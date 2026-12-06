"""
Stage-2 multi-embodiment action dataset.

Returns per-sample dicts of the schema DiT4DiT.forward expects in joint/action
mode::

    {
        "image":          [T frames, HWC uint8],
        "lang":           str,
        "action":         np.float32 (chunk_len, max_action_dim),  # padded
        "action_mask":    np.bool_   (chunk_len, max_action_dim),  # True on valid dims
        "state":          np.float32 (1, max_state_dim),           # padded, optional
        "embodiment_id":  int,                                      # index into action head's CategorySpecificMLP
        "dataset_name":   str,                                      # for debugging / logging
    }

Stage-2 embodiments (see EmbodimentTag -- must stay in sync):

    0  gr1_fourier_44    44-dim GR1 + Fourier hands full-body joints
    1  g1_psi_36         36-dim Psi G1 (L/R hand+arm + rpy/height/torso)
    2  g1_unifolm_36     36-dim UnifoLM robot_q_desired (distinct from psi)
    3  g1edu_28          28-dim RoboCOIN G1edu (4x7 joints, drops last 2 unlabeled)
    4  humanoid_g1_28    28-dim Humanoid-Everyday G1-only (hand_angles + sol_q)

Multiple sources may map to the same embodiment (e.g. gr00t_sim + gr00t_teleop
both -> 0). Each source has its own `AssembleFn` that reads one row's raw
parquet cells and returns (action_vec, state_vec) in the source's native
layout; we then pad to max_action_dim / max_state_dim and attach a mask.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset

from DiT4DiT.dataloader.gr00t_lerobot.embodiment_tags import (
    EMBODIMENT_TAG_MAPPING,
    EmbodimentTag,
)
from DiT4DiT.dataloader.video_reader import open_video
from DiT4DiT.dataloader._index_cache import (
    default_cache_path,
    load_index_cache,
    save_index_cache,
)

logger = logging.getLogger(__name__)


# Maximum action / state dims we pad to. 44 is the largest (gr1_fourier); we
# leave a small buffer so that adding a slightly larger embodiment doesn't
# force a projector re-initialization.
DEFAULT_MAX_ACTION_DIM = 48
DEFAULT_MAX_STATE_DIM = 64


# --------------------------------------------------------------------- helpers


def _normalize_instruction(text: Any) -> str:
    """Lowercased, collapsed-whitespace instruction from various inputs."""
    if text is None:
        return ""
    if isinstance(text, (list, tuple)) and text:
        text = text[0]
    if isinstance(text, dict):
        text = text.get("task") or text.get("instruction") or ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not isinstance(text, str):
        text = str(text)
    return " ".join(text.replace("_", " ").strip().lower().split())


def _pad_action(
    action: np.ndarray,
    max_action_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pad (T, D) action to (T, max_action_dim); return (padded, mask)."""
    T, D = action.shape
    if D > max_action_dim:
        raise ValueError(
            f"action dim {D} exceeds max_action_dim {max_action_dim}; "
            f"increase max_action_dim or slice the source action layout."
        )
    padded = np.zeros((T, max_action_dim), dtype=np.float32)
    padded[:, :D] = action.astype(np.float32, copy=False)
    mask = np.zeros((T, max_action_dim), dtype=bool)
    mask[:, :D] = True
    return padded, mask


def _pad_state(state: np.ndarray, max_state_dim: int) -> np.ndarray:
    """Pad (1, D) state to (1, max_state_dim)."""
    if state.ndim == 1:
        state = state[None, :]
    assert state.ndim == 2
    if state.shape[1] > max_state_dim:
        state = state[:, :max_state_dim]
    padded = np.zeros((state.shape[0], max_state_dim), dtype=np.float32)
    padded[:, : state.shape[1]] = state.astype(np.float32, copy=False)
    return padded


# --------------------------------------------------------------------- per-source assembly

# An AssembleFn takes a raw parquet row (dict of column name -> value) and
# returns (action_native, state_native). Shapes are source-specific; padding
# happens one layer up. Row dicts only contain the columns this source needs.

AssembleFn = Callable[[dict], Tuple[np.ndarray, np.ndarray]]


def _asm_gr00t_gr1(row: dict) -> Tuple[np.ndarray, np.ndarray]:
    """gr00t_sim_gr1 and gr00t_teleop_gr1_robot: action=44, state column(s) from modality.json.
    Both use a single `action` column (44) and a single `observation.state` column."""
    act = np.asarray(row["action"], dtype=np.float32)
    st = row.get("observation.state")
    state = np.asarray(st, dtype=np.float32) if st is not None else np.zeros(1, dtype=np.float32)
    return act, state


def _asm_psi_g1(row: dict) -> Tuple[np.ndarray, np.ndarray]:
    """psi_real and psi_simple: action=36, states=32 (different dim, OK after padding)."""
    act = np.asarray(row["action"], dtype=np.float32)
    st = row.get("states")
    state = np.asarray(st, dtype=np.float32) if st is not None else np.zeros(1, dtype=np.float32)
    return act, state


def _asm_unifolm(row: dict) -> Tuple[np.ndarray, np.ndarray]:
    """unifolm_wbt: prefer action.robot_q_desired (36) as the unified action.
    State is observation.state.robot_q_current if available."""
    act = np.asarray(row["action.robot_q_desired"], dtype=np.float32)
    st = row.get("observation.state.robot_q_current")
    state = np.asarray(st, dtype=np.float32) if st is not None else np.zeros(1, dtype=np.float32)
    return act, state


def _asm_g1edu(row: dict) -> Tuple[np.ndarray, np.ndarray]:
    """robocoin_g1edu: action is 30-dim but only first 28 are labeled; drop last 2."""
    act = np.asarray(row["action"], dtype=np.float32)
    if act.shape[-1] > 28:
        act = act[..., :28]
    st = row.get("observation.state")
    state = np.asarray(st, dtype=np.float32) if st is not None else np.zeros(1, dtype=np.float32)
    if state.shape[-1] > 28:
        state = state[..., :28]
    return act, state


def _asm_humanoid_g1(row: dict) -> Tuple[np.ndarray, np.ndarray]:
    """humanoid_everyday G1-only: action is 28-dim (7+7+7+7). State is concat of
    observation.arm_joints (14) + observation.hand_joints (14) = 28."""
    act = np.asarray(row["action"], dtype=np.float32)
    arm = np.asarray(row.get("observation.arm_joints", []), dtype=np.float32)
    hand = np.asarray(row.get("observation.hand_joints", []), dtype=np.float32)
    state = np.concatenate([arm, hand], axis=-1) if arm.size or hand.size else np.zeros(1, dtype=np.float32)
    return act, state


ASSEMBLERS: dict[str, AssembleFn] = {
    "gr00t_gr1": _asm_gr00t_gr1,
    "psi_g1": _asm_psi_g1,
    "unifolm": _asm_unifolm,
    "g1edu": _asm_g1edu,
    "humanoid_g1": _asm_humanoid_g1,
}


# Embodiment-tag-string -> integer id for the action head projector.
# Resolved once at import to fail loudly if EmbodimentTag enum changes.
EMB_IDS = {
    "gr1_fourier_44": EMBODIMENT_TAG_MAPPING[EmbodimentTag.GR1_FOURIER_44.value],
    "g1_psi_36":      EMBODIMENT_TAG_MAPPING[EmbodimentTag.G1_PSI_36.value],
    "g1_unifolm_36":  EMBODIMENT_TAG_MAPPING[EmbodimentTag.G1_UNIFOLM_36.value],
    "g1edu_28":       EMBODIMENT_TAG_MAPPING[EmbodimentTag.G1EDU_28.value],
    "humanoid_g1_28": EMBODIMENT_TAG_MAPPING[EmbodimentTag.HUMANOID_G1_28.value],
}


# --------------------------------------------------------------------- dataset


@dataclass
class _EpisodeRef:
    """Pointer to one usable episode inside a concrete LeRobot dataset root."""
    data_parquet: Path   # data/chunk-*/episode_*.parquet (v2) or file-*.parquet (v3)
    mp4_path: Path
    length: int
    instruction: str
    # v2 layout: episode_start_frame=0 in the parquet; v3: start is offset.
    start_frame: int
    # v3: which (chunk, file) index the mp4 lives in; v2: unused.
    is_v3: bool


class LeRobotActionDataset(Dataset):
    """One source inside the stage-2 mixture (one LeRobot root directory).

    Supports:
      - LeRobot v2 (per-episode parquet, per-episode mp4)
      - LeRobot v3 (multi-episode-per-file parquet + multi-episode-per-file mp4)
      - optional `robot_type_filter` to pick only episodes matching a value in
        episodes.jsonl (used by humanoid_everyday to drop H1)

    Each sample reads `chunk_size` consecutive action rows starting from a random
    position within an episode, runs the per-source assembler to produce native
    (T, D_action) + (D_state,), pads to max_action_dim / max_state_dim, and
    returns along with the corresponding mp4 frames + language.
    """

    def __init__(
        self,
        data_root_dir: str | Path,
        *,
        assembler: str,
        embodiment_id: int,
        action_chunk_size: int,
        video_delta_indices: Sequence[int],
        action_video_freq_ratio: int = 1,
        image_size: Sequence[int] = (224, 224),
        video_subdir: str | None = None,
        video_key: str | None = None,     # v3 only
        video_backend: str = "auto",
        robot_type_filter: str | None = None,
        max_action_dim: int = DEFAULT_MAX_ACTION_DIM,
        max_state_dim: int = DEFAULT_MAX_STATE_DIM,
        dataset_name: str | None = None,
        max_retries: int = 8,
        rebuild_cache: bool = False,
        include_prev_action: bool = False,
    ) -> None:
        super().__init__()
        self.data_root_dir = Path(data_root_dir)
        self.data_dir = self.data_root_dir / "data"
        self.videos_dir = self.data_root_dir / "videos"
        self.meta_dir = self.data_root_dir / "meta"
        for d in (self.data_dir, self.videos_dir, self.meta_dir):
            if not d.exists():
                raise FileNotFoundError(f"Missing LeRobot subdir: {d}")

        if assembler not in ASSEMBLERS:
            raise ValueError(f"Unknown assembler {assembler!r}; options: {list(ASSEMBLERS)}")
        self.assembler_name = assembler
        self.assembler_fn: AssembleFn = ASSEMBLERS[assembler]
        self.embodiment_id = int(embodiment_id)
        self.action_chunk_size = int(action_chunk_size)
        self.video_delta_indices = [int(x) for x in video_delta_indices]
        self.action_video_freq_ratio = max(1, int(action_video_freq_ratio))
        self.sample_offsets = self.video_delta_indices[:: self.action_video_freq_ratio]
        if len(self.sample_offsets) < 2:
            raise ValueError(f"Need >=2 sampled frames, got {self.sample_offsets}")
        self.max_video_offset = int(self.sample_offsets[-1])
        # Minimum episode length needed to sample this many frames AND chunk_size actions.
        self.min_episode_len = max(self.max_video_offset + 1, self.action_chunk_size + 1)

        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.video_subdir = video_subdir        # v2
        self.video_key = video_key              # v3
        self.video_backend = str(video_backend)
        self.robot_type_filter = robot_type_filter
        self.max_action_dim = int(max_action_dim)
        self.max_state_dim = int(max_state_dim)
        self.dataset_name = dataset_name or self.data_root_dir.name
        self.max_retries = max(1, int(max_retries))
        self.rebuild_cache = bool(rebuild_cache)
        self.include_prev_action = bool(include_prev_action)

        self.info = self._load_info()
        self.fps = float(self.info.get("fps", 30.0))
        self.is_v3 = "v3" in str(self.info.get("codebase_version", "")).lower()
        self.episodes = self._index_episodes()
        if not self.episodes:
            raise RuntimeError(f"No usable episodes in {self.data_root_dir}")

        logger.info(
            "LeRobotActionDataset[%s]: %d episodes, embodiment_id=%d, v3=%s, fps=%s, chunk=%d",
            self.dataset_name, len(self.episodes), self.embodiment_id,
            self.is_v3, self.fps, self.action_chunk_size,
        )

    # ------------------------------------------------------------------ setup

    def _load_info(self) -> dict:
        p = self.meta_dir / "info.json"
        return json.load(open(p)) if p.exists() else {}

    def _index_episodes(self) -> List[_EpisodeRef]:
        cache_path = default_cache_path(
            self.data_root_dir, name=".dit4dit_action_cache.pkl"
        )
        cache_params = {
            "assembler": self.assembler_name,
            "min_episode_len": self.min_episode_len,
            "video_subdir": self.video_subdir,
            "video_key": self.video_key,
            "robot_type_filter": self.robot_type_filter,
            "dataset_class": "LeRobotActionDataset",
            "is_v3": self.is_v3,
        }
        manifest: list[Path] = []
        if self.is_v3:
            manifest.extend(sorted((self.meta_dir / "episodes").rglob("*.parquet")))
            manifest.append(self.meta_dir / "info.json")
        else:
            manifest.append(self.meta_dir / "episodes.jsonl")
        cached = load_index_cache(
            cache_path,
            manifest_files=manifest,
            params=cache_params,
            rebuild=self.rebuild_cache,
        )
        if cached is not None:
            logger.info("LeRobotActionDataset[%s]: loaded %d episodes from cache",
                        self.dataset_name, len(cached))
            return cached

        episodes = self._scan_v3() if self.is_v3 else self._scan_v2()
        save_index_cache(
            cache_path,
            episodes=episodes,
            manifest_files=manifest,
            params=cache_params,
        )
        return episodes

    def _scan_v2(self) -> List[_EpisodeRef]:
        # Map episode_index -> chunk name by scanning the filesystem once.
        ep_to_chunk: dict[int, str] = {}
        for chunk_dir in sorted(self.data_dir.glob("chunk-*")):
            if not chunk_dir.is_dir():
                continue
            for fp in chunk_dir.iterdir():
                name = fp.name
                if name.startswith("episode_") and name.endswith(".parquet"):
                    try:
                        ep_idx = int(name[len("episode_"):-len(".parquet")])
                    except ValueError:
                        continue
                    ep_to_chunk[ep_idx] = chunk_dir.name

        out: List[_EpisodeRef] = []
        with open(self.meta_dir / "episodes.jsonl") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                length = int(entry["length"])
                if length < self.min_episode_len:
                    continue
                # Robot type filter (e.g. humanoid_everyday: keep g1, skip h1)
                if self.robot_type_filter is not None:
                    rt = entry.get("robot_type")
                    if rt != self.robot_type_filter:
                        continue
                ep_idx = int(entry["episode_index"])
                chunk = ep_to_chunk.get(ep_idx)
                if chunk is None:
                    continue

                parquet_path = self.data_dir / chunk / f"episode_{ep_idx:06d}.parquet"
                # Find mp4 under videos/<chunk>/<subdir>/episode_*.mp4
                if self.video_subdir is None:
                    video_subdir = self._auto_detect_v2_video_subdir(chunk)
                else:
                    video_subdir = self.video_subdir
                mp4_path = self.videos_dir / chunk / video_subdir / f"episode_{ep_idx:06d}.mp4"
                if not mp4_path.exists():
                    continue

                # Instruction: prefer episodes.jsonl's `instruction` (may be
                # str or {'task': ...} dict in psi_simple); fall back to tasks
                # list, then to dataset_name.
                instr = entry.get("instruction")
                if isinstance(instr, dict):
                    instr = instr.get("task") or instr.get("instruction")
                if not isinstance(instr, str) or not instr:
                    tasks = entry.get("tasks")
                    if isinstance(tasks, list) and tasks:
                        first = tasks[0]
                        if isinstance(first, str):
                            instr = first
                        elif isinstance(first, int):
                            # tasks references meta/tasks.jsonl by index;
                            # resolve lazily on first use.
                            instr = self._resolve_task_index(first)
                        else:
                            instr = self.dataset_name
                    else:
                        instr = self.dataset_name
                out.append(_EpisodeRef(
                    data_parquet=parquet_path,
                    mp4_path=mp4_path,
                    length=length,
                    instruction=_normalize_instruction(instr),
                    start_frame=0,
                    is_v3=False,
                ))
        return out

    def _resolve_task_index(self, task_index: int) -> str:
        """Read meta/tasks.jsonl once and cache task_index -> task text."""
        if not hasattr(self, "_task_map"):
            self._task_map: dict[int, str] = {}
            tasks_path = self.meta_dir / "tasks.jsonl"
            if tasks_path.exists():
                with open(tasks_path) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if "task_index" in row:
                            # Prefer human-readable 'description' over 'task' (which
                            # is sometimes a slash-separated path like
                            # "g1/Pick_bottle_..."). Both are fine after normalize.
                            text = row.get("description") or row.get("task") or ""
                            self._task_map[int(row["task_index"])] = text
        return self._task_map.get(task_index, self.dataset_name)

    def _auto_detect_v2_video_subdir(self, chunk_name: str) -> str:
        chunk_dir = self.videos_dir / chunk_name
        if not chunk_dir.is_dir():
            return ""
        # Prefer head/ego view; avoid wrist.
        preferred = [
            "egocentric", "observation.images.egocentric",
            "observation.images.ego_view", "observation.images.image",
            "observation.images.ego_view_freq20",
            "observation.images.cam_high_rgb", "observation.images.camera_head_rgb",
        ]
        children = [c.name for c in chunk_dir.iterdir() if c.is_dir()]
        for p in preferred:
            if p in children:
                return p
        # Fall back to any non-wrist child
        for c in children:
            if "wrist" not in c.lower():
                return c
        return children[0] if children else ""

    def _scan_v3(self) -> List[_EpisodeRef]:
        import pyarrow.parquet as pq

        if self.video_key is None:
            raise ValueError("v3 layout requires explicit video_key")

        # Useful per-video-key columns to locate the mp4 and the time slice.
        prefix = f"videos/{self.video_key}"
        key_chunk = f"{prefix}/chunk_index"
        key_file = f"{prefix}/file_index"
        key_from = f"{prefix}/from_timestamp"

        want_cols = [
            "episode_index", "tasks", "length",
            "data/chunk_index", "data/file_index",
            key_chunk, key_file, key_from,
        ]
        out: List[_EpisodeRef] = []
        episodes_root = self.meta_dir / "episodes"
        for chunk in sorted(episodes_root.glob("chunk-*")):
            for fp in sorted(chunk.glob("file-*.parquet")):
                t = pq.read_table(str(fp), columns=want_cols).to_pylist()
                for row in t:
                    length = int(row["length"])
                    if length < self.min_episode_len:
                        continue

                    instr = self.dataset_name
                    tasks = row.get("tasks") or []
                    if isinstance(tasks, list) and tasks and isinstance(tasks[0], str):
                        instr = tasks[0]

                    # v3 data parquet
                    data_parquet = (
                        self.data_dir
                        / f"chunk-{int(row['data/chunk_index']):03d}"
                        / f"file-{int(row['data/file_index']):03d}.parquet"
                    )
                    mp4_path = (
                        self.videos_dir / self.video_key
                        / f"chunk-{int(row[key_chunk]):03d}"
                        / f"file-{int(row[key_file]):03d}.mp4"
                    )
                    if not data_parquet.exists() or not mp4_path.exists():
                        continue

                    start_frame = int(round(float(row[key_from]) * self.fps))

                    out.append(_EpisodeRef(
                        data_parquet=data_parquet,
                        mp4_path=mp4_path,
                        length=length,
                        instruction=_normalize_instruction(instr),
                        start_frame=start_frame,
                        is_v3=True,
                    ))
        return out

    # ------------------------------------------------------------------ io

    @staticmethod
    def _resize(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        if frame.shape[0] == size[0] and frame.shape[1] == size[1]:
            return frame
        try:
            import cv2
            return cv2.resize(frame, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
        except ImportError:
            from PIL import Image
            return np.asarray(Image.fromarray(frame).resize((size[1], size[0]), Image.BILINEAR), dtype=np.uint8)

    def _read_frames(self, mp4_path: Path, indices: List[int]) -> List[np.ndarray]:
        vr = open_video(str(mp4_path), backend=self.video_backend)
        batch = vr.get_batch(indices)  # (T,H,W,3) uint8
        frames = [self._resize(batch[i], self.image_size) for i in range(batch.shape[0])]
        del batch, vr
        return frames

    def _read_action_chunk(self, ep: _EpisodeRef, start_within_ep: int) -> Tuple[np.ndarray, np.ndarray]:
        """Read action_chunk_size rows starting at start_within_ep (relative to
        episode start). Returns (action_T_D, state_D_from_first_row)."""
        import pyarrow.parquet as pq

        if ep.is_v3:
            # v3: episode's rows within the file span [start_within_ep+0 .. +chunk_size)
            # starting from ep.start_frame inside the whole file.
            row_offset = ep.start_frame + start_within_ep
            row_limit = self.action_chunk_size
        else:
            row_offset = start_within_ep
            row_limit = self.action_chunk_size

        # Read only the rows we need. pyarrow's slice is cheap; we read all columns
        # then pick what the assembler wants -- keeps the helper column-agnostic.
        t = pq.read_table(str(ep.data_parquet))
        sub = t.slice(row_offset, row_limit).to_pylist()
        if len(sub) < row_limit:
            raise RuntimeError(
                f"parquet slice too short ({len(sub)}<{row_limit}) at {ep.data_parquet}"
            )

        actions = []
        state = None
        for i, row in enumerate(sub):
            a, s = self.assembler_fn(row)
            actions.append(np.asarray(a, dtype=np.float32))
            if i == 0:
                state = np.asarray(s, dtype=np.float32)
        action_arr = np.stack(actions, axis=0)  # (T, D)
        if state is None:
            state = np.zeros(1, dtype=np.float32)
        return action_arr, state

    # ------------------------------------------------------------------ Dataset API

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> dict:
        ep_idx = index % len(self.episodes)
        last_err: Exception | None = None
        for _ in range(self.max_retries):
            ep = self.episodes[ep_idx]
            try:
                max_start = ep.length - max(self.max_video_offset, self.action_chunk_size) - 1
                if max_start < 0:
                    raise RuntimeError(f"episode too short: length={ep.length}")
                t0 = random.randint(0, max_start)

                # Video frames (in global mp4 coordinates for v3)
                video_base = ep.start_frame + t0
                video_idx = [video_base + off for off in self.sample_offsets]
                frames = self._read_frames(ep.mp4_path, video_idx)

                # Action chunk (episode-relative; _read_action_chunk adds
                # start_frame for v3 internally).
                action_native, state_native = self._read_action_chunk(ep, t0)

                # Pad both action and state to max_*_dim with masks.
                action_padded, action_mask = _pad_action(action_native, self.max_action_dim)
                state_padded = _pad_state(state_native, self.max_state_dim)

                sample = {
                    "image": frames,
                    "lang": ep.instruction,
                    "action": action_padded,
                    "action_mask": action_mask,
                    "state": state_padded,
                    "embodiment_id": self.embodiment_id,
                    "dataset_name": self.dataset_name,
                }
                if self.include_prev_action:
                    if t0 > 0:
                        prev_chunk, _ = self._read_action_chunk(ep, t0 - 1)
                        prev_native = prev_chunk[0:1]
                    else:
                        prev_native = action_native[0:1]
                    prev_padded, prev_mask = _pad_action(prev_native, self.max_action_dim)
                    sample["prev_action"] = prev_padded[0]
                    sample["prev_action_mask"] = prev_mask[0]
                    sample["has_prev_action"] = bool(t0 > 0)
                    sample["is_episode_start"] = bool(t0 == 0)
                return sample
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                ep_idx = random.randint(0, len(self.episodes) - 1)

        raise RuntimeError(
            f"LeRobotActionDataset[{self.dataset_name}]: exhausted retries. Last error: {last_err}"
        )


# --------------------------------------------------------------------- mixture


class ActionMixtureDataset(Dataset):
    """Weighted mixture of multiple LeRobotActionDataset instances.

    Same sampling semantics as stage-1's MixtureVideoDataset: __getitem__
    ignores its ``index`` argument and picks a source by weight, then a random
    local index from that source. __len__ is the total for book-keeping only.
    """

    def __init__(self, mixture: Sequence[Tuple[Dataset, float]]) -> None:
        super().__init__()
        if not mixture:
            raise ValueError("mixture must be non-empty")
        self._datasets = [ds for ds, _ in mixture]
        weights = np.array([float(w) for _, w in mixture], dtype=np.float64)
        if (weights <= 0).any():
            raise ValueError("All mixture weights must be positive")
        self._probs = weights / weights.sum()
        self._total = sum(len(ds) for ds in self._datasets)
        logger.info(
            "ActionMixtureDataset: %d sources, probs=%s, total len=%d",
            len(self._datasets), self._probs.tolist(), self._total,
        )

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int) -> dict:
        _ = index  # intentionally ignored; we sample by weight
        src_idx = int(np.random.choice(len(self._datasets), p=self._probs))
        ds = self._datasets[src_idx]
        local_idx = random.randint(0, len(ds) - 1)
        return ds[local_idx]


# --------------------------------------------------------------------- helper: multi-task collection

def collect_task_dirs(parent: str | Path, patterns: Iterable[str]) -> List[Path]:
    """Expand a list of glob patterns under `parent`, skipping hidden dirs."""
    parent = Path(parent)
    dirs: list[Path] = []
    seen: set[str] = set()
    for pat in patterns:
        for p in sorted(parent.glob(str(pat))):
            if p.is_dir() and not p.name.startswith(".") and str(p) not in seen:
                dirs.append(p)
                seen.add(str(p))
    return dirs
