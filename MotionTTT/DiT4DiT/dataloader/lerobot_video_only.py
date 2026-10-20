"""
Generic LeRobot-style video-only dataset for stage-1 pretraining.

This reads a LeRobot-like directory structure:
    <root>/data/chunk-XXX/episode_NNNNNN.parquet    (only for length fallback)
    <root>/videos/chunk-XXX/<video_subdir>/episode_NNNNNN.mp4
    <root>/meta/episodes.jsonl                       (preferred for length + instruction)
    <root>/meta/tasks.jsonl                          (fallback task-index -> text map)

It never reads parquet (neither action nor state), so it works for any dataset
conforming to that layout regardless of schema differences.

Output schema matches EgoDexVideoDataset:
    {"image": [np.uint8 HxWx3] * T, "lang": str}

where T = len(video_delta_indices[::action_video_freq_ratio]).

Also provides MixtureVideoDataset that combines multiple sources via weighted
sampling (chooses a source per __getitem__, then a random (episode, start) pair).
"""

from __future__ import annotations

import json
import logging
import random
import re
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


_CAMEL_RE1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_RE2 = re.compile(r"([a-z0-9])([A-Z])")


def _normalize_instruction(text: str) -> str:
    """Lowercase / collapse whitespace / split CamelCase and dots.

    Accepts either a plain string or something like
    "unlocked_waist: pick up the can, place it into the drawer".
    """
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    # Split CamelCase -> space-separated
    text = _CAMEL_RE1.sub(r"\1 \2", text)
    text = _CAMEL_RE2.sub(r"\1 \2", text)
    text = text.replace("_", " ").replace(".", " ").strip().lower()
    return " ".join(text.split())


def _auto_detect_video_subdir(videos_root: Path) -> str:
    """Find a preferred video subdir name under a chunk dir.

    When multiple view folders exist (e.g. RoboCOIN has cam_high / cam_left_wrist /
    cam_right_wrist), prefer a head/ego view over wrist views.
    """
    # Priority: exact-match ego/head names, then substring preferences
    exact_preferred = [
        "egocentric",
        "observation.images.egocentric",
        "observation.images.ego_view",
        "observation.images.image",
        "observation.images.cam_high_rgb",
        "observation.images.camera_head_rgb",
        "observation.images.head_stereo_left",
    ]
    contains_preferred = ["ego", "head", "cam_high", "image", "main"]
    avoid_substrings = ["wrist", "side", "stereo_right"]

    candidates: list[str] = []
    for chunk_dir in sorted(videos_root.glob("chunk-*")):
        if not chunk_dir.is_dir():
            continue
        for child in chunk_dir.iterdir():
            if child.is_dir():
                candidates.append(child.name)
        if candidates:
            break

    # v3.0 layout: videos/<key>/chunk-* instead of videos/chunk-*/<key>
    if not candidates:
        for child in videos_root.iterdir():
            if child.is_dir() and (child / "chunk-000").is_dir():
                candidates.append(child.name)

    if not candidates:
        raise RuntimeError(f"Could not detect video subdir under {videos_root}")

    # Exact match first
    for pref in exact_preferred:
        if pref in candidates:
            return pref

    # Substring match with avoid filter
    filtered = [c for c in candidates if not any(a in c.lower() for a in avoid_substrings)]
    pool = filtered or candidates
    for hint in contains_preferred:
        for c in pool:
            if hint in c.lower():
                return c
    return pool[0]


class LeRobotVideoOnlyDataset(Dataset):
    """Video + language only, no action/state, for one LeRobot-like directory.

    Args:
        data_root_dir: Root of a LeRobot dataset (has data/, videos/, meta/).
        video_delta_indices: Raw-frame offsets defining the sampled span.
            `sample_offsets = video_delta_indices[::action_video_freq_ratio]`.
        action_video_freq_ratio: Stride for pixel-space downsampling.
        image_size: (H, W) final resize.
        video_subdir: Name of the per-chunk video folder (e.g. 'egocentric').
            If None, auto-detected.
        samples_per_episode: Multiplier for __len__.
        instruction_override: If set, use this as lang for every sample (useful
            when episodes.jsonl has no task/instruction). Default None.
    """

    def __init__(
        self,
        data_root_dir: str | Path,
        *,
        video_delta_indices: Sequence[int],
        action_video_freq_ratio: int = 1,
        image_size: Sequence[int] = (224, 224),
        video_subdir: str | None = None,
        samples_per_episode: int = 1,
        max_retries: int = 8,
        instruction_override: str | None = None,
        dataset_name: str | None = None,
        rebuild_cache: bool = False,
        video_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.rebuild_cache = bool(rebuild_cache)
        self.video_backend = str(video_backend)
        self.data_root_dir = Path(data_root_dir)
        self.data_dir = self.data_root_dir / "data"
        self.videos_dir = self.data_root_dir / "videos"
        self.meta_dir = self.data_root_dir / "meta"
        for d in (self.data_dir, self.videos_dir, self.meta_dir):
            if not d.exists():
                raise FileNotFoundError(f"Expected LeRobot subdir missing: {d}")

        self.video_delta_indices = [int(x) for x in video_delta_indices]
        if not self.video_delta_indices:
            raise ValueError("video_delta_indices must be non-empty")
        self.action_video_freq_ratio = max(1, int(action_video_freq_ratio))
        self.sample_offsets = self.video_delta_indices[:: self.action_video_freq_ratio]
        if len(self.sample_offsets) < 2:
            raise ValueError(f"Need >=2 sampled frames, got offsets={self.sample_offsets}")
        self.max_offset = int(self.sample_offsets[-1])
        self.min_episode_len = self.max_offset + 1

        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.samples_per_episode = max(1, int(samples_per_episode))
        self.max_retries = max(1, int(max_retries))
        self.instruction_override = instruction_override
        self.dataset_name = dataset_name or self.data_root_dir.name

        # Resolve video subdir
        self.video_subdir = video_subdir or _auto_detect_video_subdir(self.videos_dir)

        # Load task_index -> text (in case episodes.jsonl references by index)
        self.task_map: dict[int, str] = {}
        tasks_path = self.meta_dir / "tasks.jsonl"
        if tasks_path.exists():
            with open(tasks_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    if "task_index" in entry:
                        self.task_map[int(entry["task_index"])] = _normalize_instruction(entry.get("task", ""))

        # Build episode list
        self.episodes: List[Tuple[Path, int, str]] = self._index_episodes()
        if not self.episodes:
            raise RuntimeError(
                f"No usable episodes in {self.data_root_dir} "
                f"(min_episode_len={self.min_episode_len})"
            )

        total_frames = sum(e[1] for e in self.episodes)
        logger.info(
            "LeRobotVideoOnlyDataset[%s] initialized: episodes=%d, total_frames=%d, "
            "video_subdir=%s, sample_offsets=%s",
            self.dataset_name, len(self.episodes), total_frames, self.video_subdir, self.sample_offsets,
        )

        # No VideoReader caching; see egodex_dataset.py for rationale.

    # ------------------------------------------------------------------ index

    def _resolve_instruction(self, entry: dict) -> str:
        """Resolve an instruction string from one episodes.jsonl row.

        Priority:
          1. explicit instruction_override
          2. episodes.jsonl 'instruction' (can be str or {'task': ...} dict)
          3. episodes.jsonl 'tasks' (list of str or list of int indices)
          4. fallback to dataset_name (derived from dir name)
        """
        if self.instruction_override is not None:
            return self.instruction_override

        instr = entry.get("instruction")
        if isinstance(instr, str) and instr:
            return _normalize_instruction(instr)
        # psi/simple style: instruction is a dict like {"task_index":..., "task":"..."}
        if isinstance(instr, dict):
            text = instr.get("task") or instr.get("instruction")
            if isinstance(text, str) and text:
                return _normalize_instruction(text)

        tasks = entry.get("tasks")
        if isinstance(tasks, list) and tasks:
            first = tasks[0]
            if isinstance(first, str):
                return _normalize_instruction(first)
            if isinstance(first, int) and first in self.task_map:
                return self.task_map[first]

        # Fallback: dataset_name (usually the task_dir name)
        return _normalize_instruction(self.dataset_name)

    def _index_episodes(self) -> List[Tuple[Path, int, str]]:
        from DiT4DiT.dataloader._index_cache import (
            default_cache_path, load_index_cache, save_index_cache,
        )

        episodes_path = self.meta_dir / "episodes.jsonl"
        if not episodes_path.exists():
            raise FileNotFoundError(f"Missing episodes.jsonl: {episodes_path}")

        cache_path = default_cache_path(
            self.data_root_dir, name=".dit4dit_video_cache_lerobot_v2.pkl"
        )
        cache_params = {
            "min_episode_len": self.min_episode_len,
            "video_subdir": self.video_subdir,
            "instruction_override": self.instruction_override,
            "dataset_class": "LeRobotVideoOnlyDataset",
        }
        cached = load_index_cache(
            cache_path,
            manifest_files=[episodes_path],
            params=cache_params,
            rebuild=self.rebuild_cache,
        )
        if cached is not None:
            logger.info(
                "LeRobotVideoOnlyDataset[%s]: loaded %d episodes from cache",
                self.dataset_name, len(cached),
            )
            return cached

        # --- Fresh scan ---

        # Scan data/chunk-*/ once to find episode -> chunk assignment
        ep_to_chunk: dict[int, str] = {}
        for chunk_dir in sorted(self.data_dir.glob("chunk-*")):
            if not chunk_dir.is_dir():
                continue
            for fp in chunk_dir.iterdir():
                name = fp.name
                if not name.startswith("episode_") or not name.endswith(".parquet"):
                    continue
                try:
                    ep_idx = int(name[len("episode_"):-len(".parquet")])
                except ValueError:
                    continue
                ep_to_chunk[ep_idx] = chunk_dir.name

        out: List[Tuple[Path, int, str]] = []
        missing_mp4 = 0
        with open(episodes_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                ep_idx = int(entry["episode_index"])
                length = int(entry["length"])
                if length < self.min_episode_len:
                    continue
                chunk_name = ep_to_chunk.get(ep_idx)
                if chunk_name is None:
                    continue
                mp4_path = (
                    self.videos_dir / chunk_name / self.video_subdir / f"episode_{ep_idx:06d}.mp4"
                )
                if not mp4_path.exists():
                    missing_mp4 += 1
                    continue
                instr = self._resolve_instruction(entry)
                out.append((mp4_path, length, instr))

        if missing_mp4 > 0:
            logger.warning(
                "LeRobotVideoOnlyDataset[%s]: %d episodes skipped due to missing mp4",
                self.dataset_name, missing_mp4,
            )

        save_index_cache(
            cache_path,
            episodes=out,
            manifest_files=[episodes_path],
            params=cache_params,
        )
        return out

    # ------------------------------------------------------------------ io

    def _get_video_reader(self, mp4_path: str):
        from DiT4DiT.dataloader.video_reader import open_video
        return open_video(mp4_path, backend=self.video_backend)

    @staticmethod
    def _resize_frame(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        h_out, w_out = size
        if frame.shape[0] == h_out and frame.shape[1] == w_out:
            return frame
        try:
            import cv2
            return cv2.resize(frame, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
        except ImportError:
            from PIL import Image
            img = Image.fromarray(frame).resize((w_out, h_out), Image.BILINEAR)
            return np.asarray(img, dtype=np.uint8)

    # ------------------------------------------------------------------ Dataset API

    def __len__(self) -> int:
        return len(self.episodes) * self.samples_per_episode

    def __getitem__(self, index: int) -> dict:
        ep_idx = index % len(self.episodes)
        last_err: Exception | None = None
        for _ in range(self.max_retries):
            mp4_path, num_frames, instruction = self.episodes[ep_idx]
            try:
                max_start = num_frames - self.max_offset - 1
                t0 = random.randint(0, max_start)
                indices = [t0 + off for off in self.sample_offsets]

                vr = self._get_video_reader(str(mp4_path))
                batch = vr.get_batch(indices)  # (T,H,W,3) RGB uint8
                frames = [self._resize_frame(batch[i], self.image_size) for i in range(batch.shape[0])]
                del batch, vr
                return {"image": frames, "lang": instruction}
            except Exception as exc:
                last_err = exc
                ep_idx = random.randint(0, len(self.episodes) - 1)

        raise RuntimeError(
            f"LeRobotVideoOnlyDataset[{self.dataset_name}]: failed after {self.max_retries} retries. "
            f"Last error: {last_err}"
        )


class MultiTaskLeRobotVideoOnlyDataset(Dataset):
    """Wrap multiple LeRobot task directories as a single virtual dataset.

    For example, GR00T Sim has 25 gr1_* task dirs, each a standalone LeRobot
    dataset. This treats them uniformly (equal episode sampling weight).
    """

    def __init__(
        self,
        task_dirs: Iterable[str | Path],
        *,
        video_delta_indices: Sequence[int],
        action_video_freq_ratio: int = 1,
        image_size: Sequence[int] = (224, 224),
        video_subdir: str | None = None,
        samples_per_episode: int = 1,
        dataset_name: str | None = None,
        rebuild_cache: bool = False,
        video_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sub_datasets: List[LeRobotVideoOnlyDataset] = []
        for td in task_dirs:
            try:
                self.sub_datasets.append(
                    LeRobotVideoOnlyDataset(
                        data_root_dir=td,
                        video_delta_indices=video_delta_indices,
                        action_video_freq_ratio=action_video_freq_ratio,
                        image_size=image_size,
                        video_subdir=video_subdir,
                        samples_per_episode=samples_per_episode,
                        dataset_name=Path(td).name,
                        rebuild_cache=rebuild_cache,
                        video_backend=video_backend,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping task dir %s: %s", td, exc)
        if not self.sub_datasets:
            raise RuntimeError(f"No usable task subsets found in {list(task_dirs)}")

        # Flat index -> (sub_dataset_idx, local_idx) mapping via cumulative lengths
        self._cum_lens: list[int] = []
        total = 0
        for ds in self.sub_datasets:
            total += len(ds)
            self._cum_lens.append(total)
        self._total = total
        self.dataset_name = dataset_name or "multi_task"

        logger.info(
            "MultiTaskLeRobotVideoOnlyDataset[%s]: %d sub-datasets, total samples=%d",
            self.dataset_name, len(self.sub_datasets), self._total,
        )

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int) -> dict:
        # Binary search into cumulative lengths
        lo, hi = 0, len(self._cum_lens) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if index < self._cum_lens[mid]:
                hi = mid
            else:
                lo = mid + 1
        sub_idx = lo
        local_idx = index - (self._cum_lens[sub_idx - 1] if sub_idx > 0 else 0)
        return self.sub_datasets[sub_idx][local_idx]


class MixtureVideoDataset(Dataset):
    """Weighted mixture of several video-only datasets.

    __len__ is the sum of all sub-dataset lengths, but __getitem__ samples a
    source according to weights and then picks a random sample from that source
    (the input index determines the RNG seed for reproducibility but not the
    source). Similar in spirit to LeRobotMixtureDataset.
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
            "MixtureVideoDataset: %d sources, weights=%s, total len=%d",
            len(self._datasets), self._probs.tolist(), self._total,
        )

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int) -> dict:
        # Use global RNG (each worker has its own seed set by torch DataLoader).
        src_idx = int(np.random.choice(len(self._datasets), p=self._probs))
        ds = self._datasets[src_idx]
        local_idx = random.randint(0, len(ds) - 1)
        return ds[local_idx]
