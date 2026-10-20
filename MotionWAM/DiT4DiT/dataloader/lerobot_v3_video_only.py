"""
LeRobot v3.0 video-only dataset (UnifoLM_WBT_teli).

In v3.0, a single mp4 contains many episodes concatenated, and each episode's
byte/time range is described by rows in meta/episodes/chunk-*/file-*.parquet.

Layout::

    <root>/
      data/chunk-*/file-*.parquet        (ignored here, we only do video)
      videos/<image_key>/chunk-*/file-*.mp4
      meta/
        info.json
        tasks.parquet                    (task_index -> task text)
        episodes/chunk-*/file-*.parquet  (episode rows, referencing videos)

Each row of the episodes parquet has::

    episode_index: int
    tasks: list<str>
    length: int (frames within this episode)
    videos/<image_key>/chunk_index: int
    videos/<image_key>/file_index: int
    videos/<image_key>/from_timestamp: double (seconds)
    videos/<image_key>/to_timestamp:   double (seconds)

We sample a start offset within an episode and translate to absolute frame
indices inside the referenced mp4.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class LeRobotV3VideoOnlyDataset(Dataset):
    """Video + language only, LeRobot v3.0 layout."""

    def __init__(
        self,
        data_root_dir: str | Path,
        *,
        video_delta_indices: Sequence[int],
        action_video_freq_ratio: int = 1,
        image_size: Sequence[int] = (224, 224),
        video_key: str | None = None,
        samples_per_episode: int = 1,
        max_retries: int = 8,
        dataset_name: str | None = None,
        rebuild_cache: bool = False,
        video_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.rebuild_cache = bool(rebuild_cache)
        self.video_backend = str(video_backend)
        self.data_root_dir = Path(data_root_dir)
        self.videos_dir = self.data_root_dir / "videos"
        self.meta_dir = self.data_root_dir / "meta"
        for d in (self.videos_dir, self.meta_dir):
            if not d.exists():
                raise FileNotFoundError(f"Expected v3 subdir missing: {d}")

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
        self.dataset_name = dataset_name or self.data_root_dir.name

        # FPS + video key selection
        info_path = self.meta_dir / "info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"Missing info.json: {info_path}")
        info = json.load(open(info_path))
        self.fps = float(info.get("fps", 30.0))
        feats = info.get("features", {})
        all_video_keys = [k for k in feats if "image" in k.lower()]
        if not all_video_keys:
            raise RuntimeError(f"No image features in {info_path}")
        self.video_key = video_key or self._pick_video_key(all_video_keys)
        if self.video_key not in all_video_keys:
            raise RuntimeError(
                f"Requested video_key {self.video_key!r} not in {all_video_keys}"
            )

        # Task table: task_index -> text
        self.task_map: dict[int, str] = {}
        tasks_pq = self.meta_dir / "tasks.parquet"
        if tasks_pq.exists():
            import pyarrow.parquet as pq
            t = pq.read_table(tasks_pq).to_pylist()
            for row in t:
                ti = int(row.get("task_index"))
                self.task_map[ti] = _normalize_instruction(row.get("task", ""))

        # Build per-episode info
        self.episodes: List[dict] = self._index_episodes()
        if not self.episodes:
            raise RuntimeError(f"No usable v3 episodes in {self.data_root_dir}")

        logger.info(
            "LeRobotV3VideoOnlyDataset[%s] initialized: episodes=%d, fps=%s, video_key=%s, sample_offsets=%s",
            self.dataset_name, len(self.episodes), self.fps, self.video_key, self.sample_offsets,
        )

        # No VideoReader caching; see egodex_dataset.py for rationale.

    # ------------------------------------------------------------------ index

    @staticmethod
    def _pick_video_key(keys: list[str]) -> str:
        # Prefer head > ego > main over wrist/side/right-eye stereo.
        avoid = ["wrist", "side", "stereo_right"]
        pool = [k for k in keys if not any(a in k.lower() for a in avoid)]
        for hint in ("head_stereo_left", "head", "ego", "image", "main"):
            for k in pool:
                if hint in k.lower():
                    return k
        return pool[0] if pool else keys[0]

    def _index_episodes(self) -> List[dict]:
        import pyarrow.parquet as pq
        from DiT4DiT.dataloader._index_cache import (
            default_cache_path, load_index_cache, save_index_cache,
        )

        episodes_root = self.meta_dir / "episodes"
        if not episodes_root.is_dir():
            raise FileNotFoundError(f"Missing meta/episodes/: {episodes_root}")

        # Manifest files for cache invalidation: every episodes parquet + info.json.
        manifest = sorted(episodes_root.rglob("*.parquet")) + [
            self.meta_dir / "info.json",
        ]
        cache_path = default_cache_path(
            self.data_root_dir, name=".dit4dit_video_cache_lerobot_v3.pkl"
        )
        cache_params = {
            "min_episode_len": self.min_episode_len,
            "video_key": self.video_key,
            "dataset_class": "LeRobotV3VideoOnlyDataset",
        }
        cached = load_index_cache(
            cache_path,
            manifest_files=manifest,
            params=cache_params,
            rebuild=self.rebuild_cache,
        )
        if cached is not None:
            logger.info(
                "LeRobotV3VideoOnlyDataset[%s]: loaded %d episodes from cache",
                self.dataset_name, len(cached),
            )
            return cached

        prefix = f"videos/{self.video_key}"
        key_chunk = f"{prefix}/chunk_index"
        key_file = f"{prefix}/file_index"
        key_from = f"{prefix}/from_timestamp"
        key_to = f"{prefix}/to_timestamp"

        want_cols = [
            "episode_index", "tasks", "length",
            key_chunk, key_file, key_from, key_to,
        ]

        out: List[dict] = []
        # Iterate episode parquets in order
        for chunk_dir in sorted(episodes_root.glob("chunk-*")):
            if not chunk_dir.is_dir():
                continue
            for fp in sorted(chunk_dir.glob("file-*.parquet")):
                t = pq.read_table(str(fp), columns=want_cols).to_pylist()
                for row in t:
                    length = int(row["length"])
                    if length < self.min_episode_len:
                        continue
                    tasks = row.get("tasks") or []
                    instr = ""
                    if tasks and isinstance(tasks[0], str):
                        instr = _normalize_instruction(tasks[0])
                    if not instr:
                        instr = _normalize_instruction(self.dataset_name)

                    out.append({
                        "episode_index": int(row["episode_index"]),
                        "length": length,
                        "instruction": instr,
                        "video_chunk_index": int(row[key_chunk]),
                        "video_file_index": int(row[key_file]),
                        "from_timestamp": float(row[key_from]),
                        "to_timestamp": float(row[key_to]),
                    })

        save_index_cache(
            cache_path,
            episodes=out,
            manifest_files=manifest,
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

    def _mp4_path(self, ep: dict) -> Path:
        # videos/<key>/chunk-XXX/file-NNN.mp4
        return (
            self.videos_dir / self.video_key
            / f"chunk-{ep['video_chunk_index']:03d}"
            / f"file-{ep['video_file_index']:03d}.mp4"
        )

    # ------------------------------------------------------------------ Dataset API

    def __len__(self) -> int:
        return len(self.episodes) * self.samples_per_episode

    def __getitem__(self, index: int) -> dict:
        ep_idx = index % len(self.episodes)
        last_err: Exception | None = None
        for _ in range(self.max_retries):
            ep = self.episodes[ep_idx]
            try:
                mp4_path = self._mp4_path(ep)
                # Translate from_timestamp -> start frame within the concatenated mp4
                start_frame = int(round(ep["from_timestamp"] * self.fps))
                # Random t0 within the episode
                max_start_within = ep["length"] - self.max_offset - 1
                t0_within = random.randint(0, max_start_within)
                indices = [start_frame + t0_within + off for off in self.sample_offsets]

                vr = self._get_video_reader(str(mp4_path))
                # Safety: clamp to file's true frame count
                total_frames = len(vr)
                if max(indices) >= total_frames:
                    raise RuntimeError(
                        f"Computed frame index {max(indices)} exceeds mp4 length {total_frames} "
                        f"for episode {ep['episode_index']} in {mp4_path}"
                    )
                batch = vr.get_batch(indices)  # (T, H, W, 3) uint8
                frames = [self._resize_frame(batch[i], self.image_size) for i in range(batch.shape[0])]
                del batch, vr
                return {"image": frames, "lang": ep["instruction"]}
            except Exception as exc:
                last_err = exc
                ep_idx = random.randint(0, len(self.episodes) - 1)

        raise RuntimeError(
            f"LeRobotV3VideoOnlyDataset[{self.dataset_name}]: failed after {self.max_retries} retries. "
            f"Last error: {last_err}"
        )


class MultiTaskLeRobotV3VideoOnlyDataset(Dataset):
    """Wrap multiple v3 sub-datasets (one per task dir) into a single dataset."""

    def __init__(
        self,
        task_dirs: Iterable[str | Path],
        *,
        video_delta_indices: Sequence[int],
        action_video_freq_ratio: int = 1,
        image_size: Sequence[int] = (224, 224),
        video_key: str | None = None,
        samples_per_episode: int = 1,
        dataset_name: str | None = None,
        rebuild_cache: bool = False,
        video_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.sub_datasets: List[LeRobotV3VideoOnlyDataset] = []
        for td in task_dirs:
            try:
                self.sub_datasets.append(
                    LeRobotV3VideoOnlyDataset(
                        data_root_dir=td,
                        video_delta_indices=video_delta_indices,
                        action_video_freq_ratio=action_video_freq_ratio,
                        image_size=image_size,
                        video_key=video_key,
                        samples_per_episode=samples_per_episode,
                        dataset_name=Path(td).name,
                        rebuild_cache=rebuild_cache,
                        video_backend=video_backend,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping v3 task dir %s: %s", td, exc)
        if not self.sub_datasets:
            raise RuntimeError(f"No usable v3 sub-datasets in {list(task_dirs)}")

        self._cum_lens: list[int] = []
        total = 0
        for ds in self.sub_datasets:
            total += len(ds)
            self._cum_lens.append(total)
        self._total = total
        self.dataset_name = dataset_name or "multi_task_v3"
        logger.info(
            "MultiTaskLeRobotV3VideoOnlyDataset[%s]: %d sub-datasets, total=%d",
            self.dataset_name, len(self.sub_datasets), self._total,
        )

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int) -> dict:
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


def _normalize_instruction(text: str) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = text.replace("_", " ").strip().lower()
    return " ".join(text.split())
