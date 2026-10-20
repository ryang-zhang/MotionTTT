"""
EgoDex video-only dataset for DiT4DiT stage-1 pretraining.

Outputs samples in the schema expected by DiT4DiT video_fm_only forward:
    {
        "image": [frame_0, frame_1, ..., frame_{T-1}],  # HWC np.uint8 (or PIL) frames
        "lang":  str,
    }

Where frame_0 is the conditioning frame and frame_1..T-1 are temporally-later
frames used as future-video flow-matching targets. T is controlled by
`video_delta_indices` + `action_video_freq_ratio` to match the LeRobot path.

Data layout (LeRobot-like, without info.json):
    <root>/data/chunk-xxx/episode_NNNNNN.parquet        # has frame_index, task_index
    <root>/videos/chunk-xxx/observation.images.image/episode_NNNNNN.mp4
    <root>/meta/tasks.jsonl                              # task_index -> task description
    <root>/meta/episodes.jsonl                           # episode_index -> tasks/length
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def _normalize_instruction(text: str) -> str:
    """Normalize a task description to a lowercased, whitespace-collapsed string."""
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = text.replace("_", " ").strip().lower()
    return " ".join(text.split())


class EgoDexVideoDataset(Dataset):
    """EgoDex dataset that returns a multi-frame video clip + language instruction.

    The clip is sampled at pixel-space indices::

        raw_offsets = list(video_delta_indices)                     # e.g. [0..16]
        sample_offsets = raw_offsets[::action_video_freq_ratio]     # e.g. [0,2,4,...,16] -> 9 frames

    so that the returned frame count matches what Cosmos25_Video expects.
    """

    def __init__(
        self,
        data_root_dir: str | Path,
        *,
        video_delta_indices: Sequence[int],
        action_video_freq_ratio: int = 2,
        image_size: Sequence[int] = (224, 224),
        min_episode_len: int | None = None,
        samples_per_episode: int = 1,
        max_retries: int = 8,
        rebuild_cache: bool = False,
        video_backend: str = "auto",
    ) -> None:
        super().__init__()

        self.rebuild_cache = bool(rebuild_cache)
        self.video_backend = str(video_backend)
        self.data_root_dir = Path(data_root_dir)
        if not self.data_root_dir.exists():
            raise FileNotFoundError(f"EgoDex data_root_dir does not exist: {self.data_root_dir}")

        self.data_dir = self.data_root_dir / "data"
        self.videos_dir = self.data_root_dir / "videos"
        self.meta_dir = self.data_root_dir / "meta"
        for d in (self.data_dir, self.videos_dir, self.meta_dir):
            if not d.exists():
                raise FileNotFoundError(f"Expected EgoDex subdir missing: {d}")

        self.video_delta_indices = [int(x) for x in video_delta_indices]
        if len(self.video_delta_indices) == 0:
            raise ValueError("video_delta_indices must be non-empty")
        self.action_video_freq_ratio = max(1, int(action_video_freq_ratio))

        # Final pixel-space sample offsets (relative to t0)
        self.sample_offsets = self.video_delta_indices[:: self.action_video_freq_ratio]
        if len(self.sample_offsets) < 2:
            raise ValueError(
                "After pixel-space downsampling there must be >=2 frames "
                "(need at least 1 conditioning + 1 future). "
                f"Got offsets={self.sample_offsets}"
            )
        self.max_offset = int(self.sample_offsets[-1])

        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.samples_per_episode = max(1, int(samples_per_episode))
        self.max_retries = max(1, int(max_retries))

        self.min_episode_len = (
            int(min_episode_len)
            if min_episode_len is not None
            else (self.max_offset + 1)
        )
        if self.min_episode_len < self.max_offset + 1:
            self.min_episode_len = self.max_offset + 1

        # Build episode index: list of (mp4_path, length, instruction)
        self.episodes = self._index_episodes()
        if len(self.episodes) == 0:
            raise RuntimeError(f"No usable EgoDex episodes found under {self.data_root_dir}")

        total_frames = sum(e[1] for e in self.episodes)
        logger.info(
            "EgoDexVideoDataset initialized: episodes=%d, total_frames=%d, "
            "sample_offsets=%s, image_size=%s",
            len(self.episodes),
            total_frames,
            self.sample_offsets,
            self.image_size,
        )

        # NOTE: we deliberately do NOT cache VideoReader instances.
        # decord's VideoReader holds an internal frame pool that grows with
        # usage and does not release even on .close() / gc; keeping any
        # instances alive over many iterations leaks memory (~50 MB per
        # 1080p file read). We take the hit of ~22 ms per cold open instead.
        # See lerobot_video_only.py / lerobot_v3_video_only.py for the same.

    # ------------------------------------------------------------------ index

    def _index_episodes(self) -> List[Tuple[Path, int, str]]:
        """Return list of (mp4_path, num_frames, instruction).

        Uses episodes.jsonl for (length, tasks) so we never have to open any
        parquet at init -- EgoDex has ~275k episodes, and per-file reads don't
        scale.

        LeRobot layout: mp4 path is
            <root>/videos/chunk-XXX/observation.images.image/episode_NNNNNN.mp4
        where chunk-XXX is determined by LeRobot's chunk size (typically 1000
        episodes per chunk). We infer it from the data/ parquet layout instead of
        assuming a constant chunk size.

        First call scans the filesystem (~80s on NAS); result is cached to
        pickle under data_root_dir and reloaded instantly on subsequent runs.
        """
        from DiT4DiT.dataloader._index_cache import (
            default_cache_path, load_index_cache, save_index_cache,
        )

        episodes_path = self.meta_dir / "episodes.jsonl"

        cache_path = default_cache_path(self.data_root_dir, name=".dit4dit_video_cache_egodex.pkl")
        cache_params = {
            "min_episode_len": self.min_episode_len,
            "dataset_class": "EgoDexVideoDataset",
        }
        cached = load_index_cache(
            cache_path,
            manifest_files=[episodes_path],
            params=cache_params,
            rebuild=self.rebuild_cache,
        )
        if cached is not None:
            logger.info("EgoDexVideoDataset: loaded %d episodes from cache %s",
                        len(cached), cache_path)
            return cached

        # --- Fresh scan ---

        # Step 1: map episode_index -> (length, instruction)
        ep_meta: dict[int, Tuple[int, str]] = {}
        with open(episodes_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                ep_idx = int(entry["episode_index"])
                length = int(entry["length"])
                tasks = entry.get("tasks", [])
                instr_raw = tasks[0] if isinstance(tasks, list) and len(tasks) > 0 else ""
                ep_meta[ep_idx] = (length, _normalize_instruction(instr_raw))

        # Step 2: scan data/chunk-*/ to find which chunk each episode belongs to
        # This is one os.scandir per chunk dir (cheap), not per file parquet read.
        ep_to_chunk: dict[int, str] = {}
        for chunk_dir in sorted(self.data_dir.glob("chunk-*")):
            if not chunk_dir.is_dir():
                continue
            chunk_name = chunk_dir.name
            for entry in chunk_dir.iterdir():
                name = entry.name
                if not name.startswith("episode_") or not name.endswith(".parquet"):
                    continue
                try:
                    ep_idx = int(name[len("episode_"):-len(".parquet")])
                except ValueError:
                    continue
                ep_to_chunk[ep_idx] = chunk_name

        # Step 3: build final episode list
        out: List[Tuple[Path, int, str]] = []
        missing_mp4 = 0
        for ep_idx, (length, instr) in ep_meta.items():
            chunk_name = ep_to_chunk.get(ep_idx)
            if chunk_name is None:
                continue
            if length < self.min_episode_len:
                continue
            mp4_path = (
                self.videos_dir / chunk_name / "observation.images.image" / f"episode_{ep_idx:06d}.mp4"
            )
            if not mp4_path.exists():
                missing_mp4 += 1
                continue
            out.append((mp4_path, length, instr))

        if missing_mp4 > 0:
            logger.warning("EgoDexVideoDataset: %d episodes skipped due to missing mp4", missing_mp4)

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
        # Always a fresh reader -- see __init__ note on why we don't cache.
        return open_video(mp4_path, backend=self.video_backend)

    def _sample_start_frame(self, num_frames: int) -> int:
        max_start = num_frames - self.max_offset - 1
        if max_start < 0:
            raise ValueError(
                f"Episode too short: num_frames={num_frames}, need at least {self.max_offset + 1}"
            )
        return random.randint(0, max_start)

    @staticmethod
    def _resize_frame(frame: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """Resize HWC uint8 frame to (H, W). Using cv2 for speed; numpy path as fallback."""
        h_out, w_out = size
        if frame.shape[0] == h_out and frame.shape[1] == w_out:
            return frame
        try:
            import cv2  # local import
            return cv2.resize(frame, (w_out, h_out), interpolation=cv2.INTER_LINEAR)
        except ImportError:
            from PIL import Image
            img = Image.fromarray(frame).resize((w_out, h_out), Image.BILINEAR)
            return np.asarray(img, dtype=np.uint8)

    # ------------------------------------------------------------------ Dataset API

    def __len__(self) -> int:
        return len(self.episodes) * self.samples_per_episode

    def __getitem__(self, index: int) -> dict:
        # Map virtual index to episode; the within-episode frame is random.
        ep_idx = index % len(self.episodes)

        last_err: Exception | None = None
        for _ in range(self.max_retries):
            mp4_path, num_frames, instruction = self.episodes[ep_idx]
            try:
                t0 = self._sample_start_frame(num_frames)
                indices = [t0 + off for off in self.sample_offsets]

                vr = self._get_video_reader(str(mp4_path))
                # decord returns frames in RGB HWC uint8
                batch = vr.get_batch(indices)  # (T, H, W, 3) uint8

                frames = [
                    self._resize_frame(batch[i], self.image_size)
                    for i in range(batch.shape[0])
                ]

                # Release the big raw (T,1080,1920,3) buffer and the reader
                # before returning; don't let them survive into the next call.
                del batch, vr

                return {
                    "image": frames,
                    "lang": instruction,
                }
            except Exception as exc:
                last_err = exc
                ep_idx = random.randint(0, len(self.episodes) - 1)

        raise RuntimeError(
            f"EgoDexVideoDataset: failed to sample a valid clip after {self.max_retries} retries. "
            f"Last error: {last_err}"
        )
