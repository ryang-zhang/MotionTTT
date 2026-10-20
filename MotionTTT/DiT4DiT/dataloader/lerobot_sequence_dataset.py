"""Fixed-window robot-decision sequences for TTT training."""

from __future__ import annotations

import bisect
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from torch.utils.data import Dataset

from DiT4DiT.dataloader.gr00t_lerobot.datasets import CompactStepIndex


@dataclass(frozen=True)
class SequenceWindow:
    dataset_index: int
    trajectory_id: int
    start_index: int


@dataclass(frozen=True)
class SequenceWindowSpan:
    dataset_index: int
    trajectory_id: int
    first_start: int
    count: int


def sequence_index_filename(
    sequence_length: int, action_horizon: int, anchor_stride: int, start_stride: int
) -> str:
    return f"k{sequence_length}_h{action_horizon}_anchor{anchor_stride}_start{start_stride}.npz"


def sequence_index_path(data_cfg, sequence_length: int) -> Path | None:
    """Resolve the optional index directory inside the configured data root."""
    index_rel = data_cfg.get("sequence_index_rel")
    if index_rel in (None, "", "null"):
        return None
    root = Path(data_cfg.data_root_dir).expanduser().resolve()
    relative = Path(str(index_rel))
    directory = (root / relative).resolve()
    if relative.is_absolute() or not directory.is_relative_to(root) or directory == root:
        raise ValueError("sequence_index_rel must be a subdirectory relative to data_root_dir")
    horizon = int(data_cfg.get("sequence_action_horizon", 50))
    return directory / sequence_index_filename(
        sequence_length, horizon,
        int(data_cfg.get("sequence_anchor_stride", horizon)),
        int(data_cfg.get("sequence_start_stride", 1)),
    )


def valid_window_starts(
    trajectory_length: int,
    sequence_length: int,
    action_horizon: int,
    candidate_starts: Iterable[int] | None = None,
    anchor_stride: int | None = None,
    start_stride: int = 1,
) -> list[int]:
    """Return legal starts on a start_stride grid with anchors spaced by anchor_stride."""
    if trajectory_length < 0:
        raise ValueError("trajectory_length must be non-negative")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if action_horizon <= 0:
        raise ValueError("action_horizon must be positive")
    anchor_stride = action_horizon if anchor_stride is None else int(anchor_stride)
    if anchor_stride <= 0:
        raise ValueError("anchor_stride must be positive")
    start_stride = int(start_stride)
    if start_stride <= 0:
        raise ValueError("start_stride must be positive")

    required_tail = (sequence_length - 1) * anchor_stride + action_horizon - 1
    max_start = trajectory_length - required_tail - 1
    if max_start < 0:
        return []

    if candidate_starts is None:
        return list(range(0, max_start + 1, start_stride))

    candidates = {int(start) for start in candidate_starts}
    return [
        start
        for start in sorted(candidates)
        if 0 <= start <= max_start
        and start % start_stride == 0
        and all(
            start + decision_index * anchor_stride in candidates
            for decision_index in range(sequence_length)
        )
    ]


class LeRobotSequenceDataset(Dataset):
    """Enumerate legal, non-padded decision sequences from a mixture dataset.

    A sample contains K anchors at start + k * anchor_stride. Each anchor still
    supervises a complete action_horizon-step chunk, so anchor_stride may be
    smaller than action_horizon to create overlapping action chunks. Sequence
    starts are spaced by start_stride from step zero within each episode. Every
    anchor is fetched by an exact reference, so the mixture dataset cannot
    silently retry with another episode or clamp across the episode boundary.
    """

    def __init__(
        self,
        mixture_dataset,
        sequence_length: int,
        action_horizon: int = 50,
        verify_video_paths: bool = True,
        anchor_stride: int | None = None,
        start_stride: int = 1,
        index_path: Path | str | None = None,
    ) -> None:
        self.mixture_dataset = mixture_dataset
        self.sequence_length = int(sequence_length)
        self.action_horizon = int(action_horizon)
        self.anchor_stride = (
            self.action_horizon if anchor_stride is None else int(anchor_stride)
        )
        self.start_stride = int(start_stride)
        self.verify_video_paths = bool(verify_video_paths)
        self.index_path = None if index_path is None else Path(index_path)
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if self.action_horizon <= 0:
            raise ValueError("action_horizon must be positive")
        if self.anchor_stride <= 0:
            raise ValueError("anchor_stride must be positive")
        if self.start_stride <= 0:
            raise ValueError("start_stride must be positive")
        if self.index_path is not None:
            self._load_index(self.index_path)
            self._report_index()
            return

        spans: list[SequenceWindowSpan] = []
        cumulative_window_counts: list[int] = []
        total_windows = 0
        per_dataset_counts: list[int] = []
        for dataset_index, dataset in enumerate(mixture_dataset.datasets):
            compact_steps = isinstance(dataset.all_steps, CompactStepIndex)
            valid_steps_by_trajectory: dict[int, set[int]] = defaultdict(set)
            if not compact_steps:
                for trajectory_id, step in dataset.all_steps:
                    valid_steps_by_trajectory[int(trajectory_id)].add(int(step))

            dataset_window_count = 0
            for trajectory_id, trajectory_length in zip(
                dataset.trajectory_ids, dataset.trajectory_lengths
            ):
                trajectory_id = int(trajectory_id)
                candidate_starts = (
                    None
                    if compact_steps
                    else valid_steps_by_trajectory.get(trajectory_id)
                )
                if not compact_steps and not candidate_starts:
                    continue

                if verify_video_paths:
                    video_paths = [
                        Path(
                            dataset.get_video_path(
                                trajectory_id, video_key.replace("video.", "")
                            )
                        )
                        for video_key in dataset.modality_keys["video"]
                    ]
                    if not all(video_path.exists() for video_path in video_paths):
                        continue

                if compact_steps:
                    required_steps = (
                        (self.sequence_length - 1) * self.anchor_stride
                        + self.action_horizon
                    )
                    count = max(
                        0,
                        (int(trajectory_length) - required_steps)
                        // self.start_stride + 1,
                    )
                    if count:
                        spans.append(
                            SequenceWindowSpan(
                                dataset_index=dataset_index,
                                trajectory_id=trajectory_id,
                                first_start=0,
                                count=count,
                            )
                        )
                        total_windows += count
                        cumulative_window_counts.append(total_windows)
                    dataset_window_count += count
                else:
                    starts = valid_window_starts(
                        trajectory_length=int(trajectory_length),
                        sequence_length=self.sequence_length,
                        action_horizon=self.action_horizon,
                        candidate_starts=candidate_starts,
                        anchor_stride=self.anchor_stride,
                        start_stride=self.start_stride,
                    )
                    # Pause-frame filtering can produce non-contiguous starts,
                    # so retain one compact unit span per valid start here.
                    for start in starts:
                        spans.append(
                            SequenceWindowSpan(
                                dataset_index=dataset_index,
                                trajectory_id=trajectory_id,
                                first_start=start,
                                count=1,
                            )
                        )
                        total_windows += 1
                        cumulative_window_counts.append(total_windows)
                    dataset_window_count += len(starts)
            per_dataset_counts.append(dataset_window_count)

        if not spans:
            required = (
                (self.sequence_length - 1) * self.anchor_stride
                + self.action_horizon
            )
            raise ValueError(
                "No legal sequence windows found. "
                f"Each episode needs at least {required} robot steps."
            )

        self.spans = tuple(spans)
        self.cumulative_window_counts = tuple(cumulative_window_counts)
        self.per_dataset_window_counts = tuple(per_dataset_counts)
        self._report_index()

    def _report_index(self) -> None:
        print(
            "Initialized fixed sequence dataset: "
            f"K={self.sequence_length}, "
            f"action_horizon={self.action_horizon}, windows={len(self)}, "
            f"anchor_stride={self.anchor_stride}, "
            f"start_stride={self.start_stride}, "
            f"spans={len(self.spans)}, "
            f"per_dataset={self.per_dataset_window_counts}"
            + (f", index={self.index_path}" if self.index_path is not None else "")
        )

    def _index_metadata(self) -> dict:
        datasets = []
        for dataset in self.mixture_dataset.datasets:
            if not isinstance(dataset.all_steps, CompactStepIndex):
                raise ValueError("Saved sequence indices require compact_all_steps=true without pause filtering")
            episodes = np.column_stack((dataset.trajectory_ids, dataset.trajectory_lengths)).astype("<i8")
            if (
                tuple(map(int, dataset.trajectory_ids)) != dataset.all_steps.trajectory_ids
                or tuple(map(int, dataset.trajectory_lengths)) != dataset.all_steps.trajectory_lengths
            ):
                raise ValueError("CompactStepIndex does not cover all episode steps")
            datasets.append({
                "path": str(Path(dataset.dataset_path).resolve()),
                "episodes_sha256": hashlib.sha256(episodes.tobytes()).hexdigest(),
                "num_episodes": len(episodes),
                "video_keys": list(dataset.modality_keys.get("video", [])),
            })
        return {
            "format_version": 1,
            "sequence_length": self.sequence_length,
            "action_horizon": self.action_horizon,
            "anchor_stride": self.anchor_stride,
            "start_stride": self.start_stride,
            "verify_video_paths": self.verify_video_paths,
            "datasets": datasets,
        }

    def save_index(self, path: Path | str) -> None:
        """Save one span per eligible episode, never materializing frames/windows."""
        metadata = self._index_metadata()
        spans = np.asarray([
            (span.dataset_index, span.trajectory_id, span.first_start, span.count)
            for span in self.spans
        ], dtype=np.int64)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation protects any existing index from accidental replacement.
        with path.open("xb") as handle:
            np.savez_compressed(
                handle,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                spans=spans,
                per_dataset_window_counts=np.asarray(self.per_dataset_window_counts, dtype=np.int64),
            )

    def _load_index(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(
                f"Sequence index not found: {path}. Build it with tools/build_lerobot_sequence_indices.py."
            )
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            rows = archive["spans"]
            saved_counts = archive["per_dataset_window_counts"]
        if metadata != self._index_metadata():
            raise ValueError(f"Sequence index metadata mismatch: {path}; rebuild for the current datasets/configuration")
        if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype.kind not in "iu" or not len(rows):
            raise ValueError(f"Invalid sequence index spans: {path}")
        spans = []
        cumulative_counts = []
        counts = [0] * len(self.mixture_dataset.datasets)
        episode_maps = [
            {int(episode): (order, int(length)) for order, (episode, length) in enumerate(
                zip(dataset.trajectory_ids, dataset.trajectory_lengths)
            )}
            for dataset in self.mixture_dataset.datasets
        ]
        previous_key = (-1, -1)
        total = 0
        required_steps = (self.sequence_length - 1) * self.anchor_stride + self.action_horizon
        for row in rows:
            dataset_index, trajectory_id, first_start, count = map(int, row)
            if not 0 <= dataset_index < len(counts) or trajectory_id not in episode_maps[dataset_index]:
                raise ValueError(f"Invalid episode reference in sequence index: {path}")
            order, length = episode_maps[dataset_index][trajectory_id]
            key = (dataset_index, order)
            expected_count = max(0, (length - required_steps) // self.start_stride + 1)
            if first_start != 0 or count <= 0 or count != expected_count or key <= previous_key:
                raise ValueError(f"Invalid sequence window range in index: {path}")
            if self.verify_video_paths:
                dataset = self.mixture_dataset.datasets[dataset_index]
                for video_key in dataset.modality_keys["video"]:
                    video = Path(dataset.get_video_path(trajectory_id, video_key.replace("video.", "")))
                    if not video.is_file():
                        raise FileNotFoundError(f"Indexed episode video not found: {video}")
            previous_key = key
            spans.append(SequenceWindowSpan(dataset_index, trajectory_id, first_start, count))
            total += count
            cumulative_counts.append(total)
            counts[dataset_index] += count
        if saved_counts.ndim != 1 or saved_counts.dtype.kind not in "iu" or list(saved_counts) != counts:
            raise ValueError(f"Sequence index window counts mismatch: {path}")
        self.spans = tuple(spans)
        self.cumulative_window_counts = tuple(cumulative_counts)
        self.per_dataset_window_counts = tuple(counts)

    def __len__(self) -> int:
        return self.cumulative_window_counts[-1]

    def __getitem__(self, index: int) -> dict:
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        span_index = bisect.bisect_right(self.cumulative_window_counts, index)
        previous = (
            0 if span_index == 0 else self.cumulative_window_counts[span_index - 1]
        )
        span = self.spans[span_index]
        window = SequenceWindow(
            dataset_index=span.dataset_index,
            trajectory_id=span.trajectory_id,
            start_index=span.first_start + (index - previous) * self.start_stride,
        )
        anchor_indices = tuple(
            window.start_index + offset * self.anchor_stride
            for offset in range(self.sequence_length)
        )
        steps = [
            self.mixture_dataset[
                (window.dataset_index, window.trajectory_id, anchor_index)
            ]
            for anchor_index in anchor_indices
        ]
        return {
            "steps": steps,
            "dataset_index": window.dataset_index,
            "trajectory_id": window.trajectory_id,
            "start_index": window.start_index,
            "anchor_indices": anchor_indices,
            "sequence_length": self.sequence_length,
        }

    def set_epoch(self, epoch: int) -> None:
        self.mixture_dataset.set_epoch(epoch)

    def save_dataset_statistics(self, *args, **kwargs):
        return self.mixture_dataset.save_dataset_statistics(*args, **kwargs)
