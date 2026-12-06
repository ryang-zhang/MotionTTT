"""Balanced sampling of legal TTT sequence windows by source or task."""

from __future__ import annotations

import bisect
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
from torch.utils.data import Sampler

from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset


class _GroupBalancedSequenceSampler(Sampler[int]):
    """Choose a group with P(group) proportional to N(group)**alpha.

    Within each sampling epoch, visit a shuffled permutation of each group's
    legal windows, reshuffling only when that group is exhausted.

    This sampler emits a GLOBAL stream. Every rank must use the same seed and
    epoch; Accelerate's BatchSamplerShard then partitions it exactly once. Do
    not wrap it in another DistributedSampler or add the rank to its seed.

    By default, an epoch contains len(dataset) draws, retaining the existing
    loader length/step budget. It no longer means a unique traversal of every
    window: small groups may cycle while large groups remain only partly seen.
    Setting a new epoch resets the per-group permutations with new RNG seeds.
    """

    def __init__(
        self,
        dataset,
        grouped_ranges: dict[str, list[tuple[int, int]]],
        *,
        alpha: float = 0.4,
        seed: int = 42,
        num_samples: int | None = None,
        max_oversample_ratio: float | None = None,
        group_max_oversample_ratios: dict[str, float] | None = None,
    ) -> None:
        self.alpha = float(alpha)
        if not math.isfinite(self.alpha) or not 0.0 <= self.alpha <= 1.0:
            raise ValueError("sequence_sampling_alpha must be finite and between 0 and 1")
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("Sampling seed must be non-negative")
        self.epoch = 0
        self.num_samples = len(dataset) if num_samples is None else int(num_samples)
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive")

        ranges: dict[str, list[tuple[int, int]]] = {}
        intervals = []
        for raw_group, raw_ranges in grouped_ranges.items():
            group = str(raw_group)
            if not group:
                raise ValueError("Sampling group names must be non-empty strings")
            valid_ranges = []
            for raw_start, raw_count in raw_ranges:
                start, count = int(raw_start), int(raw_count)
                if start < 0 or count < 0:
                    raise ValueError("Window ranges must be nonnegative")
                if count:
                    valid_ranges.append((start, count))
                    intervals.append((start, start + count))
            if valid_ranges:
                ranges[group] = sorted(valid_ranges)
        if not ranges:
            raise ValueError("Sampling groups must contain at least one window")

        expected = 0
        for start, end in sorted(intervals):
            if start != expected:
                raise ValueError("Sampling group ranges must partition the dataset")
            expected = end
        if expected != len(dataset):
            raise ValueError("Sampling group ranges must cover the dataset exactly once")

        self.group_names = tuple(sorted(ranges))
        self.group_window_counts = tuple(
            sum(count for _, count in ranges[group]) for group in self.group_names
        )
        counts_arr = np.asarray(self.group_window_counts, dtype=np.float64)
        uniform_probs = counts_arr / counts_arr.sum()
        weights = counts_arr ** self.alpha
        probs = weights / weights.sum()
        if max_oversample_ratio is not None or group_max_oversample_ratios:
            caps = np.full(len(self.group_names), np.inf, dtype=np.float64)
            if max_oversample_ratio is not None:
                r_default = float(max_oversample_ratio)
                if r_default <= 0.0:
                    raise ValueError("max_oversample_ratio must be positive")
                caps = np.minimum(caps, uniform_probs * r_default)
            if group_max_oversample_ratios:
                for idx_g, gname in enumerate(self.group_names):
                    if gname in group_max_oversample_ratios:
                        r_g = float(group_max_oversample_ratios[gname])
                        if r_g <= 0.0:
                            raise ValueError(f"group_max_oversample_ratios[{gname!r}] must be positive")
                        caps[idx_g] = min(caps[idx_g], uniform_probs[idx_g] * r_g)
            fixed = np.zeros(len(self.group_names), dtype=bool)
            for _ in range(len(self.group_names) + 1):
                over = (~fixed) & (probs > caps + 1e-15)
                if not over.any():
                    break
                fixed |= over
                probs[fixed] = caps[fixed]
                rem_mass = max(0.0, 1.0 - float(probs[fixed].sum()))
                free = ~fixed
                if not free.any():
                    break
                free_w = weights[free]
                probs[free] = rem_mass * (free_w / free_w.sum())
            probs = probs / probs.sum()
        self.group_probabilities = tuple(probs.tolist())
        # Backward-compatible aliases used by existing reporting code/tests.
        self.source_names = self.group_names
        self.source_window_counts = self.group_window_counts
        self.source_probabilities = self.group_probabilities
        self._range_offsets = []
        self._range_cumulative_counts = []
        for group in self.group_names:
            self._range_offsets.append(tuple(start for start, _ in ranges[group]))
            self._range_cumulative_counts.append(
                tuple(np.cumsum([count for _, count in ranges[group]]).tolist())
            )

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) < 0:
            raise ValueError("Sampling epoch must be non-negative")
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        # Local RNGs make the stream independent of worker/model RNG use and
        # rank-specific random draws. Separate group/window RNGs also preserve
        # the prefix when a caller changes num_samples or stops early.
        seeds = np.random.SeedSequence([self.seed, self.epoch]).spawn(len(self.group_names) + 1)
        group_rng = np.random.default_rng(seeds[0])
        window_rngs = [np.random.default_rng(seed) for seed in seeds[1:]]
        permutations = [None] * len(self.group_names)
        positions = [0] * len(self.group_names)

        remaining = self.num_samples
        while remaining:
            chunk_size = min(4096, remaining)
            chosen_groups = group_rng.choice(
                len(self.group_names), size=chunk_size, p=self.group_probabilities
            )
            for group_index in chosen_groups:
                group_index = int(group_index)
                count = self.group_window_counts[group_index]
                permutation = permutations[group_index]
                if permutation is None:
                    # No O(N) Python lists or per-window floating-point weights.
                    # int32 permutations cost ~80 MiB for the current 20.8M
                    # windows, and are allocated lazily in the main process.
                    dtype = np.int32 if count <= np.iinfo(np.int32).max else np.int64
                    permutation = np.arange(count, dtype=dtype)
                    window_rngs[group_index].shuffle(permutation)
                    permutations[group_index] = permutation
                elif positions[group_index] == count:
                    window_rngs[group_index].shuffle(permutation)
                    positions[group_index] = 0

                local_index = int(permutation[positions[group_index]])
                positions[group_index] += 1
                cumulative = self._range_cumulative_counts[group_index]
                range_index = bisect.bisect_right(cumulative, local_index)
                previous = 0 if range_index == 0 else cumulative[range_index - 1]
                yield self._range_offsets[group_index][range_index] + local_index - previous
            remaining -= chunk_size


class SourceBalancedSequenceSampler(_GroupBalancedSequenceSampler):
    """Balance constituent datasets or collection source directories."""

    def __init__(
        self,
        dataset: LeRobotSequenceDataset,
        source_names: Sequence[str],
        *,
        alpha: float = 0.4,
        seed: int = 42,
        num_samples: int | None = None,
        max_oversample_ratio: float | None = None,
        group_max_oversample_ratios: dict[str, float] | None = None,
    ) -> None:
        counts = dataset.per_dataset_window_counts
        if len(source_names) != len(counts):
            raise ValueError("Expected one source name per constituent dataset")
        # SequenceWindowSpan construction makes each constituent dataset's
        # global window indices contiguous, even with filtered episode starts.
        ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
        offset = 0
        for source, count in zip(source_names, counts):
            count = int(count)
            if not isinstance(source, str) or not source:
                raise ValueError("Source names must be non-empty strings")
            if count < 0:
                raise ValueError("Window counts must be nonnegative")
            if count:
                ranges[source].append((offset, count))
            offset += count
        if offset != len(dataset):
            raise ValueError("Source window counts must sum to the dataset length")
        super().__init__(
            dataset,
            dict(ranges),
            alpha=alpha,
            seed=seed,
            num_samples=num_samples,
            max_oversample_ratio=max_oversample_ratio,
            group_max_oversample_ratios=group_max_oversample_ratios,
        )
        self.grouping = "source"


def _episode_task_indices(value) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            decoded = value
        if decoded != value:
            return _episode_task_indices(decoded)
    try:
        return tuple(int(task) for task in value)
    except TypeError:
        return (int(value),)


def _single_episode_task_index(episode: dict, source: Path) -> int:
    task_indices = _episode_task_indices(episode.get("tasks"))
    if not task_indices:
        instruction = episode.get("instruction")
        if isinstance(instruction, str):
            try:
                instruction = json.loads(instruction)
            except ValueError:
                instruction = None
        if isinstance(instruction, dict):
            task_indices = _episode_task_indices(instruction.get("task_index"))
    unique = set(task_indices)
    if len(unique) != 1:
        raise ValueError(
            f"Task-balanced sampling requires exactly one task per episode in {source}; "
            f"found {sorted(unique)}"
        )
    return unique.pop()


def _leaf_trajectory_task_indices(leaf) -> dict[int, int]:
    explicit = getattr(leaf, "trajectory_task_indices", None)
    if explicit is not None:
        return {int(episode): int(task) for episode, task in explicit.items()}

    dataset_path = Path(leaf.dataset_path)
    episode_jsonl = dataset_path / "meta/episodes.jsonl"
    result: dict[int, int] = {}
    if episode_jsonl.is_file():
        with episode_jsonl.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                episode = json.loads(line)
                result[int(episode["episode_index"])] = _single_episode_task_index(
                    episode, episode_jsonl
                )
    else:
        # LeRobot v3 stores episode metadata as sharded parquet files.
        pattern = str(dataset_path / "meta/episodes/*/*.parquet")
        for file_path in sorted(glob.glob(pattern)):
            frame = pd.read_parquet(file_path)
            for episode in frame.to_dict(orient="records"):
                result[int(episode["episode_index"])] = _single_episode_task_index(
                    episode, Path(file_path)
                )
    if not result:
        raise FileNotFoundError(
            f"No episode task metadata found below {dataset_path / 'meta'}"
        )

    missing = {
        int(trajectory_id)
        for trajectory_id in leaf.trajectory_ids
        if int(trajectory_id) not in result
    }
    if missing:
        preview = sorted(missing)[:8]
        raise ValueError(
            f"Missing task metadata for {len(missing)} episodes in {dataset_path}: {preview}"
        )
    return result


def _span_task_indices(dataset: LeRobotSequenceDataset) -> tuple[int, ...]:
    task_maps = [
        _leaf_trajectory_task_indices(leaf)
        for leaf in dataset.mixture_dataset.datasets
    ]
    return tuple(
        task_maps[int(span.dataset_index)][int(span.trajectory_id)]
        for span in dataset.spans
    )


class TaskBalancedSequenceSampler(_GroupBalancedSequenceSampler):
    """Balance legal sequence windows by LeRobot episode task_index."""

    def __init__(
        self,
        dataset: LeRobotSequenceDataset,
        task_indices: Sequence[int],
        *,
        alpha: float = 0.4,
        seed: int = 42,
        num_samples: int | None = None,
    ) -> None:
        if len(task_indices) != len(dataset.spans):
            raise ValueError("Expected one task index per sequence window span")
        ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
        offset = 0
        for span, task_index in zip(dataset.spans, task_indices):
            task_index = int(task_index)
            if task_index < 0:
                raise ValueError("Task indices must be nonnegative")
            count = int(span.count)
            if count <= 0:
                raise ValueError("Sequence window spans must be positive")
            ranges[str(task_index)].append((offset, count))
            offset += count
        if offset != len(dataset):
            raise ValueError("Task window counts must sum to the dataset length")
        super().__init__(
            dataset,
            dict(ranges),
            alpha=alpha,
            seed=seed,
            num_samples=num_samples,
        )
        self.grouping = "task"


def build_sequence_sampler(dataset, data_cfg, *, seed: int = 42):
    """Opt in via sequence_sampling_alpha and an explicit grouping mode.

    ``sequence_sampling_group=task`` aggregates windows by episode task_index.
    ``source`` preserves the existing collection-folder grouping contract.
    A missing/null alpha preserves the existing uniform shuffle.
    """
    alpha = data_cfg.get("sequence_sampling_alpha", None)
    if alpha is None:
        return None
    if not isinstance(dataset, LeRobotSequenceDataset):
        raise ValueError("sequence_sampling_alpha requires sequence_length > 1")
    grouping = str(data_cfg.get("sequence_sampling_group", "source")).strip().lower()
    if grouping in {"task", "task_index"}:
        return TaskBalancedSequenceSampler(
            dataset,
            _span_task_indices(dataset),
            alpha=alpha,
            seed=seed,
        )
    if grouping not in {"source", "dataset_source"}:
        raise ValueError(
            "sequence_sampling_group must be one of: task, source; "
            f"got {grouping!r}"
        )
    collection_rel = data_cfg.get("dataset_collection_rel", None)
    if not collection_rel:
        raise ValueError("Source-balanced sampling requires dataset_collection_rel")
    relative = Path(str(collection_rel))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("dataset_collection_rel must be a safe relative path")
    # Keep the logical collection hierarchy even when leaf directories are
    # symlinks; resolving each leaf could erase its source grouping.
    collection = (Path(data_cfg.get("data_root_dir")).expanduser() / relative).absolute()
    sources = []
    for leaf in dataset.mixture_dataset.datasets:
        path = Path(leaf.dataset_path).expanduser().absolute()
        try:
            parts = path.relative_to(collection).parts
        except ValueError as exc:
            raise ValueError(f"Dataset {path} is outside collection {collection}") from exc
        if not parts:
            raise ValueError(f"Dataset {path} has no source folder below {collection}")
        sources.append(parts[0])
    max_ratio = data_cfg.get("sequence_max_oversample_ratio", None)
    group_caps_raw = data_cfg.get("sequence_group_max_oversample_ratios", None)
    group_caps = (
        {str(k): float(v) for k, v in dict(group_caps_raw).items()}
        if group_caps_raw is not None
        else None
    )
    return SourceBalancedSequenceSampler(
        dataset,
        sources,
        alpha=alpha,
        seed=seed,
        max_oversample_ratio=max_ratio,
        group_max_oversample_ratios=group_caps,
    )
