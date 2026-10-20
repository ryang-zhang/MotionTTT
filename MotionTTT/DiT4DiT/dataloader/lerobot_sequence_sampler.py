"""Source-balanced sampling of legal TTT sequence windows."""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from torch.utils.data import Sampler

from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset


class SourceBalancedSequenceSampler(Sampler[int]):
    """Choose a source with P(source) proportional to N(source)**alpha.

    Within each sampling epoch, visit a shuffled permutation of each source's legal windows,
    reshuffling only when that source is exhausted. Subdatasets belonging to
    the same source share one probability budget, regardless of their count.

    This sampler emits a GLOBAL stream. Every rank must use the same seed and
    epoch; Accelerate's BatchSamplerShard then partitions it exactly once. Do
    not wrap it in another DistributedSampler or add the rank to its seed.

    By default, an epoch contains len(dataset) draws, retaining the existing
    loader length/step budget. It no longer means a unique traversal of every
    window: small sources may cycle while large sources remain only partly seen.
    Setting a new epoch resets the per-source permutations with new RNG seeds.
    """

    def __init__(
        self,
        dataset: LeRobotSequenceDataset,
        source_names: Sequence[str],
        *,
        alpha: float = 0.4,
        seed: int = 42,
        num_samples: int | None = None,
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

        counts = dataset.per_dataset_window_counts
        if len(source_names) != len(counts):
            raise ValueError("Expected one source name per constituent dataset")
        # SequenceWindowSpan construction makes each constituent dataset's
        # global window indices contiguous, even with filtered episode starts.
        ranges = defaultdict(list)
        offset = 0
        for source, count in zip(source_names, counts):
            count = int(count)
            if not isinstance(source, str) or not source:
                raise ValueError("Source names must be non-empty strings")
            if count < 0:
                raise ValueError("Window counts must be non-negative")
            if count:
                ranges[source].append((offset, count))
            offset += count
        if offset != len(dataset) or not ranges:
            raise ValueError("Source window counts must sum to the non-empty dataset length")

        self.source_names = tuple(sorted(ranges))
        self.source_window_counts = tuple(
            sum(count for _, count in ranges[source]) for source in self.source_names
        )
        weights = np.asarray(self.source_window_counts, dtype=np.float64) ** self.alpha
        self.source_probabilities = tuple((weights / weights.sum()).tolist())
        self._range_offsets = []
        self._range_cumulative_counts = []
        for source in self.source_names:
            self._range_offsets.append(tuple(start for start, _ in ranges[source]))
            self._range_cumulative_counts.append(
                tuple(np.cumsum([count for _, count in ranges[source]]).tolist())
            )

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) < 0:
            raise ValueError("Sampling epoch must be non-negative")
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        # Local RNGs make the stream independent of worker/model RNG use and
        # rank-specific random draws. Separate source/window RNGs also preserve
        # the prefix when a caller changes num_samples or stops early.
        seeds = np.random.SeedSequence([self.seed, self.epoch]).spawn(len(self.source_names) + 1)
        source_rng = np.random.default_rng(seeds[0])
        window_rngs = [np.random.default_rng(seed) for seed in seeds[1:]]
        permutations = [None] * len(self.source_names)
        positions = [0] * len(self.source_names)

        remaining = self.num_samples
        while remaining:
            chunk_size = min(4096, remaining)
            chosen_sources = source_rng.choice(
                len(self.source_names), size=chunk_size, p=self.source_probabilities
            )
            for source_index in chosen_sources:
                source_index = int(source_index)
                count = self.source_window_counts[source_index]
                permutation = permutations[source_index]
                if permutation is None:
                    # No O(N) Python lists or per-window floating-point weights.
                    # int32 permutations cost ~80 MiB for the current 20.8M
                    # windows, and are allocated lazily in the main process.
                    dtype = np.int32 if count <= np.iinfo(np.int32).max else np.int64
                    permutation = np.arange(count, dtype=dtype)
                    window_rngs[source_index].shuffle(permutation)
                    permutations[source_index] = permutation
                elif positions[source_index] == count:
                    window_rngs[source_index].shuffle(permutation)
                    positions[source_index] = 0

                local_index = int(permutation[positions[source_index]])
                positions[source_index] += 1
                cumulative = self._range_cumulative_counts[source_index]
                range_index = bisect.bisect_right(cumulative, local_index)
                previous = 0 if range_index == 0 else cumulative[range_index - 1]
                yield self._range_offsets[source_index][range_index] + local_index - previous
            remaining -= chunk_size


def build_sequence_sampler(dataset, data_cfg, *, seed: int = 42):
    """Opt in via sequence_sampling_alpha; group by collection's first folder.

    For example, ttt_pretrain/HIW-500/task_a and .../task_b belong to the same
    HIW-500 source. A missing/null alpha preserves the existing uniform shuffle.
    """
    alpha = data_cfg.get("sequence_sampling_alpha", None)
    if alpha is None:
        return None
    if not isinstance(dataset, LeRobotSequenceDataset):
        raise ValueError("sequence_sampling_alpha requires sequence_length > 1")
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
    return SourceBalancedSequenceSampler(dataset, sources, alpha=alpha, seed=seed)
