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
from DiT4DiT.dataloader.sequence_policy import (
    TEMPLATE_INDEX_FORMAT_VERSION,
    LEGACY_INDEX_FORMAT_VERSION,
    END_UNCOVERED_THRESHOLD,
    TAIL_POLICY,
    TEMPLATE_END_UNCOVERED_THRESHOLD,
    TEMPLATE_TAIL_POLICY,
    WINDOW_KIND_FULL_GRID,
    WINDOW_KIND_TO_CODE,
    WINDOW_CODE_TO_KIND,
    WINDOW_KINDS,
    normalize_sequence_templates,
    required_steps,
    template_anchor_indices,
    template_window_spans,
    window_spans,
    short_trajectory_episode_ids,
    extra_tail_episode_starts,
)


@dataclass(frozen=True)
class SequenceWindow:
    dataset_index: int
    trajectory_id: int
    start_index: int
    template_index: int
    window_kind: str


@dataclass(frozen=True)
class SequenceWindowSpan:
    dataset_index: int
    trajectory_id: int
    first_start: int
    count: int
    template_index: int = 0
    window_kind: str = WINDOW_KIND_FULL_GRID


def sequence_index_filename(
    sequence_length: int,
    action_horizon: int,
    anchor_stride,
    start_stride: int,
    head_offsets=None,
) -> str:
    if isinstance(anchor_stride, (list, tuple)) or head_offsets is not None:
        heads = [0] if head_offsets is None else list(head_offsets)
        strides = list(anchor_stride)
        heads = [int(value) for value in heads]
        head_part = (
            f"{heads[0]}-{heads[-1]}"
            if len(heads) > 1 and heads == list(range(heads[0], heads[-1] + 1))
            else "-".join(str(value) for value in heads)
        )
        stride_part = "-".join(str(int(value)) for value in strides)
        return (
            f"k{int(sequence_length)}_h{int(action_horizon)}"
            f"_head{head_part}_anchor{stride_part}_start{int(start_stride)}.npz"
        )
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
    head_offsets = data_cfg.get("sequence_head_offsets")
    anchor_strides = data_cfg.get("sequence_anchor_strides")
    if head_offsets is not None or anchor_strides is not None:
        if anchor_strides is None:
            raise ValueError(
                "sequence_anchor_strides is required when sequence_head_offsets is configured"
            )
        return directory / sequence_index_filename(
            sequence_length,
            horizon,
            list(anchor_strides),
            int(data_cfg.get("sequence_start_stride", 1)),
            head_offsets=[0] if head_offsets is None else list(head_offsets),
        )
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
    allow_short_trajectory: bool = False,
    extra_tail_starts: Iterable[int] = (),
) -> list[int]:
    """Return admitted full starts, an optional padded tail and an optional end-fit."""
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

    starts = [first + offset * start_stride
              for first, count in window_spans(trajectory_length, sequence_length,
                                               action_horizon, anchor_stride, start_stride,
                                               allow_short_trajectory=allow_short_trajectory,
                                               extra_tail_starts=extra_tail_starts)
              for offset in range(count)]
    if candidate_starts is None:
        return starts
    candidates = {int(start) for start in candidate_starts}
    return [start for start in starts if all(
        anchor in candidates
        for anchor in (start + k * anchor_stride for k in range(sequence_length))
        if anchor < trajectory_length
    )]



class LeRobotSequenceDataset(Dataset):
    """Enumerate fixed-K sequences for one or more fixed anchor templates.

    A template is ``(head_offset, anchor_stride)``. A window's anchors are
    ``start + head_offset + k * anchor_stride`` for ``k in range(K)``. The
    template remains fixed for the whole window. Sequence starts are spaced by
    ``start_stride`` from step zero within each episode.

    The legacy scalar-stride constructor preserves the existing V3 policy.
    Supplying ``anchor_strides`` activates the V4 fixed-template policy:
    per-template ``L >= required`` admission, all complete grid windows, one
    optional next-grid padded tail and one independent end-fit window.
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
        short_trajectory_tasks: Iterable[str] | None = None,
        extra_tail_starts_by_task: dict | None = None,
        head_offsets=None,
        anchor_strides=None,
    ) -> None:
        self.mixture_dataset = mixture_dataset
        self.sequence_length = int(sequence_length)
        self.action_horizon = int(action_horizon)
        self.start_stride = int(start_stride)
        self.verify_video_paths = bool(verify_video_paths)
        self.index_path = None if index_path is None else Path(index_path)
        self.multi_template = anchor_strides is not None
        if self.multi_template:
            self.templates = normalize_sequence_templates(
                [0] if head_offsets is None else head_offsets,
                anchor_strides,
            )
            self.head_offsets = tuple(
                dict.fromkeys(template.head_offset for template in self.templates)
            )
            self.anchor_strides = tuple(
                dict.fromkeys(template.anchor_stride for template in self.templates)
            )
            if head_offsets is None:
                self.head_offsets = (0,)
            self.anchor_stride = None
        else:
            scalar_stride = (
                self.action_horizon if anchor_stride is None else int(anchor_stride)
            )
            self.templates = normalize_sequence_templates([0], [scalar_stride])
            self.head_offsets = (0,)
            self.anchor_strides = (scalar_stride,)
            self.anchor_stride = scalar_stride
        self.short_trajectory_tasks = tuple(sorted(set(short_trajectory_tasks or ())))
        self._short_trajectory_ids = tuple(
            short_trajectory_episode_ids(leaf.dataset_path, self.short_trajectory_tasks)
            if self.short_trajectory_tasks else ()
            for leaf in mixture_dataset.datasets
        )
        self.extra_tail_starts_by_task = {
            task: sorted(set(starts)) for task, starts in (extra_tail_starts_by_task or {}).items()
        }
        self._extra_tail_starts = tuple(
            extra_tail_episode_starts(leaf.dataset_path, self.extra_tail_starts_by_task)
            if self.extra_tail_starts_by_task else {}
            for leaf in mixture_dataset.datasets
        )
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if self.action_horizon <= 0:
            raise ValueError("action_horizon must be positive")
        if self.start_stride <= 0:
            raise ValueError("start_stride must be positive")
        if self.multi_template and (
            self.short_trajectory_tasks or self.extra_tail_starts_by_task
        ):
            raise ValueError(
                "short-trajectory and extra-tail overrides are not supported "
                "with multi-template sampling"
            )
        self._window_anchors = None
        self._trajectory_lengths = [dict(zip(map(int, leaf.trajectory_ids),
                                             map(int, leaf.trajectory_lengths)))
                                    for leaf in mixture_dataset.datasets]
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

                if self.multi_template:
                    for template_index, template in enumerate(self.templates):
                        template_spans = template_window_spans(
                            int(trajectory_length),
                            self.sequence_length,
                            self.action_horizon,
                            template,
                            self.start_stride,
                        )
                        if compact_steps:
                            for template_span in template_spans:
                                spans.append(
                                    SequenceWindowSpan(
                                        dataset_index,
                                        trajectory_id,
                                        template_span.first_start,
                                        template_span.count,
                                        template_index,
                                        template_span.window_kind,
                                    )
                                )
                                total_windows += template_span.count
                                cumulative_window_counts.append(total_windows)
                                dataset_window_count += template_span.count
                            continue

                        for template_span in template_spans:
                            starts = [
                                template_span.first_start
                                + offset * self.start_stride
                                for offset in range(template_span.count)
                            ]
                            starts = [
                                start
                                for start in starts
                                if all(
                                    anchor in candidate_starts
                                    for anchor in template_anchor_indices(
                                        start, self.sequence_length, template
                                    )
                                    if anchor < trajectory_length
                                )
                            ]
                            for start in starts:
                                spans.append(
                                    SequenceWindowSpan(
                                        dataset_index,
                                        trajectory_id,
                                        start,
                                        1,
                                        template_index,
                                        template_span.window_kind,
                                    )
                                )
                                total_windows += 1
                                cumulative_window_counts.append(total_windows)
                            dataset_window_count += len(starts)
                elif compact_steps:
                    for first, count in window_spans(
                        int(trajectory_length), self.sequence_length,
                        self.action_horizon, self.anchor_stride, self.start_stride,
                        allow_short_trajectory=trajectory_id in self._short_trajectory_ids[dataset_index],
                        extra_tail_starts=self._extra_tail_starts[dataset_index].get(trajectory_id, ()),
                    ):
                        spans.append(SequenceWindowSpan(dataset_index, trajectory_id, first, count))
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
                        allow_short_trajectory=trajectory_id in self._short_trajectory_ids[dataset_index],
                        extra_tail_starts=self._extra_tail_starts[dataset_index].get(trajectory_id, ()),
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

        self.spans = tuple(spans)
        self.cumulative_window_counts = tuple(cumulative_window_counts)
        self.per_dataset_window_counts = tuple(per_dataset_counts)
        self._report_index()

    def _report_index(self) -> None:
        template_report = (
            f"templates={len(self.templates)}, head_offsets={list(self.head_offsets)}, "
            f"anchor_strides={list(self.anchor_strides)}"
            if self.multi_template
            else f"anchor_stride={self.anchor_stride}"
        )
        print(
            "Initialized fixed sequence dataset: "
            f"K={self.sequence_length}, "
            f"action_horizon={self.action_horizon}, windows={len(self)}, "
            f"{template_report}, "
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
        if self.multi_template:
            metadata = {
                "format_version": TEMPLATE_INDEX_FORMAT_VERSION,
                "tail_policy": TEMPLATE_TAIL_POLICY,
                "trajectory_admission": (
                    "L >= head_offset + (K-1)*anchor_stride + action_horizon"
                ),
                "padded_tail_policy": (
                    "one next-grid window when start < L; action/video overflow masked"
                ),
                "end_fit_policy": (
                    f"one full window at L-required when uncovered "
                    f">{TEMPLATE_END_UNCOVERED_THRESHOLD}"
                ),
                "end_uncovered_threshold": TEMPLATE_END_UNCOVERED_THRESHOLD,
                "window_kinds": list(WINDOW_KINDS),
                "sequence_length": self.sequence_length,
                "action_horizon": self.action_horizon,
                "head_offsets": list(self.head_offsets),
                "anchor_strides": list(self.anchor_strides),
                "templates": [
                    [template.head_offset, template.anchor_stride]
                    for template in self.templates
                ],
                "required_steps_by_template": [
                    required_steps(self.sequence_length, self.action_horizon, template)
                    for template in self.templates
                ],
                "start_stride": self.start_stride,
                "verify_video_paths": self.verify_video_paths,
                "datasets": datasets,
            }
        else:
            metadata = {
                "format_version": LEGACY_INDEX_FORMAT_VERSION,
                "tail_policy": TAIL_POLICY,
                "minimum_real_steps": (
                    (self.sequence_length - 1) * self.anchor_stride
                    + self.action_horizon
                    + 1
                ),
                "padded_tail_fraction": "2/K (strict)",
                "end_uncovered_threshold": END_UNCOVERED_THRESHOLD,
                "sequence_length": self.sequence_length,
                "action_horizon": self.action_horizon,
                "anchor_stride": self.anchor_stride,
                "start_stride": self.start_stride,
                "verify_video_paths": self.verify_video_paths,
                "datasets": datasets,
            }
        # Preserve compatibility for all existing strict-policy indices. An
        # exception index also fingerprints the selected episode assignments.
        if self.short_trajectory_tasks:
            metadata["short_trajectory_tasks"] = list(self.short_trajectory_tasks)
            metadata["short_trajectory_episodes"] = [sorted(ids) for ids in self._short_trajectory_ids]
        if self.extra_tail_starts_by_task:
            metadata["extra_tail_starts_by_task"] = self.extra_tail_starts_by_task
            metadata["extra_tail_episode_starts"] = [
                {str(ep): list(starts) for ep, starts in sorted(mapping.items())}
                for mapping in self._extra_tail_starts
            ]
        return metadata

    def _expanded_window_arrays(self, spans):
        datasets = []
        trajectories = []
        starts = []
        templates = []
        kinds = []
        anchors = []
        for span in spans:
            template = self.templates[span.template_index]
            for offset in range(span.count):
                start = span.first_start + offset * self.start_stride
                datasets.append(span.dataset_index)
                trajectories.append(span.trajectory_id)
                starts.append(start)
                templates.append(span.template_index)
                kinds.append(WINDOW_KIND_TO_CODE[span.window_kind])
                anchors.append(
                    template_anchor_indices(start, self.sequence_length, template)
                )
        return {
            "window_dataset_indices": np.asarray(datasets, dtype=np.int64),
            "window_trajectory_ids": np.asarray(trajectories, dtype=np.int64),
            "window_start_indices": np.asarray(starts, dtype=np.int64),
            "window_template_ids": np.asarray(templates, dtype=np.int16),
            "window_kinds": np.asarray(kinds, dtype=np.uint8),
            "window_anchors": np.asarray(anchors, dtype=np.int64).reshape(
                len(starts), self.sequence_length
            ),
        }

    def save_index(self, path: Path | str, selected_episodes=None) -> None:
        """Save spans plus V4 per-window template, kind and anchor metadata."""
        metadata = self._index_metadata()
        selected_episodes = None if selected_episodes is None else set(selected_episodes)

        def included(span):
            if selected_episodes is None:
                return True
            pair = (int(span.dataset_index), int(span.trajectory_id))
            return pair in selected_episodes or int(span.trajectory_id) in selected_episodes

        saved_spans = tuple(span for span in self.spans if included(span))
        if self.multi_template:
            rows = [
                (
                    span.dataset_index,
                    span.trajectory_id,
                    span.template_index,
                    span.first_start,
                    span.count,
                    WINDOW_KIND_TO_CODE[span.window_kind],
                )
                for span in saved_spans
            ]
            arrays = {
                "spans": np.asarray(rows, dtype=np.int64).reshape(-1, 6),
                **self._expanded_window_arrays(saved_spans),
            }
        else:
            arrays = {
                "spans": np.asarray([
                    (span.dataset_index, span.trajectory_id, span.first_start, span.count)
                    for span in saved_spans
                ], dtype=np.int64).reshape(-1, 4),
            }
        counts = [0] * len(self.mixture_dataset.datasets)
        for span in saved_spans:
            counts[int(span.dataset_index)] += int(span.count)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation protects any existing index from accidental replacement.
        with path.open("xb") as handle:
            np.savez_compressed(
                handle,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                per_dataset_window_counts=np.asarray(counts, dtype=np.int64),
                **arrays,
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
            window_arrays = (
                {
                    name: archive[name].copy()
                    for name in (
                        "window_dataset_indices",
                        "window_trajectory_ids",
                        "window_start_indices",
                        "window_template_ids",
                        "window_kinds",
                        "window_anchors",
                    )
                }
                if self.multi_template
                else None
            )
        if metadata != self._index_metadata():
            raise ValueError(f"Sequence index metadata mismatch: {path}; rebuild for the current datasets/configuration")
        if self.multi_template:
            self._load_template_index(path, rows, saved_counts, window_arrays)
            return
        if rows.ndim != 2 or rows.shape[1] != 4 or rows.dtype.kind not in "iu":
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
        current_episode_rows = []
        current_expected = []
        total = 0
        for row in rows:
            dataset_index, trajectory_id, first_start, count = map(int, row)
            if not 0 <= dataset_index < len(counts) or trajectory_id not in episode_maps[dataset_index]:
                raise ValueError(f"Invalid episode reference in sequence index: {path}")
            order, length = episode_maps[dataset_index][trajectory_id]
            key = (dataset_index, order)
            if key != previous_key:
                if key <= previous_key or current_episode_rows != current_expected:
                    raise ValueError(f"Invalid sequence window range in index: {path}")
                current_episode_rows = []
                current_expected = window_spans(length, self.sequence_length, self.action_horizon,
                                                self.anchor_stride, self.start_stride,
                                                allow_short_trajectory=trajectory_id in self._short_trajectory_ids[dataset_index],
                                                extra_tail_starts=self._extra_tail_starts[dataset_index].get(trajectory_id, ()))
            current_episode_rows.append((first_start, count))
            if count <= 0 or current_episode_rows != current_expected[:len(current_episode_rows)]:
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
        if current_episode_rows != current_expected:
            raise ValueError(f"Incomplete episode spans in sequence index: {path}")
        if saved_counts.ndim != 1 or saved_counts.dtype.kind not in "iu" or list(saved_counts) != counts:
            raise ValueError(f"Sequence index window counts mismatch: {path}")
        self.spans = tuple(spans)
        self.cumulative_window_counts = tuple(cumulative_counts)
        self.per_dataset_window_counts = tuple(counts)

    def _load_template_index(self, path, rows, saved_counts, window_arrays) -> None:
        if rows.ndim != 2 or rows.shape[1] != 6 or rows.dtype.kind not in "iu":
            raise ValueError(f"Invalid V4 sequence index spans: {path}")
        counts = [0] * len(self.mixture_dataset.datasets)
        episode_maps = [
            {
                int(episode): (order, int(length))
                for order, (episode, length) in enumerate(
                    zip(dataset.trajectory_ids, dataset.trajectory_lengths)
                )
            }
            for dataset in self.mixture_dataset.datasets
        ]
        spans = []
        cumulative_counts = []
        previous_key = (-1, -1, -1)
        current_rows = []
        current_expected = []
        checked_video_episodes = set()
        total = 0
        for row in rows:
            (
                dataset_index,
                trajectory_id,
                template_index,
                first_start,
                count,
                kind_code,
            ) = map(int, row)
            if not 0 <= dataset_index < len(counts):
                raise ValueError(f"Invalid dataset reference in sequence index: {path}")
            if trajectory_id not in episode_maps[dataset_index]:
                raise ValueError(f"Invalid episode reference in sequence index: {path}")
            if not 0 <= template_index < len(self.templates):
                raise ValueError(f"Invalid template reference in sequence index: {path}")
            if kind_code not in WINDOW_CODE_TO_KIND:
                raise ValueError(f"Invalid window kind in sequence index: {path}")
            order, length = episode_maps[dataset_index][trajectory_id]
            key = (dataset_index, order, template_index)
            if key != previous_key:
                if previous_key != (-1, -1, -1) and current_rows != current_expected:
                    raise ValueError(f"Invalid sequence window range in index: {path}")
                expected_spans = template_window_spans(
                    length,
                    self.sequence_length,
                    self.action_horizon,
                    self.templates[template_index],
                    self.start_stride,
                )
                current_expected = [
                    (span.first_start, span.count, span.window_kind)
                    for span in expected_spans
                ]
                current_rows = []
            window_kind = WINDOW_CODE_TO_KIND[kind_code]
            current_rows.append((first_start, count, window_kind))
            if count <= 0 or current_rows != current_expected[:len(current_rows)]:
                raise ValueError(f"Invalid sequence window range in index: {path}")
            video_key = (dataset_index, trajectory_id)
            if self.verify_video_paths and video_key not in checked_video_episodes:
                dataset = self.mixture_dataset.datasets[dataset_index]
                for key_name in dataset.modality_keys["video"]:
                    video = Path(
                        dataset.get_video_path(
                            trajectory_id, key_name.replace("video.", "")
                        )
                    )
                    if not video.is_file():
                        raise FileNotFoundError(f"Indexed episode video not found: {video}")
                checked_video_episodes.add(video_key)
            previous_key = key
            spans.append(
                SequenceWindowSpan(
                    dataset_index,
                    trajectory_id,
                    first_start,
                    count,
                    template_index,
                    window_kind,
                )
            )
            total += count
            cumulative_counts.append(total)
            counts[dataset_index] += count
        if previous_key != (-1, -1, -1) and current_rows != current_expected:
            raise ValueError(f"Incomplete episode/template spans in sequence index: {path}")
        if (
            saved_counts.ndim != 1
            or saved_counts.dtype.kind not in "iu"
            or list(saved_counts) != counts
        ):
            raise ValueError(f"Sequence index window counts mismatch: {path}")

        expected_arrays = self._expanded_window_arrays(spans)
        for name, expected in expected_arrays.items():
            actual = window_arrays[name]
            if actual.shape != expected.shape or actual.dtype.kind not in "iu":
                raise ValueError(f"Invalid {name} in sequence index: {path}")
            if not np.array_equal(actual, expected):
                raise ValueError(f"Sequence index {name} does not match spans: {path}")

        self.spans = tuple(spans)
        self.cumulative_window_counts = tuple(cumulative_counts)
        self.per_dataset_window_counts = tuple(counts)
        self._window_anchors = window_arrays["window_anchors"]

    def __len__(self) -> int:
        return self.cumulative_window_counts[-1] if self.cumulative_window_counts else 0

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
            template_index=span.template_index,
            window_kind=span.window_kind if self.multi_template else "legacy",
        )
        template = self.templates[window.template_index]
        if self.multi_template and self._window_anchors is not None:
            anchor_indices = tuple(
                int(anchor) for anchor in self._window_anchors[index]
            )
        else:
            anchor_indices = template_anchor_indices(
                window.start_index, self.sequence_length, template
            )
        length = self._trajectory_lengths[window.dataset_index][window.trajectory_id]
        sequence_valid = tuple(anchor < length for anchor in anchor_indices)
        steps = []
        for anchor, valid in zip(anchor_indices, sequence_valid):
            # Keep the logical index so low-level readers can create the fixed
            # tensor shape, then force every padded value to zero here.
            step = dict(self.mixture_dataset[(window.dataset_index, window.trajectory_id, anchor)])
            step["sequence_valid"] = valid

            if "action" in step:
                action = np.asarray(step["action"])
                action_is_scalar = action.ndim == 1
                expected_time_shape = action.shape if action_is_scalar else action.shape[:-1]
                action_time_mask = np.asarray(
                    step.get(
                        "action_time_mask",
                        np.ones(expected_time_shape, dtype=bool),
                    ),
                    dtype=bool,
                )
                if action_time_mask.shape != expected_time_shape:
                    raise ValueError(
                        "action_time_mask must match the action time shape, got "
                        f"{action_time_mask.shape} and {action.shape}"
                    )
                action_valid = (
                    action_time_mask
                    if action_is_scalar
                    else action_time_mask[..., None]
                )
                step["action"] = np.where(action_valid, action, 0)
                action_mask = np.asarray(
                    step.get("action_mask", np.ones(action.shape, dtype=bool)),
                    dtype=bool,
                )
                step["action_mask"] = action_mask & action_valid
                step["action_time_mask"] = action_time_mask

                if not valid:
                    step["action"] = np.zeros_like(step["action"])
                    step["action_mask"] = np.zeros_like(
                        step["action_mask"], dtype=bool
                    )
                    step["action_time_mask"] = np.zeros_like(
                        step["action_time_mask"], dtype=bool
                    )
            if not valid:
                if "prev_action" in step:
                    step["prev_action"] = np.zeros_like(step["prev_action"])
                if "prev_action_mask" in step:
                    step["prev_action_mask"] = np.zeros_like(
                        step["prev_action_mask"], dtype=bool
                    )
                if "has_prev_action" in step:
                    step["has_prev_action"] = False
                if "is_episode_start" in step:
                    step["is_episode_start"] = False
                if "state" in step:
                    step["state"] = np.zeros_like(step["state"])
                if "state_mask" in step:
                    step["state_mask"] = np.zeros_like(step["state_mask"], dtype=bool)
                if "video_frame_mask" in step:
                    step["video_frame_mask"] = np.zeros_like(
                        step["video_frame_mask"], dtype=bool
                    )
                if "image" in step:
                    zeroed_images = []
                    for image in step["image"]:
                        if hasattr(image, "new_zeros") and hasattr(image, "shape"):
                            zeroed_images.append(image.new_zeros(image.shape))
                        else:
                            zeroed_images.append(np.zeros_like(image))
                    step["image"] = zeroed_images
            steps.append(step)
        return {
            "steps": steps,
            "dataset_index": window.dataset_index,
            "trajectory_id": window.trajectory_id,
            "start_index": window.start_index,
            "anchor_indices": anchor_indices,
            "head_offset": int(template.head_offset),
            "anchor_stride": int(template.anchor_stride),
            "template_index": int(window.template_index),
            "window_kind": window.window_kind,
            "is_tail": self.multi_template and window.window_kind != WINDOW_KIND_FULL_GRID,
            "sequence_length": self.sequence_length,
            "sequence_valid_mask": sequence_valid,
        }

    def set_epoch(self, epoch: int) -> None:
        self.mixture_dataset.set_epoch(epoch)

    def save_dataset_statistics(self, *args, **kwargs):
        return self.mixture_dataset.save_dataset_statistics(*args, **kwargs)
