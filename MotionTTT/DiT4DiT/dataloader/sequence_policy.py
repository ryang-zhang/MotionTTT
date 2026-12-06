"""Fixed sequence sampling policies shared by loaders, indices and launch checks."""

import json
import numbers
from dataclasses import dataclass
from pathlib import Path

# Scalar-stride policy used by the K=4/8/.../256 TTT collections.
TAIL_POLICY = "l_gt_required_all_grid_tails_half_anchors_no_endfit"
LEGACY_INDEX_FORMAT_VERSION = 5
INDEX_FORMAT_VERSION = LEGACY_INDEX_FORMAT_VERSION
END_UNCOVERED_THRESHOLD = 30

# Multi-template policy:
# - each (head_offset, anchor_stride) pair is a fixed K-anchor template;
# - admit an episode for a template when L >= required_steps;
# - keep all complete grid starts;
# - add at most one next-grid padded tail;
# - independently add at most one end-fit full window when uncovered > 25.
TEMPLATE_INDEX_FORMAT_VERSION = 4
TEMPLATE_TAIL_POLICY = "template_l_ge_required_one_padded_one_endfit_uncovered_gt25"
TEMPLATE_END_UNCOVERED_THRESHOLD = 25

WINDOW_KIND_FULL_GRID = "full_grid"
WINDOW_KIND_PADDED_TAIL = "padded_tail"
WINDOW_KIND_END_FIT = "end_fit"
WINDOW_KINDS = (
    WINDOW_KIND_FULL_GRID,
    WINDOW_KIND_PADDED_TAIL,
    WINDOW_KIND_END_FIT,
)
WINDOW_KIND_TO_CODE = {kind: index for index, kind in enumerate(WINDOW_KINDS)}
WINDOW_CODE_TO_KIND = {index: kind for kind, index in WINDOW_KIND_TO_CODE.items()}


@dataclass(frozen=True)
class SequenceTemplate:
    head_offset: int
    anchor_stride: int


@dataclass(frozen=True)
class TemplateWindowSpan:
    first_start: int
    count: int
    window_kind: str


def normalize_sequence_templates(head_offsets, anchor_strides):
    """Return templates in deterministic head-major, stride-minor order."""
    def normalize(values, name):
        if values is None:
            raise ValueError(f"{name} must be provided for template sampling")
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{name} must be a sequence of integers")
        if not isinstance(values, (list, tuple)):
            try:
                values = list(values)
            except TypeError as exc:
                raise ValueError(f"{name} must be a sequence of integers") from exc
        result = []
        for original in values:
            if isinstance(original, bool) or not isinstance(original, numbers.Integral):
                raise ValueError(f"{name} must contain integers")
            result.append(int(original))
        if not result:
            raise ValueError(f"{name} must not be empty")
        if len(set(result)) != len(result):
            raise ValueError(f"{name} must not contain duplicates")
        return tuple(result)

    heads = normalize(head_offsets, "head_offsets")
    strides = normalize(anchor_strides, "anchor_strides")
    if any(head < 0 for head in heads):
        raise ValueError("head_offsets must be non-negative")
    if any(stride <= 0 for stride in strides):
        raise ValueError("anchor_strides must be positive")
    return tuple(
        SequenceTemplate(head_offset=head, anchor_stride=stride)
        for head in heads
        for stride in strides
    )


def required_steps(sequence_length, horizon, template):
    """Number of episode-relative steps covered by one complete template."""
    return (
        int(template.head_offset)
        + (int(sequence_length) - 1) * int(template.anchor_stride)
        + int(horizon)
    )


def template_window_spans(
    length,
    sequence_length,
    horizon,
    template,
    start_stride,
    end_uncovered_threshold=TEMPLATE_END_UNCOVERED_THRESHOLD,
):
    """Enumerate one fixed template for one episode."""
    length = int(length)
    sequence_length = int(sequence_length)
    horizon = int(horizon)
    start_stride = int(start_stride)
    if length < 0:
        raise ValueError("length must be non-negative")
    if sequence_length <= 0 or horizon <= 0 or start_stride <= 0:
        raise ValueError("sequence_length, horizon and start_stride must be positive")
    if template.head_offset < 0 or template.anchor_stride <= 0:
        raise ValueError("Template head offset must be non-negative and stride positive")

    required = required_steps(sequence_length, horizon, template)
    if length < required:
        return []

    full_count = (length - required) // start_stride + 1
    spans = [
        TemplateWindowSpan(
            first_start=0,
            count=full_count,
            window_kind=WINDOW_KIND_FULL_GRID,
        )
    ]
    known_starts = {offset * start_stride for offset in range(full_count)}

    padded_start = full_count * start_stride
    last_anchor_offset = (
        template.head_offset + (sequence_length - 1) * template.anchor_stride
    )
    if padded_start + last_anchor_offset < length:
        spans.append(
            TemplateWindowSpan(
                first_start=padded_start,
                count=1,
                window_kind=WINDOW_KIND_PADDED_TAIL,
            )
        )
        known_starts.add(padded_start)

    last_full_start = (full_count - 1) * start_stride
    uncovered = length - (last_full_start + required)
    end_fit_start = length - required
    if (
        uncovered > int(end_uncovered_threshold)
        and end_fit_start not in known_starts
    ):
        spans.append(
            TemplateWindowSpan(
                first_start=end_fit_start,
                count=1,
                window_kind=WINDOW_KIND_END_FIT,
            )
        )
    return spans


def template_window_count(
    length,
    sequence_length,
    horizon,
    template,
    start_stride,
    end_uncovered_threshold=TEMPLATE_END_UNCOVERED_THRESHOLD,
):
    return sum(
        span.count
        for span in template_window_spans(
            length,
            sequence_length,
            horizon,
            template,
            start_stride,
            end_uncovered_threshold=end_uncovered_threshold,
        )
    )


def template_anchor_indices(start, sequence_length, template):
    return tuple(
        int(start)
        + int(template.head_offset)
        + offset * int(template.anchor_stride)
        for offset in range(int(sequence_length))
    )


def short_trajectory_episode_ids(dataset_path, task_names):
    """Select explicitly allowed tasks by exact instruction, never by a global task ID."""
    if not task_names:
        return frozenset()
    meta = Path(dataset_path) / "meta"
    tasks = [json.loads(line) for line in (meta / "tasks.jsonl").read_text().splitlines() if line.strip()]
    task_ids = {task["task_index"] for task in tasks if task["task"] in task_names}
    if not task_ids:
        return frozenset()
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines() if line.strip()]
    return frozenset(int(episode["episode_index"]) for episode in episodes
                     if task_ids.intersection(episode["tasks"]))


def extra_tail_episode_starts(dataset_path, task_starts):
    """Resolve configured extra tail starts against each leaf's local task IDs."""
    selected = {}
    for task, starts in (task_starts or {}).items():
        if any(not isinstance(start, int) or isinstance(start, bool) or start < 0 for start in starts):
            raise ValueError("Extra tail starts must be nonnegative integers")
        for episode in short_trajectory_episode_ids(dataset_path, [task]):
            selected.setdefault(episode, set()).update(starts)
    return {episode: tuple(sorted(starts)) for episode, starts in selected.items()}


def window_spans(length, sequence_length, horizon, anchor_stride, start_stride,
                 allow_short_trajectory=False, extra_tail_starts=()):
    if int(length) <= (int(sequence_length) - 1) * int(anchor_stride) + int(horizon):
        return []
    spans = _base_window_spans(length, sequence_length, horizon, anchor_stride, start_stride,
                               allow_short_trajectory=allow_short_trajectory)
    required = (sequence_length - 1) * anchor_stride + horizon
    for start in sorted(set(extra_tail_starts)):
        # Extra windows must contain real data and actually require tail padding.
        # This task override intentionally bypasses the normal 2R/K cutoff.
        if not 0 <= start < length < start + required:
            continue
        if any(start >= first and (start - first) % start_stride == 0
               and (start - first) // start_stride < count for first, count in spans):
            continue
        spans.append((start, 1))
    return spans


def _base_window_spans(length, sequence_length, horizon, anchor_stride, start_stride,
                       allow_short_trajectory=False):
    """Require L>R; keep full starts and eligible incomplete grid starts.

    An incomplete start is eligible when at least ``floor(K/2)+1`` of its
    anchor positions are real. There is no end-fit window and no one-tail cap.
    All eligible incomplete starts use the compact grid representation.
    """
    if length < 0 or min(sequence_length, horizon, anchor_stride, start_stride) <= 0:
        raise ValueError("Lengths must be nonnegative and sequence/strides positive")
    required = (sequence_length - 1) * anchor_stride + horizon
    if length <= required:
        return []
    full_count = (length - required) // start_stride + 1
    spans = [(0, full_count)]
    anchor_threshold = sequence_length // 2 + 1
    padded_first = full_count * start_stride
    padded_count = 0
    for start in range(padded_first, length, start_stride):
        actual_anchors = sum(
            start + index * anchor_stride < length
            for index in range(sequence_length)
        )
        if actual_anchors < anchor_threshold:
            break
        padded_count += 1
    if padded_count:
        spans.append((padded_first, padded_count))
    return spans


def window_count(length, sequence_length, horizon, anchor_stride, start_stride,
                 allow_short_trajectory=False, extra_tail_starts=()):
    return sum(count for _, count in window_spans(
        length, sequence_length, horizon, anchor_stride, start_stride,
        allow_short_trajectory=allow_short_trajectory,
        extra_tail_starts=extra_tail_starts,
    ))
