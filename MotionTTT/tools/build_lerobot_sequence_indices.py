#!/usr/bin/env python3
"""Build compact masked-tail sequence indices without decoding robot data.

Example (run from the repository root):
    python tools/build_lerobot_sequence_indices.py --data-root-dir /path/to/data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from DiT4DiT.dataloader.sequence_policy import (
    TEMPLATE_INDEX_FORMAT_VERSION,
    LEGACY_INDEX_FORMAT_VERSION,
    TAIL_POLICY,
    TEMPLATE_TAIL_POLICY,
    END_UNCOVERED_THRESHOLD,
    TEMPLATE_END_UNCOVERED_THRESHOLD,
    WINDOW_KINDS,
    normalize_sequence_templates,
    required_steps,
)
from DiT4DiT.dataloader.lerobot_datasets import get_vla_dataset
from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset, sequence_index_path


def build_indices(
    config_path: Path,
    data_root_dir: Path | None,
    sequence_lengths: list[int],
    selected_index: Path | None = None,
) -> dict:
    config = OmegaConf.load(config_path)
    data_cfg = config.datasets.vla_data
    if data_root_dir is not None:
        data_cfg.data_root_dir = str(data_root_dir.expanduser().resolve(strict=True))
    lengths = sorted(set(sequence_lengths))
    if not lengths or min(lengths) <= 1:
        raise ValueError("All sequence lengths must be greater than 1")
    paths = {length: sequence_index_path(data_cfg, length) for length in lengths}
    if any(path is None for path in paths.values()):
        raise ValueError("Set datasets.vla_data.sequence_index_rel in the configuration")
    directory = paths[lengths[0]].parent
    manifest_path = directory / "manifest.json"
    # Check every target before constructing or saving anything; never overwrite.
    for path in [*paths.values(), manifest_path]:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    horizon = int(data_cfg.get("sequence_action_horizon", 50))
    anchor_strides = data_cfg.get("sequence_anchor_strides")
    head_offsets = data_cfg.get("sequence_head_offsets")
    multi_template = anchor_strides is not None
    if multi_template:
        templates = normalize_sequence_templates(
            [0] if head_offsets is None else head_offsets,
            anchor_strides,
        )
        head_offsets = tuple(dict.fromkeys(item.head_offset for item in templates))
        anchor_strides = tuple(dict.fromkeys(item.anchor_stride for item in templates))
        anchor_stride = None
    else:
        head_offsets = (0,)
        anchor_stride = int(data_cfg.get("sequence_anchor_stride", horizon))
        anchor_strides = (anchor_stride,)
        templates = normalize_sequence_templates([0], [anchor_stride])
    start_stride = int(data_cfg.get("sequence_start_stride", 1))
    verify_videos = bool(data_cfg.get("verify_sequence_video_paths", True))
    short_tasks = list(data_cfg.get("sequence_short_trajectory_tasks") or [])
    extra_tail_tasks = OmegaConf.to_container(data_cfg.sequence_extra_tail_starts_by_task, resolve=True) if data_cfg.get("sequence_extra_tail_starts_by_task") else {}
    selected_episodes = None
    selected_source = None
    if selected_index is not None:
        selected_index = Path(selected_index).expanduser().resolve(strict=True)
        with np.load(selected_index, allow_pickle=False) as archive:
            selected_rows = archive["spans"]
        if selected_rows.ndim != 2 or selected_rows.shape[1] < 4:
            raise ValueError(f"Invalid selected source index: {selected_index}")
        selected_episodes = {
            (int(row[0]), int(row[1])) for row in selected_rows
        }
        selected_source = {
            "path": str(selected_index),
            "sha256": hashlib.sha256(selected_index.read_bytes()).hexdigest(),
            "num_episodes": len({episode for _, episode in selected_episodes}),
        }
    mixture_cfg = OmegaConf.create(OmegaConf.to_container(data_cfg, resolve=True))
    mixture_cfg.sequence_length = 1
    mixture_cfg.pop("sequence_index_rel", None)
    mixture = get_vla_dataset(mixture_cfg, seed=int(config.get("seed", 42)))
    root = Path(data_cfg.data_root_dir).expanduser().resolve()
    collection_rel = data_cfg.get("dataset_collection_rel")
    collection = root if collection_rel in (None, "", "null") else root / str(collection_rel)
    manifest = {
        "format_version": (
            TEMPLATE_INDEX_FORMAT_VERSION
            if multi_template else LEGACY_INDEX_FORMAT_VERSION
        ),
        "tail_policy": TEMPLATE_TAIL_POLICY if multi_template else TAIL_POLICY,
        "trajectory_admission": (
            "Per template: L >= head_offset + (K-1)*anchor_stride + action_horizon"
            if multi_template
            else "L > (K-1)*anchor_stride + action_horizon"
        ),
        "end_uncovered_threshold": (
            TEMPLATE_END_UNCOVERED_THRESHOLD if multi_template else None
        ),
        "data_root_dir": str(root),
        "dataset_collection_rel": collection_rel,
        "action_horizon": horizon,
        "start_stride": start_stride,
        "num_datasets": len(mixture.datasets),
        "num_episodes": sum(len(dataset.trajectory_ids) for dataset in mixture.datasets),
        "total_robot_steps": sum(sum(map(int, dataset.trajectory_lengths)) for dataset in mixture.datasets),
        "indices": [],
    }
    if multi_template:
        manifest.update({
            "head_offsets": list(head_offsets),
            "anchor_strides": list(anchor_strides),
            "templates": [
                [template.head_offset, template.anchor_stride]
                for template in templates
            ],
            "window_kinds": list(WINDOW_KINDS),
        })
    else:
        manifest.update({
            "anchor_stride": anchor_stride,
            "padded_tail_anchor_threshold": "K//2 + 1",
            "padded_tail_policy": "All incomplete grid starts with at least K//2+1 real anchors",
            "end_fit": False,
            "full_windows_only": False,
        })
    if selected_source is not None:
        manifest["selected_source_index"] = selected_source
    if short_tasks:
        manifest["short_trajectory_tasks"] = sorted(set(short_tasks))
        manifest["short_trajectory_policy"] = "One start-zero padded window for 0<L<=R; otherwise normal strict policy"
    if extra_tail_tasks:
        manifest["extra_tail_starts_by_task"] = extra_tail_tasks
        manifest["extra_tail_policy"] = "Append configured start if 0<=start<L<start+R, deduplicated; bypass 2R/K cutoff"
    for length in lengths:
        dataset_kwargs = dict(
            sequence_length=length,
            action_horizon=horizon,
            start_stride=start_stride,
            verify_video_paths=verify_videos,
        )
        if multi_template:
            dataset_kwargs.update(
                head_offsets=head_offsets,
                anchor_strides=anchor_strides,
            )
        else:
            dataset_kwargs.update(
                anchor_stride=anchor_stride,
                short_trajectory_tasks=short_tasks,
                extra_tail_starts_by_task=extra_tail_tasks,
            )
        dataset = LeRobotSequenceDataset(
            mixture,
            **dataset_kwargs,
        )
        path = paths[length]
        dataset.save_index(path, selected_episodes=selected_episodes)
        saved_spans = tuple(
            span for span in dataset.spans
            if selected_episodes is None
            or (int(span.dataset_index), int(span.trajectory_id)) in selected_episodes
        )
        # Validate the serialized representation before including it in the manifest.
        loaded = LeRobotSequenceDataset(
            mixture,
            **dataset_kwargs,
            index_path=path,
        )
        if loaded.spans != saved_spans:
            raise RuntimeError(f"Sequence index round-trip failed: {path}")
        sources = defaultdict(int)
        for leaf, count in zip(mixture.datasets, loaded.per_dataset_window_counts):
            relative = Path(leaf.dataset_path).resolve().relative_to(collection.resolve())
            sources[relative.parts[0]] += count
        required_by_template = [
            required_steps(length, horizon, template) for template in templates
        ]
        window_kind_counts = {
            kind: sum(
                span.count for span in saved_spans if span.window_kind == kind
            )
            for kind in WINDOW_KINDS
        } if multi_template else {}
        entry = {
            "sequence_length": length,
            "required_steps_by_template": required_by_template,
            "num_eligible_episodes": len({
                (span.dataset_index, span.trajectory_id) for span in saved_spans
            }),
            "filename": path.name,
            "num_windows": len(loaded),
            "num_spans": len(loaded.spans),
            "file_size_bytes": path.stat().st_size,
            "per_source_windows": dict(sorted(sources.items())),
        }
        if multi_template:
            entry["window_kind_counts"] = window_kind_counts
            entry["padded_tail_windows"] = window_kind_counts["padded_tail"]
            entry["end_fit_windows"] = window_kind_counts["end_fit"]
        else:
            entry["required_robot_steps"] = required_by_template[0]
            entry["minimum_real_steps"] = required_by_template[0] + 1
        manifest["indices"].append(entry)
        print(
            f"Saved K={length}: {len(loaded):,} windows, "
            f"{len(loaded.spans):,} spans -> {path}"
        )

    manifest["total_windows"] = sum(entry["num_windows"] for entry in manifest["indices"])
    manifest["total_index_bytes"] = sum(entry["file_size_bytes"] for entry in manifest["indices"])
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(f"Manifest: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=REPOSITORY_ROOT / "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt.yaml",
    )
    parser.add_argument("--data-root-dir", type=Path)
    parser.add_argument("--sequence-lengths", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128, 256])
    parser.add_argument(
        "--selected-index",
        type=Path,
        help="Optional existing index whose (dataset, episode) selection is preserved.",
    )
    args = parser.parse_args()
    build_indices(
        args.config,
        args.data_root_dir,
        args.sequence_lengths,
        selected_index=args.selected_index,
    )


if __name__ == "__main__":
    main()
