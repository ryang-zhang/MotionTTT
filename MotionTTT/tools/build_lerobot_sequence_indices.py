#!/usr/bin/env python3
"""Build compact, full-window sequence indices without decoding robot data.

Example (run from the repository root):
    python tools/build_lerobot_sequence_indices.py --data-root-dir /path/to/data
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from omegaconf import OmegaConf

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from DiT4DiT.dataloader.lerobot_datasets import get_vla_dataset
from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset, sequence_index_path


def build_indices(config_path: Path, data_root_dir: Path | None, sequence_lengths: list[int]) -> dict:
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
    anchor_stride = int(data_cfg.get("sequence_anchor_stride", horizon))
    start_stride = int(data_cfg.get("sequence_start_stride", 1))
    verify_videos = bool(data_cfg.get("verify_sequence_video_paths", True))
    mixture_cfg = OmegaConf.create(OmegaConf.to_container(data_cfg, resolve=True))
    mixture_cfg.sequence_length = 1
    mixture_cfg.pop("sequence_index_rel", None)
    mixture = get_vla_dataset(mixture_cfg, seed=int(config.get("seed", 42)))
    root = Path(data_cfg.data_root_dir).expanduser().resolve()
    collection_rel = data_cfg.get("dataset_collection_rel")
    collection = root if collection_rel in (None, "", "null") else root / str(collection_rel)
    manifest = {
        "format_version": 1,
        "data_root_dir": str(root),
        "dataset_collection_rel": collection_rel,
        "action_horizon": horizon,
        "anchor_stride": anchor_stride,
        "start_stride": start_stride,
        "full_windows_only": True,
        "num_datasets": len(mixture.datasets),
        "num_episodes": sum(len(dataset.trajectory_ids) for dataset in mixture.datasets),
        "total_robot_steps": sum(sum(map(int, dataset.trajectory_lengths)) for dataset in mixture.datasets),
        "indices": [],
    }
    for length in lengths:
        dataset = LeRobotSequenceDataset(
            mixture, sequence_length=length, action_horizon=horizon,
            anchor_stride=anchor_stride, start_stride=start_stride,
            verify_video_paths=verify_videos,
        )
        path = paths[length]
        dataset.save_index(path)
        # Validate the serialized representation before including it in the manifest.
        loaded = LeRobotSequenceDataset(
            mixture, sequence_length=length, action_horizon=horizon,
            anchor_stride=anchor_stride, start_stride=start_stride,
            verify_video_paths=verify_videos, index_path=path,
        )
        if loaded.spans != dataset.spans or len(loaded) != len(dataset):
            raise RuntimeError(f"Sequence index round-trip failed: {path}")
        sources = defaultdict(int)
        for leaf, count in zip(mixture.datasets, dataset.per_dataset_window_counts):
            relative = Path(leaf.dataset_path).resolve().relative_to(collection.resolve())
            sources[relative.parts[0]] += count
        entry = {
            "sequence_length": length,
            "required_robot_steps": (length - 1) * anchor_stride + horizon,
            "filename": path.name,
            "num_windows": len(dataset),
            "num_spans": len(dataset.spans),
            "file_size_bytes": path.stat().st_size,
            "per_source_windows": dict(sorted(sources.items())),
        }
        manifest["indices"].append(entry)
        print(f"Saved K={length}: {len(dataset):,} windows, {len(dataset.spans):,} spans -> {path}")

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
    args = parser.parse_args()
    build_indices(args.config, args.data_root_dir, args.sequence_lengths)


if __name__ == "__main__":
    main()
