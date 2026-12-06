#!/usr/bin/env python3
"""Select complete episodes from an existing compact sequence index.

The original dataset metadata is retained so the existing sequence loader can
read each subset without changing or copying any robot data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from DiT4DiT.dataloader.sequence_policy import INDEX_FORMAT_VERSION, TAIL_POLICY, END_UNCOVERED_THRESHOLD


def build_subset(source_index, output_dir, config_path, train_fraction=0.1,
                 validation_fraction=0.02, seed=42):
    source_index = Path(source_index).resolve(strict=True)
    output_dir = Path(output_dir).resolve()
    config = OmegaConf.load(config_path)
    data_cfg = config.datasets.vla_data
    # The collection and index are siblings underneath the data root.
    data_root = source_index.parent.parent
    collection = (data_root / str(data_cfg.dataset_collection_rel)).resolve(strict=True)
    if not output_dir.is_relative_to(data_root) or output_dir == data_root:
        raise ValueError("Output must be a new subdirectory of the data root")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1
            and train_fraction + validation_fraction < 1):
        raise ValueError("Fractions must be positive and sum to less than one")
    with np.load(source_index, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        spans = archive["spans"].copy()
        original_counts = archive["per_dataset_window_counts"].copy()
    for name in ("sequence_length", "action_horizon", "anchor_stride", "start_stride"):
        config_name = name if name == "sequence_length" else f"sequence_{name}"
        if int(data_cfg[config_name]) != int(metadata[name]):
            raise ValueError(f"Config and source index differ: {config_name}")
    if metadata.get("format_version") != INDEX_FORMAT_VERSION or metadata.get("tail_policy") != TAIL_POLICY:
        raise ValueError("Rebuild source indices for the fixed masked tail policy")
    # An episode owns a grid span and possibly an extra end-aligned span.
    # Split whole episodes, never individual spans, to prevent train/val leakage.
    episode_keys, row_to_episode = np.unique(spans[:, :2], axis=0, return_inverse=True)
    dataset_count = len(metadata["datasets"])
    actual_counts = np.zeros(dataset_count, dtype=np.int64)
    np.add.at(actual_counts, spans[:, 0], spans[:, 3])
    if not np.array_equal(actual_counts, original_counts):
        raise ValueError("Source index counts are inconsistent")

    assignments = np.full(len(episode_keys), "unused", dtype="<U10")
    per_dataset = []
    for index, dataset in enumerate(metadata["datasets"]):
        relative = Path(dataset["path"]).relative_to(collection).as_posix()
        positions = np.flatnonzero(episode_keys[:, 0] == index)
        count = len(positions)
        # Stable per-dataset randomization, independent of other strata sizes.
        digest = hashlib.sha256(f"{seed}:{relative}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        shuffled = rng.permutation(positions)
        n_val = min(max(1, int(count * validation_fraction + 0.5)), count - 1) if count >= 2 else 0
        n_train = min(max(1, int(count * train_fraction + 0.5)), count - n_val) if count else 0
        assignments[shuffled[:n_val]] = "validation"
        assignments[shuffled[n_val:n_val + n_train]] = "train"
        per_dataset.append({"dataset_index": index, "dataset": relative,
                            "source": relative.split("/")[0], "eligible_episodes": count,
                            "train_episodes": n_train, "validation_episodes": n_val})

    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "source_index": str(source_index),
        "source_index_sha256": hashlib.sha256(source_index.read_bytes()).hexdigest(),
        "seed": seed, "requested_train_fraction": train_fraction,
        "requested_validation_fraction": validation_fraction,
        "split_unit": "complete episode", "stratification": "dataset leaf (source/task)",
        "head_supervision_used_for_selection": False,
        "small_strata_policy": "At least one train and one validation episode when n >= 2; singletons train only",
        "sequence_length": metadata["sequence_length"],
        "action_horizon": metadata["action_horizon"],
        "anchor_stride": metadata["anchor_stride"], "start_stride": metadata["start_stride"],
        "required_robot_steps": (metadata["sequence_length"] - 1) * metadata["anchor_stride"] + metadata["action_horizon"],
        "minimum_real_steps": metadata["minimum_real_steps"], "tail_policy": metadata["tail_policy"],
        "end_uncovered_threshold": END_UNCOVERED_THRESHOLD, "padded_tail_fraction": "2/K (strict)",
        "eligible_episodes": len(episode_keys), "eligible_windows": int(spans[:, 3].sum()),
        "splits": {}, "per_dataset": per_dataset,
        "validation_scope": "Disjoint from this tuning train split; not unseen by checkpoints previously trained on the full collection. Original normalization statistics are retained.",
    }
    for split in ("train", "validation"):
        selected = spans[assignments[row_to_episode] == split]
        if not len(selected):
            raise ValueError(f"Empty {split} split")
        counts = np.zeros(dataset_count, dtype=np.int64)
        np.add.at(counts, selected[:, 0], selected[:, 3])
        directory = output_dir / split
        directory.mkdir()
        index_path = directory / source_index.name
        with index_path.open("xb") as handle:
            np.savez_compressed(handle, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                                spans=selected, per_dataset_window_counts=counts)
        split_cfg = OmegaConf.create(OmegaConf.to_container(data_cfg, resolve=True))
        split_cfg.data_root_dir = str(data_root)
        split_cfg.sequence_index_rel = directory.relative_to(data_root).as_posix()
        split_cfg.sequence_sampling_alpha = None
        OmegaConf.save(split_cfg, output_dir / f"{split}_data.yaml")
        per_source = {}
        for item in per_dataset:
            source = per_source.setdefault(item["source"], {"episodes": 0, "windows": 0})
            source["episodes"] += item[f"{split}_episodes"]
            source["windows"] += int(counts[item["dataset_index"]])
        manifest["splits"][split] = {
            "episodes": int((assignments == split).sum()), "windows": int(counts.sum()),
            "index_rel": split_cfg.sequence_index_rel,
            "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
            "per_source": per_source,
        }
    with (output_dir / "episodes.jsonl").open("x") as handle:
        for episode_number, (index, episode) in enumerate(episode_keys):
            index, episode = int(index), int(episode)
            rows = spans[row_to_episode == episode_number]
            handle.write(json.dumps({"split": str(assignments[episode_number]),
                                     "dataset": per_dataset[index]["dataset"],
                                     "dataset_index": index, "episode_index": episode,
                                     "first_start": int(rows[0, 2]), "windows": int(rows[:, 3].sum()),
                                     "spans": rows[:, 2:].tolist()}) + "\n")
    with (output_dir / "manifest.json").open("x") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-fraction", type=float, default=0.1)
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = build_subset(args.source_index, args.output_dir, args.config,
                            args.train_fraction, args.validation_fraction, args.seed)
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
