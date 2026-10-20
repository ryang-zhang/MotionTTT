#!/usr/bin/env python3
"""Create a small, task-balanced SIMPLE-24 LeRobot subset.

The subset keeps the original episode indices and chunk layout.  Keeping those
indices means the parquet/video paths remain valid without rewriting the data
columns, while the manifest records exactly which source episodes were chosen.
Episodes are sampled independently within each of the 16 SIMPLE Appendix A.5
tasks, so every task remains represented in a small hyperparameter-search set.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


A5_TASK_INDICES = (0, 1, 2, 5, 6, 7, 9, 10, 11, 12, 13, 14, 16, 17, 18, 23)
DEFAULT_SOURCE = Path("/home/ruiyangz/eval/data/simple-24-v20")
DEFAULT_OUTPUT = Path("/home/ruiyangz/eval/data/simple-a5-5pct")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def episode_task_indices(episode: dict[str, Any]) -> set[int]:
    values = episode.get("tasks", [])
    if not values:
        instruction = episode.get("instruction", {})
        if isinstance(instruction, dict) and "task_index" in instruction:
            values = [instruction["task_index"]]
    try:
        return {int(value) for value in values}
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Episode {episode.get('episode_index')} has invalid task indices: {values!r}"
        ) from exc


def select_episodes(
    episodes: list[dict[str, Any]], fraction: float, seed: int
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for episode in episodes:
        task_indices = episode_task_indices(episode)
        for task_index in sorted(task_indices.intersection(A5_TASK_INDICES)):
            grouped[task_index].append(episode)

    rng = random.Random(seed)
    selected_by_id: dict[int, dict[str, Any]] = {}
    task_manifest: dict[int, dict[str, Any]] = {}
    for task_index in A5_TASK_INDICES:
        candidates = grouped.get(task_index, [])
        if not candidates:
            raise ValueError(f"No source episodes found for A.5 task index {task_index}")
        sample_count = min(len(candidates), max(1, math.ceil(len(candidates) * fraction)))
        sampled = rng.sample(candidates, sample_count)
        for episode in sampled:
            selected_by_id[int(episode["episode_index"])] = episode
        task_manifest[task_index] = {
            "available_episodes": len(candidates),
            "sampled_episodes": sample_count,
            "sampled_episode_indices": sorted(int(e["episode_index"]) for e in sampled),
            "sampled_frames": int(sum(int(e["length"]) for e in sampled)),
        }

    selected = [selected_by_id[index] for index in sorted(selected_by_id)]
    return selected, task_manifest


def calculate_statistics(parquet_paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Calculate the same low-dimensional statistics expected by the loader."""

    frames: dict[str, list[np.ndarray]] = defaultdict(list)
    for parquet_path in parquet_paths:
        frame_data = pd.read_parquet(parquet_path)
        for column in frame_data.columns:
            if "task_info" in column:
                continue
            for value in frame_data[column].tolist():
                array = np.atleast_1d(np.asarray(value, dtype=np.float64))
                frames[column].append(array)

    statistics: dict[str, dict[str, Any]] = {}
    for column, values in frames.items():
        try:
            data = np.vstack(values)
        except ValueError as exc:
            raise ValueError(f"Cannot stack values for parquet column {column!r}") from exc
        statistics[column] = {
            "mean": np.mean(data, axis=0).tolist(),
            "std": np.std(data, axis=0).tolist(),
            "min": np.min(data, axis=0).tolist(),
            "max": np.max(data, axis=0).tolist(),
            "q01": np.quantile(data, 0.01, axis=0).tolist(),
            "q99": np.quantile(data, 0.99, axis=0).tolist(),
        }
    return statistics


def copy_episode_files(source: Path, target: Path, episode: dict[str, Any], chunk_size: int) -> None:
    episode_index = int(episode["episode_index"])
    chunk_index = episode_index // chunk_size
    data_relative = Path("data") / f"chunk-{chunk_index:03d}" / f"episode_{episode_index:06d}.parquet"
    video_relative = (
        Path("videos")
        / f"chunk-{chunk_index:03d}"
        / "egocentric"
        / f"episode_{episode_index:06d}.mp4"
    )
    for relative_path in (data_relative, video_relative):
        source_path = source / relative_path
        target_path = target / relative_path
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing source file for episode {episode_index}: {source_path}")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)


def build_subset(source: Path, output: Path, fraction: float, seed: int, overwrite: bool) -> dict[str, Any]:
    if not source.is_dir():
        raise FileNotFoundError(f"SIMPLE source directory does not exist: {source}")
    required_metadata = [
        "info.json",
        "modality.json",
        "tasks.jsonl",
        "episodes.jsonl",
        "episodes_stats.jsonl",
    ]
    for name in required_metadata:
        if not (source / "meta" / name).is_file():
            raise FileNotFoundError(f"Missing source metadata: {source / 'meta' / name}")
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    source_info = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
    episodes = read_jsonl(source / "meta" / "episodes.jsonl")
    episode_stats = {
        int(record["episode_index"]): record for record in read_jsonl(source / "meta" / "episodes_stats.jsonl")
    }
    eligible_episodes = [
        episode
        for episode in episodes
        if episode_task_indices(episode).intersection(A5_TASK_INDICES)
    ]
    eligible_frames = int(sum(int(episode["length"]) for episode in eligible_episodes))
    selected, task_manifest = select_episodes(episodes, fraction, seed)
    selected_ids = {int(episode["episode_index"]) for episode in selected}
    missing_stats = sorted(selected_ids.difference(episode_stats))
    if missing_stats:
        raise ValueError(f"Missing episode statistics for selected episodes: {missing_stats[:5]}")

    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists; pass --overwrite to replace it: {output}")
        if not output.is_dir():
            raise NotADirectoryError(f"Output exists but is not a directory: {output}")
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))

    try:
        meta_target = temporary / "meta"
        meta_target.mkdir(parents=True, exist_ok=True)
        for name in ("modality.json",):
            shutil.copy2(source / "meta" / name, meta_target / name)

        source_tasks = read_jsonl(source / "meta" / "tasks.jsonl")
        selected_tasks = [task for task in source_tasks if int(task["task_index"]) in A5_TASK_INDICES]
        write_jsonl(meta_target / "tasks.jsonl", selected_tasks)
        write_jsonl(meta_target / "episodes.jsonl", selected)
        write_jsonl(meta_target / "episodes_stats.jsonl", (episode_stats[index] for index in sorted(selected_ids)))

        chunk_size = int(source_info["chunks_size"])
        for episode in selected:
            copy_episode_files(source, temporary, episode, chunk_size)

        selected_parquets = [
            temporary
            / "data"
            / f"chunk-{int(episode['episode_index']) // chunk_size:03d}"
            / f"episode_{int(episode['episode_index']):06d}.parquet"
            for episode in selected
        ]
        statistics = calculate_statistics(selected_parquets)
        (meta_target / "stats_gr00t.json").write_text(
            json.dumps(statistics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        statistics_with_count = {
            column: {**values, "count": int(sum(int(e["length"]) for e in selected))}
            for column, values in statistics.items()
        }
        (meta_target / "stats.json").write_text(
            json.dumps(statistics_with_count, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        selected_frames = int(sum(int(episode["length"]) for episode in selected))
        chunks = sorted({int(episode["episode_index"]) // chunk_size for episode in selected})
        info = dict(source_info)
        info.update(
            {
                "total_episodes": len(selected),
                "total_frames": selected_frames,
                "total_tasks": len(A5_TASK_INDICES),
                "total_videos": len(selected),
                "total_chunks": len(chunks),
                "splits": {"train": f"0:{len(selected)}"},
            }
        )
        (meta_target / "info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        manifest = {
            "source": str(source),
            "output": str(output),
            "seed": seed,
            "fraction": fraction,
            "sampling": "independent uniform random sampling without replacement per A.5 task",
            "task_indices": list(A5_TASK_INDICES),
            "source_episodes": len(episodes),
            "source_frames": int(source_info["total_frames"]),
            "eligible_a5_episodes": len(eligible_episodes),
            "eligible_a5_frames": eligible_frames,
            "selected_episodes": len(selected),
            "selected_frames": selected_frames,
            "episode_fraction_of_source": len(selected) / len(episodes),
            "frame_fraction_of_source": selected_frames / int(source_info["total_frames"]),
            "episode_fraction_of_a5": len(selected) / len(eligible_episodes),
            "frame_fraction_of_a5": selected_frames / eligible_frames,
            "original_episode_indices_preserved": True,
            "task_counts": task_manifest,
            "selected_episode_indices": [int(episode["episode_index"]) for episode in selected],
        }
        (meta_target / "sample_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        temporary.rename(output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_subset(args.source, args.output, args.fraction, args.seed, args.overwrite)
    print(
        f"Created {manifest['output']}: {manifest['selected_episodes']} episodes, "
        f"{manifest['selected_frames']} frames, tasks={manifest['task_indices']}, "
        f"episode_fraction_of_a5={manifest['episode_fraction_of_a5']:.4f}, "
        f"frame_fraction_of_a5={manifest['frame_fraction_of_a5']:.4f}"
    )


if __name__ == "__main__":
    main()
