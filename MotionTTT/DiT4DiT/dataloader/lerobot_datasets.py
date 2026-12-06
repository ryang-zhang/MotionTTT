# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Fangjing Wang/ SUST University] in [2025]. 
# Modification: [return raw data and suport multi-dataset mixture].
# Modified by [Jinhui YE/ HKUST University] in [2025]. 
# Modification: [suport topdowm processing, suport param from config].

import json
from pathlib import Path
from typing import Sequence

import torch
from omegaconf import OmegaConf

from DiT4DiT.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from DiT4DiT.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from DiT4DiT.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from DiT4DiT.dataloader.gr00t_lerobot.embodiment_tags import ROBOT_TYPE_TO_EMBODIMENT_TAG, EmbodimentTag
from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset, sequence_index_path


_TTT_PRETRAIN_STATE_KEYS = {
    "left_hand",
    "right_hand",
    "left_arm",
    "right_arm",
    "rpy",
    "height",
    "head_yaw",
    "head_pitch",
}
_TTT_PRETRAIN_ACTION_KEYS = {
    "left_hand",
    "right_hand",
    "left_arm",
    "right_arm",
    "rpy",
    "height",
    "torso_vx",
    "torso_vy",
    "torso_vyaw",
    "target_yaw",
    "head_yaw",
    "head_pitch",
}
_TTT_PRETRAIN_VIDEO_CONFIGS = {
    frozenset({"rs_view"}): "g1_ttt_pretrain_rs_view",
    frozenset({"egocentric_left", "egocentric_right"}): (
        "g1_ttt_pretrain_egocentric_stereo"
    ),
    frozenset({"head_left", "head_right"}): "g1_ttt_pretrain_head_stereo",
}


def discover_lerobot_collection(
    data_root_dir: Path | str,
    collection_rel: str,
) -> list[tuple[str, float, str]]:
    """Discover and validate the unified leaves in a LeRobot collection.

    The returned paths remain relative to ``data_root_dir`` so they can be fed
    through the existing mixture construction path.  Camera schema selects the
    matching data config; every variant shares the existing G1 dex3+head
    embodiment projector.
    """

    root = Path(data_root_dir).expanduser().resolve()
    relative = Path(str(collection_rel))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            f"dataset_collection_rel must be a safe relative path, got {collection_rel!r}"
        )
    collection = (root / relative).resolve()
    if root not in collection.parents and collection != root:
        raise ValueError(f"Dataset collection escapes data_root_dir: {collection}")
    if not collection.is_dir():
        raise FileNotFoundError(f"Dataset collection not found: {collection}")

    specs: list[tuple[str, float, str]] = []
    errors: list[str] = []
    for info_path in sorted(collection.rglob("meta/info.json")):
        dataset_dir = info_path.parent.parent
        required = (
            dataset_dir / "meta/modality.json",
            dataset_dir / "meta/stats.json",
            dataset_dir / "meta/tasks.jsonl",
            dataset_dir / "meta/episodes.jsonl",
        )
        missing = [str(path.relative_to(dataset_dir)) for path in required if not path.is_file()]
        if missing:
            errors.append(f"{dataset_dir}: missing {', '.join(missing)}")
            continue

        try:
            info = json.loads(info_path.read_text())
            modality = json.loads(required[0].read_text())
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{dataset_dir}: invalid metadata: {exc}")
            continue

        state_keys = set(modality.get("state", {}))
        action_keys = set(modality.get("action", {}))
        video_keys = frozenset(modality.get("video", {}))
        action_shape = info.get("features", {}).get("action", {}).get("shape")
        state_shape = info.get("features", {}).get("states", {}).get("shape")
        if state_keys != _TTT_PRETRAIN_STATE_KEYS:
            errors.append(f"{dataset_dir}: unsupported state keys {sorted(state_keys)}")
            continue
        if action_keys != _TTT_PRETRAIN_ACTION_KEYS:
            errors.append(f"{dataset_dir}: unsupported action keys {sorted(action_keys)}")
            continue
        if action_shape != [38] or state_shape != [34]:
            errors.append(
                f"{dataset_dir}: expected state/action shapes [34]/[38], "
                f"got {state_shape!r}/{action_shape!r}"
            )
            continue
        robot_type = _TTT_PRETRAIN_VIDEO_CONFIGS.get(video_keys)
        if robot_type is None:
            errors.append(f"{dataset_dir}: unsupported video keys {sorted(video_keys)}")
            continue

        try:
            video_pattern = str(info["video_path"])
            chunk_size = int(info["chunks_size"])
            episodes = [
                json.loads(line)
                for line in required[3].read_text().splitlines()
                if line
            ]
            if chunk_size <= 0:
                raise ValueError("chunks_size must be positive")
            missing_videos = []
            for episode in episodes:
                episode_index = int(episode["episode_index"])
                episode_chunk = episode_index // chunk_size
                for video_key, video_meta in modality["video"].items():
                    original_key = video_meta.get("original_key") or video_key
                    candidate_keys = [original_key]
                    if "." in original_key:
                        candidate_keys.append(original_key.rsplit(".", 1)[-1])
                    candidates = [
                        dataset_dir
                        / video_pattern.format(
                            episode_chunk=episode_chunk,
                            episode_index=episode_index,
                            video_key=candidate_key,
                        )
                        for candidate_key in candidate_keys
                    ]
                    if not any(path.is_file() for path in candidates):
                        missing_videos.append(
                            f"episode={episode_index} camera={video_key}"
                        )
            if missing_videos:
                preview = ", ".join(missing_videos[:8])
                suffix = (
                    ""
                    if len(missing_videos) <= 8
                    else f" (+{len(missing_videos) - 8} more)"
                )
                errors.append(
                    f"{dataset_dir}: missing required videos: {preview}{suffix}"
                )
                continue
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{dataset_dir}: invalid episode/video metadata: {exc}")
            continue

        data_name = dataset_dir.relative_to(root).as_posix()
        specs.append((data_name, 1.0, robot_type))

    if errors:
        preview = "\n".join(f"- {message}" for message in errors[:20])
        suffix = "" if len(errors) <= 20 else f"\n... and {len(errors) - 20} more"
        raise ValueError(f"Invalid LeRobot collection metadata:\n{preview}{suffix}")
    if not specs:
        raise ValueError(f"No LeRobot dataset leaves found below {collection}")
    return specs

def collate_fn(batch):
    if not batch or "steps" not in batch[0]:
        return batch

    sequence_length = int(batch[0]["sequence_length"])
    if any(int(sample["sequence_length"]) != sequence_length for sample in batch):
        raise ValueError("All samples in a sequence batch must use the same K")
    flat_examples = [
        step
        for sample in batch
        for step in sample["steps"]
    ]
    return {
        "flat_examples": flat_examples,
        "batch_size": len(batch),
        "sequence_length": sequence_length,
        "sequence_valid_mask": torch.as_tensor(
            [sample.get("sequence_valid_mask", [True] * sequence_length) for sample in batch],
            dtype=torch.bool,
        ),
        "anchor_indices": torch.as_tensor(
            [sample["anchor_indices"] for sample in batch], dtype=torch.long
        ),
        "dataset_indices": torch.as_tensor(
            [sample["dataset_index"] for sample in batch], dtype=torch.long
        ),
        "trajectory_ids": torch.as_tensor(
            [sample["trajectory_id"] for sample in batch], dtype=torch.long
        ),
        "start_indices": torch.as_tensor(
            [sample["start_index"] for sample in batch], dtype=torch.long
        ),
        "head_offsets": torch.as_tensor(
            [sample["head_offset"] for sample in batch], dtype=torch.long
        ),
        "anchor_strides": torch.as_tensor(
            [sample["anchor_stride"] for sample in batch], dtype=torch.long
        ),
        "template_indices": torch.as_tensor(
            [sample["template_index"] for sample in batch], dtype=torch.long
        ),
        "window_kinds": [sample["window_kind"] for sample in batch],
        "is_tail": torch.as_tensor(
            [sample["is_tail"] for sample in batch], dtype=torch.bool
        ),
    }


def _resolve_video_backend(data_cfg, data_name: str, robot_type: str) -> str:
    """Resolve a per-source override before the per-embodiment default.

    Collections can contain mixed codecs that share one robot type. In that
    case the first path component below ``dataset_collection_rel`` identifies
    the source whose decoder is required.
    """

    if not data_cfg:
        return "decord"
    video_backend = str(data_cfg.get("video_backend", "decord"))

    per_type = data_cfg.get("video_backend_per_robot_type", None)
    if per_type is not None and robot_type in per_type:
        video_backend = str(per_type[robot_type])

    per_source = data_cfg.get("video_backend_per_collection_source", None)
    collection_rel = data_cfg.get("dataset_collection_rel", None)
    if (
        per_source is not None
        and collection_rel not in (None, "", "null")
    ):
        collection_path = Path(str(collection_rel))
        data_path = Path(data_name)
        if data_path.is_relative_to(collection_path):
            relative = data_path.relative_to(collection_path)
            if relative.parts and relative.parts[0] in per_source:
                video_backend = str(per_source[relative.parts[0]])
    return video_backend


def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
) -> LeRobotSingleDataset:
    """
    Make a LeRobotSingleDataset object.

    :param data_root_dir: The root directory of the dataset.
    :param data_name: The name of the dataset.
    :param robot_type: The robot type config to use.
    :param crop_obs_camera: Whether to crop the observation camera images.
    :return: A LeRobotSingleDataset object.
    """
    
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = data_root_dir / data_name
    if robot_type not in ROBOT_TYPE_TO_EMBODIMENT_TAG:
        print(f"Warning: Robot type {robot_type} not found in ROBOT_TYPE_TO_EMBODIMENT_TAG, using {EmbodimentTag.NEW_EMBODIMENT} as default")
        embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    else:
        embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[robot_type]
    
    video_backend = _resolve_video_backend(data_cfg, data_name, robot_type)

    dataset = LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend=video_backend, # decord is more efficiency | torchvision_av for video.av1
        delete_pause_frame=delete_pause_frame,
        data_cfg=data_cfg,
    )
    dataset.robot_type = robot_type
    return dataset

def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    """
    Get a LeRobotMixtureDataset object.
    """
    data_root_dir = data_cfg.data_root_dir
    data_mix = data_cfg.data_mix
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)
    collection_rel = data_cfg.get("dataset_collection_rel", None)
    if collection_rel not in (None, "", "null"):
        mixture_spec = discover_lerobot_collection(data_root_dir, str(collection_rel))
        print(
            f"Discovered {len(mixture_spec)} LeRobot datasets below "
            f"{Path(data_root_dir) / str(collection_rel)}"
        )
    else:
        mixture_spec = DATASET_NAMED_MIXTURES[data_mix]
    included_datasets, filtered_mixture_spec = set(), []
    for d_name, d_weight, robot_type in mixture_spec:  
        dataset_key = (d_name, robot_type)  
        if dataset_key in included_datasets:
            print(f"Skipping Duplicate Dataset: `{(d_name, d_weight, robot_type)}`")
            continue

        included_datasets.add(dataset_key)
        filtered_mixture_spec.append((d_name, d_weight, robot_type))

    dataset_mixture = []
    for d_name, d_weight, robot_type in filtered_mixture_spec:
        dataset_mixture.append((make_LeRobotSingleDataset(Path(data_root_dir), d_name, robot_type, delete_pause_frame=delete_pause_frame, data_cfg=data_cfg), d_weight))

    mixture_dataset = LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        data_cfg=data_cfg,
        **kwargs,
    )

    sequence_length = int(data_cfg.get("sequence_length", 1))
    if sequence_length > 1:
        # The anchor stride is independent of the supervised action horizon;
        # stride < horizon intentionally creates overlapping action chunks.
        anchor_strides = data_cfg.get("sequence_anchor_strides")
        head_offsets = data_cfg.get("sequence_head_offsets")
        return LeRobotSequenceDataset(
            mixture_dataset,
            sequence_length=sequence_length,
            action_horizon=int(data_cfg.get("sequence_action_horizon", 50)),
            verify_video_paths=bool(data_cfg.get("verify_sequence_video_paths", True)),
            anchor_stride=(
                None
                if anchor_strides is not None
                else int(
                    data_cfg.get(
                        "sequence_anchor_stride",
                        data_cfg.get("sequence_action_horizon", 50),
                    )
                )
            ),
            start_stride=int(data_cfg.get("sequence_start_stride", 1)),
            head_offsets=head_offsets,
            anchor_strides=anchor_strides,
            index_path=sequence_index_path(data_cfg, sequence_length),
            short_trajectory_tasks=data_cfg.get("sequence_short_trajectory_tasks"),
            extra_tail_starts_by_task=data_cfg.get("sequence_extra_tail_starts_by_task"),
        )
    return mixture_dataset
