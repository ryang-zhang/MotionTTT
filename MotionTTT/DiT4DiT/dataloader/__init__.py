import json
import os
from accelerate.logging import get_logger
import numpy as np
from torch.utils.data import DataLoader
import numpy as np
import torch.distributed as dist
from pathlib import Path

logger = get_logger(__name__)

def save_dataset_statistics(dataset_statistics, run_dir):
    """Saves a `dataset_statistics.json` file."""
    out_path = run_dir / "dataset_statistics.json"
    with open(out_path, "w") as f_json:
        for _, stats in dataset_statistics.items():
            for k in stats["action"].keys():
                if isinstance(stats["action"][k], np.ndarray):
                    stats["action"][k] = stats["action"][k].tolist()
            if "proprio" in stats:
                for k in stats["proprio"].keys():
                    if isinstance(stats["proprio"][k], np.ndarray):
                        stats["proprio"][k] = stats["proprio"][k].tolist()
            if "num_trajectories" in stats:
                if isinstance(stats["num_trajectories"], np.ndarray):
                    stats["num_trajectories"] = stats["num_trajectories"].item()
            if "num_transitions" in stats:
                if isinstance(stats["num_transitions"], np.ndarray):
                    stats["num_transitions"] = stats["num_transitions"].item()
        json.dump(dataset_statistics, f_json, indent=2)
    logger.info(f"Saved dataset statistics file at path {out_path}")



def build_dataloader(cfg, dataset_py="lerobot_datasets_oxe"):

    if dataset_py == "lerobot_datasets":
        from DiT4DiT.dataloader.lerobot_datasets import get_vla_dataset, collate_fn
        from DiT4DiT.dataloader.lerobot_sequence_sampler import build_sequence_sampler
        vla_dataset_cfg = cfg.datasets.vla_data

        vla_dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)

        sequence_length = int(vla_dataset_cfg.get("sequence_length", 1))
        if sequence_length > 1 and len(vla_dataset) == 0:
            from DiT4DiT.dataloader.sequence_policy import (
                normalize_sequence_templates,
                required_steps,
            )

            horizon = int(vla_dataset_cfg.get("sequence_action_horizon", 50))
            anchor_strides = vla_dataset_cfg.get("sequence_anchor_strides")
            if anchor_strides is None:
                templates = normalize_sequence_templates(
                    [0],
                    [int(vla_dataset_cfg.get("sequence_anchor_stride", horizon))],
                )
                required = required_steps(sequence_length, horizon, templates[0])
                raise ValueError(
                    f"No trainable windows for K={sequence_length}: "
                    f"trajectories must have L > {required} steps"
                )
            else:
                templates = normalize_sequence_templates(
                    vla_dataset_cfg.get("sequence_head_offsets", [0]),
                    anchor_strides,
                )
            required = [
                required_steps(sequence_length, horizon, template)
                for template in templates
            ]
            raise ValueError(
                f"No trainable windows for K={sequence_length}: L >= required; "
                f"required steps by template={required}"
            )
        sampler = build_sequence_sampler(
            vla_dataset, vla_dataset_cfg, seed=int(cfg.get("seed", 42))
        )
        num_workers = int(vla_dataset_cfg.get("num_workers", 4))
        dataloader_kwargs = {
            "batch_size": cfg.datasets.vla_data.per_device_batch_size,
            "collate_fn": collate_fn,
            "num_workers": num_workers,
            "sampler": sampler,
            "shuffle": sequence_length > 1 and sampler is None,
            "pin_memory": bool(vla_dataset_cfg.get("pin_memory", True)),
        }
        if num_workers > 0:
            dataloader_kwargs["prefetch_factor"] = int(
                vla_dataset_cfg.get("prefetch_factor", 4)
            )
            dataloader_kwargs["persistent_workers"] = bool(
                vla_dataset_cfg.get("persistent_workers", True)
            )
        vla_train_dataloader = DataLoader(vla_dataset, **dataloader_kwargs)
        if dist.get_rank() == 0:
            if sampler is not None:
                logger.info(
                    f"Sequence balanced sampling: group_by={sampler.grouping}, "
                    f"alpha={sampler.alpha}, seed={sampler.seed}, "
                    f"draws_per_epoch={len(sampler)}; shuffled cycles within each group"
                )
                for name, count, probability in zip(
                    sampler.group_names, sampler.group_window_counts, sampler.group_probabilities
                ):
                    logger.info(
                        f"  {sampler.grouping}={name}: legal_windows={count}, "
                        f"probability={probability:.6%}"
                    )

            output_dir = Path(cfg.output_dir)
            vla_dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
        return vla_train_dataloader

    elif dataset_py == "egodex":
        # Video-only EgoDex pretraining: returns {"image": [T frames], "lang": str}
        from DiT4DiT.dataloader.egodex_dataset import EgoDexVideoDataset

        def _collate(batch):
            return batch

        vla_dataset_cfg = cfg.datasets.vla_data
        dataset = EgoDexVideoDataset(
            data_root_dir=vla_dataset_cfg.data_root_dir,
            video_delta_indices=list(vla_dataset_cfg.video_delta_indices),
            action_video_freq_ratio=int(vla_dataset_cfg.get("action_video_freq_ratio", 2)),
            image_size=tuple(vla_dataset_cfg.get("image_size", (224, 224))),
            samples_per_episode=int(vla_dataset_cfg.get("samples_per_episode", 1)),
            rebuild_cache=bool(vla_dataset_cfg.get("rebuild_cache", False)),
            video_backend=str(vla_dataset_cfg.get("video_backend", "auto")),
        )

        return DataLoader(
            dataset,
            batch_size=vla_dataset_cfg.per_device_batch_size,
            collate_fn=_collate,
            num_workers=int(vla_dataset_cfg.get("num_workers", 4)),
            shuffle=True,
        )

    elif dataset_py == "video_mixture":
        # Stage-1 video-only mixture: EgoDex + any number of LeRobot-style robot
        # datasets (Psi real, GR00T Sim gr1_*, etc.). No action/state.
        #
        # Expected config schema (under cfg.datasets.vla_data):
        #   video_delta_indices: [...]
        #   action_video_freq_ratio: int
        #   image_size: [H, W]
        #   per_device_batch_size: int
        #   num_workers: int
        #   samples_per_episode: int          # applied to every source unless overridden
        #   sources:                          # list of source specs
        #     - type: egodex
        #       root: /path
        #       weight: 0.5
        #     - type: lerobot
        #       root: /path                   # single LeRobot dataset root
        #       weight: 0.2
        #       video_subdir: egocentric      # optional, auto-detected if omitted
        #     - type: lerobot_multi           # wraps many LeRobot datasets (e.g. GR00T Sim gr1_*)
        #       root: /path/to/parent
        #       pattern: "gr1_*"              # glob under parent dir
        #       weight: 0.3
        #       video_subdir: observation.images.ego_view
        from DiT4DiT.dataloader.egodex_dataset import EgoDexVideoDataset
        from DiT4DiT.dataloader.lerobot_video_only import (
            LeRobotVideoOnlyDataset,
            MultiTaskLeRobotVideoOnlyDataset,
            MixtureVideoDataset,
        )

        vla_dataset_cfg = cfg.datasets.vla_data
        default_backend = str(vla_dataset_cfg.get("video_backend", "auto"))
        common_kwargs_base = dict(
            video_delta_indices=list(vla_dataset_cfg.video_delta_indices),
            action_video_freq_ratio=int(vla_dataset_cfg.get("action_video_freq_ratio", 1)),
            image_size=tuple(vla_dataset_cfg.get("image_size", (224, 224))),
            samples_per_episode=int(vla_dataset_cfg.get("samples_per_episode", 1)),
            rebuild_cache=bool(vla_dataset_cfg.get("rebuild_cache", False)),
        )

        mixture = []
        sources = vla_dataset_cfg.get("sources", [])
        if not sources:
            raise ValueError("cfg.datasets.vla_data.sources must be non-empty for dataset_py='video_mixture'")

        for src in sources:
            src_type = str(src["type"]).lower()
            weight = float(src.get("weight", 1.0))
            root = src["root"]
            # Per-source video backend overrides the global default.
            src_kwargs = dict(
                common_kwargs_base,
                video_backend=str(src.get("video_backend", default_backend)),
            )

            if src_type == "egodex":
                ds = EgoDexVideoDataset(data_root_dir=root, **src_kwargs)
            elif src_type == "lerobot":
                ds = LeRobotVideoOnlyDataset(
                    data_root_dir=root,
                    video_subdir=src.get("video_subdir", None),
                    instruction_override=src.get("instruction_override", None),
                    dataset_name=src.get("name", None),
                    **src_kwargs,
                )
            elif src_type == "lerobot_multi":
                from pathlib import Path as _P
                parent = _P(root)
                pattern = str(src.get("pattern", "*"))
                task_dirs = sorted([
                    p for p in parent.glob(pattern)
                    if p.is_dir() and not p.name.startswith(".")
                ])
                if not task_dirs:
                    raise RuntimeError(f"No dirs match {parent}/{pattern}")
                ds = MultiTaskLeRobotVideoOnlyDataset(
                    task_dirs=task_dirs,
                    video_subdir=src.get("video_subdir", None),
                    dataset_name=src.get("name", pattern),
                    **src_kwargs,
                )
            elif src_type == "lerobot_v3_multi":
                # LeRobot v3.0 layout (multi-episode-per-mp4 files), e.g. UnifoLM_WBT_teli.
                from pathlib import Path as _P
                from DiT4DiT.dataloader.lerobot_v3_video_only import (
                    MultiTaskLeRobotV3VideoOnlyDataset,
                )
                parent = _P(root)
                pattern = str(src.get("pattern", "*"))
                task_dirs = sorted([
                    p for p in parent.glob(pattern)
                    if p.is_dir() and not p.name.startswith(".")
                ])
                if not task_dirs:
                    raise RuntimeError(f"No v3 dirs match {parent}/{pattern}")
                ds = MultiTaskLeRobotV3VideoOnlyDataset(
                    task_dirs=task_dirs,
                    video_key=src.get("video_key", None),
                    dataset_name=src.get("name", pattern),
                    **src_kwargs,
                )
            elif src_type == "lerobot_multi_prefix":
                # Match a union of glob patterns under one parent dir.
                # e.g. RoboCOIN with prefixes [G1edu-u3, Galbot_g1, leju, R1_Lite, RMC-AIDA-L].
                from pathlib import Path as _P
                parent = _P(root)
                patterns = src.get("patterns", [])
                if not patterns:
                    raise ValueError("lerobot_multi_prefix source requires 'patterns' list")
                task_dirs = []
                seen: set[str] = set()
                for pat in patterns:
                    for p in sorted(parent.glob(str(pat))):
                        if p.is_dir() and str(p) not in seen:
                            task_dirs.append(p)
                            seen.add(str(p))
                if not task_dirs:
                    raise RuntimeError(f"No dirs under {parent} match any of {patterns}")
                ds = MultiTaskLeRobotVideoOnlyDataset(
                    task_dirs=task_dirs,
                    video_subdir=src.get("video_subdir", None),
                    dataset_name=src.get("name", ",".join(map(str, patterns))),
                    **src_kwargs,
                )
            else:
                raise ValueError(f"Unknown video_mixture source type: {src_type!r}")

            mixture.append((ds, weight))

        def _collate(batch):
            return batch

        dataset = MixtureVideoDataset(mixture)
        return DataLoader(
            dataset,
            batch_size=vla_dataset_cfg.per_device_batch_size,
            collate_fn=_collate,
            num_workers=int(vla_dataset_cfg.get("num_workers", 4)),
            shuffle=True,
        )

    elif dataset_py == "action_mixture":
        # Stage-2 multi-embodiment action + video training.
        # Per-source config extends stage-1's video_mixture schema with:
        #   assembler:   str  (one of gr00t_gr1 / psi_g1 / unifolm / g1edu / humanoid_g1)
        #   embodiment:  str  (EmbodimentTag value, e.g. "gr1_fourier_44")
        #   robot_type_filter: optional str (e.g. "g1" for humanoid_everyday)
        from DiT4DiT.dataloader.action_mixture import (
            ActionMixtureDataset,
            LeRobotActionDataset,
            EMB_IDS,
            collect_task_dirs,
        )

        def _collate(batch):
            return batch

        vla_dataset_cfg = cfg.datasets.vla_data
        shared_kwargs = dict(
            action_chunk_size=int(vla_dataset_cfg.get("action_chunk_size", 16)),
            video_delta_indices=list(vla_dataset_cfg.video_delta_indices),
            action_video_freq_ratio=int(vla_dataset_cfg.get("action_video_freq_ratio", 1)),
            image_size=tuple(vla_dataset_cfg.get("image_size", (224, 224))),
            max_action_dim=int(vla_dataset_cfg.get("max_action_dim", 48)),
            max_state_dim=int(vla_dataset_cfg.get("max_state_dim", 64)),
            rebuild_cache=bool(vla_dataset_cfg.get("rebuild_cache", False)),
        )
        default_backend = str(vla_dataset_cfg.get("video_backend", "auto"))

        sources = vla_dataset_cfg.get("sources", [])
        if not sources:
            raise ValueError("action_mixture requires non-empty cfg.datasets.vla_data.sources")

        mixture = []
        for src in sources:
            src_type = str(src["type"]).lower()
            weight = float(src.get("weight", 1.0))
            root = src["root"]
            assembler = str(src["assembler"])
            embodiment = str(src["embodiment"])
            if embodiment not in EMB_IDS:
                raise ValueError(
                    f"Unknown embodiment tag {embodiment!r}. Known: {list(EMB_IDS)}"
                )
            emb_id = EMB_IDS[embodiment]

            common = dict(
                shared_kwargs,
                assembler=assembler,
                embodiment_id=emb_id,
                video_backend=str(src.get("video_backend", default_backend)),
                robot_type_filter=src.get("robot_type_filter", None),
            )

            if src_type == "lerobot":
                ds = LeRobotActionDataset(
                    data_root_dir=root,
                    video_subdir=src.get("video_subdir", None),
                    dataset_name=src.get("name", None),
                    **common,
                )
            elif src_type == "lerobot_multi":
                from pathlib import Path as _P
                parent = _P(root)
                pattern = str(src.get("pattern", "*"))
                task_dirs = sorted([
                    p for p in parent.glob(pattern)
                    if p.is_dir() and not p.name.startswith(".")
                ])
                if not task_dirs:
                    raise RuntimeError(f"No dirs match {parent}/{pattern}")
                # Create one LeRobotActionDataset per task dir, then wrap them
                # so they share the same embodiment but live as one "source"
                # in the outer ActionMixtureDataset (one weight).
                sub_datasets = []
                for td in task_dirs:
                    try:
                        sub_datasets.append(LeRobotActionDataset(
                            data_root_dir=td,
                            video_subdir=src.get("video_subdir", None),
                            dataset_name=td.name,
                            **common,
                        ))
                    except Exception as exc:  # noqa: BLE001
                        import logging
                        logging.getLogger(__name__).warning(
                            "Skipping task dir %s: %s", td, exc
                        )
                if not sub_datasets:
                    raise RuntimeError(f"No usable sub-datasets under {parent}/{pattern}")
                # Inline the multiple LeRobotActionDataset instances as equal-weight
                # sub-sources so the outer mixture still treats them as one.
                ds = ActionMixtureDataset([(sd, 1.0) for sd in sub_datasets])
            elif src_type == "lerobot_multi_prefix":
                task_dirs = collect_task_dirs(root, src.get("patterns", []))
                if not task_dirs:
                    raise RuntimeError(
                        f"No dirs under {root} match {src.get('patterns')}"
                    )
                sub_datasets = []
                for td in task_dirs:
                    try:
                        sub_datasets.append(LeRobotActionDataset(
                            data_root_dir=td,
                            video_subdir=src.get("video_subdir", None),
                            dataset_name=td.name,
                            **common,
                        ))
                    except Exception as exc:  # noqa: BLE001
                        import logging
                        logging.getLogger(__name__).warning(
                            "Skipping task dir %s: %s", td, exc
                        )
                if not sub_datasets:
                    raise RuntimeError(f"No usable sub-datasets under prefix set")
                ds = ActionMixtureDataset([(sd, 1.0) for sd in sub_datasets])
            elif src_type == "lerobot_v3_multi":
                from pathlib import Path as _P
                parent = _P(root)
                pattern = str(src.get("pattern", "*"))
                task_dirs = sorted([
                    p for p in parent.glob(pattern)
                    if p.is_dir() and not p.name.startswith(".")
                ])
                sub_datasets = []
                for td in task_dirs:
                    try:
                        sub_datasets.append(LeRobotActionDataset(
                            data_root_dir=td,
                            video_key=src.get("video_key"),
                            dataset_name=td.name,
                            **common,
                        ))
                    except Exception as exc:  # noqa: BLE001
                        import logging
                        logging.getLogger(__name__).warning(
                            "Skipping v3 dir %s: %s", td, exc
                        )
                if not sub_datasets:
                    raise RuntimeError(f"No usable v3 sub-datasets under {parent}/{pattern}")
                ds = ActionMixtureDataset([(sd, 1.0) for sd in sub_datasets])
            else:
                raise ValueError(f"Unknown source type for action_mixture: {src_type!r}")

            mixture.append((ds, weight))

        dataset = ActionMixtureDataset(mixture)
        return DataLoader(
            dataset,
            batch_size=vla_dataset_cfg.per_device_batch_size,
            collate_fn=_collate,
            num_workers=int(vla_dataset_cfg.get("num_workers", 4)),
            shuffle=True,
        )

    else:
        raise NotImplementedError(f"Dataset {dataset_py} is not supported yet")
        
