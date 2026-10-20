"""
Verify the two newly-added UnifoLM v3 tasks load correctly with the right
embodiment_id (g1_unifolm -> EmbodimentTag.G1_UNIFOLM_36 -> id 6).

We build a *minimal* mixture containing only these two new sub-datasets so
that the LeRobotMixtureDataset.__getitem__ path -- which is the one that
actually injects ``embodiment_id`` and the rest of the training schema --
gets exercised, regardless of dataset weighting in `all_data`.

Run from repo root:
    python -m DiT4DiT.dataloader.test_new_unifolm
"""

from pathlib import Path

from omegaconf import OmegaConf

from DiT4DiT.dataloader.lerobot_datasets import (
    get_vla_dataset,
    make_LeRobotSingleDataset,
)
from DiT4DiT.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset
from DiT4DiT.dataloader.gr00t_lerobot.embodiment_tags import (
    EMBODIMENT_TAG_MAPPING,
    EmbodimentTag,
)


NEW_TASKS = (
    "UnifoLM_WBT_teli_v2/G1_WBT_Brainco_Pick_Up_Medicine",
    "UnifoLM_WBT_teli_v2/G1_WBT_Inspire_Pick_Up_Drinks",
)
ROBOT_TYPE = "g1_unifolm"
EXPECTED_EMB_ID = EMBODIMENT_TAG_MAPPING[EmbodimentTag.G1_UNIFOLM_36.value]


CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "config/action_pretrain/mixture_action_posttrain.yaml"
)


def main():
    cfg = OmegaConf.load(CONFIG_PATH)
    data_cfg = cfg.datasets.vla_data
    # We rely on yaml's `video_backend_per_robot_type` to route g1_unifolm
    # (AV1-encoded) through torchvision_av while keeping decord for everyone
    # else. Print both so any future regression in routing is visible.
    print(f"[config] data_root_dir          = {data_cfg.data_root_dir}")
    print(f"[config] video_backend (global) = {data_cfg.get('video_backend', 'decord')}")
    print(f"[config] per-robot-type override= {dict(data_cfg.get('video_backend_per_robot_type', {}) or {})}")
    print(f"[expected] embodiment_id for {ROBOT_TYPE} = {EXPECTED_EMB_ID}\n")

    data_root = Path(data_cfg.data_root_dir)
    sub_datasets = []
    for task in NEW_TASKS:
        sd = make_LeRobotSingleDataset(
            data_root,
            task,
            ROBOT_TYPE,
            delete_pause_frame=False,
            data_cfg=data_cfg,
        )
        sub_datasets.append((sd, 1.0))
        print(f"[built]   {task}  len={len(sd)}  tag={sd.tag}")

    mixture = LeRobotMixtureDataset(
        sub_datasets,
        mode="train",
        balance_dataset_weights=False,
        balance_trajectory_weights=False,
        seed=42,
        data_cfg=data_cfg,
    )
    print(f"[mixture] len={len(mixture)}  sub-datasets={len(mixture.datasets)}\n")

    # Sample several items; record which sub_dataset each came from and its
    # embodiment_id. Two new tasks both map to g1_unifolm -> id=6, so every
    # sample should hit EXPECTED_EMB_ID.
    fail = False
    n_samples = 8
    seen_per_task = {0: 0, 1: 0}  # mixture has only the two new ones
    for i in range(n_samples):
        sample = mixture[i]
        emb = sample.get("embodiment_id")
        ok = emb == EXPECTED_EMB_ID
        tag = "[OK  ]" if ok else "[FAIL]"
        keys = sorted(sample.keys())
        print(f"{tag} sample {i}: embodiment_id={emb}  "
              f"action.shape={getattr(sample.get('action'), 'shape', None)}  "
              f"n_frames={len(sample.get('image', []))}  "
              f"lang={sample.get('lang')!r}")
        print(f"        keys={keys}")
        if not ok:
            fail = True

    if fail:
        raise SystemExit(1)
    print("\nAll samples from new UnifoLM tasks have correct embodiment_id.")


if __name__ == "__main__":
    main()
