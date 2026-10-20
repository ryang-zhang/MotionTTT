"""Smoke test for the converted UnifoLM v2 dataset.

Run from repo root:
    python -m DiT4DiT.dataloader.test_unifolm
"""
from omegaconf import OmegaConf

from DiT4DiT.dataloader.lerobot_datasets import get_vla_dataset
from DiT4DiT.dataloader.test_all_data import _describe


def main():
    data_cfg = OmegaConf.create({
        "data_root_dir": "/data/nas_ray/project/rx/dataset",
        "data_mix": "unifolm_wbt",
        "lerobot_version": "v2.0",
        "video_backend": "torchvision_av",  # AV1 — decord can't read it
        "max_state_dim": 64,
        "max_action_dim": 36,
    })

    print(f"[config] data_root_dir = {data_cfg.data_root_dir}")
    print(f"[config] data_mix     = {data_cfg.data_mix}")
    print(f"[config] video_backend= {data_cfg.video_backend}")

    dataset = get_vla_dataset(data_cfg=data_cfg)
    print(f"[dataset] type = {type(dataset).__name__}")
    print(f"[dataset] len  = {len(dataset)}")

    sub = getattr(dataset, "datasets", None)
    if sub is not None:
        for i, sd in enumerate(sub):
            name = getattr(sd, "dataset_name", None) or type(sd).__name__
            print(f"  [{i:02d}] {name}  len={len(sd)}")

    print("\n[sample 0]")
    sample = dataset[0]
    print(_describe(sample))


if __name__ == "__main__":
    main()
