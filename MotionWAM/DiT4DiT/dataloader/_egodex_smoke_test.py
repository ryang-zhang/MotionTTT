"""
Smoke test for EgoDex video-only stage-1 pretraining path.

Usage (dataset-only, no GPU, no Cosmos checkpoint needed):
    python -m DiT4DiT.dataloader._egodex_smoke_test --dataset-only

Usage (full forward+backward, requires Cosmos2.5 checkpoint):
    python -m DiT4DiT.dataloader._egodex_smoke_test \
        --cosmos-ckpt /path/to/Cosmos-Predict2.5-2B

What it verifies:
  1. EgoDexVideoDataset produces {"image": [9 frames], "lang": str}
  2. build_cosmos_inputs splits 9 frames into (videos=1 cond, future_videos=8 future)
  3. Cosmos25_Video backbone returns a scalar future_video_loss with grad_fn
  4. loss.backward() reaches trainable params (if --cosmos-ckpt given)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def run_dataset_only():
    from DiT4DiT.dataloader.egodex_dataset import EgoDexVideoDataset

    ds = EgoDexVideoDataset(
        data_root_dir="/data/nas_ray/project/rx/dataset/EgoDex_Lerobot",
        video_delta_indices=list(range(17)),
        action_video_freq_ratio=2,
        image_size=(224, 224),
    )
    print(f"len(ds) = {len(ds)}")

    sample = ds[0]
    print(f"keys: {list(sample.keys())}")
    frames = sample["image"]
    print(f"n frames: {len(frames)}, frame[0] shape: {frames[0].shape}, dtype: {frames[0].dtype}")
    print(f"lang: {sample['lang']!r}")
    assert len(frames) == 9, "expected 9 frames (17 raw @ ratio=2)"
    assert frames[0].shape == (224, 224, 3)
    assert frames[0].dtype == np.uint8
    assert isinstance(sample["lang"], str) and len(sample["lang"]) > 0

    # Batch schema check: DiT4DiT.forward expects a list of example dicts (batch).
    batch = [ds[i] for i in [0, 1, 2, 3]]
    assert all(len(b["image"]) == 9 for b in batch)
    print("dataset-only smoke test passed.")


def run_full(cosmos_ckpt: str):
    from omegaconf import OmegaConf

    from DiT4DiT.dataloader.egodex_dataset import EgoDexVideoDataset
    from DiT4DiT.model.modules.vlm import get_backbone_model

    cfg_yaml = f"""
framework:
  cosmos25:
    training: video
    future_num_inference_steps: 2
    future_loss_type: flow_matching
    extract_layer: 17
    base_model: {cosmos_ckpt}
    attn_implementation: flash_attention_2
    vl_hidden_dim: 2048
    flow_matching:
      time_distribution: logit_normal
      high_sigma_ratio: 0.05
      high_sigma_min: 0.98
    conditional_frame_timestep: 0.0001
    trainable: true

datasets:
  vla_data:
    dataset_py: egodex
    data_root_dir: /data/nas_ray/project/rx/dataset/EgoDex_Lerobot
    video_delta_indices: [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]
    action_video_freq_ratio: 2
    image_size: [224, 224]
    per_device_batch_size: 2
"""
    cfg = OmegaConf.create(cfg_yaml)

    ds = EgoDexVideoDataset(
        data_root_dir=cfg.datasets.vla_data.data_root_dir,
        video_delta_indices=list(cfg.datasets.vla_data.video_delta_indices),
        action_video_freq_ratio=int(cfg.datasets.vla_data.action_video_freq_ratio),
        image_size=tuple(cfg.datasets.vla_data.image_size),
    )
    batch = [ds[0], ds[1]]

    print("building backbone...")
    t0 = time.time()
    backbone = get_backbone_model(cfg).cuda()
    print(f"backbone built in {time.time()-t0:.1f}s")

    batch_images = [ex["image"] for ex in batch]
    instructions = [ex["lang"] for ex in batch]

    inputs = backbone.build_cosmos_inputs(images=batch_images, instructions=instructions)
    print(
        f"inputs: videos={tuple(inputs['videos'].shape)}, "
        f"future_videos={tuple(inputs['future_videos'].shape)}, "
        f"H={inputs['height']}, W={inputs['width']}"
    )
    # Expected: videos=(B,1,3,224,224), future_videos=(B,8,3,224,224)
    assert inputs["videos"].shape[1] == 1
    assert inputs["future_videos"].shape[1] == 8

    inputs["videos"] = inputs["videos"].cuda()
    inputs["future_videos"] = inputs["future_videos"].cuda()

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = backbone(**inputs)

    loss = out.future_video_loss
    print(f"future_video_loss = {loss.item():.4f}, grad_fn={loss.grad_fn}")
    assert loss.grad_fn is not None, "future_video_loss has no grad_fn; was backbone frozen?"

    print("backward...")
    loss.backward()
    grad_params = sum(1 for p in backbone.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    total_trainable = sum(1 for p in backbone.parameters() if p.requires_grad)
    print(f"trainable params: {total_trainable}, params with non-zero grad: {grad_params}")
    assert grad_params > 0, "no parameter received a gradient"

    print("full smoke test passed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-only", action="store_true")
    ap.add_argument("--cosmos-ckpt", type=str, default=None)
    args = ap.parse_args()

    if args.dataset_only or args.cosmos_ckpt is None:
        run_dataset_only()
    else:
        run_dataset_only()
        run_full(args.cosmos_ckpt)


if __name__ == "__main__":
    sys.exit(main() or 0)
