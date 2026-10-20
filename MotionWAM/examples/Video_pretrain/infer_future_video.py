"""
Inference script: generate future video frames from a video-pretrained DiT4DiT checkpoint.

The video pretrain pipeline uses rectified-flow (flow-matching) supervision on
future VAE latents. At inference we sample x_T ~ N(0, I) for the future latent
slots, then integrate the learned velocity field from t=1 -> t=0 over N Euler
steps, while keeping the conditioning frame latents pinned.

Usage:
  python examples/Video_pretrain/infer_future_video.py \
    --config_yaml DiT4DiT/config/video_pretrain/mixture_video_pretrain.yaml \
    --checkpoint playground/Checkpoints_pretrain/dit4dit_pretrain_v1/final_model/pytorch_model.pt \
    --image path/to/cond_frame.jpg \
    --prompt "A robot picks up the red cup." \
    --num_future_frames 16 \
    --num_inference_steps 8 \
    --output_dir playground/infer_output
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

_workspace_root = Path(__file__).parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from DiT4DiT.model.framework import build_framework


# ----------------------------- utilities -----------------------------


def _load_image_as_chw01(path: str, height: int, width: int) -> torch.Tensor:
    """Load an image, resize to (height, width), return CHW float tensor in [0,1]."""
    img = Image.open(path).convert("RGB").resize((width, height), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.uint8)  # (H, W, 3)
    t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0
    return t


def _save_frames(frames_bthw3: np.ndarray, output_dir: str, prefix: str = "frame") -> List[str]:
    """Save a (T, H, W, 3) uint8 array as individual PNGs. Returns list of paths."""
    os.makedirs(output_dir, exist_ok=True)
    paths: List[str] = []
    for t in range(frames_bthw3.shape[0]):
        p = os.path.join(output_dir, f"{prefix}_{t:03d}.png")
        Image.fromarray(frames_bthw3[t]).save(p)
        paths.append(p)
    return paths


def _save_gif(frames_bthw3: np.ndarray, path: str, fps: int = 8) -> None:
    """Save a (T, H, W, 3) uint8 array as an animated GIF."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pil_frames = [Image.fromarray(frames_bthw3[t]) for t in range(frames_bthw3.shape[0])]
    duration_ms = int(1000 / max(1, fps))
    pil_frames[0].save(
        path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )


# ----------------------------- sampling -----------------------------


@torch.no_grad()
def sample_future_video(
    model,
    *,
    cond_image_chw01: torch.Tensor,   # (3,H,W) in [0,1]
    prompt: str,
    num_future_frames: int,
    num_inference_steps: int = 8,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    generator: Optional[torch.Generator] = None,
) -> np.ndarray:
    """
    Run flow-matching Euler integration over the future latent slots.

    Returns: numpy array (T_future, H, W, 3) in uint8.
    """
    extractor = model.backbone_interface.extractor  # Cosmos25FeatureExtractor
    transformer = extractor.transformer
    transformer_dtype = transformer.dtype

    H = int(cond_image_chw01.shape[-2])
    W = int(cond_image_chw01.shape[-1])
    if H % 16 != 0 or W % 16 != 0:
        raise ValueError(f"H/W must be divisible by 16, got ({H}, {W})")

    # ---- Text embedding ----
    prompt_embeds, _ = extractor.encode_prompt(
        prompt=[prompt],
        guidance_scale=1.0,
        num_videos_per_prompt=1,
        device=device,
        max_sequence_length=extractor.max_sequence_length,
    )

    # ---- Prepare conditioning video (B=1, T=1 frame) in BCTHW ----
    # build_cosmos_inputs would wrap to (B,1,3,H,W); we do it manually here.
    cond_btchw = cond_image_chw01.unsqueeze(0).unsqueeze(0)  # (1,1,3,H,W)
    videos_bcthw = extractor._coerce_videos_to_bcthw(cond_btchw, height=H, width=W)  # (1,3,1,H,W)
    videos_bcthw = videos_bcthw.to(device=device, dtype=extractor.vae.dtype)

    num_frames_in = int(videos_bcthw.shape[2])  # 1
    num_frames_out = num_frames_in + int(num_future_frames)
    # Ensure at least one future latent slot given VAE temporal factor.
    tf = max(1, int(getattr(extractor, "vae_scale_factor_temporal", 1) or 1))
    num_frames_out = max(num_frames_out, 1 + tf)

    # Report the latent slot layout vs. training configuration.
    T_lat_total = (num_frames_out - 1) // tf + 1
    cond_latent_slots = (num_frames_in - 1) // tf + 1
    future_latent_slots = T_lat_total - cond_latent_slots
    # Training-time future latent slots (from config).
    data_cfg = getattr(getattr(model.config, "datasets", None), "vla_data", None)
    train_future = None
    if data_cfg is not None:
        vdi = getattr(data_cfg, "video_delta_indices", None)
        ratio = int(getattr(data_cfg, "action_video_freq_ratio", 1))
        if vdi is not None:
            train_nfo = len(range(0, len(vdi), ratio))
            train_future = (train_nfo - 1) // tf + 1 - 1  # minus cond slot
    print(
        f"🔍 Latent layout: {cond_latent_slots} cond slot(s) + "
        f"{future_latent_slots} future slot(s) | VAE temporal factor: {tf}"
    )
    if train_future is not None and future_latent_slots != train_future:
        print(
            f"⚠️  WARNING: training used {train_future} future latent slot(s), "
            f"but inference is using {future_latent_slots}. "
            f"Set --num_future_frames={train_future * tf} to match training."
        )

    num_channels_latents = int(transformer.config.in_channels) - 1
    latents, cond_latents, cond_mask, cond_indicator = extractor.prepare_latents(
        video=videos_bcthw,
        batch_size=1,
        num_channels_latents=num_channels_latents,
        height=H,
        width=W,
        num_frames_in=num_frames_in,
        num_frames_out=int(num_frames_out),
        dtype=torch.float32,
        device=device,
        generator=generator,
        latents=None,
    )

    cond_mask_t = cond_mask.to(transformer_dtype)
    padding_mask = latents.new_zeros(1, 1, H, W, dtype=transformer_dtype)

    # Pull conditional_frame_timestep from the config (matches training).
    cosmos_cfg = getattr(model.config.framework, "cosmos25", None)
    cond_frame_ts = float(getattr(cosmos_cfg, "conditional_frame_timestep", 0.0001))
    cond_timestep = torch.ones_like(cond_indicator) * cond_frame_ts

    # ---- Flow-matching Euler sampling on future latents only ----
    # x starts as noise in future slots (already the case from prepare_latents).
    # Cond slots will be overridden every step by `cond_latents` via cond_mask.
    x = latents  # (1, C, T_lat, H_lat, W_lat), float32, noise in future slots

    # Uniform schedule t: 1 -> 0 in num_inference_steps steps.
    ts = torch.linspace(1.0, 0.0, steps=num_inference_steps + 1, device=device, dtype=torch.float32)

    cond_count = int(cond_indicator[0, 0, :, 0, 0].sum().item())
    T_lat = int(x.shape[2])
    T_future = T_lat - cond_count

    for i in range(num_inference_steps):
        t_now = ts[i]
        t_next = ts[i + 1]
        dt = (t_next - t_now)  # negative

        # Build timestep tensor per-slot: cond slots -> cond_timestep, future slots -> t_now.
        t_slot = latents.new_zeros(cond_indicator.shape, dtype=torch.float32)
        t_slot[:, :, cond_count:] = t_now
        in_timestep = cond_indicator * cond_timestep + (1 - cond_indicator) * t_slot.to(dtype=transformer_dtype)

        # Pin conditioning slots to GT cond latents; let future slots carry x.
        in_latents = cond_mask_t * cond_latents + (1 - cond_mask_t) * x.to(transformer_dtype)

        with torch.autocast("cuda", dtype=dtype):
            v_pred = transformer(
                hidden_states=in_latents,
                condition_mask=cond_mask_t,
                timestep=in_timestep,
                encoder_hidden_states=prompt_embeds,
                padding_mask=padding_mask,
                return_dict=False,
            )[0]

        # Only advance future slots; cond slots are pinned and will be re-pinned next step.
        v_pred = v_pred.to(dtype=torch.float32)
        x_future = x[:, :, cond_count:]
        v_future = v_pred[:, :, cond_count:]
        # Rectified flow Euler step: x_{t+dt} = x_t + dt * v(x_t, t).
        # Here dt < 0 because we integrate from t=1 -> t=0.
        x_future_next = x_future + dt * v_future

        x = x.clone()
        x[:, :, cond_count:] = x_future_next

    # ---- Decode future latents to pixels ----
    # x holds predicted future latents in the future slots; cond slots contain noise,
    # but we only decode what we need. However the VAE expects contiguous latents,
    # so we feed the full tensor but slice out future frames after decoding.
    full_latents_norm = x.clone()
    # Put the GT cond latents back so VAE decode is consistent at the seam.
    full_latents_norm[:, :, :cond_count] = cond_latents[:, :, :cond_count].to(full_latents_norm.dtype)

    with torch.autocast("cuda", dtype=dtype):
        video_btchw01 = extractor._decode_latents_to_video(full_latents_norm)  # (1,T,3,H,W) in [0,1]

    # Pull out the future frames (skip the cond frame slot).
    video = video_btchw01[0].float().cpu()  # (T,3,H,W)
    # cond_count latent slots correspond to (cond_count-1)*tf + 1 pixel frames.
    pixel_cond_count = (cond_count - 1) * tf + 1 if cond_count > 0 else 0
    future_pixels = video[pixel_cond_count : pixel_cond_count + num_future_frames]  # (T_f,3,H,W)
    # If decoding produced fewer frames than requested, keep what we have.
    if future_pixels.shape[0] == 0:
        future_pixels = video  # fall back to full

    future_np = (future_pixels.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)
    return future_np


# ----------------------------- main -----------------------------


def load_model(config_yaml: str, checkpoint: str, device: torch.device,
               overrides: Optional[List[str]] = None) -> torch.nn.Module:
    cfg = OmegaConf.load(config_yaml)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    # Force video mode so no action_model is built (we only need the backbone).
    OmegaConf.update(cfg, "framework.cosmos25.training", "video", force_add=True)

    print(f"🏗️  Building model...")
    model = build_framework(cfg)

    print(f"📦 Loading checkpoint: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu")
    incompatible = model.load_state_dict(state, strict=False)
    print(f"✅ Loaded. Missing: {len(incompatible.missing_keys)}, Unexpected: {len(incompatible.unexpected_keys)}")
    if incompatible.missing_keys[:3]:
        print(f"   sample missing: {incompatible.missing_keys[:3]}")
    if incompatible.unexpected_keys[:3]:
        print(f"   sample unexpected: {incompatible.unexpected_keys[:3]}")

    model.eval().to(device)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True, help="Path to a single conditioning image")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--num_future_frames", type=int, default=16)
    parser.add_argument("--num_inference_steps", type=int, default=8)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--output_dir", type=str, default="playground/infer_output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gif_fps", type=int, default=8)
    args, extra = parser.parse_known_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=device).manual_seed(args.seed)

    # Any extra `key=value` strings are treated as OmegaConf dotlist overrides.
    overrides = [a.lstrip("-") for a in extra if "=" in a]
    model = load_model(args.config_yaml, args.checkpoint, device, overrides=overrides)

    cond = _load_image_as_chw01(args.image, args.height, args.width)
    print(f"🖼️  Conditioning image: {args.image} -> shape {tuple(cond.shape)}")
    print(f"📝 Prompt: {args.prompt!r}")
    print(f"🎬 Generating {args.num_future_frames} future frames with {args.num_inference_steps} steps...")

    future_np = sample_future_video(
        model,
        cond_image_chw01=cond.to(device),
        prompt=args.prompt,
        num_future_frames=args.num_future_frames,
        num_inference_steps=args.num_inference_steps,
        device=device,
        generator=gen,
    )
    print(f"✅ Generated frames: {future_np.shape}")

    # Save cond frame alongside for reference.
    os.makedirs(args.output_dir, exist_ok=True)
    cond_uint8 = (cond.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    combined = np.concatenate([cond_uint8[None], future_np], axis=0)

    frames_dir = os.path.join(args.output_dir, "frames")
    _save_frames(combined, frames_dir, prefix="out")
    gif_path = os.path.join(args.output_dir, "future.gif")
    _save_gif(combined, gif_path, fps=args.gif_fps)

    print(f"💾 Frames saved to: {frames_dir}")
    print(f"💾 GIF saved to:    {gif_path}")


if __name__ == "__main__":
    main()
