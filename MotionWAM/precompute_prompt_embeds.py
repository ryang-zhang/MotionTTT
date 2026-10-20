"""
Pre-compute prompt embeddings from the text_encoder in a Cosmos25-based DiT4DiT model.

Memory-aware: only the Cosmos25 text_encoder is moved to CUDA. Transformer, VAE,
action head, etc. stay on CPU. This keeps VRAM usage around ~4 GB (bf16 text
encoder) instead of the ~20 GB a full ``.to("cuda")`` would consume.

Usage:
    python precompute_prompt_embeds.py \
        --model_path /path/to/pytorch_model.pt \
        --instruction "pick the bottle and place it in the basket." \
        --output_path prompt_embeds_pick_bottle.pt

The saved .pt can then be passed via --prompt_embeds_path to server_policy_zmq.py
so the server offloads the ~16 GB text_encoder and runs inference on much less VRAM.
"""

import argparse
import gc
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(
        description="Pre-compute and save prompt embeddings for DiT4DiT Cosmos25 models"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model checkpoint (pytorch_model.pt). Sibling config.yaml and "
             "dataset_statistics.json must exist in the same directory.",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        required=True,
        help='Task instruction string, e.g. "pick the bottle and place it in the basket."',
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Output .pt file path. Defaults to prompt_embeds_<sanitized_instruction>.pt",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run the text_encoder on (other modules stay on CPU).",
    )
    parser.add_argument(
        "--text_encoder_dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Dtype for the text_encoder on GPU. bfloat16 by default to match training.",
    )
    args = parser.parse_args()

    if args.output_path is None:
        safe_name = args.instruction.replace(" ", "_").replace(".", "")[:50]
        args.output_path = f"prompt_embeds_{safe_name}.pt"

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.text_encoder_dtype]

    print(f"Loading model from {args.model_path} (everything stays on CPU until explicitly moved) ...")
    from DiT4DiT.model.framework.base_framework import baseframework

    model = baseframework.from_pretrained(args.model_path)
    model.eval()

    # DiT4DiT wraps the Cosmos25 pipeline under backbone_interface.extractor
    extractor = model.backbone_interface.extractor

    text_encoder = extractor.text_encoder
    if text_encoder is None:
        raise RuntimeError(
            "text_encoder was not loaded. Did a previous run already offload it?"
        )

    # Only move the text_encoder to GPU; cast to the training dtype to cut VRAM.
    target_device = torch.device(args.device)
    print(
        f"Moving ONLY text_encoder to {target_device} as {dtype} "
        f"(transformer/vae/action_model remain on CPU)."
    )
    text_encoder.to(device=target_device, dtype=dtype)

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
        vram_mb = torch.cuda.memory_allocated(target_device) / 1024 / 1024
        print(f"VRAM after text_encoder.to(cuda): {vram_mb:.1f} MiB")

    print(f"Computing prompt embeddings for: '{args.instruction}'")
    with torch.no_grad():
        prompt_embeds, _ = extractor.encode_prompt(
            prompt=args.instruction,
            guidance_scale=1.0,
            num_videos_per_prompt=1,
            device=target_device,
            dtype=dtype,
            max_sequence_length=extractor.max_sequence_length,
        )

    print(f"prompt_embeds shape: {tuple(prompt_embeds.shape)}, dtype: {prompt_embeds.dtype}")

    save_dict = {
        "prompt_embeds": prompt_embeds.detach().cpu(),
        "instruction": args.instruction,
        "max_sequence_length": extractor.max_sequence_length,
        "model_path": args.model_path,
    }

    # Release GPU memory before writing the checkpoint.
    del prompt_embeds, text_encoder, extractor, model
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    torch.save(save_dict, args.output_path)
    print(f"Saved to {args.output_path}")
    print(f"File size: {Path(args.output_path).stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
