"""
Pre-compute prompt embeddings for a Cosmos25-based DiT4DiT model.

Memory-aware: only the frozen official Cosmos25 tokenizer and text encoder are
loaded; the checkpoint's Cosmos transformer, VAE, and action model are never
constructed.  The checkpoint config is checked to ensure that its text encoder
was frozen during training, making the official text-encoder weights equivalent.
The default is CPU because the text encoder in the provided Psi checkpoint is
about 15.4 GiB by itself and does not safely fit on a 16 GiB GPU.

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
import os
from pathlib import Path
import resource
import time

import torch


def main():
    parser = argparse.ArgumentParser(
        description="Pre-compute and save prompt embeddings for DiT4DiT Cosmos25 models"
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        required=True,
        help="Target checkpoint used for config validation and cache provenance.",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        required=True,
        help='Task instruction string, e.g. "pick the bottle and place it in the basket."',
    )
    parser.add_argument(
        "--cosmos_model_path",
        type=Path,
        default=None,
        help="Local Cosmos-Predict2.5-2B snapshot (or set MOTIONWAM_COSMOS_MODEL_PATH).",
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
        default="cpu",
        help="Device for the text_encoder (default: cpu; GPU requires ample free VRAM).",
    )
    parser.add_argument(
        "--text_encoder_dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help=(
            "Text-encoder dtype. bfloat16 matches training and is required by the Psi "
            "offline acceptance smoke; other choices are diagnostic only."
        ),
    )
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=512,
        help="Cosmos prompt token length (default: 512, matching MotionWAM).",
    )
    args = parser.parse_args()

    args.model_path = args.model_path.expanduser().resolve()
    if not args.model_path.is_file():
        raise FileNotFoundError(f"Missing MotionWAM checkpoint: {args.model_path}")

    cosmos_path_value = args.cosmos_model_path or os.environ.get("MOTIONWAM_COSMOS_MODEL_PATH")
    if cosmos_path_value is None:
        raise ValueError(
            "Pass --cosmos_model_path or set MOTIONWAM_COSMOS_MODEL_PATH to the official snapshot"
        )
    cosmos_model_path = Path(cosmos_path_value).expanduser().resolve()
    if not cosmos_model_path.is_dir():
        raise FileNotFoundError(f"Missing Cosmos model directory: {cosmos_model_path}")
    os.environ["MOTIONWAM_COSMOS_MODEL_PATH"] = str(cosmos_model_path)

    config_candidates = (args.model_path.parent / "config.yaml", args.model_path.parents[1] / "config.yaml")
    config_path = next((path for path in config_candidates if path.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(f"No checkpoint config.yaml found for {args.model_path}")
    import yaml

    with config_path.open("r", encoding="utf-8") as handle:
        checkpoint_config = yaml.safe_load(handle)
    frozen_modules = str(checkpoint_config.get("trainer", {}).get("freeze_modules", ""))
    if "backbone_interface.extractor.text_encoder" not in frozen_modules:
        raise RuntimeError(
            "Text-only prompt precompute is valid only for checkpoints trained with the Cosmos "
            f"text encoder frozen; config has freeze_modules={frozen_modules!r}"
        )

    if args.output_path is None:
        safe_name = args.instruction.replace(" ", "_").replace(".", "")[:50]
        args.output_path = f"prompt_embeds_{safe_name}.pt"

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.text_encoder_dtype]
    target_device = torch.device(args.device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {target_device}, but CUDA is unavailable")

    started = time.perf_counter()

    def report_resources(label: str) -> None:
        elapsed = time.perf_counter() - started
        max_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
        message = f"[{label}] elapsed={elapsed:.1f}s max_rss={max_rss_gib:.2f} GiB"
        if target_device.type == "cuda":
            message += (
                f" cuda_allocated={torch.cuda.memory_allocated() / (1024**3):.2f} GiB"
                f" cuda_reserved={torch.cuda.memory_reserved() / (1024**3):.2f} GiB"
                f" cuda_peak={torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB"
            )
        print(message, flush=True)

    print(f"Loading only tokenizer + frozen text encoder from {cosmos_model_path} ...")
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    tokenizer = AutoTokenizer.from_pretrained(
        cosmos_model_path / "tokenizer",
        local_files_only=True,
    )
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cosmos_model_path / "text_encoder",
        torch_dtype=dtype,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    text_encoder.eval()
    report_resources("text-encoder-loaded")

    print(
        f"Moving ONLY text_encoder to {target_device} as {dtype} "
        "(transformer/vae/action_model were not loaded)."
    )
    text_encoder.to(device=target_device, dtype=dtype)

    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
        vram_mb = torch.cuda.memory_allocated(target_device) / 1024 / 1024
        print(f"VRAM after text_encoder.to(cuda): {vram_mb:.1f} MiB")
    report_resources("text-encoder-ready")

    print(f"Computing prompt embeddings for: '{args.instruction}'")
    conversations = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a helpful assistant who will provide prompts to an image generator.",
                }
            ],
        },
        {"role": "user", "content": [{"type": "text", "text": args.instruction}]},
    ]
    input_ids = tokenizer.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=False,
        add_vision_id=False,
        max_length=args.max_sequence_length,
        truncation=True,
        padding="max_length",
    )
    input_ids_batch = torch.LongTensor(input_ids).unsqueeze(0).to(target_device)
    with torch.inference_mode():
        outputs = text_encoder(input_ids_batch, output_hidden_states=True)
        normalized_hidden_states = [
            (hidden_state - hidden_state.mean(dim=-1, keepdim=True))
            / (hidden_state.std(dim=-1, keepdim=True) + 1e-8)
            for hidden_state in outputs.hidden_states[1:]
        ]
        prompt_embeds = torch.cat(normalized_hidden_states, dim=-1).to(
            dtype=dtype, device=target_device
        )

    text_config = getattr(text_encoder.config, "text_config", text_encoder.config)
    expected_shape = (
        1,
        args.max_sequence_length,
        int(text_config.num_hidden_layers) * int(text_config.hidden_size),
    )
    if tuple(prompt_embeds.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected Cosmos prompt embedding shape {tuple(prompt_embeds.shape)}; "
            f"expected {expected_shape}"
        )
    if not torch.isfinite(prompt_embeds).all():
        raise RuntimeError("Prompt embeddings contain NaN or Inf")
    print(f"prompt_embeds shape: {tuple(prompt_embeds.shape)}, dtype: {prompt_embeds.dtype}")
    report_resources("prompt-encoded")

    save_dict = {
        "prompt_embeds": prompt_embeds.detach().cpu(),
        "instruction": args.instruction,
        "max_sequence_length": args.max_sequence_length,
        "model_path": str(args.model_path),
        "cosmos_model_path": str(cosmos_model_path),
    }

    # Release accelerator/working memory before writing the cache.
    del prompt_embeds, outputs, normalized_hidden_states, input_ids_batch, text_encoder, tokenizer
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(save_dict, args.output_path)
    print(f"Saved to {args.output_path}")
    print(f"File size: {Path(args.output_path).stat().st_size / 1024 / 1024:.1f} MB")
    report_resources("saved")


if __name__ == "__main__":
    main()
