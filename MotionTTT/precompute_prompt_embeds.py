"""Precompute validated Cosmos 2.5 prompt embeddings without loading training.

Single ``--instruction`` invocations retain the legacy v1 ``.pt`` format.
Dataset or instruction-file invocations create a resumable v2 directory with
one tensor shard per exact prompt and write ``manifest.json`` last.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
from pathlib import Path
from typing import Any, Callable

import torch

from DiT4DiT.model.modules.vlm.prompt_cache import (
    CACHE_FORMAT_VERSION,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_SHA256,
    collect_lerobot_prompts,
    prompt_sha256,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-compute validated Cosmos25 prompt embedding caches."
    )
    model_source = parser.add_mutually_exclusive_group(required=True)
    model_source.add_argument(
        "--base_model",
        type=str,
        help=(
            "Cosmos-Predict2.5 model directory. Only tokenizer and the 7B "
            "text_encoder are loaded."
        ),
    )
    model_source.add_argument(
        "--model_path",
        type=str,
        help="Legacy DiT4DiT checkpoint path (loads the full model on CPU).",
    )
    prompt_source = parser.add_mutually_exclusive_group(required=True)
    prompt_source.add_argument("--instruction", type=str)
    prompt_source.add_argument(
        "--dataset_root",
        type=str,
        help="LeRobot collection scanned recursively for meta/tasks.jsonl.",
    )
    prompt_source.add_argument(
        "--instructions_file",
        type=str,
        help="UTF-8 file containing one exact prompt per line.",
    )
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--text_encoder_dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16"],
    )
    parser.add_argument(
        "--revision", type=str, default="diffusers/base/post-trained"
    )
    parser.add_argument("--max_sequence_length", type=int, default=512)
    return parser.parse_args()


def _default_output_path(instruction: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", instruction).strip("_")
    return Path(f"prompt_embeds_{slug or 'prompt'}.pt")


def _collect_prompts(args: argparse.Namespace) -> list[str]:
    if args.instruction is not None:
        return [args.instruction]
    if args.dataset_root is not None:
        return collect_lerobot_prompts(args.dataset_root)

    source = Path(args.instructions_file).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Instructions file not found: {source}")
    # Remove only the line terminator. Other whitespace is part of the prompt.
    prompts = {
        line.removesuffix("\n").removesuffix("\r")
        for line in source.open("r", encoding="utf-8")
    }
    if not prompts:
        raise ValueError(f"Instructions file is empty: {source}")
    return sorted(prompts)


def _validate_device(device: torch.device) -> None:
    if device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device {device.index} does not exist; "
            f"found {torch.cuda.device_count()} device(s)."
        )


def _encode_from_components(
    *,
    tokenizer: Any,
    text_encoder: torch.nn.Module,
    instruction: str,
    device: torch.device,
    dtype: torch.dtype,
    max_sequence_length: int,
) -> torch.Tensor:
    conversations = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": instruction}]},
    ]
    input_ids = tokenizer.apply_chat_template(
        conversations,
        tokenize=True,
        add_generation_prompt=False,
        add_vision_id=False,
        max_length=max_sequence_length,
        truncation=True,
        padding="max_length",
    )
    input_ids_batch = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        hidden_states = text_encoder(
            input_ids_batch, output_hidden_states=True
        ).hidden_states
        normalized = []
        for hidden in hidden_states[1:]:
            hidden = (hidden - hidden.mean(dim=-1, keepdim=True)) / (
                hidden.std(dim=-1, keepdim=True) + 1e-8
            )
            normalized.append(hidden)
        return torch.cat(normalized, dim=-1).to(device=device, dtype=dtype)


def _load_encoder(
    args: argparse.Namespace,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Callable[[str], torch.Tensor], str, str, list[Any]]:
    if args.base_model:
        from transformers import (
            Qwen2_5_VLForConditionalGeneration,
            Qwen2TokenizerFast,
        )

        base_model = Path(args.base_model).expanduser().resolve()
        tokenizer_dir = base_model / "tokenizer"
        text_encoder_dir = base_model / "text_encoder"
        if not tokenizer_dir.is_dir():
            raise FileNotFoundError(f"Tokenizer directory not found: {tokenizer_dir}")
        if not text_encoder_dir.is_dir():
            raise FileNotFoundError(
                f"Text encoder directory not found: {text_encoder_dir}"
            )
        print(f"Loading tokenizer from {tokenizer_dir}")
        tokenizer = Qwen2TokenizerFast.from_pretrained(
            tokenizer_dir, local_files_only=True
        )
        print(f"Loading the 7B text encoder once from {text_encoder_dir}")
        text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            text_encoder_dir,
            dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        text_encoder.eval().to(device=device, dtype=dtype)

        def encode(prompt: str) -> torch.Tensor:
            return _encode_from_components(
                tokenizer=tokenizer,
                text_encoder=text_encoder,
                instruction=prompt,
                device=device,
                dtype=dtype,
                max_sequence_length=args.max_sequence_length,
            )

        return encode, str(base_model), args.revision, [text_encoder, tokenizer]

    from DiT4DiT.model.framework.base_framework import baseframework

    print(f"Loading legacy checkpoint {args.model_path} on CPU")
    model = baseframework.from_pretrained(args.model_path)
    model.eval()
    extractor = model.backbone_interface.extractor
    text_encoder = getattr(extractor, "text_encoder", None)
    if text_encoder is None:
        raise RuntimeError("The checkpoint model has no loaded text_encoder.")
    text_encoder.to(device=device, dtype=dtype)

    def encode(prompt: str) -> torch.Tensor:
        with torch.inference_mode():
            embeds, _ = extractor.encode_prompt(
                prompt=prompt,
                guidance_scale=1.0,
                num_videos_per_prompt=1,
                device=device,
                dtype=dtype,
                max_sequence_length=args.max_sequence_length,
            )
        return embeds

    model_id = str(getattr(extractor, "model_id_or_path", args.model_path))
    revision = str(getattr(extractor, "revision", args.revision))
    return encode, model_id, revision, [model, extractor]


def _validate_embedding(
    prompt_embeds: torch.Tensor, *, max_sequence_length: int
) -> torch.Tensor:
    prompt_embeds = prompt_embeds.detach().to(
        device="cpu", dtype=torch.bfloat16
    ).contiguous()
    if prompt_embeds.ndim != 3 or prompt_embeds.shape[0] != 1:
        raise ValueError(
            "Expected one prompt embedding with shape [1, sequence, hidden], "
            f"got {tuple(prompt_embeds.shape)}"
        )
    if prompt_embeds.shape[1] != max_sequence_length:
        raise ValueError(
            f"Expected sequence length {max_sequence_length}, "
            f"got {prompt_embeds.shape[1]}"
        )
    if not bool(torch.isfinite(prompt_embeds).all().item()):
        raise ValueError("Prompt embedding contains NaN or Inf values")
    return prompt_embeds


def _atomic_torch_save(data: dict, path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(data, temporary_path)
    os.replace(temporary_path, path)


def _atomic_json_save(data: dict, path: Path) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary_path, path)


def _load_valid_shard(
    path: Path,
    *,
    prompt: str,
    max_sequence_length: int,
    model_id_or_path: str,
    revision: str,
) -> torch.Tensor | None:
    if not path.is_file():
        return None
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            return None
        digest = prompt_sha256(prompt)
        if data.get("prompt") != prompt or data.get("prompt_sha256") != digest:
            return None
        if int(data.get("max_sequence_length", -1)) != max_sequence_length:
            return None
        if str(data.get("dtype")) != str(torch.bfloat16):
            return None
        if data.get("model_id_or_path") != model_id_or_path:
            return None
        if data.get("revision") != revision:
            return None
        if data.get("system_prompt_sha256") != SYSTEM_PROMPT_SHA256:
            return None
        embeds = _validate_embedding(
            data["prompt_embeds"], max_sequence_length=max_sequence_length
        )
        if tuple(data.get("shape", ())) != tuple(embeds.shape):
            return None
        return embeds
    except (KeyError, TypeError, ValueError, RuntimeError, OSError):
        return None


def _write_v1(
    output_path: Path,
    *,
    prompt: str,
    prompt_embeds: torch.Tensor,
    model_id_or_path: str,
    revision: str,
    max_sequence_length: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {
        "format_version": 1,
        "prompt": prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "max_sequence_length": max_sequence_length,
        "model_id_or_path": model_id_or_path,
        "revision": revision,
        "dtype": str(prompt_embeds.dtype),
        "shape": list(prompt_embeds.shape),
        "prompt_embeds": prompt_embeds,
    }
    _atomic_torch_save(cache, output_path)
    print(f"Saved legacy single-prompt cache to {output_path}")


def _write_v2(
    output_dir: Path,
    *,
    prompts: list[str],
    encode: Callable[[str], torch.Tensor],
    model_id_or_path: str,
    revision: str,
    max_sequence_length: int,
) -> None:
    shards_dir = output_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}
    for index, prompt in enumerate(prompts, start=1):
        digest = prompt_sha256(prompt)
        relative_path = Path("shards") / f"{digest}.pt"
        shard_path = output_dir / relative_path
        prompt_embeds = _load_valid_shard(
            shard_path,
            prompt=prompt,
            max_sequence_length=max_sequence_length,
            model_id_or_path=model_id_or_path,
            revision=revision,
        )
        if prompt_embeds is None:
            print(f"[{index}/{len(prompts)}] encoding {prompt!r}")
            prompt_embeds = _validate_embedding(
                encode(prompt), max_sequence_length=max_sequence_length
            )
            shard = {
                "format_version": CACHE_FORMAT_VERSION,
                "prompt": prompt,
                "prompt_sha256": digest,
                "max_sequence_length": max_sequence_length,
                "model_id_or_path": model_id_or_path,
                "revision": revision,
                "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
                "dtype": str(prompt_embeds.dtype),
                "shape": list(prompt_embeds.shape),
                "prompt_embeds": prompt_embeds,
            }
            _atomic_torch_save(shard, shard_path)
        else:
            print(f"[{index}/{len(prompts)}] resume: valid shard exists for {prompt!r}")
        entries[digest] = {
            "prompt": prompt,
            "prompt_sha256": digest,
            "file": relative_path.as_posix(),
            "dtype": str(prompt_embeds.dtype),
            "shape": list(prompt_embeds.shape),
        }

    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "model_id_or_path": model_id_or_path,
        "revision": revision,
        "max_sequence_length": max_sequence_length,
        "dtype": str(torch.bfloat16),
        "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
        "prompt_count": len(entries),
        "prompts": entries,
    }
    # The manifest is the completion marker and is deliberately written last.
    _atomic_json_save(manifest, output_dir / "manifest.json")
    print(f"Saved sharded cache manifest with {len(entries)} prompts to {output_dir}")


def main() -> None:
    args = _parse_args()
    if args.max_sequence_length <= 0:
        raise ValueError("--max_sequence_length must be positive")
    prompts = _collect_prompts(args)
    if not prompts:
        raise ValueError("No prompts found")
    print(f"Collected {len(prompts)} unique exact prompt(s)")

    device = torch.device(args.device)
    _validate_device(device)
    dtype = torch.bfloat16
    encode, model_id_or_path, revision, loaded_objects = _load_encoder(
        args, device=device, dtype=dtype
    )

    legacy_v1 = args.instruction is not None and (
        args.output_path is None or Path(args.output_path).suffix == ".pt"
    )
    if legacy_v1:
        output_path = (
            Path(args.output_path)
            if args.output_path is not None
            else _default_output_path(args.instruction)
        )
        prompt_embeds = _validate_embedding(
            encode(args.instruction), max_sequence_length=args.max_sequence_length
        )
        _write_v1(
            output_path,
            prompt=args.instruction,
            prompt_embeds=prompt_embeds,
            model_id_or_path=model_id_or_path,
            revision=revision,
            max_sequence_length=args.max_sequence_length,
        )
    else:
        if args.output_path is None:
            raise ValueError("--output_path is required for a sharded prompt cache")
        output_dir = Path(args.output_path).expanduser().resolve()
        if output_dir.exists() and not output_dir.is_dir():
            raise ValueError(f"Sharded cache output must be a directory: {output_dir}")
        _write_v2(
            output_dir,
            prompts=prompts,
            encode=encode,
            model_id_or_path=model_id_or_path,
            revision=revision,
            max_sequence_length=args.max_sequence_length,
        )

    loaded_objects.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
