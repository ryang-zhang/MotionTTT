#!/usr/bin/env python3
"""Cache the selected SIMPLE prompts using the checkpoint's exact frozen encoder."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--task-indices", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--reuse-if-valid", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model_path, checkpoint = Path(args.model_path).resolve(), Path(args.checkpoint).resolve()
    allowed = set(json.loads(args.task_indices))
    records = [json.loads(line) for line in Path(args.tasks).read_text().splitlines()]
    prompts = sorted({row["task"] for row in records if row["task_index"] in allowed})
    if not prompts:
        raise ValueError("No prompts selected")
    output = Path(args.output).resolve()
    stat = checkpoint.stat()
    identity = {"path": str(checkpoint), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if args.reuse_if_valid and output.exists():
        cached = torch.load(output, map_location="cpu", mmap=True, weights_only=True)
        if (cached.get("format_version") != 1 or cached.get("prompts") != prompts
                or cached.get("model_path") != str(model_path)
                or cached.get("max_sequence_length") != 512
                or cached.get("text_encoder_cast_policy") != "parameters_and_buffers_bfloat16"):
            raise ValueError("Existing cache does not match the selected prompts/model/BF16 policy")
        if cached.get("source_checkpoint") != identity:
            state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
            fingerprint = state.get("backbone_interface.extractor._prompt_cache_sha256")
            digest = hashlib.sha256()
            with output.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if fingerprint is None or bytes(fingerprint.tolist()) != digest.digest():
                raise ValueError("Existing cache does not match the source checkpoint; select another --output")
        print(f"Reusing verified prompt cache: {output}", flush=True)
        return
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2TokenizerFast
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path / "text_encoder", torch_dtype=torch.bfloat16,
        local_files_only=True, attn_implementation="sdpa",
    )
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    prefix = "backbone_interface.extractor.text_encoder."
    text_state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if not text_state:
        raise ValueError("Cached checkpoint: reuse its run's prompt_cache.pt instead of rebuilding the encoder")
    model.load_state_dict(text_state, strict=True, assign=True)
    # DeepSpeed calls module.bfloat16(), including nonpersistent RoPE buffers.
    # Casting only checkpoint parameters leaves inv_freq in fp32 and changes features.
    model.requires_grad_(False).eval().to(device=args.device, dtype=torch.bfloat16)
    tokenizer = Qwen2TokenizerFast.from_pretrained(model_path / "tokenizer", local_files_only=True)
    path = Path(__file__).resolve().parents[1] / "DiT4DiT/model/modules/vlm/Cosmos25.py"
    spec = importlib.util.spec_from_file_location("cache_cosmos", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    extractor = module.Cosmos25FeatureExtractor.__new__(module.Cosmos25FeatureExtractor)
    torch.nn.Module.__init__(extractor)
    extractor.text_encoder, extractor.tokenizer = model, tokenizer
    started = time.monotonic()
    embeddings = []
    for start in range(0, len(prompts), args.batch_size):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(args.device).startswith("cuda")):
            value = extractor._get_prompt_embeds(
                prompts[start:start + args.batch_size], device=torch.device(args.device),
                dtype=torch.bfloat16, max_sequence_length=512,
            )
        embeddings.append(value.cpu())
        print(f"Cached {min(start + args.batch_size, len(prompts))}/{len(prompts)} prompts", flush=True)
    tensor = torch.cat(embeddings)
    payload = {
        "format_version": 1, "prompts": prompts, "embeddings": tensor,
        "text_encoder_cast_policy": "parameters_and_buffers_bfloat16",
        "max_sequence_length": 512, "model_path": str(model_path),
        "source_checkpoint": identity,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.pt")
    torch.save(payload, temporary)
    temporary.replace(output)
    report = {key: value for key, value in payload.items() if key != "embeddings"}
    report.update(shape=list(tensor.shape), dtype=str(tensor.dtype), bytes=tensor.numel() * tensor.element_size(), seconds=time.monotonic() - started)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "prompts"}), flush=True)


if __name__ == "__main__":
    main()
