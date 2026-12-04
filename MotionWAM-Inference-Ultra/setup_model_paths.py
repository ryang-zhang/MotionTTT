#!/usr/bin/env python3
"""Update exported model config.yaml paths for any target RTX 5080 / 5090 workstation."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rewrite model/config.yaml base_model & prompt_embeds_path for the local machine."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing config.yaml, dataset_statistics.json, and final_model/pytorch_model.pt.",
    )
    parser.add_argument(
        "--cosmos-dir",
        type=Path,
        required=True,
        help="Local path to Cosmos-Predict2.5-2B base weights directory.",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        required=True,
        help="Local path to precomputed prompt_embeds .pt file.",
    )
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    cfg_path = model_dir / "config.yaml"
    cosmos_dir = args.cosmos_dir.expanduser().resolve()
    prompt_file = args.prompt_file.expanduser().resolve()

    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.yaml not found: {cfg_path}")
    if not cosmos_dir.is_dir():
        raise FileNotFoundError(f"Cosmos-Predict2.5-2B directory not found: {cosmos_dir}")
    if not prompt_file.is_file():
        raise FileNotFoundError(f"Prompt embedding file not found: {prompt_file}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["framework"]["cosmos25"]["base_model"] = str(cosmos_dir)
    cfg["framework"]["cosmos25"]["prompt_embeds_path"] = str(prompt_file)
    cfg["framework"]["cosmos25"]["offload_text_encoder_after_load"] = True
    cfg["framework"]["cosmos25"]["offload_vae"] = False
    if "datasets" in cfg and "vla_data" in cfg["datasets"]:
        cfg["datasets"]["vla_data"]["precomputed_latents_path"] = None

    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    ckpt_path = model_dir / "final_model" / "pytorch_model.pt"
    print("Updated:", cfg_path)
    print("  base_model         =", cosmos_dir)
    print("  prompt_embeds_path =", prompt_file)
    print("  offload_vae        = False (live camera VAE enabled)")
    print("Ready to load checkpoint:", ckpt_path)


if __name__ == "__main__":
    main()
