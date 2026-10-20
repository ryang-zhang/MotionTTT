#!/usr/bin/env python3
"""Expand a Psi G1 36D/64D checkpoint to G1 dex3+head 38D/68D."""

from __future__ import annotations

import argparse
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch


EXPANSIONS = {
    "action_model.state_encoder.layer1.weight": ((2560, 64), (2560, 68)),
    "action_model.action_encoder.layer1.weight": ((768, 36), (768, 38)),
    "action_model.action_decoder.layer2.weight": ((36, 2560), (38, 2560)),
    "action_model.action_decoder.layer2.bias": ((36,), (38,)),
}


def _load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _expand_tensor(source: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    target = source.new_zeros(target_shape)
    source_slices = tuple(slice(0, size) for size in source.shape)
    target[source_slices].copy_(source)
    return target


def expand_checkpoint(source_path: Path, output_path: Path) -> None:
    source_path = source_path.expanduser().resolve(strict=True)
    output_path = output_path.expanduser().resolve(strict=False)
    if source_path == output_path:
        raise ValueError("Refusing to overwrite the source checkpoint")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")

    checkpoint = _load_checkpoint(source_path)
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Expected a state-dict mapping, got {type(checkpoint)!r}")

    expanded = checkpoint.copy()
    if hasattr(checkpoint, "_metadata"):
        expanded._metadata = checkpoint._metadata

    for key, (expected_shape, target_shape) in EXPANSIONS.items():
        if key not in checkpoint:
            raise KeyError(f"Checkpoint is missing required tensor: {key}")
        tensor = checkpoint[key]
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Unexpected shape for {key}: {tuple(tensor.shape)}; expected {expected_shape}"
            )
        expanded[key] = _expand_tensor(tensor, target_shape)
        print(f"expanded {key}: {expected_shape} -> {target_shape} (new values are zero)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(expanded, temporary_path)
        os.replace(temporary_path, output_path)
        os.chmod(output_path, source_path.stat().st_mode & 0o777)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    size_gib = output_path.stat().st_size / (1024**3)
    print(f"saved expanded checkpoint: {output_path} ({size_gib:.2f} GiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="36D/64D source checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="new 38D/68D checkpoint")
    args = parser.parse_args()
    expand_checkpoint(args.input, args.output)


if __name__ == "__main__":
    main()
