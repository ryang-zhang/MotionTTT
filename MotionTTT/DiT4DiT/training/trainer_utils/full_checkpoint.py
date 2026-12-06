"""Complete training checkpoints, committed only at optimizer-step boundaries."""
from __future__ import annotations

import json
import hashlib
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf


STATE_FILE = "training_state.json"
FORMAT_VERSION = 1


def resolve_full_checkpoint(output_dir, requested=None):
    """Ignore unfinished writes; never silently fall back to weights-only resume."""
    if requested:
        path = Path(requested).expanduser().resolve()
        if not (path / STATE_FILE).is_file():
            raise FileNotFoundError(f"Not a completed full checkpoint: {path}")
        return path
    directory = Path(output_dir) / "checkpoints" / "full_state"
    candidates = []
    for path in directory.glob("steps_*"):
        match = re.fullmatch(r"steps_(\d+)", path.name)
        if match and (path / STATE_FILE).is_file():
            candidates.append((int(match[1]), path))
    if not candidates:
        raise FileNotFoundError(f"No completed full checkpoint in {directory}")
    return max(candidates)[1]


def capture_rng_state(include_cuda=True):
    state = {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if include_cuda and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


class FullCheckpointMixin:
    """Persist optimizer/RNG state through Accelerate, plus scheduler/data cursor."""

    def _full_checkpoint_interval(self):
        every = int(self.config.trainer.get("full_state_every_n_checkpoints", 0))
        if every < 0:
            raise ValueError("full_state_every_n_checkpoints must be nonnegative")
        return every * int(self.config.trainer.save_interval)

    def _full_checkpoint_due(self):
        interval = self._full_checkpoint_interval()
        return interval > 0 and self.completed_steps > 0 and self.completed_steps % interval == 0

    def _resume_contract(self):
        cfg = getattr(self.config, "_cfg", self.config)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        trainer = dict(resolved["trainer"])
        for name in ("is_resume", "resume_from_checkpoint", "pretrained_checkpoint",
                     "full_state_every_n_checkpoints", "logging_frequency"):
            trainer.pop(name, None)
        index_path = getattr(self.vla_train_dataloader.dataset, "index_path", None)
        return {
            "world_size": self.accelerator.num_processes,
            "batches_per_epoch": len(self.vla_train_dataloader),
            "seed": resolved.get("seed", 42),
            "framework": resolved.get("framework", {}),
            "datasets": resolved.get("datasets", {}),
            "trainer": trainer,
            "sequence_index_sha256": hashlib.sha256(Path(index_path).read_bytes()).hexdigest() if index_path else None,
        }

    def _start_data_epoch(self, epoch):
        self.vla_epoch_count = epoch
        self.vla_batches_in_epoch = 0
        loader = self.vla_train_dataloader
        if callable(getattr(loader, "set_epoch", None)):
            loader.set_epoch(epoch)
        elif callable(getattr(getattr(loader, "sampler", None), "set_epoch", None)):
            loader.sampler.set_epoch(epoch)
        if not hasattr(self, "_data_rng_state"):
            self._data_rng_state = capture_rng_state(include_cuda=False)
        self._data_epoch_rng_state = self._data_rng_state
        generator = getattr(loader, "generator", None)
        self._data_epoch_generator_state = generator.get_state() if generator is not None else None
        training_rng = capture_rng_state(include_cuda=False)
        try:
            restore_rng_state(self._data_rng_state)
            self.vla_iter = iter(loader)
            self._data_rng_state = capture_rng_state(include_cuda=False)
        finally:
            restore_rng_state(training_rng)

    def _next_full_data_batch(self):
        # Keep data augmentation RNG independent of model noise, including when
        # num_workers=0. This also lets cursor replay reproduce prefetched data.
        training_rng = capture_rng_state(include_cuda=False)
        try:
            restore_rng_state(self._data_rng_state)
            return next(self.vla_iter)
        finally:
            self._data_rng_state = capture_rng_state(include_cuda=False)
            restore_rng_state(training_rng)

    def _restore_data_iterator(self):
        """Replay this epoch's consumed batches to reconstruct worker RNG/prefetch.

        Merely skipping sampler indices loses worker augmentation RNG state.
        Replay includes evaluation reads, but never performs model forwards.
        Restore the saved training RNG after replay so it consumes no flow noise.
        """
        state = self._resume_data_state
        current_rng = capture_rng_state(include_cuda=False)
        try:
            self._data_rng_state = state["epoch_rng"]
            generator = getattr(self.vla_train_dataloader, "generator", None)
            if generator is not None and state["epoch_generator"] is not None:
                generator.set_state(state["epoch_generator"])
            self._start_data_epoch(state["epoch"])
            for _ in range(state["batches_consumed"]):
                self._next_full_data_batch()
            self.vla_batches_in_epoch = state["batches_consumed"]
        finally:
            restore_rng_state(current_rng)
        self._resume_data_state = None

    def _save_full_checkpoint(self):
        if not self.accelerator.sync_gradients:
            raise RuntimeError("Full checkpoints require a completed optimizer step")
        root = Path(self.checkpoint_dir) / "full_state"
        final = root / f"steps_{self.completed_steps}"
        if final.exists():
            raise FileExistsError(f"Full checkpoint already exists: {final}")
        # A unique staging directory allows retrying after a previous interrupted
        # write without overwriting either partial or committed checkpoints.
        stamp = [time.time_ns() if self.accelerator.is_main_process else None]
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(stamp, src=0)
        staging = root / f".steps_{self.completed_steps}.{stamp[0]}.incomplete"
        if self.accelerator.is_main_process:
            staging.mkdir(parents=True, exist_ok=False)
        self.accelerator.wait_for_everyone()
        # Every rank must enter: DeepSpeed saves distributed optimizer shards.
        self.accelerator.save_state(str(staging))
        generator = getattr(self.vla_train_dataloader, "generator", None)
        data_state = {
            "epoch": self.vla_epoch_count,
            "batches_consumed": self.vla_batches_in_epoch,
            "epoch_rng": self._data_epoch_rng_state,
            "epoch_generator": self._data_epoch_generator_state,
            "generator": generator.get_state() if generator is not None else None,
        }
        torch.save(data_state, staging / f"data_state_rank_{self.accelerator.process_index}.pt")
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            metadata = {
                "format_version": FORMAT_VERSION,
                "completed_steps": self.completed_steps,
                "optimizer_step_boundary": True,
                "contract": self._resume_contract(),
            }
            (staging / STATE_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
            os.rename(staging, final)
            self.accelerator.print(f"✅ Full training state saved at {final}")
        self.accelerator.wait_for_everyone()

    def _restore_full_checkpoint(self):
        path = self._resume_full_checkpoint
        metadata = json.loads((path / STATE_FILE).read_text())
        if metadata.get("format_version") != FORMAT_VERSION or not metadata.get("optimizer_step_boundary"):
            raise ValueError(f"Unsupported full checkpoint metadata: {path}")
        if metadata["contract"] != self._resume_contract():
            raise ValueError("Full resume requires the same GPU count, dataset, batch, accumulation and training configuration")
        data_state = torch.load(
            path / f"data_state_rank_{self.accelerator.process_index}.pt",
            map_location="cpu", weights_only=False,
        )
        if not 0 <= data_state["batches_consumed"] <= len(self.vla_train_dataloader):
            raise ValueError("Invalid data cursor in full checkpoint")
        self.accelerator.load_state(str(path))
        generator = getattr(self.vla_train_dataloader, "generator", None)
        if generator is not None and data_state["generator"] is not None:
            generator.set_state(data_state["generator"])
        self.completed_steps = int(metadata["completed_steps"])
        self._resume_data_state = data_state
        self.accelerator.print(f"✅ Full resume from {path}, completed steps={self.completed_steps}")
