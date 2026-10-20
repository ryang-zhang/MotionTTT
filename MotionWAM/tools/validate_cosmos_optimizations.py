#!/usr/bin/env python3
"""Bounded real-data ZeRO-2 validation; never resumes the production training run."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.distributed as dist
from accelerate.utils import set_seed
from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Existing run's config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True, help="New, isolated validation directory")
    parser.add_argument("--reference", help="Optional baseline directory with rankN.json")
    parser.add_argument("--timing-steps", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.timing_steps <= 10:
        raise ValueError("Validation is limited to 1--10 timed optimizer steps")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("validation_training", root / "DiT4DiT/training/train.py")
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    accelerator = training.accelerator
    rank = accelerator.process_index
    output = Path(args.output).resolve()
    config = OmegaConf.merge(
        OmegaConf.load(root / "DiT4DiT/config/real_robot/dit4dit_g1.yaml"),
        OmegaConf.load(args.config),
    )
    if output == Path(config.output_dir).resolve() or output == Path(args.config).resolve().parent:
        raise ValueError("Validation output must differ from the production run")
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=False)
    accelerator.wait_for_everyone()
    config.run_id = output.name
    config.run_root_dir = str(output.parent)
    config.trainer.pretrained_checkpoint = str(Path(args.checkpoint).resolve())
    config.trainer.is_resume = False
    config.trainer.freeze_modules = "backbone_interface.extractor.vae"
    config.framework.cosmos25.prompt_embedding_cache_path = str(Path(args.cache).resolve())
    config.framework.cosmos25.feature_forward_no_grad = True
    config.framework.cosmos25.feature_early_exit = True
    training.setup_directories(config)
    if accelerator.is_main_process:
        OmegaConf.save(config, output / "config.yaml")
    model = training.build_framework(config)
    data = training.prepare_data(config, accelerator, output)
    optimizer, scheduler = training.setup_optimizer_and_scheduler(model, config)
    trainer = training.VLATrainer(config, model, data, optimizer, scheduler, accelerator)
    trainer.prepare_training()
    trainer._create_data_iterators()
    unwrapped = accelerator.unwrap_model(trainer.model)
    extractor = unwrapped.backbone_interface.extractor
    assert extractor.text_encoder is None and extractor.tokenizer is None
    feature_samples, feature_grad_modes = [], []

    def capture_feature(mod, inputs, result):
        if not feature_samples:
            value = result.hidden_states[-1].detach().flatten()
            stride = max(1, value.numel() // 2048)
            feature_samples.extend(value[::stride][:2048].float().cpu().tolist())

    def capture_grad_mode(mod, inputs):
        if extractor._capture_hidden_enabled:
            feature_grad_modes.append(torch.is_grad_enabled())

    handles = [unwrapped.backbone_interface.register_forward_hook(capture_feature)]
    handles.append(extractor.transformer.transformer_blocks[0].register_forward_pre_hook(capture_grad_mode))
    set_seed(9000 + rank)
    batch = trainer._get_next_batch()
    set_seed(17000 + rank)
    losses = []
    accumulation = int(config.trainer.gradient_accumulation_steps)

    def step():
        started = time.perf_counter()
        for _ in range(accumulation):
            metrics = trainer._train_step(batch)
            assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
            if len(losses) < accumulation:
                losses.append({key: metrics[key] for key in ("action_dit_loss", "future_video_loss", "total_loss")})
            if accelerator.sync_gradients:
                trainer.completed_steps += 1
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.perf_counter() - started, device=accelerator.device)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        return elapsed.item()

    step()  # One warmup optimizer step, excluded from timing.
    torch.cuda.reset_peak_memory_stats()
    times = [step() for _ in range(args.timing_steps)]
    peak = {"allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    assert feature_grad_modes and not any(feature_grad_modes)
    numeric = {}
    if args.reference:
        baseline = json.loads((Path(args.reference) / f"rank{rank}.json").read_text())
        feature_diff = (torch.tensor(feature_samples) - torch.tensor(baseline["feature_sample"])).abs().max().item()
        loss_diff = max(abs(value - baseline["first_microstep_losses"][i][key])
                        for i, row in enumerate(losses) for key, value in row.items())
        assert feature_diff == 0.0 and loss_diff == 0.0, (feature_diff, loss_diff)
        numeric = {"feature_sample_max_abs_difference": feature_diff,
                   "first_losses_max_abs_difference": loss_diff}
    trainer._save_checkpoint()
    checkpoint = output / "checkpoints" / f"steps_{trainer.completed_steps}_pytorch_model.pt"
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    assert not any(".text_encoder." in key for key in state)
    assert "backbone_interface.extractor._prompt_cache_sha256" in state
    extractor.set_prompt_cache_checkpoint_source(checkpoint)
    unwrapped.load_state_dict(state, strict=True)
    report = dict(rank=rank, optimizer_steps=trainer.completed_steps,
                  mean_step_seconds=statistics.mean(times), step_seconds=times,
                  peak_memory=peak, text_encoder_present=False,
                  feature_forward_grad_enabled=any(feature_grad_modes),
                  checkpoint_strict_roundtrip=True, checkpoint_bytes=checkpoint.stat().st_size,
                  numerical_comparison=numeric, first_microstep_losses=losses)
    (output / f"rank{rank}.json").write_text(json.dumps(report, indent=2))
    if accelerator.is_main_process:
        print("VALIDATION_RESULT " + json.dumps(report), flush=True)
    for handle in handles:
        handle.remove()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        training.wandb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
