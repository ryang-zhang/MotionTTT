# Copyright 2025 DiT4DiT team. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Jinhui YE / HKUST University] in [2025].
# Modified by [Teli Ma/ HKUST GZ] in [2025]. 
# Modification: [modify more efficient distributed training and from pre-training mode to training mode].


# Standard Library
import argparse
import json
import os
from functools import partial
from pathlib import Path
from typing import Tuple
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time
import re

# Third-Party Libraries
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint as activation_checkpoint
import contextlib
import math
import wandb
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None
import yaml
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from DiT4DiT.training.trainer_utils.trainer_tools import normalize_dotlist_args
from DiT4DiT.model.framework import build_framework
from DiT4DiT.training.trainer_utils.trainer_tools import TrainerUtils
from DiT4DiT.training.trainer_utils.trainer_tools import build_param_lr_groups
from DiT4DiT.training.trainer_utils.trainer_tools import build_warmup_stable_decay_scheduler
from DiT4DiT.training.trainer_utils.config_tracker import wrap_config, AccessTrackedConfig
from DiT4DiT.training.trainer_utils.full_checkpoint import FullCheckpointMixin, resolve_full_checkpoint
# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# Initialize Overwatch =>> Wraps `logging.Logger`
from accelerate.logging import get_logger

logger = get_logger(__name__)


def build_accelerator(cfg) -> Accelerator:
    """Build Accelerator from the YAML trainer configuration.

    The DeepSpeed JSON is treated as a runtime template. Values that are also
    exposed in the experiment YAML are overwritten here so the YAML remains
    the single source of truth.
    """
    deepspeed_config_path = os.environ.get(
        "DIT4DIT_DEEPSPEED_CONFIG",
        "DiT4DiT/config/deepseeds/ds_config.yaml",
    )
    with open(deepspeed_config_path, "r", encoding="utf-8") as config_file:
        deepspeed_config = json.load(config_file)

    gradient_accumulation_steps = int(
        cfg.trainer.gradient_accumulation_steps
    )
    if gradient_accumulation_steps <= 0:
        raise ValueError(
            "trainer.gradient_accumulation_steps must be positive, got "
            f"{gradient_accumulation_steps}"
        )
    deepspeed_config["gradient_accumulation_steps"] = (
        gradient_accumulation_steps
    )

    gradient_clipping = cfg.trainer.get("gradient_clipping", None)
    if gradient_clipping is not None:
        deepspeed_config["gradient_clipping"] = float(gradient_clipping)

    deepspeed_plugin = DeepSpeedPlugin(hf_ds_config=deepspeed_config)
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        deepspeed_plugin=deepspeed_plugin,
    )
    if int(cfg.trainer.get("full_state_every_n_checkpoints", 0)) > 0 or cfg.trainer.get("resume_from_checkpoint"):
        # Rebuild exactly the same permutation from (seed, epoch) after resume.
        accelerator.dataloader_config.use_seedable_sampler = True
        accelerator.dataloader_config.data_seed = int(cfg.get("seed", 42))
    accelerator.print(accelerator.state)
    return accelerator


def load_fast_tokenizer():
    fast_tokenizer = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
    return fast_tokenizer


def setup_directories(cfg) -> Path:
    """create output directory and save config"""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        # create output directory and checkpoint directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

        # # save config
        # OmegaConf.save(cfg, output_dir / "config.yaml")
        # with open(output_dir / "config.yaml", "r") as f_yaml, open(output_dir / "config.json", "w") as f_json:
        #     yaml_cfg = yaml.safe_load(f_yaml)
        #     json.dump(yaml_cfg, f_json, indent=2)

    return output_dir


def build_model(cfg) -> torch.nn.Module:
    """build model framework"""
    logger.info(f"Loading Base VLM `{cfg.framework.qwenvl.base_vlm}` from ID/Path")
    model = build_framework(cfg)

    return model


# here changes need to 📦 encapsulate Dataloader
from DiT4DiT.dataloader import build_dataloader


def prepare_data(cfg, accelerator, output_dir) -> Tuple[DataLoader, DataLoader]:
    """prepare training data"""
    # VLA data loader
    dataset_py = cfg.datasets.vla_data.dataset_py
    data_mix = cfg.datasets.vla_data.get("data_mix", None)
    if data_mix is not None:
        logger.info(f"Creating VLA Dataset `{dataset_py}` with Mixture `{data_mix}`")
    else:
        logger.info(f"Creating VLA Dataset `{dataset_py}` (no mixture)")
    # Access in main process so this key is tracked and persisted by AccessTrackedConfig.
    action_video_freq_ratio = cfg.datasets.vla_data.get("action_video_freq_ratio", 1)
    logger.info(f"Using action_video_freq_ratio={action_video_freq_ratio}")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    dist.barrier()

    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """set optimizer and scheduler"""
    # initialize optimizer
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer_name = str(cfg.trainer.optimizer.get("name", "AdamW")).lower()
    optimizer_classes = {
        "adamw": torch.optim.AdamW,
    }
    if optimizer_name not in optimizer_classes:
        raise ValueError(
            f"Unsupported trainer.optimizer.name: {optimizer_name!r}. "
            f"Supported optimizers: {sorted(optimizer_classes)}"
        )
    optimizer = optimizer_classes[optimizer_name](
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    # print optimizer group info
    if dist.is_initialized() and dist.get_rank() == 0:
        for i, group in enumerate(optimizer.param_groups):
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    # initialize learning rate scheduler
    scheduler_type = str(cfg.trainer.lr_scheduler_type).lower()
    if scheduler_type in {"wsd", "warmup_stable_decay"}:
        scheduler_kwargs = cfg.trainer.get("scheduler_specific_kwargs", {})
        num_warmup_steps = int(cfg.trainer.num_warmup_steps)
        num_stable_steps = int(scheduler_kwargs.get("num_stable_steps", 0))
        num_decay_steps = int(scheduler_kwargs.get("num_decay_steps", 0))
        configured_steps = (
            num_warmup_steps + num_stable_steps + num_decay_steps
        )
        if configured_steps != int(cfg.trainer.max_train_steps):
            raise ValueError(
                "WSD phase lengths must sum to trainer.max_train_steps: "
                f"{num_warmup_steps} + {num_stable_steps} + {num_decay_steps} "
                f"!= {cfg.trainer.max_train_steps}"
            )
        lr_scheduler = build_warmup_stable_decay_scheduler(
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_stable_steps=num_stable_steps,
            num_decay_steps=num_decay_steps,
            min_lr_ratio=float(scheduler_kwargs.get("min_lr_ratio", 0.0)),
        )
    else:
        lr_scheduler = get_scheduler(
            name=cfg.trainer.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=cfg.trainer.num_warmup_steps,
            num_training_steps=cfg.trainer.max_train_steps,
            scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
        )

    return optimizer, lr_scheduler


class VLATrainer(FullCheckpointMixin, TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        # training status tracking
        self.completed_steps = 0
        self.vla_epoch_count = 0
        self.vla_batches_in_epoch = 0
        self._resume_full_checkpoint = None
        self._resume_data_state = None
        self.total_batch_size = self._calculate_total_batch_size()
    
    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        # load pretrained weights
        self._init_checkpointing()

        # The generic trainer flag is not consumed by Accelerate/DeepSpeed;
        # enable checkpointed Cosmos activations explicitly before prepare().
        self._enable_cosmos_gradient_checkpointing()

        # Validate the offline prompt cache and remove the frozen 7B encoder
        # before Accelerator/DeepSpeed moves the model to GPU.
        self._activate_prompt_embedding_cache()

        # 根据  resume 调整 lr_scheduler
        if self._resume_full_checkpoint is None:
            self._adjust_lr_scheduler_for_resume()

        # Re-apply the Stage-1 allowlist after loading the checkpoint. This is
        # idempotent and keeps resume/pretrained paths on the same contract.
        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        trainable_modules = self.config.trainer.get("trainable_modules", "")
        self.model = self.configure_trainable_parameters(
            self.model,
            freeze_modules=freeze_modules,
            trainable_modules=trainable_modules,
        )

        # Guard: if everything is frozen, Deepspeed ZeRO optimizer init will crash with an opaque
        # `torch.cat(): expected a non-empty list of Tensors`.
        # any_trainable = any(p.requires_grad for p in self.model.parameters())
        # if not any_trainable:
        #     # Show a few top-level module names to help locate what got frozen.
        #     top_modules = list(dict(self.model.named_children()).keys())
        #     raise RuntimeError(
        #         "No trainable parameters found after freezing. "
        #         "Please check `trainer.freeze_modules` and any backbone wrappers that set requires_grad_(False).\n"
        #         f"- trainer.freeze_modules: {freeze_modules!r}\n"
        #         f"- top-level modules: {top_modules}\n"
        #         "Fix: ensure at least the action head stays trainable (e.g., do not freeze `action_model`)."
        #     )

        # # IMPORTANT: the optimizer was built before we freeze modules (see main()).
        # # Deepspeed ZeRO assumes optimizer param groups contain trainable params; if a group becomes empty after
        # # filtering `requires_grad`, it may crash during flattening.
        # if self.optimizer is not None and hasattr(self.optimizer, "param_groups"):
        #     for group in self.optimizer.param_groups:
        #         group["params"] = [p for p in group.get("params", []) if getattr(p, "requires_grad", False)]
        #     # drop empty groups
        #     self.optimizer.param_groups = [g for g in self.optimizer.param_groups if len(g.get("params", [])) > 0]
        #     total_opt_params = sum(len(g.get("params", [])) for g in self.optimizer.param_groups)
        #     if total_opt_params == 0:
        #         raise RuntimeError(
        #             "Optimizer has 0 trainable parameters after freezing/pruning. "
        #             "This will crash Deepspeed ZeRO.\n"
        #             f"- trainer.freeze_modules: {freeze_modules!r}\n"
        #             "Fix: ensure your action head parameters are included in the optimizer param_groups."
        #         )

        # Print parameter statistics after freezing
        if not dist.is_initialized() or dist.get_rank() == 0:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            frozen_params = total_params - trainable_params
            logger.info("=" * 80)
            logger.info("📊 Model Parameter Statistics (after freezing):")
            logger.info(f"  Total parameters:      {total_params:,} ({total_params / 10**6:.3f}M)")
            logger.info(f"  Trainable parameters:  {trainable_params:,} ({trainable_params / 10**6:.3f}M)")
            logger.info(f"  Frozen parameters:     {frozen_params:,} ({frozen_params / 10**6:.3f}M)")
            logger.info(f"  Trainable ratio:       {trainable_params / total_params * 100:.2f}%")
            logger.info("=" * 80)

        #  print model trainable parameters:
        self.print_trainable_parameters(self.model)

        # initialize distributed training components
        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,  # must be the first param
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )

        self._init_wandb()
        # The scheduler is stepped explicitly by this trainer, so it is not one
        # of Accelerator's prepared schedulers. Save it as a registered object.
        if self._full_checkpoint_interval() or self._resume_full_checkpoint is not None:
            self.accelerator.register_for_checkpointing(self.lr_scheduler)
        if self._resume_full_checkpoint is not None:
            self._restore_full_checkpoint()

    def _enable_cosmos_gradient_checkpointing(self) -> None:
        """Enable checkpointed activations for Cosmos, leaving TTT untouched."""

        trainer_cfg = getattr(self.config, "trainer", None)
        enabled = bool(trainer_cfg.get("enable_gradient_checkpointing", False)) if trainer_cfg else False
        if not enabled:
            return

        extractor = getattr(getattr(self.model, "backbone_interface", None), "extractor", None)
        transformer = getattr(extractor, "transformer", None)
        if transformer is None:
            raise RuntimeError(
                "trainer.enable_gradient_checkpointing=true, but the Cosmos "
                "transformer was not found at model.backbone_interface.extractor.transformer"
            )

        enable = getattr(transformer, "enable_gradient_checkpointing", None)
        if callable(enable):
            enable()
        else:
            # Compatibility fallback for older diffusers ModelMixin versions.
            checkpoint_func = partial(activation_checkpoint, use_reentrant=False)
            for module in transformer.modules():
                if hasattr(module, "gradient_checkpointing"):
                    module._gradient_checkpointing_func = checkpoint_func
                    module.gradient_checkpointing = True

        active = bool(getattr(transformer, "is_gradient_checkpointing", False))
        if not active:
            active = any(
                bool(getattr(module, "gradient_checkpointing", False))
                for module in transformer.modules()
            )
        logger.info(
            "Cosmos gradient checkpointing enabled=%s (transformer=%s)",
            active,
            type(transformer).__name__,
        )


    def _adjust_lr_scheduler_for_resume(self):
        """根据已完成的步数调整学习率调度器状态"""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            
            # 方法1: 直接模拟已完成的步数（适用于大多数调度器）
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            
            # 或者方法2: 对于某些调度器，可以直接设置最后步数
            # if hasattr(self.lr_scheduler, '_step_count'):
            #     self.lr_scheduler._step_count = self.completed_steps
            
            logger.info(f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}")

    def _calculate_total_batch_size(self):
        """calculate global batch size"""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """initialize Weights & Biases and TensorBoard"""
        self.tb_writer = None
        if self.accelerator.is_main_process:
            wandb.init(
                name=self.config.run_id,
                dir=os.path.join(self.config.output_dir, "wandb"),
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                group="vla-train",
            )
            enable_tb = bool(getattr(self.config.trainer, "enable_tensorboard", True))
            if enable_tb and SummaryWriter is not None:
                tb_dir = os.path.join(self.config.output_dir, "tb_logs")
                os.makedirs(tb_dir, exist_ok=True)
                self.tb_writer = SummaryWriter(log_dir=tb_dir)
                logger.info(f"TensorBoard logging enabled: {tb_dir}")

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # 获取预训练检查点和是否恢复训练的标志
        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        full_resume = self.config.trainer.get("resume_from_checkpoint")
        if full_resume or (is_resume and self._full_checkpoint_interval()):
            self._resume_full_checkpoint = resolve_full_checkpoint(self.config.output_dir, full_resume)
            return
        self.resume_from_checkpoint = pretrained_checkpoint
        if is_resume:
            # 恢复训练状态
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}")
                return None
            else:
                logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
                self.completed_steps = 0

        # 加载预训练权重
        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            checkpoint_load_mode = str(self.config.trainer.get("checkpoint_load_mode", "flexible"))
            self.model = self.load_pretrained_backbones(
                self.model,
                pretrained_checkpoint,
                reload_modules=reload_modules,
                checkpoint_load_mode=checkpoint_load_mode,
            )
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0
    

    def _activate_prompt_embedding_cache(self) -> None:
        cosmos_cfg = getattr(
            getattr(self.config, "framework", None),
            "cosmos25",
            None,
        )
        if cosmos_cfg is None:
            return

        cache_path = cosmos_cfg.get("prompt_embeds_path", None)
        if cache_path in (None, "", "null"):
            logger.info("No Cosmos prompt embedding cache configured")
            return

        expected_prompt = cosmos_cfg.get("expected_prompt", None)
        prompt_cache_lru_size = int(cosmos_cfg.get("prompt_cache_lru_size", 4))
        offload_text_encoder = bool(
            cosmos_cfg.get("offload_text_encoder_after_load", True)
        )

        required_prompts = None
        data_cfg = self.config.datasets.vla_data
        collection_rel = data_cfg.get("dataset_collection_rel", None)
        if collection_rel not in (None, "", "null"):
            from DiT4DiT.model.modules.vlm.prompt_cache import (
                collect_lerobot_prompts,
            )

            collection_dir = Path(str(data_cfg.data_root_dir)) / str(collection_rel)
            required_prompts = collect_lerobot_prompts(collection_dir)
            logger.info(
                "Validated %s unique exact prompts from %s",
                len(required_prompts),
                collection_dir,
            )

        extractor = self.model.backbone_interface.extractor
        text_encoder = getattr(extractor, "text_encoder", None)
        if offload_text_encoder and text_encoder is not None:
            text_parameter_ids = {
                id(parameter) for parameter in text_encoder.parameters()
            }
            optimizer_parameter_ids = {
                id(parameter)
                for group in self.optimizer.param_groups
                for parameter in group.get("params", [])
            }
            overlap = text_parameter_ids.intersection(optimizer_parameter_ids)
            if overlap:
                raise RuntimeError(
                    "Cannot offload text_encoder: optimizer still references "
                    f"{len(overlap)} text-encoder parameters"
                )

        self.model.load_cached_prompt_embeds(
            str(cache_path),
            expected_prompt=expected_prompt,
            required_prompts=required_prompts,
            prompt_cache_lru_size=prompt_cache_lru_size,
        )
        if offload_text_encoder:
            self.model.offload_text_encoder()
            if hasattr(extractor, "text_encoder") or hasattr(extractor, "tokenizer"):
                raise RuntimeError("Failed to remove Cosmos text encoder/tokenizer")

        cached = getattr(extractor, "_cached_prompt_embeds", None)
        store = getattr(extractor, "_prompt_cache_store", None)
        logger.info(
            "Cosmos prompt cache active: path=%s prompt=%r shape=%s prompts=%s "
            "CPU_LRU=%s offload_text_encoder=%s projected_GPU_LRU=%s/%s "
            "future_video_loss=%s early_exit_layer=%s",
            str(cache_path),
            expected_prompt,
            tuple(cached.shape) if cached is not None else None,
            len(store) if store is not None else 1,
            store.lru_size if store is not None else None,
            offload_text_encoder,
            bool(getattr(extractor, "cache_projected_prompt_embeds", False)),
            getattr(extractor, "projected_prompt_cache_size", None),
            bool(getattr(self.model.backbone_interface, "compute_future_video_loss", True)),
            (
                getattr(extractor, "extract_layer", None)
                if bool(getattr(extractor, "early_exit_after_extract", False))
                else None
            ),
        )

    def _load_checkpoint(self, checkpoint_path):
        """load checkpoint"""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """save current training state"""

        if self.accelerator.is_main_process:

            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
            # save model state
            state_dict = self.accelerator.get_state_dict(self.model)
            torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")

            # save training metadata
            summary_data = {
                "steps": self.completed_steps,
            }
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")
            # ✅ Save accessed configuration only
            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                # self.config.save_accessed_config(
                #     output_dir / "config.json", 
                #     use_original_values=False
                # )
                self.config.save_accessed_config(
                    output_dir / "config.yaml", 
                    use_original_values=False 
                )
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

        if self._full_checkpoint_due():
            self._save_full_checkpoint()

    def _iter_ttt_layers(self):
        """Yield (block_idx, TTTLayer) pairs from the unwrapped model if present."""
        unwrapped = self.accelerator.unwrap_model(self.model)
        action_model = getattr(unwrapped, "action_model", None)
        dit = getattr(action_model, "model", None)
        blocks = getattr(dit, "transformer_blocks", None)
        if blocks is None:
            return
        for idx, block in enumerate(blocks):
            ttt = getattr(block, "ttt", None)
            if ttt is not None:
                yield idx, ttt

    def _set_ttt_diagnostics_capture(self, enabled: bool, *, clear: bool = False) -> None:
        for _, ttt in self._iter_ttt_layers():
            ttt._capture_diagnostics = bool(enabled)
            if clear:
                ttt._last_diagnostics = None

    def _collect_ttt_metrics(self) -> dict[str, float]:
        """Collect lightweight per-layer and summary TTT health metrics on rank 0."""
        ttt_layers = list(self._iter_ttt_layers())
        if not ttt_layers:
            return {}
        out: dict[str, float] = {}
        gates, lrs = [], []
        overshoots, ratios, drifts_w1, drifts_w2, q_over_ks = [], [], [], [], []
        with torch.no_grad():
            for idx, ttt in ttt_layers:
                g_abs = float(ttt.gate.detach().float().tanh().abs().mean().item())
                lr_val = float(ttt.inner_lr.detach().float().item())
                gates.append(g_abs)
                lrs.append(lr_val)
                out[f"ttt/L{idx}_gate_abs_mean"] = g_abs
                out[f"ttt/L{idx}_inner_lr"] = lr_val

                diag = getattr(ttt, "_last_diagnostics", None)
                if isinstance(diag, dict):
                    if "t0_inner_loss_before" in diag and "t0_inner_loss_after" in diag:
                        lb = float(diag["t0_inner_loss_before"])
                        la = float(diag["t0_inner_loss_after"])
                        out[f"ttt/L{idx}_t0_loss_before"] = lb
                        out[f"ttt/L{idx}_t0_loss_after"] = la
                        overshoots.append(1 if la > lb else 0)
                        ratios.append(la / max(lb, 1e-12))
                    if "drift_w1" in diag:
                        dw1 = float(diag["drift_w1"])
                        out[f"ttt/L{idx}_drift_w1"] = dw1
                        drifts_w1.append(dw1)
                    if "drift_w2" in diag:
                        dw2 = float(diag["drift_w2"])
                        out[f"ttt/L{idx}_drift_w2"] = dw2
                        drifts_w2.append(dw2)
                    if "t0_q_over_k" in diag:
                        qk = float(diag["t0_q_over_k"])
                        out[f"ttt/L{idx}_q_over_k"] = qk
                        q_over_ks.append(qk)
                if hasattr(ttt, "_last_diagnostics"):
                    ttt._last_diagnostics = None

        out["ttt/gate_abs_mean"] = float(sum(gates) / len(gates))
        out["ttt/gate_abs_min"] = float(min(gates))
        out["ttt/gate_abs_max"] = float(max(gates))
        out["ttt/inner_lr_mean"] = float(sum(lrs) / len(lrs))
        out["ttt/inner_lr_min"] = float(min(lrs))
        out["ttt/inner_lr_max"] = float(max(lrs))
        if overshoots:
            out["ttt/t0_overshoot_layers"] = float(sum(overshoots))
            out["ttt/max_t0_loss_ratio"] = float(max(ratios))
        if drifts_w1:
            out["ttt/max_drift_w1"] = float(max(drifts_w1))
        if drifts_w2:
            out["ttt/max_drift_w2"] = float(max(drifts_w2))
        if q_over_ks:
            out["ttt/q_over_k_mean"] = float(sum(q_over_ks) / len(q_over_ks))
            out["ttt/q_over_k_max"] = float(max(q_over_ks))
        return out

    def _log_metrics(self, metrics, *, force=False):
        """record training metrics"""
        if force or self.completed_steps % self.config.trainer.logging_frequency == 0:
            # Per-rank RSS printed to stdout (shows up in each rank's log with prefix)
            self._log_rss_per_rank()

            if dist.get_rank() == 0:
                # add learning rate for each param group
                for group, lr in zip(self.optimizer.param_groups, self.lr_scheduler.get_last_lr()):
                    metrics[f"learning_rate/{group['name']}"] = lr

                # add epoch info
                metrics.setdefault("epoch", round(self.completed_steps * self.config.trainer.gradient_accumulation_steps / len(self.vla_train_dataloader), 2))

                # memory footprint of rank 0 (wandb)
                rank0_rss_gb = self._get_rss_gb()
                if rank0_rss_gb is not None:
                    metrics["mem/rank0_rss_gb"] = rank0_rss_gb

                # lightweight TTT health diagnostics (decoupled cadence to avoid rank-0 eager spikes)
                ttt_diag_freq = max(1, int(getattr(self.config.trainer, "ttt_diagnostics_frequency", 100) or 100))
                if force or self.completed_steps % ttt_diag_freq == 0:
                    ttt_metrics = self._collect_ttt_metrics()
                    if ttt_metrics:
                        metrics.update(ttt_metrics)

                # record to W&B + TensorBoard
                wandb.log(metrics, step=self.completed_steps)
                if getattr(self, "tb_writer", None) is not None:
                    for k, v in metrics.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                            self.tb_writer.add_scalar(k, float(v), self.completed_steps)
                    self.tb_writer.flush()
                # Keep stdout readable by omitting verbose per-layer ttt/L* keys
                console_metrics = {
                    k: v for k, v in metrics.items() if not k.startswith("ttt/L")
                }
                logger.info(f"[Exp: {self.config.run_id}] Step {self.completed_steps}, Loss: {console_metrics})")
                if (
                    metrics.get("ttt/t0_overshoot_layers", 0.0) > 0.0
                    or metrics.get("ttt/max_drift_w1", 0.0) > 1.0
                ):
                    logger.warning(
                        "[TTT HEALTH ALERT] step=%s overshoot_layers=%s max_t0_loss_ratio=%.3f max_drift_w1=%.3f",
                        self.completed_steps,
                        int(metrics.get("ttt/t0_overshoot_layers", 0)),
                        metrics.get("ttt/max_t0_loss_ratio", 0.0),
                        metrics.get("ttt/max_drift_w1", 0.0),
                    )

    @staticmethod
    def _get_rss_gb() -> float | None:
        """Return current-process RSS in GB, or None if unavailable."""
        try:
            import psutil
            return psutil.Process().memory_info().rss / (1024 ** 3)
        except Exception:
            try:
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            return int(line.split()[1]) / (1024 ** 2)
            except Exception:
                return None
        return None

    def _log_rss_per_rank(self) -> None:
        """Print this rank's RSS; surfaces gradual memory growth before OOM."""
        rss_gb = self._get_rss_gb()
        if rss_gb is None:
            return
        rank = dist.get_rank() if dist.is_initialized() else 0
        print(
            f"[step {self.completed_steps}] rank={rank} rss={rss_gb:.2f} GB",
            flush=True,
        )

    def _create_data_iterators(self):
        """create data iterators"""
        if self._resume_data_state is not None:
            self._restore_data_iterator()
        elif self._full_checkpoint_interval():
            self._start_data_epoch(0)
        else:
            self.vla_iter = iter(self.vla_train_dataloader)
        # self.vlm_iter = iter(self.vlm_train_dataloader)

    def _get_next_batch(self):
        """get next batch (automatically handle data loop)"""
        try:
            if hasattr(self, "_data_rng_state"):
                batch_vla = self._next_full_data_batch()
            else:
                batch_vla = next(self.vla_iter)
        except StopIteration:
            if self._full_checkpoint_interval():
                self._start_data_epoch(self.vla_epoch_count + 1)
                batch_vla = self._next_full_data_batch()
                self.vla_batches_in_epoch += 1
                return batch_vla
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )
            self.vla_batches_in_epoch = 0
            batch_vla = next(self.vla_iter)

        self.vla_batches_in_epoch = getattr(self, "vla_batches_in_epoch", 0) + 1
        return batch_vla

    def train(self):
        """execute training loop"""
        # print training config
        self._log_training_config()

        # prepare data iterators
        self._create_data_iterators()

        eval_interval_unit = str(self.config.trainer.get("eval_interval_unit", "step")).lower()
        if eval_interval_unit not in {"step", "epoch"}:
            raise ValueError(f"Unsupported eval_interval_unit: {eval_interval_unit}")
        eval_interval = int(self.config.trainer.eval_interval)
        if eval_interval <= 0:
            raise ValueError("eval_interval must be positive")
        epoch_based_eval = eval_interval_unit == "epoch"
        if epoch_based_eval:
            batches_per_epoch = len(self.vla_train_dataloader)
            if batches_per_epoch <= 0:
                raise ValueError("Epoch-based evaluation requires a nonempty training loader")
            # Full-state resume restores both the epoch and its data cursor.
            # Mark epochs already consumed before scheduling the next eval.
            last_reported_epoch = self.vla_epoch_count + int(
                self.vla_batches_in_epoch >= batches_per_epoch
            )

        # create progress bar
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps, initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        # main training loop
        while self.completed_steps < self.config.trainer.max_train_steps:
            # get data batch
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            # execute training step
            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            # update progress
            did_step = bool(self.accelerator.sync_gradients)
            if did_step:
                progress_bar.update(1)
                self.completed_steps += 1
            
            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                        {
                            "data_times": f"{t_end_data - t_start_data:.3f}",
                            "model_times": f"{t_end_model - t_start_model:.3f}",
                        }
                    )

            # Only eval/log/save on real optimizer steps (end of accumulation window)
            if did_step:
                # evaluate model (skip action eval in video-only mode)
                # After accelerator.prepare, self.model may be wrapped (DDP/DeepSpeed);
                # `video_fm_only` lives on the underlying module.
                unwrapped = self.accelerator.unwrap_model(self.model)
                video_fm_only = getattr(unwrapped, "video_fm_only", False)
                final_eval = bool(self.config.trainer.get("eval_at_end", False)) and (
                    self.completed_steps == self.config.trainer.max_train_steps
                )
                if epoch_based_eval:
                    completed_epochs = self.vla_epoch_count + int(
                        self.vla_batches_in_epoch >= batches_per_epoch
                    )
                    epoch_due = completed_epochs // eval_interval > last_reported_epoch // eval_interval
                    if epoch_due:
                        last_reported_epoch = completed_epochs
                    epoch_position = self.vla_epoch_count + min(
                        self.vla_batches_in_epoch, batches_per_epoch
                    ) / batches_per_epoch
                    eval_due = epoch_due
                else:
                    eval_due = self.completed_steps % eval_interval == 0
                did_eval = (not video_fm_only) and (
                    eval_due or final_eval
                )
                # Capture the data cursor before eval consumes its own batch.
                if epoch_based_eval and (eval_due or final_eval):
                    step_metrics["epoch"] = round(epoch_position, 3)
                if did_eval:
                    step_metrics = self.eval_action_model(step_metrics)

                # record metrics
                step_metrics["data_time"] = t_end_data - t_start_data
                step_metrics["model_time"] = t_end_model - t_start_model
                # Evaluation is comparatively expensive and its MSE must never
                # be dropped just because this step misses the logging cadence.
                if not epoch_based_eval or eval_due or final_eval:
                    self._log_metrics(step_metrics, force=did_eval or epoch_based_eval)

                # save checkpoint
                if self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                    self._save_checkpoint()

            # check termination condition
            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        # training end processing
        self._finalize_training()

        # execute evaluation step

    def eval_action_model(self, step_metrics: dict = None) -> dict:
        """Consume the next training-loader batch for evaluation only.

        Sequence batches are evaluated in decision order so each trajectory's
        TTT state is carried along K.  The state is local to this call and is
        discarded afterwards, so every evaluation batch starts from W0.
        Report masked MSE over all decisions and the last two real decisions'
        action chunks; both metrics are weighted by valid elements across ranks.
        """
        if step_metrics is None:
            step_metrics = {}

        examples = self._get_next_batch()
        is_sequence_batch = isinstance(examples, dict) and "flat_examples" in examples
        if is_sequence_batch:
            flat_examples = examples["flat_examples"]
            batch_size = int(examples["batch_size"])
            sequence_length = int(examples["sequence_length"])
        else:
            flat_examples = examples
            batch_size = len(flat_examples)
            sequence_length = 1

        eval_model = self.accelerator.unwrap_model(self.model)
        was_training = eval_model.training
        fork_devices = (
            [torch.cuda.current_device()]
            if self.accelerator.device.type == "cuda"
            else []
        )

        is_ode_eval = bool(getattr(getattr(eval_model, "action_model", None), "is_ode_head", False))
        eval_anchor_indices = (
            examples.get("anchor_indices") if is_sequence_batch and isinstance(examples, dict) else None
        )
        eval_model.eval()
        try:
            # Restore the training RNG after rollout noise sampling.
            with torch.random.fork_rng(devices=fork_devices):
                if is_sequence_batch:
                    predictions = []
                    ttt_states = None
                    for decision_index in range(sequence_length):
                        decision_examples = [
                            flat_examples[batch_index * sequence_length + decision_index]
                            for batch_index in range(batch_size)
                        ]
                        predict_extra = {}
                        if is_ode_eval and decision_index > 0:
                            # Use seamless chaining from the previous chunk rather than GT prev_action.
                            decision_examples = [
                                {k: v for k, v in ex.items() if k != "prev_action"}
                                for ex in decision_examples
                            ]
                            if eval_anchor_indices is not None:
                                anc_t = torch.as_tensor(eval_anchor_indices, dtype=torch.long)
                                strides = (anc_t[:, decision_index] - anc_t[:, decision_index - 1]).clamp_min(1)
                                predict_extra["prev_executed_steps"] = strides
                        output_dict, ttt_states = eval_model.predict_action(
                            examples=decision_examples,
                            ttt_states=ttt_states,
                            return_ttt_states=True,
                            **predict_extra,
                        )
                        predictions.append(output_dict["normalized_actions"])
                    normalized_actions = np.stack(predictions, axis=1)
                    target_shape = (batch_size, sequence_length)
                else:
                    output_dict = eval_model.predict_action(examples=flat_examples)
                    normalized_actions = output_dict["normalized_actions"]
                    target_shape = (batch_size,)
        finally:
            eval_model.train(was_training)

        actions = np.asarray([example["action"] for example in flat_examples])
        action_mask = np.asarray(
            [example["action_mask"] for example in flat_examples], dtype=bool
        )
        actions = actions.reshape(*target_shape, *actions.shape[1:])
        action_mask = action_mask.reshape(*target_shape, *action_mask.shape[1:])

        prediction_horizon = normalized_actions.shape[-2]
        prediction_dim = normalized_actions.shape[-1]
        actions = actions[..., -prediction_horizon:, :prediction_dim]
        action_mask = action_mask[..., -prediction_horizon:, :prediction_dim]
        safe_actions = np.where(action_mask, actions, 0.0)
        safe_predictions = np.where(action_mask, normalized_actions, 0.0)
        squared_error = np.square(safe_predictions - safe_actions, dtype=np.float64)
        squared_error_sum = float(squared_error.sum())
        valid_action_count = float(action_mask.sum())
        if is_sequence_batch:
            valid = np.asarray([ex.get("sequence_valid", True) for ex in flat_examples], dtype=bool).reshape(batch_size, sequence_length)
            # Count real decisions backwards; padding never occupies a tail slot.
            selected = valid & (np.cumsum(valid[:, ::-1], axis=1)[:, ::-1] <= 2)
            last_step_mask = action_mask & selected[..., None, None]
            last_step_error = np.where(last_step_mask, squared_error, 0.0)
        else:
            last_step_error, last_step_mask = squared_error, action_mask

        totals = torch.tensor(
            [
                squared_error_sum,
                valid_action_count,
                float(last_step_error.sum()),
                float(last_step_mask.sum()),
            ],
            dtype=torch.float64,
            device=self.accelerator.device,
        )
        totals = self.accelerator.reduce(totals, reduction="sum")
        step_metrics["mse_score"] = (
            (totals[0] / totals[1]).item()
            if totals[1].item() > 0
            else float("nan")
        )
        step_metrics["mse_last_two_anchors"] = (
            (totals[2] / totals[3]).item()
            if totals[3].item() > 0
            else float("nan")
        )
        if is_ode_eval and is_sequence_batch and sequence_length > 1 and prediction_horizon > 1:
            valid_seq = np.asarray(
                [ex.get("sequence_valid", True) for ex in flat_examples], dtype=bool
            ).reshape(batch_size, sequence_length)
            boundary_diffs = []
            inner_diffs = []
            anc_np = (
                eval_anchor_indices.detach().cpu().numpy().astype(np.int64, copy=False)
                if isinstance(eval_anchor_indices, torch.Tensor)
                else (
                    np.asarray(eval_anchor_indices, dtype=np.int64)
                    if eval_anchor_indices is not None
                    else None
                )
            )
            for b_i in range(batch_size):
                for k_i in range(1, sequence_length):
                    if not (valid_seq[b_i, k_i - 1] and valid_seq[b_i, k_i]):
                        continue
                    s_idx = prediction_horizon - 1
                    if anc_np is not None:
                        s_idx = int(np.clip(anc_np[b_i, k_i] - anc_np[b_i, k_i - 1] - 1, 0, prediction_horizon - 1))
                    dm = action_mask[b_i, k_i, 0]
                    if not dm.any():
                        continue
                    b_jump = float(np.linalg.norm(
                        normalized_actions[b_i, k_i, 0, dm] - normalized_actions[b_i, k_i - 1, s_idx, dm]
                    ))
                    chunk_valid = normalized_actions[b_i, k_i][:, dm]
                    in_step = np.linalg.norm(np.diff(chunk_valid, axis=0), axis=-1)
                    if in_step.size > 0:
                        boundary_diffs.append(b_jump)
                        inner_diffs.append(float(in_step.mean()))
            ode_totals = torch.tensor(
                [float(sum(boundary_diffs)), float(sum(inner_diffs)), float(len(boundary_diffs))],
                dtype=torch.float64,
                device=self.accelerator.device,
            )
            ode_totals = self.accelerator.reduce(ode_totals, reduction="sum")
            if ode_totals[2].item() > 0 and ode_totals[1].item() > 1e-12:
                step_metrics["ode_boundary_jump_ratio"] = float(
                    (ode_totals[0] / ode_totals[1]).item()
                )
        return step_metrics

    def _log_training_config(self):
        """record training config"""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.config.trainer.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")
            logger.info(f"  len(vla_train_dataloader) = {len(self.vla_train_dataloader)}")
            logger.info(f"  len(vla_train_dataloader.dataset) = {len(self.vla_train_dataloader.dataset)}")

    def _train_step(self, batch_vla, batch_vlm=None):
        """execute single training step"""
        with self.accelerator.accumulate(self.model):
            # VLA task forward propagation
            # NOTE: In some DeepSpeed/Accelerate configurations, autograd can be globally disabled in engine.forward().
            # We force-enable grad here to ensure `loss.grad_fn` exists in training.

            ttt_diag_freq = max(1, int(getattr(self.config.trainer, "ttt_diagnostics_frequency", 100) or 100))
            capture_ttt = bool(getattr(self.accelerator, "is_main_process", False)) and (
                (self.completed_steps + 1) % ttt_diag_freq == 0
            )
            use_ds = getattr(self.accelerator.state, "deepspeed_plugin", None) is not None
            autocast_ctx = (
                contextlib.nullcontext()
                if use_ds
                else torch.autocast("cuda", dtype=torch.bfloat16)
            )
            with torch.enable_grad():
                with autocast_ctx:
                    if capture_ttt:
                        self._set_ttt_diagnostics_capture(True, clear=True)
                    try:
                        output_dict = self.model.forward(batch_vla)
                    finally:
                        if capture_ttt:
                            self._set_ttt_diagnostics_capture(False)

                    action_loss = output_dict.get("action_loss", None)
                    body_action_loss = output_dict.get("body_action_loss", None)
                    head_action_loss = output_dict.get("head_action_loss", None)
                    valid_action_count = output_dict.get("valid_action_count", None)
                    body_valid_count = output_dict.get("body_valid_count", None)
                    head_valid_count = output_dict.get("head_valid_count", None)
                    future_video_loss = output_dict.get("future_video_loss", None)

                    # Validate at least one loss exists
                    if action_loss is None and future_video_loss is None:
                        raise KeyError(
                            "Model output must contain either `action_loss` or `future_video_loss` for training."
                        )
                    if action_loss is not None and not torch.is_tensor(action_loss):
                        raise TypeError(
                            f"`action_loss` must be a torch.Tensor, got {type(action_loss)}. "
                            "This usually means model.forward returned a Python float or did `.item()`."
                        )
                    if future_video_loss is not None and not torch.is_tensor(future_video_loss):
                        raise TypeError(
                            f"`future_video_loss` must be a torch.Tensor, got {type(future_video_loss)}."
                        )

                    # Compute total loss based on training mode:
                    #   video:  total = future_video_loss * scale
                    #   action: total = action_loss
                    #   joint:  total = action_loss + future_video_loss * scale
                    future_video_loss_scaled = None
                    # video_loss_scale = 1.0
                    if future_video_loss is not None:
                        try:
                            loss_scale_cfg = getattr(self.config.trainer, "loss_scale", None)
                            target_scale = float(getattr(loss_scale_cfg, "future_video", 1.0))
                            warmup_steps = int(getattr(loss_scale_cfg, "future_video_warmup_steps", 0))
                            start_scale = float(getattr(loss_scale_cfg, "future_video_start", 1.0))
                        except Exception:
                            target_scale = 1.0
                            warmup_steps = 0
                            start_scale = 1.0
                        if warmup_steps > 0:
                            progress = min(1.0, float(self.completed_steps) / float(warmup_steps))
                            video_loss_scale = start_scale + (target_scale - start_scale) * progress
                        else:
                            video_loss_scale = target_scale
                        if video_loss_scale != 0.0:
                            future_video_loss_scaled = future_video_loss * video_loss_scale

                    if action_loss is not None and future_video_loss_scaled is not None:
                        # joint: action + video auxiliary
                        total_loss = action_loss + future_video_loss_scaled
                    elif action_loss is not None:
                        # action only
                        total_loss = action_loss
                    elif future_video_loss_scaled is not None:
                        # video only
                        total_loss = future_video_loss_scaled
                    else:
                        raise ValueError(
                            "`loss_scale.future_video` is 0.0 but no `action_loss` is available. "
                            "Video-only training needs a non-zero future video loss scale."
                        )

                    # VLA backward propagation (keep inside enable_grad scope)
                    self.accelerator.backward(total_loss)

            # Only step optimizer / scheduler when gradients are synchronized (i.e., end of accumulation window).
            grad_norm = None
            if self.accelerator.sync_gradients:
                # gradient clipping
                if self.config.trainer.gradient_clipping is not None:
                    clipped_norm = self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.config.trainer.gradient_clipping
                    )
                    if clipped_norm is not None:
                        grad_norm = (
                            float(clipped_norm.item())
                            if torch.is_tensor(clipped_norm)
                            else float(clipped_norm)
                        )

                # optimizer step
                self.optimizer.step()
                if grad_norm is None:
                    ds_wrapper = getattr(self.accelerator, "deepspeed_engine_wrapped", None)
                    for grad_source in (ds_wrapper, self.model):
                        if grad_source is not None and hasattr(grad_source, "get_global_grad_norm"):
                            try:
                                ds_grad_norm = grad_source.get_global_grad_norm()
                                if ds_grad_norm is not None:
                                    grad_norm = (
                                        float(ds_grad_norm.item())
                                        if torch.is_tensor(ds_grad_norm)
                                        else float(ds_grad_norm)
                                    )
                                    break
                            except Exception:
                                pass
                self.lr_scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

        step_metrics = {}
        if grad_norm is not None:
            step_metrics["grad_norm"] = grad_norm
        if action_loss is not None:
            step_metrics["action_dit_loss"] = action_loss.item()
        if body_action_loss is not None:
            step_metrics["body_action_loss"] = body_action_loss.item()
        if head_action_loss is not None:
            step_metrics["head_action_loss"] = head_action_loss.item()
        if valid_action_count is not None:
            step_metrics["valid_action_count"] = valid_action_count.item()
        if body_valid_count is not None:
            step_metrics["body_valid_count"] = body_valid_count.item()
        if head_valid_count is not None:
            step_metrics["head_valid_count"] = head_valid_count.item()
        for ode_key in (
            "ode_path_loss",
            "ode_init_loss",
            "ode_div_loss",
            "ode_vel_rms",
            "ode_vel_max",
            "ode_step0_mse",
            "ode_step_end_mse",
        ):
            ode_val = output_dict.get(ode_key, None)
            if ode_val is not None:
                step_metrics[ode_key] = ode_val.item() if torch.is_tensor(ode_val) else float(ode_val)
        if future_video_loss is not None:
            # raw auxiliary loss
            step_metrics["future_video_loss"] = future_video_loss.item() if torch.is_tensor(future_video_loss) else float(future_video_loss)
        if future_video_loss_scaled is not None:
            step_metrics["future_video_loss_scaled"] = (
                future_video_loss_scaled.item()
                if torch.is_tensor(future_video_loss_scaled)
                else float(future_video_loss_scaled)
            )
            step_metrics["future_video_loss_scale"] = video_loss_scale
        # total loss (for quick monitoring only)
        step_metrics["total_loss"] = total_loss.item() if torch.is_tensor(total_loss) else float(total_loss)
        return step_metrics

    def _finalize_training(self):
        """training end processing"""
        # save final model
        if self.accelerator.is_main_process:
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self.accelerator.get_state_dict(self.model)
            torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")


        # close W&B and TensorBoard
        if self.accelerator.is_main_process:
            if getattr(self, "tb_writer", None) is not None:
                self.tb_writer.flush()
                self.tb_writer.close()
            wandb.finish()

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    #  Wrap config to enable access tracking
    cfg = wrap_config(cfg)

    # Enable TF32 Tensor Cores on Ampere+ GPUs for FP32 matmuls (e.g. Action DiT / TTT).
    allow_tf32 = bool(cfg.trainer.get("allow_tf32", True))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        if allow_tf32:
            torch.set_float32_matmul_precision("high")

    # Runtime accumulation and clipping follow trainer values from the YAML.
    accelerator = build_accelerator(cfg)
    logger.info("VLA Training :: Warming Up")
    logger.info("✅ Configuration wrapped for access tracking")

    # create output directory and save config
    output_dir = setup_directories(cfg=cfg)
    # build model
    vla = build_framework(cfg)
    freeze_modules = cfg.trainer.get("freeze_modules", "")
    trainable_modules = cfg.trainer.get("trainable_modules", "")
    vla = TrainerUtils.configure_trainable_parameters(
        vla,
        freeze_modules=freeze_modules,
        trainable_modules=trainable_modules,
    )
    # prepare data
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)

    # set optimizer and scheduler
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    # create trainer
    # Run VLA Training
    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    # execute training preparation
    trainer.prepare_training()
    # execute training
    trainer.train()

    # And... we're done!
    logger.info("... and that's all, folks!")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, default="xxx.yaml", help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    # Load YAML config & Convert CLI overrides to dotlist config
    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)  # Normalize CLI args to dotlist format
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    main(cfg)
