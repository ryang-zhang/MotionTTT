# Copyright 2025 DiT4DiT team. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Teli Ma/ HKUST GZ] in [2025]. 

"""
Cosmos 2.5 feature extractor backend for DiT4DiT.

Goal:
  - Replace VLM backbone with a video diffusion transformer feature extractor.
  - Expose a lightweight interface compatible with DiT4DiT frameworks:
      - build_cosmos_inputs(images, instructions, ...) -> dict
      - forward(**inputs) -> object/dict containing `hidden_states` (list[Tensor])
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cosmos_fast_ops import (
    CosmosFastInferenceCache,
    FastWanVAEEncoderPlan,
    build_cosmos_fast_inference_cache,
    build_fast_wan_vae_encoder_plan,
    fast_cosmos_forward,
    fast_cosmos_inference_forward,
    fast_wan_vae_encode_t1,
    install_fast_cosmos_ops,
    uninstall_fast_cosmos_ops,
    vanilla_cosmos_early_exit,
)


def _exists(v) -> bool:
    return v is not None


def _get_cfg_value(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _effective_transformer_dtype(transformer: Any) -> torch.dtype:
    """Return active compute dtype (bf16 under cuda autocast, else transformer.dtype)."""
    if torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return transformer.dtype


@dataclass
class BackboneOutput:
    """Minimal output container."""

    hidden_states: List[torch.Tensor]
    future_video_loss: Optional[torch.Tensor] = None
    pred_future_video: Optional[torch.Tensor] = None  # (B,T,3,H,W) in [0,1] if returned


class _DefaultDummySafetyChecker:
    """Used only to construct Cosmos pipeline without importing/downloading guardrail."""

    def __init__(self, *args, **kwargs):
        pass

    def to(self, device):
        return self

    def check_text_safety(self, text):
        return True

    def check_video_safety(self, video):
        return video


class Cosmos25FeatureExtractor(nn.Module):
    """
    Feature extractor based on `diffusers.Cosmos2_5_PredictBasePipeline`.
      - returns a hidden feature tensor (hooked from a transformer block)
      - optionally returns repeated per-layer hidden list for Layerwise DiT conditioning
    """

    # Class-level defaults keep __new__()-constructed instances (used in unit tests) working.
    fast_cosmos_ops: bool = False
    pass1_early_exit: bool = False
    _num_checkpoint_layers: int = 0
    _ckpt_layers_explicit: bool = False
    _sigma0_cache: Optional[float] = None
    _offloaded_vae_state_dict: Optional[dict] = None
    _vae_sd_hook_handle: Any = None
    _offloaded_vae_decoder_state_dict: Optional[dict] = None
    _vae_decoder_sd_hook_handle: Any = None
    _fast_inference_cache: Optional[CosmosFastInferenceCache] = None
    _fast_vae_encoder_plan: Optional[FastWanVAEEncoderPlan] = None
    _hook_handle: Any = None
    _capture_hidden_enabled: bool = True

    def __init__(
        self,
        model_id_or_path: str,
        *,
        revision: str = "diffusers/base/post-trained",
        torch_dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = True,
        extract_layer: int = 0,
        max_sequence_length: int = 512,
        trainable: bool = False,
        device: Optional[Union[str, torch.device]] = None,
        safety_checker: Any = None,
        config: Optional[Any] = None,
    ):
        super().__init__()
        self.config = config

        from diffusers import Cosmos2_5_PredictBasePipeline

        self.model_id_or_path = model_id_or_path
        self.revision = revision
        self.torch_dtype = torch_dtype
        self.local_files_only = local_files_only
        self.extract_layer = extract_layer
        self.max_sequence_length = max_sequence_length
        self.trainable = trainable

        if safety_checker is None:
            safety_checker = _DefaultDummySafetyChecker()

        from pathlib import Path as _Path

        cosmos_cfg = getattr(getattr(config, "framework", None), "cosmos25", None) if config is not None else None
        cfg_prompt_path = _get_cfg_value(cosmos_cfg, "prompt_embeds_path", None)
        cfg_offload_te = bool(_get_cfg_value(cosmos_cfg, "offload_text_encoder_after_load", False))
        skip_te_load = bool(cfg_offload_te and cfg_prompt_path and _Path(str(cfg_prompt_path)).expanduser().is_file())

        pipe_kwargs: dict[str, Any] = {}
        if skip_te_load:
            pipe_kwargs["text_encoder"] = None
            pipe_kwargs["tokenizer"] = None

        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            model_id_or_path,
            revision=revision,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
            safety_checker=safety_checker,
            **pipe_kwargs,
        )

        if pipe.text_encoder is not None:
            self.text_encoder = pipe.text_encoder
        if pipe.tokenizer is not None:
            self.tokenizer = pipe.tokenizer
        if skip_te_load:
            prompt_payload = torch.load(str(_Path(str(cfg_prompt_path)).expanduser()), map_location="cpu", weights_only=True)
            self._cached_prompt_embeds = (
                prompt_payload["prompt_embeds"] if isinstance(prompt_payload, dict) else prompt_payload
            )
        self.transformer = pipe.transformer
        self.vae = pipe.vae
        self.scheduler = pipe.scheduler
        self.video_processor = pipe.video_processor

        latents_mean = getattr(pipe, "latents_mean", None)
        latents_std = getattr(pipe, "latents_std", None)
        # Register as non-persistent buffers so .to(device) moves them automatically
        # without altering state_dict() keys (strict=True checkpoint compatibility).
        self.register_buffer("latents_mean", latents_mean, persistent=False)
        self.register_buffer("latents_std", latents_std, persistent=False)
        self.vae_scale_factor_temporal = getattr(pipe, "vae_scale_factor_temporal", None)
        self.vae_scale_factor_spatial = getattr(pipe, "vae_scale_factor_spatial", None)

        self.fast_cosmos_ops: bool = bool(_get_cfg_value(cosmos_cfg, "fast_cosmos_ops", False))
        self.pass1_early_exit: bool = bool(_get_cfg_value(cosmos_cfg, "pass1_early_exit", False))

        self._hook_handle = None
        self._cached_hidden: List[torch.Tensor] = []
        # Used to freeze hidden capture at step 0 (so later denoising steps don't overwrite it)
        self._capture_hidden_enabled: bool = True
        self._num_checkpoint_layers: int = 0
        self._ckpt_layers_explicit: bool = False
        self._sigma0_cache: Optional[float] = None
        self._offloaded_vae_state_dict: Optional[dict] = None
        self._vae_sd_hook_handle = None
        self._offloaded_vae_decoder_state_dict: Optional[dict] = None
        self._vae_decoder_sd_hook_handle = None
        self._fast_inference_cache: Optional[CosmosFastInferenceCache] = None
        self._fast_vae_encoder_plan: Optional[FastWanVAEEncoderPlan] = None

        # Only register the forward hook when pass1_early_exit is disabled; avoiding
        # Python-list hooks on transformer_blocks[extract_layer] prevents torch.compile
        # graph breaks.
        if not self.pass1_early_exit:
            self._register_hook()

        if self.fast_cosmos_ops:
            install_fast_cosmos_ops(self.transformer)

        if _exists(device):
            self.to(device)

        # Free memory
        del pipe

    def _apply(self, fn, recurse=True):
        orig_mean = getattr(self, "latents_mean", None)
        orig_std = getattr(self, "latents_std", None)
        res = super()._apply(fn, recurse=recurse)
        # Keep exact fp32 constants even if caller runs model.to(torch.bfloat16)
        if orig_mean is not None and self.latents_mean is not None and self.latents_mean.dtype != torch.float32:
            self.latents_mean = orig_mean.to(device=self.latents_mean.device, dtype=torch.float32)
        if orig_std is not None and self.latents_std is not None and self.latents_std.dtype != torch.float32:
            self.latents_std = orig_std.to(device=self.latents_std.device, dtype=torch.float32)
        return res

    def _effective_transformer_dtype(self) -> torch.dtype:
        return _effective_transformer_dtype(self.transformer)

    def enable_fast_ops(self, enabled: bool = True) -> None:
        """Enable or disable fast Cosmos ops (T-compact AdaLN, unique-prompt proj/KV, etc.)."""
        self.fast_cosmos_ops = bool(enabled)
        if self.fast_cosmos_ops:
            install_fast_cosmos_ops(self.transformer)
        else:
            uninstall_fast_cosmos_ops(self.transformer)

    def set_pass1_early_exit(self, enabled: bool = True) -> None:
        """Toggle direct Pass #1 early-exit at extract_layer (removes hook when enabled)."""
        self.pass1_early_exit = bool(enabled)
        if self.pass1_early_exit:
            self._remove_hook()
        elif self._hook_handle is None:
            self._register_hook()

    def _remove_hook(self) -> None:
        if _exists(self._hook_handle):
            try:
                self._hook_handle.remove()
            except Exception:
                pass
            self._hook_handle = None

    def set_gradient_checkpointing(self, num_layers: int) -> None:
        """Configure selective gradient checkpointing for Cosmos Pass #2.

        Args:
            num_layers:
              - 0: disable gradient checkpointing on all blocks.
              - 1..N: checkpoint only the first ``num_layers`` transformer blocks.
              - >= N: checkpoint all transformer blocks.
              - < 0: fall back to legacy ``config.trainer.enable_gradient_checkpointing``.
        """
        blocks = getattr(self.transformer, "transformer_blocks", [])
        total_blocks = len(blocks)
        if int(num_layers) < 0:
            trainer_cfg = getattr(self.config, "trainer", None) if self.config is not None else None
            legacy_enabled = bool(_get_cfg_value(trainer_cfg, "enable_gradient_checkpointing", False))
            resolved = total_blocks if legacy_enabled else 0
        else:
            resolved = max(0, min(int(num_layers), total_blocks))

        self._num_checkpoint_layers = resolved
        self._ckpt_layers_explicit = True
        if resolved == 0:
            if hasattr(self.transformer, "disable_gradient_checkpointing"):
                self.transformer.disable_gradient_checkpointing()
            else:
                self.transformer.gradient_checkpointing = False
        elif resolved >= total_blocks:
            self.transformer.enable_gradient_checkpointing()
        else:
            # Partial checkpointing is driven by fast_cosmos_forward; keep diffusers flag off.
            if hasattr(self.transformer, "disable_gradient_checkpointing"):
                self.transformer.disable_gradient_checkpointing()
            else:
                self.transformer.gradient_checkpointing = False

    def _get_effective_checkpoint_layers(self) -> int:
        blocks = getattr(self.transformer, "transformer_blocks", [])
        total_blocks = len(blocks)
        if self._ckpt_layers_explicit:
            return self._num_checkpoint_layers
        if getattr(self.transformer, "is_gradient_checkpointing", False):
            return total_blocks
        return 0

    def offload_vae(self) -> int:
        """Remove frozen VAE from module tree (0 GPU VRAM, 0 CPU params for DDP).

        Snapshots the VAE's bf16 state_dict on CPU and attaches a state_dict hook
        so saved checkpoints remain 100% compatible with ``strict=True`` loading
        in ``baseframework.from_pretrained`` / ``eval_policy.py``.
        """
        vae = getattr(self, "vae", None)
        if vae is None:
            return 0
        removed = sum(p.numel() for p in vae.parameters())
        self._offloaded_vae_state_dict = {
            k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            for k, v in vae.state_dict().items()
        }
        delattr(self, "vae")
        if self._vae_sd_hook_handle is None:
            def _inject_vae_sd(module, destination, prefix, local_metadata):
                sd = getattr(module, "_offloaded_vae_state_dict", None)
                if sd is not None and getattr(module, "vae", None) is None:
                    for k, v in sd.items():
                        destination[f"{prefix}vae.{k}"] = v
                return destination

            self._vae_sd_hook_handle = self._register_state_dict_hook(_inject_vae_sd)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return removed

    def offload_vae_decoder(self) -> float:
        """Remove unused ``vae.decoder`` from GPU memory post-load (Measure #5).

        Snapshots ``vae.decoder``'s state_dict on CPU and attaches a state_dict hook
        so ``state_dict()`` remains 100% compatible with checkpoint keys while freeing
        unused decoder VRAM during inference.

        Returns:
            Freed decoder parameter/buffer size in MiB.
        """
        vae = getattr(self, "vae", None)
        if vae is None:
            return 0.0
        decoder = getattr(vae, "decoder", None)
        if decoder is None:
            return 0.0

        freed_bytes = sum(
            t.numel() * t.element_size()
            for t in (*decoder.parameters(), *decoder.buffers())
        )
        self._offloaded_vae_decoder_state_dict = {
            k: v.detach().to(device="cpu").contiguous()
            for k, v in decoder.state_dict().items()
        }
        vae.decoder = None
        cached_counts = getattr(vae, "_cached_conv_counts", None)
        if isinstance(cached_counts, dict):
            cached_counts["decoder"] = 0

        if self._vae_decoder_sd_hook_handle is None:
            def _inject_vae_decoder_sd(module, destination, prefix, local_metadata):
                sd = getattr(module, "_offloaded_vae_decoder_state_dict", None)
                vae_mod = getattr(module, "vae", None)
                if sd is not None and (vae_mod is None or getattr(vae_mod, "decoder", None) is None):
                    for k, v in sd.items():
                        full_k = f"{prefix}vae.decoder.{k}"
                        if full_k not in destination:
                            destination[full_k] = v
                return destination

            self._vae_decoder_sd_hook_handle = self._register_state_dict_hook(_inject_vae_decoder_sd)

        del decoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(freed_bytes) / (1024.0 * 1024.0)

    def _get_sigma0(self) -> float:
        if self._sigma0_cache is None:
            self.scheduler.set_timesteps(1, device="cpu")
            self._sigma0_cache = float(self.scheduler.sigmas[0].item())
        return self._sigma0_cache

    @torch.no_grad()
    def prepare_fast_inference(
        self,
        *,
        height: int = 224,
        width: int = 224,
        num_frames_out: int = 9,
        conditional_frame_timestep: float = 1e-4,
        offload_vae_decoder: bool = True,
    ) -> dict:
        """Build zero-compile, mathematically strictly equivalent B=1 fast-inference caches.

        Precomputes GPU-resident static 18-layer prompt ``(K_txt, V_txt)`` (Measure #2),
        static timestep/AdaLN/RoPE/masks and zero-extra-VRAM fused Self-Attn QKV weights
        (Measure #4), optionally offloads unused ``vae.decoder`` (Measure #5), and enables
        ``torch.backends.cudnn.benchmark = True`` (Measure #7).

        Must be called strictly post-load (after ``load_state_dict(strict=True)`` and ``.to(device)``).
        """
        height = int(height)
        width = int(width)
        num_frames_out = int(num_frames_out)
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` must be divisible by 16 but are {height} and {width}.")
        if getattr(self, "vae", None) is None:
            raise RuntimeError("`vae` is required for `prepare_fast_inference()` (cannot be fully offloaded).")
        if self.latents_mean is None or self.latents_std is None:
            raise ValueError("VAE configuration must define both `latents_mean` and `latents_std`.")

        # Measure #7: enable cuDNN kernel auto-tuning for static-shape WanVAE convolutions
        torch.backends.cudnn.benchmark = True

        # Measure #5: offload unused VAE decoder from GPU
        freed_decoder_mb = self.offload_vae_decoder() if offload_vae_decoder else 0.0

        # Resolve static pre-cached prompt embeddings
        cached_prompt = getattr(self, "_cached_prompt_embeds", None)
        if cached_prompt is None:
            store = getattr(self, "_prompt_cache_store", None)
            if store is not None and hasattr(store, "keys"):
                keys = list(store.keys())
                if len(keys) == 1:
                    cached_prompt = store.get_batch(
                        [keys[0]],
                        device=self.device,
                        dtype=self.transformer.dtype,
                        num_videos_per_prompt=1,
                    )
        if cached_prompt is None:
            raise RuntimeError(
                "`prepare_fast_inference()` requires pre-cached prompt embeddings (`_cached_prompt_embeds`)."
            )

        temporal_factor = max(1, int(getattr(self, "vae_scale_factor_temporal", 4) or 4))
        spatial_factor = max(1, int(getattr(self, "vae_scale_factor_spatial", 8) or 8))

        self._fast_vae_encoder_plan = build_fast_wan_vae_encoder_plan(self.vae)
        cache = build_cosmos_fast_inference_cache(
            self.transformer,
            prompt_embeds_cpu_or_gpu=cached_prompt,
            latents_mean=self.latents_mean,
            latents_std=self.latents_std,
            sigma_0=self._get_sigma0(),
            extract_layer=int(self.extract_layer),
            height=height,
            width=width,
            num_frames_out=num_frames_out,
            vae_scale_factor_temporal=temporal_factor,
            vae_scale_factor_spatial=spatial_factor,
            conditional_frame_timestep=float(conditional_frame_timestep),
            vae_dtype=self.vae.dtype,
            device=self.device,
        )
        self._fast_inference_cache = cache

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        num_channels_latents = int(self.transformer.config.in_channels) - 1
        return {
            "latent_shape": (1, num_channels_latents, cache.t_out_lat, cache.h_lat, cache.w_lat),
            "vae_eps_shape": (1, num_channels_latents, 1, cache.h_lat, cache.w_lat),
            "vl_embs_shape": (1, cache.seq_len, cache.hidden_dim),
            "dtype": cache.dtype,
            "num_blocks_cached": len(cache.blocks),
            "prompt_kv_mb": cache.prompt_kv_mb,
            "freed_decoder_mb": freed_decoder_mb,
        }

    @torch.no_grad()
    def forward_fast_inference(
        self,
        video_uint8: torch.Tensor,
        noise_latents: torch.Tensor,
        vae_sample_eps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero-compile, 100% CUDA-Graph-capturable fast inference forward (B=1).

        Args:
            video_uint8: CUDA ``torch.uint8`` tensor of shape ``(1, 3, 1, H, W)``.
            noise_latents: CUDA ``bf16`` (or ``fp32``) tensor of shape ``(1, 16, T_lat, H_lat, W_lat)``.
            vae_sample_eps: Optional CUDA ``fp32`` (or ``bf16``) tensor of shape ``(1, 16, 1, H_lat, W_lat)``.
                If ``None``, drawn via ``torch.randn`` on CUDA.

        Returns:
            CUDA ``bf16`` ``vl_embs`` tensor of shape ``(1, 588, 2048)`` (or configured ``(1, S_vl, D)``).
        """
        cache = self._fast_inference_cache
        if cache is None:
            raise RuntimeError("Call `prepare_fast_inference()` before `forward_fast_inference()`.")

        # 1. GPU uint8 -> [-1, 1] in VAE dtype (zero CPU float32 conversion, zero autocast)
        video_bcthw = video_uint8.to(dtype=torch.float32).mul_(2.0 / 255.0).sub_(1.0).to(dtype=cache.vae_dtype)

        # 2. Bit-exact T=1 WanVAE encode (zero feat_cache clones, zero autocast)
        vae_plan = self._fast_vae_encoder_plan
        if vae_plan is not None:
            params = fast_wan_vae_encode_t1(vae_plan, video_bcthw)
        else:
            params = self.vae.quant_conv(self.vae.encoder(video_bcthw, feat_cache=None))

        # 3. Posterior sampling matching DiagonalGaussianDistribution.sample() under bf16 autocast
        mean, logvar = params.chunk(2, dim=1)
        std = torch.exp(0.5 * logvar.clamp(-30.0, 20.0).float())
        if vae_sample_eps is None:
            eps = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype)
        else:
            eps = vae_sample_eps.to(dtype=mean.dtype)
        cond_latents_raw = mean.float() + std * eps
        cond_latents_norm = ((cond_latents_raw - cache.latents_mean_f32) / cache.latents_std_f32).to(
            dtype=cache.dtype
        )

        # 4. Assemble conditioned latents & execute static-AdaLN / static-KV Cosmos blocks
        if cache.t_out_lat > 1:
            in_latents = torch.cat([cond_latents_norm, noise_latents[:, :, 1:].to(dtype=cache.dtype)], dim=2)
        else:
            in_latents = cond_latents_norm

        return fast_cosmos_inference_forward(cache, in_latents)



    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def hidden_size(self) -> Optional[int]:
        # Best-effort inference from common config names; frameworks may override via config if None.
        cfg = getattr(self.transformer, "config", None)
        if cfg is None:
            return None
        for key in ("hidden_size", "inner_dim", "model_dim", "cross_attention_dim"):
            v = getattr(cfg, key, None)
            if isinstance(v, int) and v > 0:
                return v
        return None

    def __del__(self):
        if _exists(self._hook_handle):
            try:
                self._hook_handle.remove()
            except Exception:
                pass

    def _register_hook(self):
        if not hasattr(self.transformer, "transformer_blocks"):
            return
        blocks = getattr(self.transformer, "transformer_blocks")
        if not isinstance(blocks, (list, nn.ModuleList)) or len(blocks) == 0:
            return
        if self.extract_layer < 0 or self.extract_layer >= len(blocks):
            raise ValueError(f"extract_layer={self.extract_layer} out of bounds for {len(blocks)} blocks")

        target_layer = blocks[self.extract_layer]

        def hook_fn(module, inp, out):
            if not getattr(self, "_capture_hidden_enabled", True):
                return
            if torch.is_tensor(out):
                self._cached_hidden.append(out.detach())
            elif isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
                self._cached_hidden.append(out[0].detach())

        self._hook_handle = target_layer.register_forward_hook(hook_fn)

    def _get_prompt_embeds(
        self,
        prompt: Union[str, List[str]],
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_sequence_length: int,
    ) -> torch.Tensor:
        prompt_list = [prompt] if isinstance(prompt, str) else prompt

        input_ids_batch = []
        for sample_idx in range(len(prompt_list)):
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
                {"role": "user", "content": [{"type": "text", "text": prompt_list[sample_idx]}]},
            ]

            input_ids = self.tokenizer.apply_chat_template(
                conversations,
                tokenize=True,
                add_generation_prompt=False,
                add_vision_id=False,
                max_length=max_sequence_length,
                truncation=True,
                padding="max_length",
            )
            input_ids_batch.append(torch.LongTensor(input_ids))

        input_ids_batch = torch.stack(input_ids_batch, dim=0).to(device)
        outputs = self.text_encoder(input_ids_batch, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        normalized_hidden_states = []
        for layer_idx in range(1, len(hidden_states)):
            hs = hidden_states[layer_idx]
            hs = (hs - hs.mean(dim=-1, keepdim=True)) / (hs.std(dim=-1, keepdim=True) + 1e-8)
            normalized_hidden_states.append(hs)

        prompt_embeds = torch.cat(normalized_hidden_states, dim=-1).to(dtype=dtype, device=device)
        return prompt_embeds

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        *,
        guidance_scale: float = 1.0,
        num_videos_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = device or self.device

        # Multi-task training must select embeddings by exact instruction, in
        # batch order. Keep the large raw embeddings in the CPU-side cache.
        effective_dtype = dtype or _effective_transformer_dtype(self.transformer)
        store = getattr(self, "_prompt_cache_store", None)
        if prompt_embeds is None and store is not None:
            prompt_list = [prompt] if isinstance(prompt, str) else prompt
            return store.get_batch(
                prompt_list,
                device=device,
                dtype=effective_dtype,
                num_videos_per_prompt=num_videos_per_prompt,
            ), negative_prompt_embeds

        # Fast path: use pre-computed cached embeddings (text_encoder may have been offloaded).
        cached = getattr(self, "_cached_prompt_embeds", None)
        if prompt_embeds is None and cached is not None:
            _ = guidance_scale
            return cached.to(device=device, dtype=effective_dtype, non_blocking=True), negative_prompt_embeds

        dtype = dtype or self.text_encoder.dtype
        max_sequence_length = max_sequence_length or self.max_sequence_length

        prompt_list = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt_list) if prompt_embeds is None else prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds = self._get_prompt_embeds(
                prompt_list, device=device, dtype=dtype, max_sequence_length=max_sequence_length
            )
            _, seq_len, _ = prompt_embeds.shape
            prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
            prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        # Feature extraction path uses guidance_scale=1.0 -> no negative embeds needed.
        _ = guidance_scale
        return prompt_embeds, negative_prompt_embeds

    def prepare_latents(
        self,
        *,
        video: Optional[Union[torch.Tensor, List[Any]]],
        batch_size: int,
        num_channels_latents: int,
        height: int,
        width: int,
        num_frames_in: int,
        num_frames_out: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from diffusers.utils.torch_utils import randn_tensor

        B = batch_size
        C = num_channels_latents
        if not _exists(self.vae_scale_factor_temporal) or not _exists(self.vae_scale_factor_spatial):
            raise ValueError("missing VAE scale factors")

        T = (num_frames_out - 1) // int(self.vae_scale_factor_temporal) + 1
        H = height // int(self.vae_scale_factor_spatial)
        W = width // int(self.vae_scale_factor_spatial)
        shape = (B, C, T, H, W)

        if num_frames_in == 0:
            if latents is None:
                latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
            cond_mask = torch.zeros((B, 1, T, H, W), dtype=latents.dtype, device=latents.device)
            cond_indicator = torch.zeros((B, 1, T, 1, 1), dtype=latents.dtype, device=latents.device)
            cond_latents = torch.zeros_like(latents)
            return latents, cond_latents, cond_mask, cond_indicator

        if video is None:
            raise ValueError("`video` must be provided when `num_frames_in` > 0")

        needs_preprocessing = not (
            isinstance(video, torch.Tensor) and video.ndim == 5 and (video.shape[1] == 3 or video.shape[2] == 3)
        )
        if needs_preprocessing:
            raise ValueError("`video` must be a 5D torch.Tensor in (B,3,T,H,W) or (B,T,3,H,W)")

        # Normalize to VAE dtype before encode
        video_t = video.to(device=device, dtype=self.vae.dtype, non_blocking=True)
        if video_t.shape[1] == 3:
            video_bcthw = video_t
        else:
            # GPU-side equivalent of video_processor.preprocess_video for (B,T,3,H,W) in [0,1]
            video_bcthw = self._gpu_btchw_to_bcthw_neg1_1(video_t, height=height, width=width).to(dtype=self.vae.dtype)

        temporal_factor = int(self.vae_scale_factor_temporal) if _exists(self.vae_scale_factor_temporal) else 1
        temporal_factor = max(1, temporal_factor)
        T_out_lat = (num_frames_out - 1) // temporal_factor + 1
        num_cond_latent_frames = min(T_out_lat, (num_frames_in - 1) // temporal_factor + 1)

        # Because WanEncoder3d is strictly causal and quant_conv is 1x1x1, encoding
        # only the conditioning frames in a single batched GPU call produces the
        # bit-identical posterior for latent frames [0:num_cond_latent_frames] without
        # wasting 8/9ths of compute on zero-padded dummy frames or a serial B=1 loop.
        with torch.no_grad():
            enc = self.vae.encode(video_bcthw)
            posterior = enc.latent_dist
            if isinstance(generator, list):
                cond_samples = [
                    posterior.mean[i : i + 1]
                    + posterior.std[i : i + 1]
                    * randn_tensor(
                        posterior.mean[i : i + 1].shape,
                        generator=generator[i],
                        device=device,
                        dtype=posterior.mean.dtype,
                    )
                    for i in range(batch_size)
                ]
                cond_latents_raw = torch.cat(cond_samples, dim=0).to(dtype)
            else:
                cond_latents_raw = posterior.sample(generator=generator).to(dtype)

        if self.latents_mean is None or self.latents_std is None:
            raise ValueError("VAE configuration must define both `latents_mean` and `latents_std`.")

        latents_mean = self.latents_mean.to(device=device, dtype=dtype)
        latents_std = self.latents_std.to(device=device, dtype=dtype)
        cond_latents_norm = (cond_latents_raw - latents_mean) / latents_std

        H_lat = int(cond_latents_norm.shape[-2])
        W_lat = int(cond_latents_norm.shape[-1])
        shape_out = (B, C, int(T_out_lat), H_lat, W_lat)

        if latents is None:
            # Generate noise with same pattern across batch dimension
            if generator is not None:
                single_noise = randn_tensor((1, C, int(T_out_lat), H_lat, W_lat), generator=generator, device=device, dtype=dtype)
                latents = single_noise.repeat(B, 1, 1, 1, 1)
            else:
                latents = randn_tensor(shape_out, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)
            if tuple(latents.shape) != shape_out:
                raise ValueError(f"Provided `latents` shape {tuple(latents.shape)} != expected latent shape {shape_out}")

        if cond_latents_norm.shape[2] != T_out_lat:
            cond_latents = latents.new_zeros(shape_out)
            T_copy = min(int(cond_latents_norm.shape[2]), int(T_out_lat))
            cond_latents[:, :, :T_copy] = cond_latents_norm[:, :, :T_copy]
        else:
            cond_latents = cond_latents_norm

        _, _, T_lat, H_lat, W_lat = shape_out
        cond_indicator = latents.new_zeros(B, 1, T_lat, 1, 1)
        cond_indicator[:, :, 0:num_cond_latent_frames] = 1.0
        cond_mask = cond_indicator.expand(B, 1, T_lat, H_lat, W_lat).contiguous()

        return latents, cond_latents, cond_mask, cond_indicator

    def _denorm_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Inverse of normalization done in `prepare_latents`:
            latents_norm = (latents_raw - mean) / std
        so:
            latents_raw = latents_norm * std + mean
        Supports mean/std with or without a temporal dimension.
        """
        if self.latents_mean is None or self.latents_std is None:
            raise ValueError("VAE configuration must define both `latents_mean` and `latents_std`.")

        mean = self.latents_mean.to(device=latents.device, dtype=latents.dtype)
        std = self.latents_std.to(device=latents.device, dtype=latents.dtype)

        # If mean/std have a temporal dimension, slice to match
        if mean.ndim == 5 and latents.ndim == 5 and mean.shape[2] >= latents.shape[2]:
            mean = mean[:, :, : latents.shape[2]]
        if std.ndim == 5 and latents.ndim == 5 and std.shape[2] >= latents.shape[2]:
            std = std[:, :, : latents.shape[2]]

        return latents * std + mean

    def _match_num_frames(self, video: torch.Tensor, target_num_frames: int) -> torch.Tensor:
        if target_num_frames <= 0 or video.shape[2] == target_num_frames:
            return video

        frames_per_latent = max(self.vae_scale_factor_temporal, 1)
        video = torch.repeat_interleave(video, repeats=frames_per_latent, dim=2)

        current_frames = video.shape[2]
        if current_frames < target_num_frames:
            pad = video[:, :, -1:, :, :].repeat(1, 1, target_num_frames - current_frames, 1, 1)
            video = torch.cat([video, pad], dim=2)
        elif current_frames > target_num_frames:
            video = video[:, :, :target_num_frames]

        return video

    def _decode_latents_to_video(self, latents_norm: torch.Tensor) -> torch.Tensor:
        """
        Decode normalized VAE latents to pixel video in [0,1].
        Returns shape (B,T,3,H,W).
        """


        latents_raw = self._denorm_latents(latents_norm).to(dtype=self.vae.dtype)
        out = self.vae.decode(latents_raw, return_dict=False)[0]
        x = out

        # Normalize layout to (B,T,3,H,W)
        if x.ndim == 5:
            # common: (B,3,T,H,W)
            if x.shape[1] == 3:
                x = x.permute(0, 2, 1, 3, 4).contiguous()
            # else assume already (B,T,3,H,W)
        elif x.ndim == 4:
            # (B,3,H,W) -> single frame
            if x.shape[1] == 3:
                x = x.unsqueeze(1)
            else:
                raise ValueError(f"Unexpected decoded tensor shape {tuple(x.shape)}")
        else:
            raise ValueError(f"Unexpected decoded tensor ndim={x.ndim} shape={tuple(x.shape)}")

        x = x.float()
        min_val, max_val = x.min().item(), x.max().item()

        if min_val < -0.5:  # 真正的 [-1, 1] 范围
            x = (x + 1.0) / 2.0
        x = x.clamp(0.0, 1.0)


        return x


    def _encode_video_to_latents_norm(self, video_bcthw: torch.Tensor) -> torch.Tensor:
        """
        Encode pixel video (B,3,T,H,W) into normalized latents (B,C,T_lat,H_lat,W_lat).
        Deterministic: uses encoder mean.
        """
        if video_bcthw.ndim != 5 or video_bcthw.shape[1] != 3:
            raise ValueError(f"video_bcthw must be (B,3,T,H,W), got {tuple(video_bcthw.shape)}")
        if self.latents_mean is None or self.latents_std is None:
            raise ValueError("VAE configuration must define both `latents_mean` and `latents_std`.")

        vb = video_bcthw.to(device=self.device, dtype=self.vae.dtype)
        enc = self.vae.encode(vb)
        if hasattr(enc, "latent_dist"):
            latents_raw = enc.latent_dist.mean
        else:
            latents_raw = enc

        latents_raw = latents_raw.to(dtype=torch.float32)
        mean = self.latents_mean.to(device=latents_raw.device, dtype=latents_raw.dtype)
        std = self.latents_std.to(device=latents_raw.device, dtype=latents_raw.dtype)

        if mean.ndim == 5 and mean.shape[2] >= latents_raw.shape[2]:
            mean = mean[:, :, : latents_raw.shape[2]]
        if std.ndim == 5 and std.shape[2] >= latents_raw.shape[2]:
            std = std[:, :, : latents_raw.shape[2]]

        return (latents_raw - mean) / std

    @staticmethod
    def _gpu_btchw_to_bcthw_neg1_1(
        video_btchw: torch.Tensor, *, height: int, width: int, scale_01_to_neg1_1: bool = True
    ) -> torch.Tensor:
        """Convert (B, T, 3, H, W) tensor on GPU to (B, 3, T, height, width) in [-1, 1]."""
        b, t, c, h, w = video_btchw.shape
        x = video_btchw
        if h != height or w != width:
            x = F.interpolate(
                x.reshape(b * t, c, h, w).float(),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).reshape(b, t, c, height, width)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        if scale_01_to_neg1_1:
            x = x.float().mul_(2.0).sub_(1.0)
        return x

    def _prepare_latents_from_precomputed(
        self,
        *,
        vae_latents_mean: torch.Tensor,
        vae_frame0_std: torch.Tensor,
        batch_size: int,
        num_cond_latent_frames: int,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Construct (latents, cond_latents, cond_mask, cond_indicator, gt_latents_norm)
        from offline precomputed raw WanVAE posterior mean & frame-0 std (B1).
        """
        from diffusers.utils.torch_utils import randn_tensor

        if self.latents_mean is None or self.latents_std is None:
            raise ValueError("VAE configuration must define both `latents_mean` and `latents_std`.")

        raw_mean = vae_latents_mean.to(device=device, dtype=torch.float32, non_blocking=True)
        raw_std_t0 = vae_frame0_std.to(device=device, dtype=torch.float32, non_blocking=True)
        if raw_std_t0.ndim == 4:
            raw_std_t0 = raw_std_t0.unsqueeze(2)  # (B, C, 1, H_lat, W_lat)

        mean = self.latents_mean.to(device=device, dtype=torch.float32)
        std = self.latents_std.to(device=device, dtype=torch.float32)
        if mean.ndim == 5 and mean.shape[2] >= raw_mean.shape[2]:
            mean_full = mean[:, :, : raw_mean.shape[2]]
        else:
            mean_full = mean
        if std.ndim == 5 and std.shape[2] >= raw_mean.shape[2]:
            std_full = std[:, :, : raw_mean.shape[2]]
        else:
            std_full = std

        gt_latents_norm = (raw_mean - mean_full) / std_full

        if isinstance(generator, list):
            eps_list = [
                randn_tensor(raw_std_t0[i : i + 1].shape, generator=generator[i], device=device, dtype=torch.float32)
                for i in range(batch_size)
            ]
            eps = torch.cat(eps_list, dim=0)
        else:
            eps = randn_tensor(raw_std_t0.shape, generator=generator, device=device, dtype=torch.float32)

        cond_raw_t0 = raw_mean[:, :, : raw_std_t0.shape[2]] + raw_std_t0 * eps
        mean_c = mean[:, :, : raw_std_t0.shape[2]] if (mean.ndim == 5 and mean.shape[2] >= raw_std_t0.shape[2]) else mean
        std_c = std[:, :, : raw_std_t0.shape[2]] if (std.ndim == 5 and std.shape[2] >= raw_std_t0.shape[2]) else std
        cond_latents = torch.zeros_like(gt_latents_norm)
        cond_latents[:, :, : raw_std_t0.shape[2]] = (cond_raw_t0 - mean_c) / std_c

        _, C, T_lat, H_lat, W_lat = gt_latents_norm.shape
        shape_out = (batch_size, C, T_lat, H_lat, W_lat)
        if generator is not None and not isinstance(generator, list):
            single_noise = randn_tensor((1, C, T_lat, H_lat, W_lat), generator=generator, device=device, dtype=torch.float32)
            latents = single_noise.repeat(batch_size, 1, 1, 1, 1)
        else:
            latents = randn_tensor(shape_out, generator=generator, device=device, dtype=torch.float32)

        cond_indicator = latents.new_zeros(batch_size, 1, T_lat, 1, 1)
        cond_indicator[:, :, 0:num_cond_latent_frames] = 1.0
        cond_mask = cond_indicator.expand(batch_size, 1, T_lat, H_lat, W_lat).contiguous()
        return latents, cond_latents, cond_mask, cond_indicator, gt_latents_norm

    def _prepare_latents_single_vae_pass(
        self,
        *,
        full_bcthw: torch.Tensor,
        batch_size: int,
        num_frames_in: int,
        num_frames_out: int,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """A1: Encode full pixel video ONCE on GPU (batched, no_grad) to obtain both
        posterior-sampled cond_latents (frame 0) and posterior-mean gt_latents_norm.
        """
        from diffusers.utils.torch_utils import randn_tensor

        temporal_factor = max(1, int(getattr(self, "vae_scale_factor_temporal", 1) or 1))
        min_full_frames = 1 + temporal_factor
        if int(full_bcthw.shape[2]) < min_full_frames:
            n_pad = min_full_frames - int(full_bcthw.shape[2])
            last = full_bcthw[:, :, -1:, :, :].repeat(1, 1, n_pad, 1, 1)
            full_bcthw = torch.cat([full_bcthw, last], dim=2)

        vb = full_bcthw.to(device=device, dtype=self.vae.dtype, non_blocking=True)
        with torch.no_grad():
            enc = self.vae.encode(vb)
            posterior = enc.latent_dist
            raw_mean = posterior.mean.to(dtype=torch.float32)
            T_out_lat = (num_frames_out - 1) // temporal_factor + 1
            num_cond_latent_frames = min(T_out_lat, (num_frames_in - 1) // temporal_factor + 1)
            raw_std_cond = posterior.std[:, :, :num_cond_latent_frames].to(dtype=torch.float32)

        if self.latents_mean is None or self.latents_std is None:
            raise ValueError("VAE configuration must define both `latents_mean` and `latents_std`.")

        mean = self.latents_mean.to(device=device, dtype=torch.float32)
        std = self.latents_std.to(device=device, dtype=torch.float32)
        mean_full = mean[:, :, : raw_mean.shape[2]] if (mean.ndim == 5 and mean.shape[2] >= raw_mean.shape[2]) else mean
        std_full = std[:, :, : raw_mean.shape[2]] if (std.ndim == 5 and std.shape[2] >= raw_mean.shape[2]) else std
        gt_latents_norm = (raw_mean - mean_full) / std_full

        if isinstance(generator, list):
            eps_list = [
                randn_tensor(raw_std_cond[i : i + 1].shape, generator=generator[i], device=device, dtype=torch.float32)
                for i in range(batch_size)
            ]
            eps = torch.cat(eps_list, dim=0)
        else:
            eps = randn_tensor(raw_std_cond.shape, generator=generator, device=device, dtype=torch.float32)

        cond_raw = raw_mean[:, :, :num_cond_latent_frames] + raw_std_cond * eps
        mean_c = mean[:, :, :num_cond_latent_frames] if (mean.ndim == 5 and mean.shape[2] >= num_cond_latent_frames) else mean
        std_c = std[:, :, :num_cond_latent_frames] if (std.ndim == 5 and std.shape[2] >= num_cond_latent_frames) else std

        _, C, _, H_lat, W_lat = gt_latents_norm.shape
        shape_out = (batch_size, C, int(T_out_lat), H_lat, W_lat)
        if generator is not None and not isinstance(generator, list):
            single_noise = randn_tensor((1, C, int(T_out_lat), H_lat, W_lat), generator=generator, device=device, dtype=torch.float32)
            latents = single_noise.repeat(batch_size, 1, 1, 1, 1)
        else:
            latents = randn_tensor(shape_out, generator=generator, device=device, dtype=torch.float32)

        cond_latents = latents.new_zeros(shape_out)
        cond_latents[:, :, :num_cond_latent_frames] = (cond_raw - mean_c) / std_c

        cond_indicator = latents.new_zeros(batch_size, 1, int(T_out_lat), 1, 1)
        cond_indicator[:, :, 0:num_cond_latent_frames] = 1.0
        cond_mask = cond_indicator.expand(batch_size, 1, int(T_out_lat), H_lat, W_lat).contiguous()
        return latents, cond_latents, cond_mask, cond_indicator, gt_latents_norm

    def _coerce_videos_to_bcthw(self, videos: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
        if not isinstance(videos, torch.Tensor) or videos.ndim != 5:
            raise ValueError("`videos` must be a 5D torch.Tensor")

        if videos.shape[1] == 3:
            return videos
        if videos.shape[2] == 3:
            return self._gpu_btchw_to_bcthw_neg1_1(
                videos.to(device=self.device, non_blocking=True), height=height, width=width
            )
        raise ValueError(f"Unsupported `videos` shape {tuple(videos.shape)}; expected (B,3,T,H,W) or (B,T,3,H,W).")

    def forward(
        self,
        *,
        prompts: Union[str, List[str]],
        videos: Optional[torch.Tensor] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 1,
        capture_step_index: int = 0,
        conditional_frame_timestep: float = 0.001,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        detach: bool = True,
        num_frames_out: Optional[int] = None,
        gt_future_videos: Optional[torch.Tensor] = None,  # (B,Tf,3,H,W) float in [0,1]
        video_uint8: Optional[torch.Tensor] = None,       # (B,T_total,3,H,W) uint8 [0..255]
        vae_latents_mean: Optional[torch.Tensor] = None,  # (B,16,T_lat,H_lat,W_lat) bf16 raw .mean
        vae_frame0_std: Optional[torch.Tensor] = None,    # (B,16,H_lat,W_lat) bf16 raw .std[:,:,0]
        compute_future_loss: bool = True,
        return_pred_future_video: bool = False,
        fixed_seed: Optional[int] = None,
    ) -> torch.Tensor:
        device = self.device
        transformer_dtype = _effective_transformer_dtype(self.transformer)

        use_precomputed_latents = vae_latents_mean is not None
        if use_precomputed_latents:
            if vae_frame0_std is None:
                raise ValueError("`vae_frame0_std` must be provided alongside `vae_latents_mean`.")
            b = int(vae_latents_mean.shape[0])
            spatial_factor = int(getattr(self, "vae_scale_factor_spatial", 8) or 8)
            height = int(height) if height is not None else int(vae_latents_mean.shape[-2]) * spatial_factor
            width = int(width) if width is not None else int(vae_latents_mean.shape[-1]) * spatial_factor
        elif video_uint8 is not None:
            b = int(video_uint8.shape[0])
            height = int(height) if height is not None else int(video_uint8.shape[-2])
            width = int(width) if width is not None else int(video_uint8.shape[-1])
        else:
            if videos is None or height is None or width is None:
                raise ValueError("`videos`, `height`, and `width` are required when not using precomputed latents.")
            b = int(videos.shape[0])
            height = int(height)
            width = int(width)

        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` must be divisible by 16 but are {height} and {width}.")

        if isinstance(prompts, str):
            prompts_list: List[str] = [prompts] * b
        else:
            prompts_list = list(prompts)
            if len(prompts_list) != b:
                raise ValueError(f"len(prompts)={len(prompts_list)} must match batch size B={b}")

        # Create fixed generator if seed is provided
        if fixed_seed is not None and generator is None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(fixed_seed)

        # Resolve future loss type early so we can skip sampling/decoding and unify VAE encode.
        cosmos_cfg = getattr(getattr(self, "config", None), "framework", None)
        cosmos_cfg = getattr(cosmos_cfg, "cosmos25", None) if cosmos_cfg is not None else None
        has_future_target = compute_future_loss and (
            use_precomputed_latents
            or (video_uint8 is not None and int(video_uint8.shape[1]) > 1)
            or (gt_future_videos is not None)
        )
        loss_type = None
        if has_future_target:
            loss_type = str(_get_cfg_value(cosmos_cfg, "future_loss_type", "pixel_l1")).lower()

        flow_matching_types = ("flow_matching", "latent_flow_matching", "rectified_flow", "rf")
        train_flow_matching_only = (
            has_future_target and (loss_type in flow_matching_types) and (not return_pred_future_video)
        )
        need_generate = (has_future_target or bool(return_pred_future_video)) and (not train_flow_matching_only)

        with torch.set_grad_enabled(not torch.is_inference_mode_enabled()):
            # Shared-prompt fast path: when all prompts in batch are identical and fast ops are active,
            # fetch & project only [1, S_txt, D] instead of expanding to B copies.
            if self.fast_cosmos_ops and b > 1 and len(set(prompts_list)) == 1:
                prompt_embeds, _ = self.encode_prompt(
                    prompt=[prompts_list[0]],
                    guidance_scale=1.0,
                    num_videos_per_prompt=1,
                    device=device,
                    dtype=transformer_dtype,
                    max_sequence_length=self.max_sequence_length,
                )
            else:
                prompt_embeds, _ = self.encode_prompt(
                    prompt=prompts_list,
                    guidance_scale=1.0,
                    num_videos_per_prompt=1,
                    device=device,
                    dtype=transformer_dtype,
                    max_sequence_length=self.max_sequence_length,
                )

            temporal_factor = max(1, int(getattr(self, "vae_scale_factor_temporal", 1) or 1))
            min_frames_out_for_future = 1 + temporal_factor
            gt_latents_norm: Optional[torch.Tensor] = None
            videos_bcthw: Optional[torch.Tensor] = None

            if use_precomputed_latents:
                num_cond_latent_frames = 1
                latents, cond_latents, cond_mask, cond_indicator, gt_latents_norm = (
                    self._prepare_latents_from_precomputed(
                        vae_latents_mean=vae_latents_mean,
                        vae_frame0_std=vae_frame0_std,
                        batch_size=b,
                        num_cond_latent_frames=num_cond_latent_frames,
                        device=device,
                        generator=generator,
                    )
                )
            elif video_uint8 is not None:
                # Packed uint8 video: (B, T_total, 3, H, W) transferred once to GPU
                num_frames_in = 1
                t_total = int(video_uint8.shape[1])
                if num_frames_out is None:
                    num_frames_out = max(t_total, min_frames_out_for_future)
                else:
                    num_frames_out = max(int(num_frames_out), min_frames_out_for_future)
                num_cond_latent_frames = min(
                    (int(num_frames_out) - 1) // temporal_factor + 1,
                    (num_frames_in - 1) // temporal_factor + 1,
                )

                if train_flow_matching_only and t_total > 1:
                    vid_gpu = video_uint8.to(device=device, non_blocking=True)
                    full_bcthw = vid_gpu.permute(0, 2, 1, 3, 4).contiguous().float().mul_(2.0 / 255.0).sub_(1.0)
                    if full_bcthw.shape[-2] != height or full_bcthw.shape[-1] != width:
                        bf, cf, tf, hf, wf = full_bcthw.shape
                        full_bcthw = (
                            F.interpolate(
                                full_bcthw.permute(0, 2, 1, 3, 4).reshape(bf * tf, cf, hf, wf),
                                size=(height, width),
                                mode="bilinear",
                                align_corners=False,
                            )
                            .reshape(bf, tf, cf, height, width)
                            .permute(0, 2, 1, 3, 4)
                            .contiguous()
                        )
                    latents, cond_latents, cond_mask, cond_indicator, gt_latents_norm = (
                        self._prepare_latents_single_vae_pass(
                            full_bcthw=full_bcthw,
                            batch_size=b,
                            num_frames_in=num_frames_in,
                            num_frames_out=int(num_frames_out),
                            device=device,
                            generator=generator,
                        )
                    )
                else:
                    # Only encode frame 0 (e.g., eval / predict_action on raw video_uint8)
                    cond_u8 = video_uint8[:, :1].to(device=device, non_blocking=True)
                    videos_bcthw = cond_u8.permute(0, 2, 1, 3, 4).contiguous().float().mul_(2.0 / 255.0).sub_(1.0)
                    if videos_bcthw.shape[-2] != height or videos_bcthw.shape[-1] != width:
                        videos_bcthw = F.interpolate(
                            videos_bcthw.squeeze(2), size=(height, width), mode="bilinear", align_corners=False
                        ).unsqueeze(2)
                    num_channels_latents = int(self.transformer.config.in_channels) - 1
                    latents, cond_latents, cond_mask, cond_indicator = self.prepare_latents(
                        video=videos_bcthw,
                        batch_size=b,
                        num_channels_latents=num_channels_latents,
                        height=height,
                        width=width,
                        num_frames_in=num_frames_in,
                        num_frames_out=int(num_frames_out),
                        dtype=torch.float32,
                        device=device,
                        generator=generator,
                        latents=None,
                    )
            else:
                videos_bcthw = self._coerce_videos_to_bcthw(videos, height=height, width=width)
                videos_bcthw = videos_bcthw.to(device=device, dtype=self.vae.dtype, non_blocking=True)
                num_frames_in = int(videos_bcthw.shape[2])

                if num_frames_out is None:
                    if gt_future_videos is not None and torch.is_tensor(gt_future_videos):
                        gt_t_dim = gt_future_videos.shape[1] if gt_future_videos.shape[2] == 3 else gt_future_videos.shape[2]
                        num_frames_out = num_frames_in + int(gt_t_dim)
                    else:
                        num_frames_out = num_frames_in
                    num_frames_out = max(int(num_frames_out), int(min_frames_out_for_future))

                num_cond_latent_frames = min(
                    (int(num_frames_out) - 1) // temporal_factor + 1,
                    (num_frames_in - 1) // temporal_factor + 1,
                )

                if train_flow_matching_only and gt_future_videos is not None:
                    # A1: Convert future video on GPU and run ONE batched VAE encode
                    gt = gt_future_videos.to(device=device, non_blocking=True)
                    if gt.ndim == 5 and gt.shape[2] == 3:
                        gt_bcthw = self._gpu_btchw_to_bcthw_neg1_1(gt, height=height, width=width, scale_01_to_neg1_1=True)
                    elif gt.ndim == 5 and gt.shape[1] == 3:
                        gt_bcthw = gt.float()
                    else:
                        raise ValueError(f"gt_future_videos must be (B,T,3,H,W) or (B,3,T,H,W), got {tuple(gt.shape)}")
                    full_bcthw = torch.cat([videos_bcthw.to(dtype=gt_bcthw.dtype), gt_bcthw], dim=2)
                    latents, cond_latents, cond_mask, cond_indicator, gt_latents_norm = (
                        self._prepare_latents_single_vae_pass(
                            full_bcthw=full_bcthw,
                            batch_size=b,
                            num_frames_in=num_frames_in,
                            num_frames_out=int(num_frames_out),
                            device=device,
                            generator=generator,
                        )
                    )
                else:
                    num_channels_latents = int(self.transformer.config.in_channels) - 1
                    latents, cond_latents, cond_mask, cond_indicator = self.prepare_latents(
                        video=videos_bcthw,
                        batch_size=b,
                        num_channels_latents=num_channels_latents,
                        height=height,
                        width=width,
                        num_frames_in=num_frames_in,
                        num_frames_out=int(num_frames_out),
                        dtype=torch.float32,
                        device=device,
                        generator=generator,
                        latents=None,
                    )

            cond_timestep = torch.ones_like(cond_indicator) * float(conditional_frame_timestep)
            cond_mask_t = cond_mask.to(transformer_dtype)
            cond_latents_t = cond_latents.to(transformer_dtype)
            cond_indicator_t = cond_indicator.to(transformer_dtype)
            cond_timestep_t = cond_timestep.to(transformer_dtype)
            padding_mask = None if self.fast_cosmos_ops else latents.new_zeros(1, 1, height, width, dtype=transformer_dtype)

            # Pass #1: Extract layer-`extract_layer` features for ActionDiT conditioning.
            if not need_generate and capture_step_index == 0:
                sigma_0 = self._get_sigma0()
                sigma_t = latents.new_full((1,), sigma_0, dtype=transformer_dtype)
                in_latents = (cond_mask_t * cond_latents_t + (1 - cond_mask_t) * latents.to(transformer_dtype)).to(
                    transformer_dtype
                )
                in_timestep = (cond_indicator_t * cond_timestep_t + (1 - cond_indicator_t) * sigma_t).to(
                    transformer_dtype
                )

                # A2: Hook/output is detached when `detach=True` and model_out is unused ->
                # run Pass #1 under no_grad and early-exit right after `extract_layer`!
                # CRITICAL: Disable autocast weight caching during no_grad Pass #1 and clear
                # the cache afterward so detached BF16 weight casts of FP32 master weights
                # cannot leak into grad-enabled Pass #2 (would cause grad=None under DDP).
                pass1_ctx = torch.no_grad() if detach else torch.enable_grad()
                cuda_ac_enabled = torch.is_autocast_enabled("cuda")
                pass1_ac_ctx = torch.autocast(
                    "cuda",
                    dtype=transformer_dtype,
                    enabled=cuda_ac_enabled,
                    cache_enabled=False,
                )
                with pass1_ctx, pass1_ac_ctx:
                    if self.fast_cosmos_ops and self.pass1_early_exit:
                        hidden = fast_cosmos_forward(
                            self.transformer,
                            hidden_states=in_latents,
                            condition_mask=cond_mask_t,
                            timestep=in_timestep,
                            encoder_hidden_states=prompt_embeds,
                            padding_mask=None,
                            is_zero_padding_mask=True,
                            stop_after_layer=self.extract_layer,
                            num_checkpoint_layers=0,
                        )
                    elif self.pass1_early_exit:
                        hidden = vanilla_cosmos_early_exit(
                            self.transformer,
                            hidden_states=in_latents,
                            condition_mask=cond_mask_t,
                            timestep=in_timestep,
                            encoder_hidden_states=prompt_embeds,
                            padding_mask=padding_mask,
                            stop_after_layer=self.extract_layer,
                        )
                    else:
                        if self._hook_handle is None:
                            self._register_hook()
                        self._cached_hidden.clear()
                        self._capture_hidden_enabled = True
                        if self.fast_cosmos_ops:
                            _ = fast_cosmos_forward(
                                self.transformer,
                                hidden_states=in_latents,
                                condition_mask=cond_mask_t,
                                timestep=in_timestep,
                                encoder_hidden_states=prompt_embeds,
                                padding_mask=None,
                                is_zero_padding_mask=True,
                                return_dict=False,
                                num_checkpoint_layers=0,
                            )[0]
                        else:
                            _ = self.transformer(
                                hidden_states=in_latents,
                                condition_mask=cond_mask_t,
                                timestep=in_timestep,
                                encoder_hidden_states=prompt_embeds,
                                padding_mask=padding_mask,
                                return_dict=False,
                            )[0]
                        self._capture_hidden_enabled = False
                        if len(self._cached_hidden) == 0:
                            raise RuntimeError(
                                "No transformer hidden captured. Your transformer may not expose `transformer_blocks`, "
                                "or `extract_layer` is not a valid block index."
                            )
                        hidden = self._cached_hidden[-1]
                        self._cached_hidden.clear()
                if detach and cuda_ac_enabled:
                    torch.clear_autocast_cache()
            else:
                # Multi-step generation / pixel-loss path (legacy fallback)
                if self._hook_handle is None:
                    self._register_hook()
                self._cached_hidden.clear()
                self._capture_hidden_enabled = True

                steps_for_hidden = int(num_inference_steps) if need_generate else max(1, int(capture_step_index) + 1)
                self.scheduler.set_timesteps(steps_for_hidden, device=device)
                timesteps = self.scheduler.timesteps

                stop_i = (len(timesteps) - 1) if need_generate else capture_step_index
                if stop_i < 0 or stop_i >= len(timesteps):
                    raise ValueError(f"stop_i={stop_i} out of range for {len(timesteps)} steps")

                scheduler_cfg = getattr(self.scheduler, "config", None)
                prediction_type = str(getattr(scheduler_cfg, "prediction_type", "")).lower() if scheduler_cfg is not None else ""
                use_flow_prediction = prediction_type == "flow_prediction"

                gt_velocity = None
                if use_flow_prediction:
                    gt_velocity = (latents - cond_latents).to(dtype=transformer_dtype) * cond_mask_t

                hidden_first: Optional[torch.Tensor] = None
                for i, t in enumerate(timesteps):
                    sigma_t = self.scheduler.sigmas[i].to(device=device, dtype=transformer_dtype).reshape(1)
                    in_latents = (cond_mask_t * cond_latents_t + (1 - cond_mask_t) * latents.to(transformer_dtype)).to(
                        transformer_dtype
                    )
                    in_timestep = (cond_indicator_t * cond_timestep_t + (1 - cond_indicator_t) * sigma_t).to(
                        transformer_dtype
                    )

                    if self.fast_cosmos_ops:
                        model_out = fast_cosmos_forward(
                            self.transformer,
                            hidden_states=in_latents,
                            condition_mask=cond_mask_t,
                            timestep=in_timestep,
                            encoder_hidden_states=prompt_embeds,
                            padding_mask=None,
                            is_zero_padding_mask=True,
                            return_dict=False,
                            num_checkpoint_layers=self._get_effective_checkpoint_layers(),
                        )[0]
                    else:
                        model_out = self.transformer(
                            hidden_states=in_latents,
                            condition_mask=cond_mask_t,
                            timestep=in_timestep,
                            encoder_hidden_states=prompt_embeds,
                            padding_mask=padding_mask,
                            return_dict=False,
                        )[0]

                    if gt_velocity is not None:
                        model_out = gt_velocity + model_out * (1 - cond_mask_t)

                    if i == 0 and hidden_first is None and len(self._cached_hidden) > 0:
                        hidden_first = self._cached_hidden[-1]
                        self._capture_hidden_enabled = False

                    if need_generate:
                        latents = self.scheduler.step(model_out, t, latents, return_dict=False)[0]

                    if i == stop_i:
                        break

                if len(self._cached_hidden) == 0:
                    raise RuntimeError(
                        "No transformer hidden captured. Your transformer may not expose `transformer_blocks`, "
                        "or `extract_layer` is not a valid block index."
                    )

                hidden = hidden_first if hidden_first is not None else self._cached_hidden[-1]
                self._cached_hidden.clear()

            # Optional future-video prediction + auxiliary supervision loss (Pass #2)
            future_loss = None
            pred_video = None
            if has_future_target or return_pred_future_video:
                need_decode = bool(return_pred_future_video) or (
                    has_future_target and (loss_type is not None) and (loss_type not in ("latent_mse",) + flow_matching_types)
                )
                pred_video_full = None
                if need_decode:
                    pred_video_full = self._decode_latents_to_video(latents)  # (B,T,3,H,W)
                    if return_pred_future_video:
                        pred_video = pred_video_full

                if has_future_target:
                    loss_type = loss_type or "pixel_l1"

                    if loss_type in flow_matching_types:
                        # gt_latents_norm was already computed by B1 (precomputed) or A1 (single GPU VAE pass).
                        if gt_latents_norm is None:
                            gt = gt_future_videos.to(device=device, non_blocking=True)
                            if gt.ndim == 5 and gt.shape[2] == 3:
                                gt_bcthw = self._gpu_btchw_to_bcthw_neg1_1(gt, height=height, width=width, scale_01_to_neg1_1=True)
                            elif gt.ndim == 5 and gt.shape[1] == 3:
                                gt_bcthw = gt.float()
                            else:
                                raise ValueError(f"gt_future_videos must be (B,T,3,H,W) or (B,3,T,H,W), got {tuple(gt.shape)}")
                            full_bcthw = torch.cat([videos_bcthw.to(dtype=gt_bcthw.dtype), gt_bcthw], dim=2)
                            if int(full_bcthw.shape[2]) < min_frames_out_for_future:
                                n_pad = int(min_frames_out_for_future - int(full_bcthw.shape[2]))
                                last = full_bcthw[:, :, -1:, :, :].repeat(1, 1, n_pad, 1, 1)
                                full_bcthw = torch.cat([full_bcthw, last], dim=2)
                            with torch.no_grad():
                                gt_latents_norm = self._encode_video_to_latents_norm(full_bcthw)

                        # Pure Python int (zero GPU->CPU .item() sync!)
                        cond_count = int(num_cond_latent_frames)
                        pred_latents_future = latents[:, :, cond_count:]
                        gt_latents_future = gt_latents_norm[:, :, cond_count : cond_count + pred_latents_future.shape[2]]

                        if pred_latents_future.numel() == 0 or gt_latents_future.numel() == 0:
                            future_loss = torch.tensor(0.0, device=latents.device, dtype=latents.dtype)
                        else:
                            T_sup = min(int(pred_latents_future.shape[2]), int(gt_latents_future.shape[2]))
                            x0_future = gt_latents_future[:, :, :T_sup].to(device=latents.device, dtype=torch.float32)

                            B_fm = latents.shape[0]
                            fm_cfg = _get_cfg_value(cosmos_cfg, "flow_matching", None)
                            time_dist = str(_get_cfg_value(fm_cfg, "time_distribution", "logit_normal")) if fm_cfg else "logit_normal"
                            _hsr = _get_cfg_value(fm_cfg, "high_sigma_ratio", 0.05) if fm_cfg else 0.05
                            _hsm = _get_cfg_value(fm_cfg, "high_sigma_min", 0.98) if fm_cfg else 0.98
                            high_sigma_ratio = None if _hsr is None else float(_hsr)
                            high_sigma_min = None if _hsm is None else float(_hsm)

                            if time_dist == "logit_normal":
                                t = torch.sigmoid(torch.randn((B_fm,), device=latents.device, dtype=torch.float32))
                            else:
                                t = torch.rand((B_fm,), device=latents.device, dtype=torch.float32)

                            if high_sigma_ratio is not None and high_sigma_ratio > 0:
                                high_mask = torch.rand((B_fm,), device=latents.device) < high_sigma_ratio
                                high_t = torch.rand((B_fm,), device=latents.device, dtype=torch.float32) * (1.0 - high_sigma_min) + high_sigma_min
                                t = torch.where(high_mask, high_t, t)

                            t = t.view(B_fm, 1, 1, 1, 1)

                            z_future = torch.randn_like(x0_future)
                            xt_future = (1.0 - t) * x0_future + t * z_future

                            xt_full = torch.randn_like(latents.float())
                            xt_full[:, :, cond_count : cond_count + T_sup] = xt_future

                            t_B1T11 = latents.new_zeros(cond_indicator.shape, dtype=torch.float32)
                            t_B1T11[:, :, cond_count : cond_count + T_sup] = t
                            t_B1T11 = t_B1T11.to(dtype=transformer_dtype)

                            in_latents_fm = (cond_mask_t * cond_latents_t + (1 - cond_mask_t) * xt_full.to(transformer_dtype)).to(
                                transformer_dtype
                            )
                            in_timestep_fm = (cond_indicator_t * cond_timestep_t + (1 - cond_indicator_t) * t_B1T11).to(
                                transformer_dtype
                            )

                            if self.fast_cosmos_ops:
                                v_pred = fast_cosmos_forward(
                                    self.transformer,
                                    hidden_states=in_latents_fm,
                                    condition_mask=cond_mask_t,
                                    timestep=in_timestep_fm,
                                    encoder_hidden_states=prompt_embeds,
                                    padding_mask=None,
                                    is_zero_padding_mask=True,
                                    return_dict=False,
                                    stop_after_layer=None,
                                    num_checkpoint_layers=self._get_effective_checkpoint_layers(),
                                )[0]
                            else:
                                v_pred = self.transformer(
                                    hidden_states=in_latents_fm,
                                    condition_mask=cond_mask_t,
                                    timestep=in_timestep_fm,
                                    encoder_hidden_states=prompt_embeds,
                                    padding_mask=padding_mask,
                                    return_dict=False,
                                )[0]

                            v_tgt_future = (z_future - x0_future).to(device=v_pred.device, dtype=v_pred.dtype)
                            v_pred_future = v_pred[:, :, cond_count : cond_count + T_sup]
                            future_loss = F.mse_loss(v_pred_future.float(), v_tgt_future.float())

                    elif loss_type == "latent_mse":
                        gt = gt_future_videos.to(device=device, non_blocking=True)
                        if gt.ndim == 5 and gt.shape[2] == 3:
                            gt_bcthw = gt.permute(0, 2, 1, 3, 4).contiguous()
                        elif gt.ndim == 5 and gt.shape[1] == 3:
                            gt_bcthw = gt
                        else:
                            raise ValueError(f"gt_future_videos must be (B,T,3,H,W) or (B,3,T,H,W), got {tuple(gt.shape)}")
                        full_bcthw = torch.cat([videos_bcthw.to(dtype=gt_bcthw.dtype), gt_bcthw], dim=2)
                        with torch.no_grad():
                            gt_latents_norm = self._encode_video_to_latents_norm(full_bcthw)
                        cond_count = int(num_cond_latent_frames)
                        pred_latents_future = latents[:, :, cond_count:]
                        gt_latents_future = gt_latents_norm[:, :, cond_count : cond_count + pred_latents_future.shape[2]]
                        if pred_latents_future.numel() == 0 or gt_latents_future.numel() == 0:
                            future_loss = torch.tensor(0.0, device=latents.device, dtype=latents.dtype)
                        else:
                            future_loss = F.mse_loss(
                                pred_latents_future.float(),
                                gt_latents_future.to(pred_latents_future.device, dtype=torch.float32),
                            )
                    else:
                        if pred_video_full is None:
                            future_loss = torch.tensor(0.0, device=latents.device, dtype=latents.dtype)
                        else:
                            gt = gt_future_videos
                            if gt.ndim == 5 and gt.shape[1] == 3 and gt.shape[2] != 3:
                                gt = gt.permute(0, 2, 1, 3, 4).contiguous()
                            tf = int(gt.shape[1])
                            if pred_video_full.shape[1] >= 1 + tf:
                                pred_future = pred_video_full[:, 1 : 1 + tf]
                            else:
                                pred_future = pred_video_full[:, -tf:]
                            gt_pix = gt.to(pred_future.device, dtype=pred_future.dtype)
                            if loss_type in ("pixel_mse", "mse"):
                                future_loss = F.mse_loss(pred_future, gt_pix)
                            else:
                                future_loss = torch.abs(pred_future - gt_pix).mean()

            if detach:
                hidden = hidden.detach()
                if pred_video is not None:
                    pred_video = pred_video.detach()

            if has_future_target or return_pred_future_video:
                return hidden, pred_video, future_loss  # type: ignore[return-value]

            return hidden


class _Cosmos25_Interface(nn.Module):
    """
    Interface wrapper around Cosmos25FeatureExtractor.

    Expected usage pattern:
      inputs = build_cosmos_inputs(images=batch_images, instructions=instructions)
      out = self(**inputs, output_hidden_states=True, return_dict=True)
      out.hidden_states -> list[Tensor] each (B, S, D)
    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        super().__init__()
        self.config = config

        cosmos_cfg = getattr(config.framework, "cosmos25", None) if config is not None else None
        if cosmos_cfg is None:
            cosmos_cfg = {}

        model_id = cosmos_cfg.get("model_id_or_path", None) or cosmos_cfg.get("base_model", None)
        if not model_id:
            raise ValueError("Cosmos25 backend requires `framework.cosmos25.model_id_or_path`")

        self.extract_layer = int(cosmos_cfg.get("extract_layer", 19))
        self.max_sequence_length = int(cosmos_cfg.get("max_sequence_length", 512))
        self.revision = cosmos_cfg.get("revision", "diffusers/base/post-trained")
        self.local_files_only = bool(cosmos_cfg.get("local_files_only", True))
        self.trainable = bool(cosmos_cfg.get("trainable", False))

        dtype_str = cosmos_cfg.get("torch_dtype", "bfloat16")
        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
            str(dtype_str).lower(), torch.bfloat16
        )

        self.extractor = Cosmos25FeatureExtractor(
            model_id_or_path=model_id,
            revision=self.revision,
            torch_dtype=torch_dtype,
            local_files_only=self.local_files_only,
            extract_layer=self.extract_layer,
            max_sequence_length=self.max_sequence_length,
            trainable=self.trainable,
            device=cosmos_cfg.get("device", None),
            config=config,
        )

        # Try to set vl_hidden_dim in config if missing
        if config is not None and getattr(config.framework.cosmos25, "vl_hidden_dim", None) in (None, 0):
            hs = self.extractor.hidden_size
            if hs is not None:
                config.framework.cosmos25.vl_hidden_dim = int(hs)

    @property
    def device(self) -> torch.device:
        return self.extractor.device

    def set_gradient_checkpointing(self, num_layers: int) -> None:
        self.extractor.set_gradient_checkpointing(num_layers)

    def offload_vae(self) -> int:
        return self.extractor.offload_vae()

    def offload_vae_decoder(self) -> float:
        return self.extractor.offload_vae_decoder()

    @staticmethod
    def _to_chw_float01(x) -> torch.Tensor:
        """
        Accept PIL / numpy(HWC) / torch(CHW or HWC) and return torch float tensor in CHW, normalized to [0,1].
        """
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu()
            if t.ndim == 3 and t.shape[0] in (1, 3, 4):  # CHW
                if t.shape[0] == 4:
                    t = t[:3]
            elif t.ndim == 3 and t.shape[-1] in (1, 3, 4):  # HWC
                if t.shape[-1] == 4:
                    t = t[..., :3]
                t = t.permute(2, 0, 1).contiguous()
            else:
                raise ValueError(f"Unsupported torch image shape {tuple(t.shape)}; expected CHW or HWC.")
            t = t.float()
            if t.max() > 1.0:
                t = t / 255.0
            return t.contiguous()

        if isinstance(x, np.ndarray):
            arr = x
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, None], 3, axis=2)
            if arr.ndim != 3:
                raise ValueError(f"Expected numpy image with shape (H,W,C), got {arr.shape}")
            if arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.shape[2] != 3:
                raise ValueError(f"Expected RGB image, got shape={arr.shape}")
            t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().float()
            if t.max() > 1.0:
                t = t / 255.0
            return t.contiguous()

        # PIL.Image.Image or compatible
        arr = np.array(x, dtype=np.uint8)  # (H,W,3)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB image, got shape={arr.shape}")
        t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0
        return t.contiguous()

    def build_cosmos_inputs(
        self,
        images: Sequence[Sequence[Any]],
        instructions: Sequence[str],
        **kwargs,
    ) -> dict:
        """
        Convert multi-frame images + instruction into Cosmos inputs.

        `images` is a list of lists: images[b] = [frame_0, frame_1, ..., frame_T-1]
        where frames are ordered temporally after pixel-space downsampling.

        Frame 0 is used as the conditioning frame (videos), and the remaining
        frames are future frames for video flow-matching supervision (future_videos).
        """

        if len(images) != len(instructions):
            raise ValueError("images and instructions must have the same batch size")

        all_cond = []      # frame 0 per sample
        all_future = []    # frames 1..T-1 per sample
        n_future = None

        for views in images:
            if not isinstance(views, (list, tuple)) or len(views) == 0:
                raise ValueError("Each sample must provide at least 1 view image")

            chw_frames = [self._to_chw_float01(v) for v in views]

            all_cond.append(chw_frames[0])
            if len(chw_frames) > 1:
                future = torch.stack(chw_frames[1:], dim=0)  # (T_f, C, H, W)
                all_future.append(future)
                if n_future is None:
                    n_future = future.shape[0]

        # videos (condition): (B, T=1, C, H, W)
        videos = torch.stack(all_cond, dim=0).unsqueeze(1)
        height, width = int(videos.shape[-2]), int(videos.shape[-1])

        # future_videos: (B, T_f, C, H, W) or None
        future_videos = None
        if len(all_future) > 0:
            future_videos = torch.stack(all_future, dim=0)  # (B, T_f, C, H, W)

        return {
            "prompts": list(instructions),
            "videos": videos,
            "height": height,
            "width": width,
            "future_videos": future_videos,
        }

    @staticmethod
    def _hidden_to_bsd(hidden: torch.Tensor) -> torch.Tensor:
        """
        Normalize different possible hidden shapes to (B, S, D) for DiT conditioning.
        Supported:
          - (B, S, D): returned as-is
          - (B, C, T, H, W): flattened to tokens (S=T*H*W), D=C
        """
        if hidden.ndim == 3:
            return hidden
        if hidden.ndim == 5:
            b, c, t, h, w = hidden.shape
            x = hidden.permute(0, 2, 3, 4, 1).contiguous().view(b, t * h * w, c)
            return x
        raise ValueError(f"Unsupported hidden shape {tuple(hidden.shape)}; expected 3D or 5D tensor.")

    def forward(
        self,
        *,
        prompts: Union[str, List[str]],
        videos: Optional[torch.Tensor] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        output_hidden_states: bool = True,
        return_dict: bool = True,
        future_videos: Optional[torch.Tensor] = None,
        video_uint8: Optional[torch.Tensor] = None,
        vae_latents_mean: Optional[torch.Tensor] = None,
        vae_frame0_std: Optional[torch.Tensor] = None,
        compute_future_loss: bool = True,
        predict_future: bool = False,
        **kwargs,
    ):
        _ = kwargs

        future_loss = None
        pred_future_video = None

        cosmos_cfg = getattr(self.config.framework, "cosmos25", None) if self.config is not None else None
        conditional_frame_timestep = float(getattr(cosmos_cfg, "conditional_frame_timestep", 0.001)) if cosmos_cfg is not None else 0.001

        # Compute training-time num_frames_out from config so that eval latent
        # shape matches training (video_delta_indices + action_video_freq_ratio).
        train_num_frames_out = None
        if cosmos_cfg is not None and self.config is not None:
            data_cfg = getattr(getattr(self.config, "datasets", None), "vla_data", None)
            if data_cfg is not None:
                video_delta = getattr(data_cfg, "video_delta_indices", None)
                if video_delta is not None:
                    n_raw = len(video_delta)
                    ratio = int(getattr(data_cfg, "action_video_freq_ratio", 1))
                    train_num_frames_out = len(range(0, n_raw, ratio))

        has_future_in = (
            vae_latents_mean is not None
            or (video_uint8 is not None and int(video_uint8.shape[1]) > 1)
            or (future_videos is not None)
        )
        want_future_out = predict_future or (compute_future_loss and has_future_in)
        future_steps = int(getattr(cosmos_cfg, "future_num_inference_steps", 2)) if cosmos_cfg is not None else 2

        extractor_out = self.extractor(
            prompts=prompts,
            videos=videos,
            height=height,
            width=width,
            detach=True,
            gt_future_videos=future_videos if compute_future_loss else None,
            video_uint8=video_uint8,
            vae_latents_mean=vae_latents_mean,
            vae_frame0_std=vae_frame0_std,
            compute_future_loss=compute_future_loss,
            return_pred_future_video=False,
            num_inference_steps=future_steps if want_future_out else 1,
            num_frames_out=train_num_frames_out,
            conditional_frame_timestep=conditional_frame_timestep,
        )
        if isinstance(extractor_out, tuple):
            hidden, pred_future_video, future_loss = extractor_out
        else:
            hidden = extractor_out

        bsd = self._hidden_to_bsd(hidden)

        out = BackboneOutput(hidden_states=[bsd], future_video_loss=future_loss, pred_future_video=pred_future_video)
        return out


