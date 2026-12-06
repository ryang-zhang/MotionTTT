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

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from DiT4DiT.model.modules.vlm.prompt_cache import cached_prompt_batch
from DiT4DiT.model.masked_losses import complete_latent_mask, valid_element_mean


def _exists(v) -> bool:
    return v is not None


class _EarlyExitAfterExtract(RuntimeError):
    """Internal control flow used to stop the frozen Cosmos backbone early."""

    def __init__(self, hidden: torch.Tensor):
        super().__init__("Cosmos feature extraction completed")
        self.hidden = hidden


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
        cache_projected_prompt_embeds: bool = False,
        projected_prompt_cache_size: int = 4,
        early_exit_after_extract: bool = False,
        load_text_encoder: bool = True,
        feature_forward_no_grad: bool = True,
        compile_frozen_backbone: bool = False,
        vae_encode_batch_size: int = 32,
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
        self.cache_projected_prompt_embeds = bool(cache_projected_prompt_embeds)
        self.projected_prompt_cache_size = int(projected_prompt_cache_size)
        self.early_exit_after_extract = bool(early_exit_after_extract)
        self.feature_forward_no_grad = bool(feature_forward_no_grad)
        self.compile_frozen_backbone = bool(compile_frozen_backbone)
        self.vae_encode_batch_size = int(vae_encode_batch_size)
        if self.projected_prompt_cache_size <= 0:
            raise ValueError("projected_prompt_cache_size must be positive")
        if self.vae_encode_batch_size <= 0:
            raise ValueError("vae_encode_batch_size must be positive")
        self._compiled_early_exit_fn = None
        self._compiled_early_exit_layer = None
        self._compiled_vae_single_frame_fn = None

        if safety_checker is None:
            safety_checker = _DefaultDummySafetyChecker()

        # Passing None skips these components inside Diffusers' loader, avoiding
        # the startup memory/IO cost of loading the 7B encoder just to delete it.
        pipeline_kwargs = {} if load_text_encoder else {"text_encoder": None, "tokenizer": None}
        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            model_id_or_path,
            revision=revision,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
            safety_checker=safety_checker,
            **pipeline_kwargs,
        )

        if load_text_encoder:
            self.text_encoder = pipe.text_encoder
            self.tokenizer = pipe.tokenizer
        self.transformer = pipe.transformer
        self.vae = pipe.vae
        self.scheduler = pipe.scheduler
        self.video_processor = pipe.video_processor

        self._projected_prompt_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        if self.cache_projected_prompt_embeds:
            if not bool(getattr(self.transformer.config, "use_crossattn_projection", False)):
                raise ValueError(
                    "cache_projected_prompt_embeds requires a Cosmos transformer "
                    "with use_crossattn_projection=True"
                )
            if not hasattr(self.transformer, "crossattn_proj"):
                raise ValueError(
                    "cache_projected_prompt_embeds requires transformer.crossattn_proj"
                )
            # Prompt embeddings are projected explicitly once per exact prompt below.
            # Keep the projection module (and its checkpoint keys), but prevent the
            # transformer from applying it again on every forward.
            self.transformer.register_to_config(use_crossattn_projection=False)

        self.latents_mean = getattr(pipe, "latents_mean", None)
        self.latents_std = getattr(pipe, "latents_std", None)
        self.vae_scale_factor_temporal = getattr(pipe, "vae_scale_factor_temporal", None)
        self.vae_scale_factor_spatial = getattr(pipe, "vae_scale_factor_spatial", None)

        self._hook_handle = None
        self._cached_hidden: List[torch.Tensor] = []
        # Used to freeze hidden capture at step 0 (so later denoising steps don't overwrite it)
        self._capture_hidden_enabled: bool = True
        self._early_exit_armed: bool = False
        self._register_hook()

        if _exists(device):
            self.to(device)

        # Free memory
        del pipe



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
        hook_handle = getattr(self, "_hook_handle", None)
        if _exists(hook_handle):
            try:
                hook_handle.remove()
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
            hidden = None
            if torch.is_tensor(out):
                hidden = out.detach()
            elif isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
                hidden = out[0].detach()
            if hidden is None:
                return
            self._cached_hidden.append(hidden)
            if getattr(self, "_early_exit_armed", False):
                self._capture_hidden_enabled = False
                raise _EarlyExitAfterExtract(hidden)

        self._hook_handle = target_layer.register_forward_hook(hook_fn)

    def _get_projected_prompt_embeds(
        self,
        prompt_list: Sequence[str],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return a batch of frozen cross-attention embeddings from a GPU LRU."""

        prompts = [str(prompt) for prompt in prompt_list]
        if not prompts:
            raise ValueError("Prompt batch must contain at least one item")

        batch_values: dict[str, torch.Tensor] = {}
        for prompt in dict.fromkeys(prompts):
            cached = self._projected_prompt_cache.pop(prompt, None)
            if cached is None or cached.device != device or cached.dtype != dtype:
                # Project unique prompts one at a time. Raw Cosmos 2.5 embeddings
                # are ~100k wide, so projecting a duplicated B*K batch would waste
                # substantial memory and compute.
                raw, _ = self.encode_prompt(
                    prompt=[prompt],
                    guidance_scale=1.0,
                    num_videos_per_prompt=1,
                    device=device,
                    dtype=dtype,
                    max_sequence_length=self.max_sequence_length,
                )
                with torch.no_grad():
                    cached = self.transformer.crossattn_proj(raw).detach().contiguous()
            batch_values[prompt] = cached
            self._projected_prompt_cache[prompt] = cached
            while len(self._projected_prompt_cache) > self.projected_prompt_cache_size:
                self._projected_prompt_cache.popitem(last=False)

        if len(set(prompts)) == 1:
            return batch_values[prompts[0]].expand(len(prompts), -1, -1)
        return torch.cat([batch_values[prompt] for prompt in prompts], dim=0)

    def _can_use_direct_early_exit(self) -> bool:
        """Return True when the Cosmos transformer supports direct prefix execution."""
        tr = getattr(self, "transformer", None)
        if tr is None:
            return False
        required = ("patch_embed", "rope", "time_embed", "transformer_blocks", "config")
        if not all(hasattr(tr, attr) for attr in required):
            return False
        cfg = tr.config
        if not hasattr(cfg, "patch_size") or not hasattr(cfg, "concat_padding_mask"):
            return False
        blocks = tr.transformer_blocks
        return isinstance(blocks, (list, nn.ModuleList)) and 0 <= self.extract_layer < len(blocks)

    def _forward_cosmos_early_exit_raw(
        self,
        hidden_states: torch.Tensor,
        condition_mask: Optional[torch.Tensor],
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run CosmosTransformer3DModel up through `extract_layer` without exception control flow."""
        tr = self.transformer
        batch_size, _, num_frames, height, width = hidden_states.shape

        if condition_mask is not None:
            hidden_states = torch.cat([hidden_states, condition_mask], dim=1)

        if tr.config.concat_padding_mask:
            pm = F.interpolate(padding_mask, size=(height, width), mode="nearest")
            hidden_states = torch.cat(
                [hidden_states, pm.unsqueeze(2).expand(batch_size, -1, num_frames, -1, -1)],
                dim=1,
            )

        image_rotary_emb = tr.rope(hidden_states, fps=None)
        extra_pos_emb = (
            tr.learnable_pos_embed(hidden_states)
            if getattr(tr.config, "extra_pos_embed_type", None)
            else None
        )

        p_t, p_h, p_w = tr.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        hidden_states = tr.patch_embed(hidden_states)
        hidden_states = hidden_states.flatten(1, 3)

        if timestep.ndim == 1:
            temb, embedded_timestep = tr.time_embed(hidden_states, timestep)
        elif timestep.ndim == 5:
            temb, embedded_timestep = tr.time_embed(hidden_states, timestep.flatten())
            temb = (
                temb.view(batch_size, post_patch_num_frames, 1, 1, -1)
                .expand(-1, -1, post_patch_height, post_patch_width, -1)
                .flatten(1, 3)
            )
            embedded_timestep = (
                embedded_timestep.view(batch_size, post_patch_num_frames, 1, 1, -1)
                .expand(-1, -1, post_patch_height, post_patch_width, -1)
                .flatten(1, 3)
            )
        else:
            raise ValueError(f"Unsupported timestep ndim={timestep.ndim}")

        if getattr(tr.config, "use_crossattn_projection", False):
            encoder_hidden_states = tr.crossattn_proj(encoder_hidden_states)

        for block in tr.transformer_blocks[: self.extract_layer + 1]:
            hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                embedded_timestep=embedded_timestep,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                extra_pos_emb=extra_pos_emb,
                attention_mask=None,
            )

        return hidden_states

    def _get_early_exit_fn(self, *, use_compile: bool):
        if not use_compile:
            return self._forward_cosmos_early_exit_raw
        # Remove the Python early-exit hook before compiling so Inductor traces
        # a single uninterrupted graph across blocks 0..extract_layer.
        hook_handle = getattr(self, "_hook_handle", None)
        if _exists(hook_handle):
            hook_handle.remove()
            self._hook_handle = None
        if (
            getattr(self, "_compiled_early_exit_fn", None) is None
            or getattr(self, "_compiled_early_exit_layer", None) != self.extract_layer
        ):
            self._compiled_early_exit_fn = torch.compile(
                self._forward_cosmos_early_exit_raw, mode="default"
            )
            self._compiled_early_exit_layer = self.extract_layer
        return self._compiled_early_exit_fn

    def _feature_transformer_early_exit(
        self,
        *,
        detach: bool,
        hidden_states: torch.Tensor,
        condition_mask: Optional[torch.Tensor],
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Run the frozen Cosmos prefix directly, optionally via `torch.compile`."""
        no_grad = detach and (
            getattr(self, "feature_forward_no_grad", True)
            or self.early_exit_after_extract
        )
        device_type = hidden_states.device.type
        grad_enabled = torch.is_grad_enabled() and not no_grad
        use_compile = (
            bool(getattr(self, "compile_frozen_backbone", False))
            and not grad_enabled
            and device_type == "cuda"
        )
        fn = self._get_early_exit_fn(use_compile=use_compile)
        with torch.set_grad_enabled(grad_enabled):
            with torch.autocast(
                device_type=device_type,
                dtype=torch.get_autocast_dtype(device_type),
                enabled=torch.is_autocast_enabled(device_type),
                cache_enabled=False if no_grad else torch.is_autocast_cache_enabled(),
            ):
                return fn(
                    hidden_states,
                    condition_mask,
                    timestep,
                    encoder_hidden_states,
                    padding_mask,
                )

    def _is_causal_wan_vae(self) -> bool:
        vae = getattr(self, "vae", None)
        return (
            vae is not None
            and type(vae).__name__ == "AutoencoderKLWan"
            and hasattr(vae, "encoder")
            and hasattr(vae, "quant_conv")
        )

    def _install_wan_single_frame_conv2d_fast_path(self) -> None:
        """Dispatch guarded T=1 WanCausalConv3d layers to algebraically exact F.conv2d."""
        if getattr(self, "_wan_conv2d_fast_path_installed", False):
            return
        import types
        for root_mod in (self.vae.encoder, self.vae.quant_conv):
            for mod in root_mod.modules():
                if type(mod).__name__ != "WanCausalConv3d":
                    continue
                if getattr(mod, "_orig_wan_forward", None) is not None:
                    continue
                orig_fwd = mod.forward
                mod._orig_wan_forward = orig_fwd

                def _fast_forward(m, x, cache_x=None):
                    if (
                        cache_x is None
                        and x.ndim == 5
                        and x.shape[2] == 1
                        and m.stride[0] == 1
                        and m._padding[4] == m.kernel_size[0] - 1
                        and m._padding[5] == 0
                    ):
                        pad_hw = (m._padding[2], m._padding[0])
                        out2d = F.conv2d(
                            x.squeeze(2),
                            m.weight[:, :, -1],
                            m.bias,
                            stride=m.stride[1:],
                            padding=pad_hw,
                            dilation=m.dilation[1:],
                            groups=m.groups,
                        )
                        return out2d.unsqueeze(2)
                    return m._orig_wan_forward(x, cache_x=cache_x)

                mod.forward = types.MethodType(_fast_forward, mod)
        self._wan_conv2d_fast_path_installed = True

    def _encode_wan_single_frame_moments(self, x: torch.Tensor) -> torch.Tensor:
        """Pure-functional single-frame Wan VAE encode (no cache clones or list mutations)."""
        self._install_wan_single_frame_conv2d_fast_path()
        return self.vae.quant_conv(self.vae.encoder(x, feat_cache=None))

    def _get_wan_single_frame_fn(self, *, use_compile: bool):
        if not use_compile:
            return self._encode_wan_single_frame_moments
        if getattr(self, "_compiled_vae_single_frame_fn", None) is None:
            self._compiled_vae_single_frame_fn = torch.compile(
                self._encode_wan_single_frame_moments, mode="default"
            )
        return self._compiled_vae_single_frame_fn

    def _feature_transformer_forward(self, *, detach: bool, need_generate: bool, **inputs):
        """Disable gradients only for the detached action-conditioning call."""
        if getattr(self, "_hook_handle", None) is None:
            self._register_hook()
        no_grad = detach and not need_generate and (
            getattr(self, "feature_forward_no_grad", True)
            or self.early_exit_after_extract
        )
        device_type = inputs["hidden_states"].device.type
        # A no_grad AMP pass must not cache detached weight casts that the
        # subsequent, differentiable video-supervision pass could reuse.
        with torch.set_grad_enabled(torch.is_grad_enabled() and not no_grad):
            with torch.autocast(
                device_type=device_type,
                dtype=torch.get_autocast_dtype(device_type),
                enabled=torch.is_autocast_enabled(device_type),
                cache_enabled=False if no_grad else torch.is_autocast_cache_enabled(),
            ):
                return self.transformer(**inputs)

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
        prompt_list = [prompt] if isinstance(prompt, str) else list(prompt)
        batch_size = len(prompt_list) if prompt_embeds is None else prompt_embeds.shape[0]

        if prompt_embeds is None:
            cached = cached_prompt_batch(
                self,
                prompt_list,
                device=device,
                dtype=dtype,
                num_videos_per_prompt=num_videos_per_prompt,
            )
            if cached is not None:
                return cached, negative_prompt_embeds

        if prompt_embeds is None:
            if not hasattr(self, "text_encoder"):
                raise RuntimeError(
                    "text_encoder is unavailable and no prompt embedding cache is loaded"
                )
            dtype = dtype or self.text_encoder.dtype
        else:
            dtype = dtype or prompt_embeds.dtype
        max_sequence_length = max_sequence_length or self.max_sequence_length

        if prompt_embeds is None:
            prompt_embeds = self._get_prompt_embeds(
                prompt_list, device=device, dtype=dtype, max_sequence_length=max_sequence_length
            )
            prompt_embeds = prompt_embeds.repeat_interleave(num_videos_per_prompt, dim=0)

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
        video_t = video.to(device=device, dtype=self.vae.dtype)
        if video_t.shape[1] == 3:
            video_bcthw = video_t
        else:
            # preprocess_video expects (B,T,C,H,W) and returns (B,C,T,H,W)
            video_bcthw = self.video_processor.preprocess_video(video_t, height=height, width=width)

        # Pad video in pixel space before VAE encode.
        # For the strictly causal AutoencoderKLWan, latent frames beyond the
        # conditioning prefix are multiplied by cond_mask=0 and discarded, so
        # encoding trailing zero-padded pixel frames does pure wasted work.
        temporal_factor = int(self.vae_scale_factor_temporal) if _exists(self.vae_scale_factor_temporal) else 1
        temporal_factor = max(1, temporal_factor)
        T_in_pix = int(video_bcthw.shape[2])
        is_causal_wan = self._is_causal_wan_vae()

        if is_causal_wan and T_in_pix < num_frames_out:
            if T_in_pix == 1:
                target_pix_frames = 1
            else:
                # Pad only to the end of the last conditioning temporal chunk.
                cond_chunks = (T_in_pix - 1 + temporal_factor - 1) // temporal_factor
                target_pix_frames = min(int(num_frames_out), 1 + temporal_factor * cond_chunks)
        else:
            target_pix_frames = max(T_in_pix, int(num_frames_out))

        if T_in_pix < target_pix_frames:
            n_pad = target_pix_frames - T_in_pix
            zero_pad = torch.zeros(
                (video_bcthw.shape[0], video_bcthw.shape[1], n_pad, video_bcthw.shape[3], video_bcthw.shape[4]),
                device=video_bcthw.device,
                dtype=video_bcthw.dtype,
            )
            video_to_encode = torch.cat([video_bcthw, zero_pad], dim=2)
        else:
            video_to_encode = video_bcthw

        # Encode conditioning frames in bounded-memory batches instead of B=1 loops.
        vae_batch_size = max(1, int(getattr(self, "vae_encode_batch_size", 32)))
        use_single_frame_fastpath = (
            is_causal_wan
            and int(video_to_encode.shape[2]) == 1
            and getattr(getattr(self.vae, "config", None), "patch_size", None) is None
            and not bool(getattr(self.vae, "use_tiling", False))
        )
        cond_latents_list = []
        if use_single_frame_fastpath:
            from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

            use_compile = (
                bool(getattr(self, "compile_frozen_backbone", False))
                and not torch.is_grad_enabled()
                and video_to_encode.is_cuda
            )
            encode_fn = self._get_wan_single_frame_fn(use_compile=use_compile)
            for start in range(0, batch_size, vae_batch_size):
                end = min(start + vae_batch_size, batch_size)
                moments = encode_fn(video_to_encode[start:end])
                if isinstance(generator, list):
                    for offset in range(end - start):
                        dist = DiagonalGaussianDistribution(moments[offset : offset + 1])
                        cond_latents_list.append(dist.sample(generator=generator[start + offset]))
                else:
                    dist = DiagonalGaussianDistribution(moments)
                    cond_latents_list.append(dist.sample(generator=generator))
        else:
            for start in range(0, batch_size, vae_batch_size):
                end = min(start + vae_batch_size, batch_size)
                if isinstance(generator, list):
                    for idx in range(start, end):
                        cond_latents_list.append(
                            self.vae.encode(video_to_encode[idx : idx + 1]).latent_dist.sample(
                                generator=generator[idx]
                            )
                        )
                else:
                    cond_latents_list.append(
                        self.vae.encode(video_to_encode[start:end]).latent_dist.sample(
                            generator=generator
                        )
                    )

        cond_latents = (
            cond_latents_list[0].to(dtype)
            if len(cond_latents_list) == 1
            else torch.cat(cond_latents_list, dim=0).to(dtype)
        )

        if self.latents_mean is None or self.latents_std is None:
            raise ValueError("VAE configuration must define both `latents_mean` and `latents_std`.")

        latents_mean = self.latents_mean.to(device=device, dtype=dtype)
        latents_std = self.latents_std.to(device=device, dtype=dtype)
        if latents_mean.ndim == 5 and latents_mean.shape[2] > cond_latents.shape[2]:
            latents_mean = latents_mean[:, :, : cond_latents.shape[2]]
        if latents_std.ndim == 5 and latents_std.shape[2] > cond_latents.shape[2]:
            latents_std = latents_std[:, :, : cond_latents.shape[2]]
        cond_latents = (cond_latents - latents_mean) / latents_std

        # Compute output latent shape
        T_out_lat = (num_frames_out - 1) // temporal_factor + 1

        H_lat = int(cond_latents.shape[-2])
        W_lat = int(cond_latents.shape[-1])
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

        # cond_latents should now already have the correct shape from VAE encode
        # Just ensure it matches shape_out
        if cond_latents.shape[2] != T_out_lat:
            # Truncate or pad if needed (should rarely happen)
            cond_latents_adjusted = latents.new_zeros(shape_out)
            T_copy = min(int(cond_latents.shape[2]), int(T_out_lat))
            cond_latents_adjusted[:, :, :T_copy] = cond_latents[:, :, :T_copy].to(dtype=dtype, device=device)
            cond_latents = cond_latents_adjusted

        _, _, T_lat, H_lat, W_lat = shape_out
        ones_padding = latents.new_ones((B, 1, T_lat, H_lat, W_lat))
        zeros_padding = latents.new_zeros((B, 1, T_lat, H_lat, W_lat))

        num_cond_latent_frames = min(T_lat, (num_frames_in - 1) // temporal_factor + 1)

        cond_indicator = latents.new_zeros(B, 1, T_lat, 1, 1)
        cond_indicator[:, :, 0:num_cond_latent_frames] = 1.0
        cond_mask = cond_indicator * ones_padding + (1.0 - cond_indicator) * zeros_padding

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

    def _coerce_videos_to_bcthw(self, videos: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
        if not isinstance(videos, torch.Tensor) or videos.ndim != 5:
            raise ValueError("`videos` must be a 5D torch.Tensor")

        if videos.dtype == torch.uint8:
            # Fast uint8 path: already transferred or ready for GPU bf16 normalization [-1, 1]
            if videos.shape[-1] == 3 and videos.shape[2] == height and videos.shape[3] == width:
                # (B, T, H, W, 3) -> (B, 3, T, H, W)
                return videos.permute(0, 4, 1, 2, 3).contiguous()
            if videos.shape[1] == 3 and videos.shape[3] == height and videos.shape[4] == width:
                return videos
            if videos.shape[2] == 3 and videos.shape[3] == height and videos.shape[4] == width:
                return videos.permute(0, 2, 1, 3, 4).contiguous()
            videos = videos.float().div(255.0)
            if videos.shape[-1] == 3:
                videos = videos.permute(0, 1, 4, 2, 3).contiguous()

        if videos.shape[1] == 3:
            return videos
        if videos.shape[2] == 3:
            if videos.shape[3] == height and videos.shape[4] == width:
                return videos.permute(0, 2, 1, 3, 4).mul(2.0).sub(1.0).contiguous()
            return self.video_processor.preprocess_video(videos, height=height, width=width)
        raise ValueError(f"Unsupported `videos` shape {tuple(videos.shape)}; expected (B,3,T,H,W) or (B,T,3,H,W).")

    def _masked_future_flow_loss(self, inputs, condition_mask, timestep, prompts,
                                 padding_mask, target, valid_future, cond_count):
        """Supervise only complete causal latent groups, without padded keys.

        Each rank executes the same group schedule. Empty local groups use a
        zero-weight dummy forward, retaining a graph for distributed training.
        """
        # DataLoader frame masks start on CPU; index_select requires indices
        # on the same device as the latent tensors, including non-empty groups.
        valid_future = valid_future.to(device=inputs.device, dtype=torch.bool)
        lengths = valid_future.long().sum(dim=1)
        numerator = inputs.new_zeros((), dtype=torch.float32)
        for length in range(1, target.shape[2] + 1):
            selected = torch.nonzero(lengths == length, as_tuple=False).flatten()
            has_targets = selected.numel() > 0
            if not has_targets:
                selected = torch.zeros(1, dtype=torch.long, device=inputs.device)
            end = cond_count + length
            pred = self.transformer(
                hidden_states=inputs.index_select(0, selected)[:, :, :end],
                condition_mask=condition_mask.index_select(0, selected)[:, :, :end],
                timestep=timestep.index_select(0, selected)[:, :, :end],
                encoder_hidden_states=prompts.index_select(0, selected),
                padding_mask=padding_mask, return_dict=False,
            )[0][:, :, cond_count:end]
            if has_targets:
                truth = target.index_select(0, selected)[:, :, :length]
                numerator = numerator + (pred.float() - truth.float()).square().sum()
            else:
                numerator = numerator + pred.float().sum() * 0.0
        elements_per_slot = target.shape[1] * target.shape[3] * target.shape[4]
        return valid_element_mean(numerator, valid_future.sum() * elements_per_slot)

    def forward(
        self,
        *,
        prompts: Union[str, List[str]],
        videos: torch.Tensor,
        height: int,
        width: int,
        num_inference_steps: int = 1,
        capture_step_index: int = 0,
        conditional_frame_timestep: float = 0.001,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        detach: bool = True,
        num_frames_out: Optional[int] = None,
        gt_future_videos: Optional[torch.Tensor] = None,  # (B,Tf,3,H,W) float in [0,1]
        return_pred_future_video: bool = False,
        fixed_seed: Optional[int] = None,
        video_frame_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` must be divisible by 16 but are {height} and {width}.")

        device = self.device
        transformer_dtype = self.transformer.dtype

        b = int(videos.shape[0])
        if isinstance(prompts, str):
            prompts_list: List[str] = [prompts] * b
        else:
            prompts_list = prompts
            if len(prompts_list) != b:
                raise ValueError(f"len(prompts)={len(prompts_list)} must match batch size B={b}")

        # Create fixed generator if seed is provided
        if fixed_seed is not None and generator is None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(fixed_seed)

        # Detached action-conditioning features never contribute gradients.
        # Use no_grad semantics (not inference_mode) so the trainable action
        # head can still save these ordinary tensors for its own backward pass.
        # Future-video supervision keeps its gradient path when requested;
        # an enclosing no_grad context must also remain effective.
        needs_grad = not detach or gt_future_videos is not None
        with torch.set_grad_enabled(torch.is_grad_enabled() and needs_grad):
            if self.cache_projected_prompt_embeds:
                prompt_embeds = self._get_projected_prompt_embeds(
                    prompts_list,
                    device=device,
                    dtype=transformer_dtype,
                )
            else:
                prompt_embeds, _ = self.encode_prompt(
                    prompt=prompts_list,
                    guidance_scale=1.0,
                    num_videos_per_prompt=1,
                    device=device,
                    max_sequence_length=self.max_sequence_length,
                )

            if isinstance(videos, torch.Tensor) and videos.dtype == torch.uint8:
                # Transfer compact uint8 (4x smaller PCIe H2D) and normalize directly on GPU.
                videos_gpu = videos.to(device=device, non_blocking=True)
                videos_bcthw = self._coerce_videos_to_bcthw(videos_gpu, height=height, width=width)
                if videos_bcthw.dtype == torch.uint8:
                    videos_bcthw = videos_bcthw.to(dtype=self.vae.dtype).mul_(2.0 / 255.0).sub_(1.0)
                else:
                    videos_bcthw = videos_bcthw.to(dtype=self.vae.dtype)
            else:
                videos_bcthw = self._coerce_videos_to_bcthw(videos, height=height, width=width)
                videos_bcthw = videos_bcthw.to(device=device, dtype=self.vae.dtype) ##[-1,1]
            num_frames_in = int(videos_bcthw.shape[2])
            # NOTE: Cosmos VAE is temporally downsampled (vae_scale_factor_temporal > 1).
            temporal_factor = int(getattr(self, "vae_scale_factor_temporal", 1) or 1)
            temporal_factor = max(1, temporal_factor)
            min_frames_out_for_future = 1 + temporal_factor

            if num_frames_out is None:
                if gt_future_videos is not None and torch.is_tensor(gt_future_videos):
                    # gt_future_videos: (B,T_f,3,H,W) or (B,3,T_f,H,W)
                    gt_t_dim = gt_future_videos.shape[1] if gt_future_videos.shape[2] == 3 else gt_future_videos.shape[2]
                    num_frames_out = num_frames_in + int(gt_t_dim)
                else:
                    num_frames_out = num_frames_in
                # Ensure enough output frames for at least one future latent slot
                num_frames_out = max(int(num_frames_out), int(min_frames_out_for_future))

            # If we need any future prediction/supervision, ensure enough output frames to create a future latent slot.
            # if (gt_future_videos is not None and torch.is_tensor(gt_future_videos)) or bool(return_pred_future_video):
            #     num_frames_out = max(int(num_frames_out), int(min_frames_out_for_future))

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
            padding_mask = latents.new_zeros(1, 1, height, width, dtype=transformer_dtype)

            self._cached_hidden.clear()
            self._capture_hidden_enabled = True

            # Resolve future loss type early so we can skip expensive sampling/decoding when training with
            # latent-space flow-matching loss only.
            loss_type = None
            if gt_future_videos is not None:
                cosmos_cfg = getattr(getattr(self, "config", None), "framework", None)
                cosmos_cfg = getattr(cosmos_cfg, "cosmos25", None) if cosmos_cfg is not None else None
                if cosmos_cfg is not None:
                    if isinstance(cosmos_cfg, dict):
                        loss_type = str(cosmos_cfg.get("future_loss_type", "pixel_l1")).lower()
                    else:
                        loss_type = str(getattr(cosmos_cfg, "future_loss_type", "pixel_l1")).lower()
                else:
                    loss_type = "pixel_l1"

            flow_matching_types = ("flow_matching", "latent_flow_matching", "rectified_flow", "rf")
            train_flow_matching_only = (gt_future_videos is not None) and (loss_type in flow_matching_types) and (not return_pred_future_video)

            # If we need generated video / future supervision, run the full denoising loop.
            # Otherwise, we can early-exit after `capture_step_index` (default 0).
            #
            # Match diffusers' Cosmos2.5 Predict pipeline behavior:
            # - Use UniPCMultistepScheduler with `prediction_type="flow_prediction"` + `use_flow_sigmas=True`
            # - Treat transformer output as velocity (a.k.a. flow) and replace conditioned frames with gt_velocity
            # For pure flow-matching training, we don't need to run the sampling loop or decode videos.
            need_generate = ((gt_future_videos is not None) or bool(return_pred_future_video)) and (not train_flow_matching_only)

            # If we aren't generating, only run enough steps to reach capture_step_index (usually 0).
            steps_for_hidden = int(num_inference_steps) if need_generate else max(1, int(capture_step_index) + 1)
            self.scheduler.set_timesteps(steps_for_hidden, device=device)
            timesteps = self.scheduler.timesteps

            stop_i = (len(timesteps) - 1) if need_generate else capture_step_index
            if stop_i < 0 or stop_i >= len(timesteps):
                raise ValueError(f"stop_i={stop_i} out of range for {len(timesteps)} steps")

            # Determine whether scheduler expects flow/velocity outputs.
            scheduler_cfg = getattr(self.scheduler, "config", None)
            prediction_type = str(getattr(scheduler_cfg, "prediction_type", "")).lower() if scheduler_cfg is not None else ""
            use_flow_prediction = prediction_type == "flow_prediction"

            # In diffusers pipeline_cosmos2_5_predict.py:
            #   gt_velocity = (latents - cond_latent) * cond_mask
            # where `latents` are the initial noise latents and `cond_latent` are the (padded) conditional latents.
            gt_velocity = None
            if use_flow_prediction:
                gt_velocity = (latents - cond_latents).to(dtype=transformer_dtype) * cond_mask_t

            hidden_first: Optional[torch.Tensor] = None
            for i, t in enumerate(timesteps):
                # NOTE: for Cosmos2.5 Predict with flow sigmas, scheduler.sigmas are mapped to [0,1]
                sigma_t = (
                    torch.tensor(self.scheduler.sigmas[i].item()).unsqueeze(0).to(device=device, dtype=transformer_dtype)
                )
                in_latents = cond_mask_t * cond_latents + (1 - cond_mask_t) * latents
                in_latents = in_latents.to(transformer_dtype)
                in_timestep = cond_indicator * cond_timestep + (1 - cond_indicator) * sigma_t

                if self.early_exit_after_extract and self._can_use_direct_early_exit():
                    if need_generate or gt_future_videos is not None or return_pred_future_video:
                        raise RuntimeError(
                            "early_exit_after_extract cannot be used while future-video "
                            "generation or supervision is enabled"
                        )
                    self._capture_hidden_enabled = False
                    self._early_exit_armed = False
                    hidden_first = self._feature_transformer_early_exit(
                        detach=detach,
                        hidden_states=in_latents,
                        condition_mask=cond_mask_t,
                        timestep=in_timestep,
                        encoder_hidden_states=prompt_embeds,
                        padding_mask=padding_mask,
                    )
                    if detach:
                        hidden_first = hidden_first.detach()
                    self._cached_hidden.append(hidden_first)
                    model_out = None
                else:
                    self._early_exit_armed = self.early_exit_after_extract
                    try:
                        model_out = self._feature_transformer_forward(
                            detach=detach,
                            need_generate=need_generate,
                            hidden_states=in_latents,
                            condition_mask=cond_mask_t,
                            timestep=in_timestep,
                            encoder_hidden_states=prompt_embeds,
                            padding_mask=padding_mask,
                            return_dict=False,
                        )[0]
                    except _EarlyExitAfterExtract as early_exit:
                        if need_generate or gt_future_videos is not None or return_pred_future_video:
                            raise RuntimeError(
                                "early_exit_after_extract cannot be used while future-video "
                                "generation or supervision is enabled"
                            ) from early_exit
                        hidden_first = early_exit.hidden
                        model_out = None
                    finally:
                        self._early_exit_armed = False

                # Replace conditional-frame velocity with gt_velocity (diffusers behavior)
                if gt_velocity is not None and model_out is not None:
                    model_out = gt_velocity + model_out * (1 - cond_mask_t)


                # Capture hidden from the FIRST transformer call and freeze capture afterwards.
                if i == 0 and hidden_first is None and len(self._cached_hidden) > 0:
                    hidden_first = self._cached_hidden[-1]
                    self._capture_hidden_enabled = False

                if model_out is None:
                    break

                # Only advance diffusion if we actually need generated video / future loss.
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

            # Optional future-video prediction + auxiliary supervision loss
            future_loss = None
            pred_video = None
            # gt_future_videos = None
            if gt_future_videos is not None or return_pred_future_video:
                # Only decode when needed:
                # - return_pred_future_video=True
                # - pixel-space supervision (pixel_l1 / pixel_mse)
                need_decode = bool(return_pred_future_video) or (
                    (gt_future_videos is not None) and (loss_type is not None) and (loss_type not in ("latent_mse",) + flow_matching_types)
                )
                pred_video_full = None
                if need_decode:
                    pred_video_full = self._decode_latents_to_video(latents)  # (B,T,3,H,W)
                    if return_pred_future_video:
                        pred_video = pred_video_full

                if gt_future_videos is not None:
                    # Keep video targets and their masks on the model device.
                    # Otherwise the latent validity indices remain on CPU and
                    # concatenating conditioning frames also copies them back.
                    gt = gt_future_videos.to(device=device)
                    if gt.ndim == 5 and gt.shape[2] == 3:
                        # (B,T,3,H,W) OK
                        pass
                    elif gt.ndim == 5 and gt.shape[1] == 3:
                        # (B,3,T,H,W) -> (B,T,3,H,W)
                        gt = gt.permute(0, 2, 1, 3, 4).contiguous()
                    else:
                        raise ValueError(f"gt_future_videos must be (B,T,3,H,W) or (B,3,T,H,W), got {tuple(gt.shape)}")

                    if video_frame_mask is not None:
                        video_frame_mask = video_frame_mask.to(device=gt.device, dtype=torch.bool)
                        expected = num_frames_in + gt.shape[1]
                        if video_frame_mask.shape != (gt.shape[0], expected):
                            raise ValueError("video_frame_mask must match conditioning + future pixel frames")
                        gt = torch.where(video_frame_mask[:, num_frames_in:, None, None, None], gt, torch.zeros_like(gt))

                    # Loss type: pixel_l1 | pixel_mse | latent_mse | flow_matching (latent-space)
                    # `loss_type` is resolved above to allow skipping sampling/decode in flow-matching-only training.
                    loss_type = loss_type or "pixel_l1"

                    if loss_type in flow_matching_types:
                        # Latent-space flow matching (rectified flow) loss, only on future latent frames.
                        #
                        # We construct x_t = (1 - t) * x0 + t * z, and train the model to predict velocity:
                        #   v*(x_t, t) = z - x0
                        # conditioned frames are masked out, and we only supervise future frames.

                        # Build full GT pixel video (B,3,T_in+T_f,H,W) and pad GT if needed so that
                        # VAE temporal downsampling produces at least one "future latent slot" (important when tf>1).
                        gt_bcthw = gt.permute(0, 2, 1, 3, 4).contiguous()
                        # gt 来自 dataloader，是 [0,1] 范围，需要转换到 [-1,1] 以匹配 videos_bcthw
                        if gt_bcthw.min() >= 0:
                            gt_bcthw = gt_bcthw * 2.0 - 1.0
                        full_bcthw = torch.cat([videos_bcthw.to(gt_bcthw.device, dtype=gt_bcthw.dtype), gt_bcthw], dim=2)

                        # Ensure we have enough *pixel* frames to create a future latent timestep.
                        temporal_factor = int(getattr(self, "vae_scale_factor_temporal", 1) or 1)
                        temporal_factor = max(1, temporal_factor)
                        min_full_frames = 1 + temporal_factor  # 2 latent timesteps in pixel domain
                        if int(full_bcthw.shape[2]) < int(min_full_frames):
                            n_pad = int(min_full_frames - int(full_bcthw.shape[2]))
                            last = full_bcthw[:, :, -1:, :, :].repeat(1, 1, n_pad, 1, 1)
                            full_bcthw = torch.cat([full_bcthw, last], dim=2)

                        with torch.no_grad():
                            gt_latents_norm = self._encode_video_to_latents_norm(full_bcthw)

                        cond_count = int(cond_indicator[0, 0, :, 0, 0].sum().item())
                        pred_latents_future = latents[:, :, cond_count:]
                        gt_latents_future = gt_latents_norm[:, :, cond_count : cond_count + pred_latents_future.shape[2]]

                        # If we still don't have a future latent to supervise, return 0.
                        if pred_latents_future.numel() == 0 or gt_latents_future.numel() == 0:
                            future_loss = torch.tensor(0.0, device=latents.device, dtype=latents.dtype)
                        else:
                            # Align lengths (just in case)
                            T_sup = min(int(pred_latents_future.shape[2]), int(gt_latents_future.shape[2]))
                            x0_future = gt_latents_future[:, :, :T_sup].to(device=latents.device, dtype=torch.float32)

                            B_fm = latents.shape[0]
                            # Read flow-matching config: time_distribution and high_sigma_strategy
                            fm_cfg = getattr(cosmos_cfg, "flow_matching", None) if cosmos_cfg is not None else None
                            time_dist = str(getattr(fm_cfg, "time_distribution", "logit_normal")) if fm_cfg else "logit_normal"
                            # high_sigma_ratio = float(getattr(fm_cfg, "high_sigma_ratio", 0.05)) if fm_cfg else 0.05
                            _hsr = getattr(fm_cfg, "high_sigma_ratio", 0.05) if fm_cfg else 0.05
                            _hsm = getattr(fm_cfg, "high_sigma_min", 0.98) if fm_cfg else 0.98
                            high_sigma_ratio = None if _hsr is None else float(_hsr)
                            high_sigma_min = None if _hsm is None else float(_hsm)

                            # Sample rectified-flow time t in [0,1]
                            if time_dist == "logit_normal":
                                # Logit-normal: t = sigmoid(N(0,1)), concentrates around t≈0.5
                                t = torch.sigmoid(torch.randn((B_fm,), device=latents.device, dtype=torch.float32))
                            else:
                                t = torch.rand((B_fm,), device=latents.device, dtype=torch.float32)

                            # High sigma strategy: force a fraction of samples to high noise (t close to 1)
                            if high_sigma_ratio is not None and high_sigma_ratio > 0:
                                high_mask = torch.rand((B_fm,), device=latents.device) < high_sigma_ratio
                                high_t = torch.rand((B_fm,), device=latents.device, dtype=torch.float32) * (1.0 - high_sigma_min) + high_sigma_min
                                t = torch.where(high_mask, high_t, t)

                            t = t.view(B_fm, 1, 1, 1, 1)  # (B,1,1,1,1) for latent broadcast

                            # Sample noise z
                            z_future = torch.randn_like(x0_future)

                            # x_t for future frames only
                            xt_future = (1.0 - t) * x0_future + t * z_future

                            # Build a full latent tensor for conditioning:
                            # - cond frames: pinned via in_latents mixing (cond_mask_t * cond_latents)
                            # - future frames: use x_t for supervised portion; fill the rest with noise
                            xt_full = torch.randn_like(latents[:, :, :, :, :].float())
                            xt_full[:, :, cond_count : cond_count + T_sup] = xt_future

                            # timestep tensor shaped like (B,1,T,1,1): cond frames use cond_timestep, future use t
                            t_B1T11 = latents.new_zeros(cond_indicator.shape, dtype=torch.float32)
                            t_B1T11[:, :, cond_count : cond_count + T_sup] = t  # broadcast over time slice
                            t_B1T11 = t_B1T11.to(dtype=transformer_dtype)

                            in_latents_fm = cond_mask_t * cond_latents + (1 - cond_mask_t) * xt_full.to(transformer_dtype)
                            in_timestep_fm = cond_indicator * cond_timestep + (1 - cond_indicator) * t_B1T11

                            target = z_future - x0_future
                            if video_frame_mask is None:
                                v_pred = self.transformer(
                                    hidden_states=in_latents_fm, condition_mask=cond_mask_t,
                                    timestep=in_timestep_fm, encoder_hidden_states=prompt_embeds,
                                    padding_mask=padding_mask, return_dict=False,
                                )[0]
                                future_loss = valid_element_mean(
                                    (v_pred[:, :, cond_count:cond_count + T_sup].float() - target.float()).square().sum(),
                                    target.numel(),
                                )
                            else:
                                latent_mask = complete_latent_mask(video_frame_mask, temporal_factor, gt_latents_norm.shape[2])
                                valid_future = latent_mask[:, cond_count:cond_count + T_sup]
                                future_loss = self._masked_future_flow_loss(
                                    in_latents_fm, cond_mask_t, in_timestep_fm, prompt_embeds,
                                    padding_mask, target, valid_future, cond_count,
                                )

                    elif loss_type == "latent_mse":
                        # Build full GT pixel video (B,3,T_in+T_f,H,W)
                        gt_bcthw = gt.permute(0, 2, 1, 3, 4).contiguous()
                        full_bcthw = torch.cat([videos_bcthw.to(gt_bcthw.device, dtype=gt_bcthw.dtype), gt_bcthw], dim=2)

                        with torch.no_grad():
                            gt_latents_norm = self._encode_video_to_latents_norm(full_bcthw)

                        # conditional latent frames count (from cond_indicator)
                        cond_count = int(cond_indicator[0, 0, :, 0, 0].sum().item())
                        pred_latents_future = latents[:, :, cond_count:]
                        gt_latents_future = gt_latents_norm[:, :, cond_count : cond_count + pred_latents_future.shape[2]]

                        if pred_latents_future.numel() == 0 or gt_latents_future.numel() == 0:
                            future_loss = torch.tensor(0.0, device=latents.device, dtype=latents.dtype)
                        else:
                            error = (pred_latents_future.float() - gt_latents_future.to(pred_latents_future.device, dtype=torch.float32)).square()
                            if video_frame_mask is None:
                                valid = torch.ones_like(error, dtype=torch.bool)
                            else:
                                valid = complete_latent_mask(video_frame_mask, self.vae_scale_factor_temporal,
                                                             gt_latents_norm.shape[2])[:, cond_count:cond_count + error.shape[2]]
                                valid = valid[:, None, :, None, None].expand_as(error)
                            future_loss = valid_element_mean(torch.where(valid, error, torch.zeros_like(error)).sum(), valid.sum())
                    else:
                        # Pixel supervision: only on future frames (skip t0)
                        if pred_video_full is None:
                            # Should not happen because pixel loss requires decode, but keep safe.
                            future_loss = torch.tensor(0.0, device=latents.device, dtype=latents.dtype)
                        else:
                            tf = int(gt.shape[1])
                            if pred_video_full.shape[1] >= 1 + tf:
                                pred_future = pred_video_full[:, 1 : 1 + tf]
                            else:
                                pred_future = pred_video_full[:, -tf:]
                            gt_pix = gt.to(pred_future.device, dtype=pred_future.dtype)
                            if loss_type in ("pixel_mse", "mse"):
                                error = (pred_future.float() - gt_pix.float()).square()
                            else:
                                error = torch.abs(pred_future.float() - gt_pix.float())
                            valid = (torch.ones_like(error, dtype=torch.bool) if video_frame_mask is None else
                                     video_frame_mask[:, num_frames_in:num_frames_in + tf, None, None, None].expand_as(error))
                            future_loss = valid_element_mean(torch.where(valid, error, torch.zeros_like(error)).sum(), valid.sum())

            if detach:
                hidden = hidden.detach()
                if pred_video is not None:
                    pred_video = pred_video.detach()

            if gt_future_videos is not None or return_pred_future_video:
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
        self.compute_future_video_loss = bool(
            cosmos_cfg.get("compute_future_video_loss", True)
        )
        cache_projected_prompt_embeds = bool(
            cosmos_cfg.get("cache_projected_prompt_embeds", False)
        )
        projected_prompt_cache_size = int(
            cosmos_cfg.get(
                "projected_prompt_cache_size",
                cosmos_cfg.get("prompt_cache_lru_size", 4),
            )
        )
        early_exit_after_extract = bool(
            cosmos_cfg.get("early_exit_after_extract", False)
        )
        if early_exit_after_extract and self.compute_future_video_loss:
            raise ValueError(
                "early_exit_after_extract requires compute_future_video_loss=false"
            )

        load_text_encoder = bool(cosmos_cfg.get("load_text_encoder", True))
        if not load_text_encoder and cosmos_cfg.get("prompt_embeds_path", None) in (None, "", "null"):
            raise ValueError("load_text_encoder=false requires a prompt_embeds_path cache")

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
            cache_projected_prompt_embeds=cache_projected_prompt_embeds,
            projected_prompt_cache_size=projected_prompt_cache_size,
            early_exit_after_extract=early_exit_after_extract,
            load_text_encoder=load_text_encoder,
            feature_forward_no_grad=bool(cosmos_cfg.get("feature_forward_no_grad", True)),
            compile_frozen_backbone=bool(cosmos_cfg.get("compile_frozen_backbone", False)),
            vae_encode_batch_size=int(cosmos_cfg.get("vae_encode_batch_size", 32)),
        )

        # Try to set vl_hidden_dim in config if missing
        if config is not None and getattr(config.framework.cosmos25, "vl_hidden_dim", None) in (None, 0):
            hs = self.extractor.hidden_size
            if hs is not None:
                config.framework.cosmos25.vl_hidden_dim = int(hs)

    @property
    def device(self) -> torch.device:
        return self.extractor.device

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
        video_frame_masks=None,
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

        # Fast uint8 path when action-only (no future video supervision): avoid per-frame float32 CPU conversion.
        fast_uint8_ok = (not self.compute_future_video_loss) and len(images) > 0
        if fast_uint8_ok:
            cond_u8 = []
            ref_shape = None
            for views in images:
                if not isinstance(views, (list, tuple)) or len(views) == 0:
                    raise ValueError("Each sample must provide at least 1 view image")
                v0 = views[0]
                if isinstance(v0, np.ndarray) and v0.dtype == np.uint8 and v0.ndim == 3 and v0.shape[2] == 3:
                    arr = v0
                elif not isinstance(v0, (torch.Tensor, np.ndarray)):
                    arr = np.asarray(v0, dtype=np.uint8)
                    if arr.ndim != 3 or arr.shape[2] != 3:
                        fast_uint8_ok = False
                        break
                else:
                    fast_uint8_ok = False
                    break
                if ref_shape is None:
                    ref_shape = arr.shape
                elif arr.shape != ref_shape:
                    fast_uint8_ok = False
                    break
                cond_u8.append(arr)
            if fast_uint8_ok:
                # (B, T=1, H, W, 3) uint8 -> pinned/transferred 4x faster and normalized on GPU.
                videos = torch.from_numpy(np.stack(cond_u8, axis=0)).unsqueeze(1)
                height, width = int(ref_shape[0]), int(ref_shape[1])

        if not fast_uint8_ok:
            for views in images:
                if not isinstance(views, (list, tuple)) or len(views) == 0:
                    raise ValueError("Each sample must provide at least 1 view image")

                # Action-only TTT needs only the conditioning frame. Avoid converting
                # and stacking future frames when their frozen auxiliary loss is off.
                cond = self._to_chw_float01(views[0])
                all_cond.append(cond)
                if self.compute_future_video_loss and len(views) > 1:
                    future = torch.stack(
                        [self._to_chw_float01(v) for v in views[1:]], dim=0
                    )  # (T_f, C, H, W)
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
            **({"video_frame_mask": torch.as_tensor(np.stack(video_frame_masks), dtype=torch.bool)}
               if video_frame_masks is not None else {}),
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
        videos: torch.Tensor,
        height: int,
        width: int,
        output_hidden_states: bool = True,
        return_dict: bool = True,
        future_videos: Optional[torch.Tensor] = None,
        video_frame_mask: Optional[torch.Tensor] = None,
        predict_future: bool = False,
        **kwargs,
    ):
        _ = kwargs

        future_loss = None
        pred_future_video = None
        fixed_seed = 42
        if not self.compute_future_video_loss:
            future_videos = None
            predict_future = False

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
                    # number of frames after pixel-space downsampling
                    train_num_frames_out = len(range(0, n_raw, ratio))

        if predict_future or (future_videos is not None):
            future_steps = int(getattr(cosmos_cfg, "future_num_inference_steps", 2)) if cosmos_cfg is not None else 2
            hidden, pred_future_video, future_loss = self.extractor(
                prompts=prompts,
                videos=videos,
                height=height,
                width=width,
                detach=True,
                gt_future_videos=future_videos,
                video_frame_mask=video_frame_mask,
                return_pred_future_video=False,
                num_inference_steps=future_steps,
                num_frames_out=train_num_frames_out,
                conditional_frame_timestep=conditional_frame_timestep,
            )
        else:
            hidden = self.extractor(
                prompts=prompts,
                videos=videos,
                height=height,
                width=width,
                detach=True,
                num_frames_out=train_num_frames_out,
                conditional_frame_timestep=conditional_frame_timestep,
            )

        bsd = self._hidden_to_bsd(hidden)

        # hidden_states = [bsd for _ in range(self.num_vl_layers)] if output_hidden_states else []
        out = BackboneOutput(hidden_states=[bsd], future_video_loss=future_loss, pred_future_video=pred_future_video)
        # return out if return_dict else (out.hidden_states,)
        return out
