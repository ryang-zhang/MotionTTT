"""
Cosmos 2.5 feature extractor backend for DiT4DiT.

Goal:
  - Replace VLM backbone with a video diffusion transformer feature extractor.
  - Expose a lightweight interface compatible with DiT4DiT frameworks:
      - build_cosmos_inputs(images, instructions, ...) -> dict
      - forward(**inputs) -> object/dict containing `hidden_states` (list[Tensor])

Notes:
  - We treat the current observation as a "video" with T=1 frame.
  - By default this backbone is frozen and runs under no_grad to save memory.
"""

#### initial version to extract the features; this version includes the padding of the video to the number of frames out
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import pdb

from DiT4DiT.model.modules.vlm.prompt_cache import cached_prompt_batch

def _exists(v) -> bool:
    return v is not None


@dataclass
class BackboneOutput:
    """Minimal output container."""

    hidden_states: List[torch.Tensor]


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
    ):
        super().__init__()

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

        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            model_id_or_path,
            revision=revision,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
            safety_checker=safety_checker,
        )

        self.text_encoder = pipe.text_encoder
        self.tokenizer = pipe.tokenizer
        self.transformer = pipe.transformer
        self.vae = pipe.vae
        self.scheduler = pipe.scheduler
        self.video_processor = pipe.video_processor

        self.latents_mean = getattr(pipe, "latents_mean", None)
        self.latents_std = getattr(pipe, "latents_std", None)
        self.vae_scale_factor_temporal = getattr(pipe, "vae_scale_factor_temporal", None)
        self.vae_scale_factor_spatial = getattr(pipe, "vae_scale_factor_spatial", None)

        self._hook_handle = None
        self._cached_hidden: List[torch.Tensor] = []
        self._register_hook()

        if _exists(device):
            self.to(device)

        # Free memory
        del pipe

        # if not self.trainable:
        #     self.eval()
        #     for p in self.parameters():
        #         p.requires_grad_(False)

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
            if torch.is_tensor(out):
                self._cached_hidden.append(out)
            elif isinstance(out, (tuple, list)) and len(out) > 0 and torch.is_tensor(out[0]):
                self._cached_hidden.append(out[0])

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

        temporal_factor = int(self.vae_scale_factor_temporal) if _exists(self.vae_scale_factor_temporal) else 1
        temporal_factor = max(1, temporal_factor)
        T_in_pix = int(video_bcthw.shape[2])

        if T_in_pix < num_frames_out:
            # Pad with zeros in pixel space (matching official implementation)
            n_pad = num_frames_out - T_in_pix
            zero_pad = torch.zeros(
                (video_bcthw.shape[0], video_bcthw.shape[1], n_pad, video_bcthw.shape[3], video_bcthw.shape[4]),
                device=video_bcthw.device,
                dtype=video_bcthw.dtype,
            )
            video_bcthw_padded = torch.cat([video_bcthw, zero_pad], dim=2)
            # video_bcthw_padded = video_bcthw.repeat(1, 1, num_frames_out, 1, 1)
        else:
            video_bcthw_padded = video_bcthw 
        
        if isinstance(generator, list):
            cond_latents_list = [
                self.vae.encode(video_bcthw_padded[i].unsqueeze(0)).latent_dist.sample(generator=generator[i])
                for i in range(batch_size)
            ]
        else:
            cond_latents_list = [
                self.vae.encode(vid.unsqueeze(0)).latent_dist.sample(generator=generator) for vid in video_bcthw_padded
            ]

        cond_latents = torch.cat(cond_latents_list, dim=0).to(dtype)

        if self.latents_mean is None or self.latents_std is None:
            raise ValueError("VAE configuration must define both `latents_mean` and `latents_std`.")

        latents_mean = self.latents_mean.to(device=device, dtype=dtype)
        latents_std = self.latents_std.to(device=device, dtype=dtype)
        cond_latents = (cond_latents - latents_mean) / latents_std

        shape_from_vae = tuple(cond_latents.shape)
        if latents is None:
            latents = randn_tensor(shape_from_vae, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)
            if tuple(latents.shape) != shape_from_vae:
                raise ValueError(f"Provided `latents` shape {tuple(latents.shape)} != VAE latent shape {shape_from_vae}")

        _, _, T_lat, H_lat, W_lat = shape_from_vae
        ones_padding = latents.new_ones((B, 1, T_lat, H_lat, W_lat))
        zeros_padding = latents.new_zeros((B, 1, T_lat, H_lat, W_lat))

        num_cond_latent_frames = min(T_lat, (num_frames_in - 1) // temporal_factor + 1)

        cond_indicator = latents.new_zeros(B, 1, T_lat, 1, 1)
        cond_indicator[:, :, 0:num_cond_latent_frames] = 1.0
        cond_mask = cond_indicator * ones_padding + (1.0 - cond_indicator) * zeros_padding

        return latents, cond_latents, cond_mask, cond_indicator

    def _coerce_videos_to_bcthw(self, videos: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
        if not isinstance(videos, torch.Tensor) or videos.ndim != 5:
            raise ValueError("`videos` must be a 5D torch.Tensor")

        if videos.shape[1] == 3:
            return videos
        if videos.shape[2] == 3:
            return self.video_processor.preprocess_video(videos, height=height, width=width)
        raise ValueError(f"Unsupported `videos` shape {tuple(videos.shape)}; expected (B,3,T,H,W) or (B,T,3,H,W).")

    def forward(
        self,
        *,
        prompts: Union[str, List[str]],
        videos: torch.Tensor,
        height: int,
        width: int,
        num_inference_steps: int = 1,
        capture_step_index: int = 0,
        conditional_frame_timestep: float = 0.1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        detach: bool = True,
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

        # ctx = torch.enable_grad() if self.trainable else torch.no_grad()
        with torch.enable_grad():
            prompt_embeds, _ = self.encode_prompt(
                prompt=prompts_list,
                guidance_scale=1.0,
                num_videos_per_prompt=1,
                device=device,
                max_sequence_length=self.max_sequence_length,
            )

            videos_bcthw = self._coerce_videos_to_bcthw(videos, height=height, width=width)
            videos_bcthw = videos_bcthw.to(device=device, dtype=self.vae.dtype)
            num_frames_in = int(videos_bcthw.shape[2])

            num_channels_latents = int(self.transformer.config.in_channels) - 1
            latents, cond_latents, cond_mask, cond_indicator = self.prepare_latents(
                video=videos_bcthw,
                batch_size=b,
                num_channels_latents=num_channels_latents,
                height=height,
                width=width,
                num_frames_in=num_frames_in,
                num_frames_out=5,
                dtype=torch.float32,
                device=device,
                generator=generator,
                latents=None,
            )

            cond_timestep = torch.ones_like(cond_indicator) * float(conditional_frame_timestep)
            cond_mask_t = cond_mask.to(transformer_dtype)
            padding_mask = latents.new_zeros(1, 1, height, width, dtype=transformer_dtype)

            self._cached_hidden.clear()
            self.scheduler.set_timesteps(num_inference_steps, device=device)
            timesteps = self.scheduler.timesteps

            if capture_step_index < 0 or capture_step_index >= len(timesteps):
                raise ValueError(f"capture_step_index={capture_step_index} out of range for {len(timesteps)} steps")

            for i, t in enumerate(timesteps):
                sigma_t = (
                    torch.tensor(self.scheduler.sigmas[i].item()).unsqueeze(0).to(device=device, dtype=transformer_dtype)
                )
                in_latents = cond_mask_t * cond_latents + (1 - cond_mask_t) * latents
                in_latents = in_latents.to(transformer_dtype)
                in_timestep = cond_indicator * cond_timestep + (1 - cond_indicator) * sigma_t

                noise_pred = self.transformer(
                    hidden_states=in_latents,
                    condition_mask=cond_mask_t,
                    timestep=in_timestep,
                    encoder_hidden_states=prompt_embeds,
                    padding_mask=padding_mask,
                    return_dict=False,
                )[0]

                if i == capture_step_index:
                    break
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            if len(self._cached_hidden) == 0:
                raise RuntimeError(
                    "No transformer hidden captured. Your transformer may not expose `transformer_blocks`, "
                    "or `extract_layer` is not a valid block index."
                )

            hidden = self._cached_hidden[-1]
            # return hidden.detach() if detach else hidden
            return hidden


class _Cosmos25_Action_Interface(nn.Module):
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
        **kwargs,
    ) -> dict:
        """
        Convert multi-view images + instruction into Cosmos inputs.
        We use only the first view as the current observation frame (T=1).
        """

        if len(images) != len(instructions):
            raise ValueError("images and instructions must have the same batch size")

        frames = []
        for views in images:
            if not isinstance(views, (list, tuple)) or len(views) == 0:
                raise ValueError("Each sample must provide at least 1 view image")
            frame0 = views[0]
            frames.append(self._to_chw_float01(frame0))

        # videos: (B, T=1, C, H, W)
        videos = torch.stack(frames, dim=0).unsqueeze(1)
        height, width = int(videos.shape[-2]), int(videos.shape[-1])

        return {
            "prompts": list(instructions),
            "videos": videos,
            "height": height,
            "width": width,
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
        **kwargs,
    ):
        _ = kwargs
        hidden = self.extractor(prompts=prompts, videos=videos, height=height, width=width, detach=not self.trainable)
        bsd = self._hidden_to_bsd(hidden)

        # hidden_states = [bsd for _ in range(self.num_vl_layers)] if output_hidden_states else []
        out = BackboneOutput(hidden_states=[bsd])
        # return out if return_dict else (out.hidden_states,)
        return out
