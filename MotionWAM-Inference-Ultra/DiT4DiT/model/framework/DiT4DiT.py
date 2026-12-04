# Copyright 2025 DiT4DiT team. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License"); 
# Implemented by [Teli Ma/ HKUST GZ] in [2025]. 


import sys
from pathlib import Path
# Add workspace root to Python path if not already there
_workspace_root = Path(__file__).parent.parent.parent.parent
if str(_workspace_root) not in sys.path:
    sys.path.insert(0, str(_workspace_root))

from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image



from DiT4DiT.training.trainer_utils import initialize_overwatch


logger = initialize_overwatch(__name__)

# HuggingFace Default / LLaMa-2 IGNORE_INDEX (for labels)
IGNORE_INDEX = -100

from DiT4DiT.model.framework.base_framework import baseframework
from DiT4DiT.model.modules.vlm import get_backbone_model
from DiT4DiT.model.modules.action_model.ActionDiT import get_action_model, FlowmatchingActionHead
from DiT4DiT.training.trainer_utils.trainer_tools import resize_images
from DiT4DiT.model.tools import FRAMEWORK_REGISTRY


@FRAMEWORK_REGISTRY.register("DiT4DiT")
class DiT4DiT(baseframework):
    """
    Multimodal vision-language-action model.

    Components:
      - Qwen2.5 VL interface for fused language/vision token embeddings
      - Layer-wise QFormer for multi-layer feature aggregation
      - DINO encoder for dense multi-view spatial tokens
      - DiT diffusion head for future action sequence modeling

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config

        # Determine training mode from config: "video", "action", or "joint"
        training_mode = config.framework.cosmos25.training.lower() if config is not None else "action"
        self.video_fm_only = (training_mode == "video")

        self.backbone_interface = get_backbone_model(config=self.config)

        # -------- Align DiT cross-attention dim with backbone output dim --------
        # GR00T ActionHead uses `diffusion_model_cfg.cross_attention_dim` to match vl_embs' last dim.
        vl_hidden_dim = None
        if hasattr(self.backbone_interface, "model") and hasattr(self.backbone_interface.model, "config"):
            vl_hidden_dim = getattr(self.backbone_interface.model.config, "hidden_size", None)
        if vl_hidden_dim is None and hasattr(self.backbone_interface, "extractor"):
            vl_hidden_dim = getattr(self.backbone_interface.extractor, "hidden_size", None)
        if vl_hidden_dim is None:
            vl_hidden_dim = getattr(self.config.framework.cosmos25, "vl_hidden_dim", None)

        if not self.video_fm_only:
            if vl_hidden_dim is None:
                raise ValueError(
                    "Cannot infer `vl_hidden_dim` for the selected backbone. "
                    "Please set `framework.cosmos25.vl_hidden_dim` in your config."
                )
            self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)

            self.future_action_window_size = config.framework.action_model.future_action_window_size
            self.past_action_window_size = config.framework.action_model.past_action_window_size
            self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size
        else:
            # Video-only mode: skip action model entirely
            self.action_model = None
            self.future_action_window_size = 0
            self.past_action_window_size = 0
            self.chunk_len = 0

        # Non-module handle for zero-compile FastMotionWAMInferenceEngine (does not affect state_dict)
        self._fast_engine = None

    @property
    def fast_inference_engine(self):
        """Active FastMotionWAMInferenceEngine instance, or None when disabled."""
        return self._fast_engine

    def enable_fast_inference(
        self,
        use_cuda_graph: bool = True,
        *,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames_out: Optional[int] = None,
        conditional_frame_timestep: Optional[float] = None,
        offload_vae_decoder: bool = True,
        action_dtype: torch.dtype = torch.float32,
        warmup_iters: int = 3,
    ) -> dict:
        """Enable zero-compile FastMotionWAMInferenceEngine for single-item (B=1) eval.

        Builds post-load backbone & ActionDiT caches, allocates pinned CPU + static GPU
        buffers, and optionally captures a native `torch.cuda.CUDAGraph`. Training `forward()`
        and batched/packed `predict_action()` calls remain completely unchanged.
        """
        from DiT4DiT.model.framework.fast_inference import FastMotionWAMInferenceEngine

        if self._fast_engine is not None:
            self._fast_engine.release()
            self._fast_engine = None

        engine = FastMotionWAMInferenceEngine(
            self,
            height=height,
            width=width,
            num_frames_out=num_frames_out,
            conditional_frame_timestep=conditional_frame_timestep,
            offload_vae_decoder=offload_vae_decoder,
            use_cuda_graph=use_cuda_graph,
            action_dtype=action_dtype,
            warmup_iters=warmup_iters,
        )
        info = engine.prepare()
        self._fast_engine = engine
        return info

    def disable_fast_inference(self) -> None:
        """Release FastMotionWAMInferenceEngine and revert predict_action() to legacy path."""
        if self._fast_engine is not None:
            self._fast_engine.release()
            self._fast_engine = None

    def set_gradient_checkpointing(self, num_layers: int) -> None:
        """Configure Cosmos Pass #2 selective gradient checkpointing (B4)."""
        if hasattr(self.backbone_interface, "set_gradient_checkpointing"):
            self.backbone_interface.set_gradient_checkpointing(num_layers)
        elif hasattr(self.backbone_interface, "extractor") and hasattr(
            self.backbone_interface.extractor, "set_gradient_checkpointing"
        ):
            self.backbone_interface.extractor.set_gradient_checkpointing(num_layers)

    def offload_vae(self) -> int:
        """Offload frozen VAE off GPU while preserving strict=True checkpoint state_dict (B1)."""
        if hasattr(self.backbone_interface, "offload_vae"):
            return self.backbone_interface.offload_vae()
        if hasattr(self.backbone_interface, "extractor") and hasattr(
            self.backbone_interface.extractor, "offload_vae"
        ):
            return self.backbone_interface.extractor.offload_vae()
        return 0

    def compile_submodules(self, **compile_kwargs) -> None:
        """Compile inner Cosmos transformer blocks and ActionDiT trunk (B5).

        Call BEFORE DDP wrapping. Compiling per-block on Cosmos preserves zero graph
        breaks across Pass #1 early-exit (blocks[:18]) and Pass #2 (blocks[:28]).
        Raises ``torch._dynamo.config.cache_size_limit`` so all 28 blocks sharing
        one ``forward`` code object compile (instead of silently falling back to
        eager after the default limit of 8).
        """
        try:
            import torch._dynamo as _dynamo

            # PyTorch 2.7 uses `recompile_limit` / `accumulated_recompile_limit`
            # (older versions use `cache_size_limit` / `accumulated_cache_size_limit`).
            # Raise both so all 28 Cosmos blocks + Pass #1/Pass #2/eval specializations
            # stay compiled instead of silently falling back to eager after 8 blocks.
            for attr, target in (
                ("recompile_limit", 128),
                ("cache_size_limit", 128),
                ("accumulated_recompile_limit", 512),
                ("accumulated_cache_size_limit", 512),
            ):
                if hasattr(_dynamo.config, attr) and getattr(_dynamo.config, attr) < target:
                    setattr(_dynamo.config, attr, target)
        except Exception:
            pass

        extractor = getattr(self.backbone_interface, "extractor", None)
        transformer = getattr(extractor, "transformer", None)
        if transformer is not None and hasattr(transformer, "transformer_blocks"):
            blocks = transformer.transformer_blocks
            for idx in range(len(blocks)):
                blocks[idx] = torch.compile(blocks[idx], **compile_kwargs)
        if self.action_model is not None and hasattr(self.action_model, "model"):
            self.action_model.model = torch.compile(self.action_model.model, **compile_kwargs)

    @staticmethod
    def _is_packed_batch(examples) -> bool:
        return isinstance(examples, dict) and bool(examples.get("packed", False))

    def _build_backbone_inputs(self, examples, *, for_eval: bool = False) -> dict:
        """Accept either a packed collated batch dict or legacy list[dict]."""
        if self._is_packed_batch(examples):
            instructions = list(examples["lang"])
            if examples.get("vae_latents_mean", None) is not None:
                return {
                    "prompts": instructions,
                    "vae_latents_mean": examples["vae_latents_mean"],
                    "vae_frame0_std": examples["vae_frame0_std"],
                    "compute_future_loss": not for_eval,
                }
            if examples.get("video_uint8", None) is not None:
                vid_u8 = examples["video_uint8"]
                if for_eval and vid_u8.ndim == 5 and vid_u8.shape[1] > 1:
                    vid_u8 = vid_u8[:, :1]
                return {
                    "prompts": instructions,
                    "video_uint8": vid_u8,
                    "compute_future_loss": not for_eval,
                }
            # Fallback if packed dict still carries list-of-images
            images = examples["image"]
            if for_eval:
                images = [[img[0]] if isinstance(img, (list, tuple)) and len(img) > 0 else [img] for img in images]
            out = self.backbone_interface.build_cosmos_inputs(images=images, instructions=instructions)
            out["compute_future_loss"] = not for_eval
            return out

        # Legacy list[dict]
        if for_eval:
            batch_images = []
            for ex in examples:
                img = ex["image"]
                if isinstance(img, (list, tuple)) and len(img) > 0:
                    batch_images.append([img[0]])
                else:
                    batch_images.append([img])
        else:
            batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        out = self.backbone_interface.build_cosmos_inputs(images=batch_images, instructions=instructions)
        out["compute_future_loss"] = not for_eval
        return out

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """
        Forward pass supporting both packed dict batches ({"packed": True, ...})
        and legacy list[dict] batches.
        """
        is_packed = self._is_packed_batch(examples)

        # Step 1: backbone input format & Cosmos2.5 forward (BF16)
        backbone_inputs = self._build_backbone_inputs(examples, for_eval=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_outputs = self.backbone_interface(
                **backbone_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            if not self.video_fm_only:
                last_hidden = backbone_outputs.hidden_states[-1]  # [B, L, H]
            else:
                last_hidden = None
            future_video_loss = getattr(backbone_outputs, "future_video_loss", None)

        # Video-only FM training: no action branch.
        if self.video_fm_only:
            if future_video_loss is None:
                raise ValueError(
                    "video_fm_only is enabled (cosmos25.training='video') but `future_video_loss` is None. "
                    "Please provide `image_next` (or future_images) and set "
                    "`framework.cosmos25.future_loss_type=flow_matching`."
                )
            return {"future_video_loss": future_video_loss}

        # Step 4: Action Expert Forward and Loss — KEEP STRICTLY IN FP32 (TF32 via allow_tf32)!
        with torch.autocast("cuda", dtype=torch.float32):
            if is_packed:
                actions = examples["action"].to(
                    device=last_hidden.device, dtype=last_hidden.dtype, non_blocking=True
                )
                action_mask = examples["action_mask"].to(
                    device=last_hidden.device, non_blocking=True
                )
                raw_state = examples.get("state", None)
                state = (
                    raw_state.to(device=last_hidden.device, dtype=last_hidden.dtype, non_blocking=True)
                    if raw_state is not None
                    else None
                )
                raw_emb = examples.get("embodiment_id", None)
                embodiment_id = (
                    raw_emb.to(device=last_hidden.device, dtype=torch.long, non_blocking=True)
                    if raw_emb is not None
                    else None
                )
            else:
                actions_list = [example["action"] for example in examples]
                state_list = [example["state"] for example in examples] if "state" in examples[0] else None
                action_mask_list = [example["action_mask"] for example in examples]
                embodiment_id = None
                if "embodiment_id" in examples[0]:
                    embodiment_id = torch.as_tensor(
                        [int(ex["embodiment_id"]) for ex in examples],
                        dtype=torch.long,
                        device=last_hidden.device,
                    )
                actions = torch.tensor(
                    np.array(actions_list), device=last_hidden.device, dtype=last_hidden.dtype
                )
                action_mask = torch.from_numpy(np.stack(action_mask_list)).to(last_hidden.device)
                state = (
                    torch.tensor(
                        np.array(state_list), device=last_hidden.device, dtype=last_hidden.dtype
                    )
                    if state_list is not None
                    else None
                )

            actions_target = actions[:, -(self.future_action_window_size + 1) :, :]  # (B, chunk_len, action_dim)

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
            )
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            action_mask_repeated = action_mask.repeat(repeated_diffusion_steps, 1, 1)
            state_repeated = state.repeat(repeated_diffusion_steps, 1, 1) if state is not None else None
            embodiment_id_repeated = (
                embodiment_id.repeat(repeated_diffusion_steps) if embodiment_id is not None else None
            )

            # B3: When share_cross_attn_kv is enabled, pass un-repeated last_hidden (B, S_vl, D)
            # so cross-attention blocks compute K/V once per sample instead of R times.
            if getattr(self.action_model, "share_cross_attn_kv", False) and repeated_diffusion_steps > 1:
                vl_embs_in = last_hidden
            else:
                vl_embs_in = last_hidden.repeat(repeated_diffusion_steps, 1, 1)

            action_result = self.action_model(
                vl_embs_in,
                actions_target_repeated,
                action_mask_repeated,
                state_repeated,
                embodiment_id=embodiment_id_repeated,
                return_diagnostics=True,
            )
            if isinstance(action_result, tuple):
                action_loss, action_diagnostics = action_result
            else:
                action_loss, action_diagnostics = action_result, {}

        out = {"action_loss": action_loss}
        out.update(action_diagnostics)
        if future_video_loss is not None:
            out["future_video_loss"] = future_video_loss
        return out

    @torch.inference_mode()
    def predict_action(
        self,
        examples: List[dict],
        **kwargs: str,
    ) -> np.ndarray:
        """
        Steps:
          1. Encode conditioning frame (or precomputed frame-0 latent) with Cosmos Pass #1 ONLY
             (skips GT VAE encode and Cosmos Pass #2 flow-matching forward).
          2. Denoise action trajectory via ActionDiT in FP32.
          3. Return normalized action trajectory.
        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        is_packed = self._is_packed_batch(examples)
        if not is_packed and not isinstance(examples, list):
            examples = [examples]

        # Fast path: single-item (B=1) eval via zero-compile FastMotionWAMInferenceEngine
        if (
            self._fast_engine is not None
            and self._fast_engine.is_ready
            and not is_packed
            and len(examples) == 1
        ):
            ex = examples[0]
            raw_img = ex.get("image", None)
            img0 = raw_img[0] if isinstance(raw_img, (list, tuple)) and len(raw_img) > 0 else raw_img
            is_u8_compatible = (
                (
                    isinstance(img0, np.ndarray)
                    and img0.dtype == np.uint8
                    and img0.ndim == 3
                    and img0.shape[2] == 3
                )
                or isinstance(img0, Image.Image)
            )
            state_in = ex.get("state", None)
            state_ok = (state_in is not None) or (not self._fast_engine.has_state)
            if is_u8_compatible and state_ok:
                emb_id = ex.get("embodiment_id", None)
                if emb_id is not None:
                    emb_id = int(emb_id)
                normalized_actions = self._fast_engine.predict_single(
                    img0,
                    state_in,
                    seed=kwargs.get("seed", None),
                    noise_latents=kwargs.get("noise_latents", None),
                    vae_eps=kwargs.get("vae_eps", kwargs.get("vae_sample_eps", None)),
                    action_noise=kwargs.get("action_noise", kwargs.get("init_noise", None)),
                    embodiment_id=emb_id,
                    use_cuda_graph=kwargs.get("use_cuda_graph", None),
                )
                return {"normalized_actions": normalized_actions}

        # Step 1: backbone input format (for_eval=True drops future frames & skips Pass #2)
        backbone_inputs = self._build_backbone_inputs(examples, for_eval=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_outputs = self.backbone_interface(
                **backbone_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = backbone_outputs.hidden_states[-1]  # [B, L, H]

        if is_packed:
            raw_state = examples.get("state", None)
            state = (
                raw_state.to(device=last_hidden.device, dtype=last_hidden.dtype, non_blocking=True)
                if raw_state is not None
                else None
            )
            raw_emb = examples.get("embodiment_id", None)
            embodiment_id = (
                raw_emb.to(device=last_hidden.device, dtype=torch.long, non_blocking=True)
                if raw_emb is not None
                else None
            )
        else:
            state_list = [example["state"] for example in examples] if "state" in examples[0] else None
            state = (
                torch.from_numpy(np.array(state_list)).to(last_hidden.device, dtype=last_hidden.dtype)
                if state_list is not None
                else None
            )
            embodiment_id = None
            if "embodiment_id" in examples[0]:
                embodiment_id = torch.as_tensor(
                    [int(ex["embodiment_id"]) for ex in examples],
                    dtype=torch.long,
                    device=last_hidden.device,
                )

        # Step 4: Action Expert Forward — KEEP IN FP32!
        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(
                last_hidden, state, embodiment_id=embodiment_id
            )  # (B, chunk_len, action_dim)

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}


