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
        diffusion_cfg = (
            getattr(config.framework.action_model, "diffusion_model_cfg", {})
            if config is not None and not self.video_fm_only
            else {}
        )
        sequence_tbptt_chunk_size = diffusion_cfg.get("ttt_tbptt_chunk_size")
        if sequence_tbptt_chunk_size is not None and int(sequence_tbptt_chunk_size) <= 0:
            raise ValueError("ttt_tbptt_chunk_size must be positive when enabled")
        self.sequence_tbptt_chunk_size = (
            None if sequence_tbptt_chunk_size is None
            else int(sequence_tbptt_chunk_size)
        )
        self.compute_future_video_loss = bool(
            getattr(
                getattr(config.framework, "cosmos25", None),
                "compute_future_video_loss",
                False,
            )
        ) if config is not None else False
        if self.sequence_tbptt_chunk_size is not None and self.compute_future_video_loss:
            raise ValueError(
                "Sequence TBPTT currently supports action-only loss; "
                "disable compute_future_video_loss"
            )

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
        

    def forward(
        self,
        examples=None,
        **kwargs,
    ) -> Tuple:
        """Run either the legacy single-decision batch or a fixed K sequence."""
        is_sequence_batch = (
            isinstance(examples, dict) and "flat_examples" in examples
        )
        if is_sequence_batch:
            flat_examples = examples["flat_examples"]
            batch_size = int(examples["batch_size"])
            sequence_length = int(examples["sequence_length"])
            if len(flat_examples) != batch_size * sequence_length:
                raise ValueError(
                    "flat_examples must be B-major/K-minor with length B*K; "
                    f"got {len(flat_examples)} for B={batch_size}, K={sequence_length}"
                )
        else:
            flat_examples = examples
            batch_size = len(flat_examples)
            sequence_length = 1

        backbone_chunk_size = (
            self.sequence_tbptt_chunk_size * batch_size
            if is_sequence_batch and self.sequence_tbptt_chunk_size is not None
            else None
        )
        if backbone_chunk_size is not None and len(flat_examples) > backbone_chunk_size:
            hidden_chunks = []
            for start in range(0, len(flat_examples), backbone_chunk_size):
                chunk_hidden, chunk_future_loss = self._forward_backbone(
                    flat_examples[start:start + backbone_chunk_size]
                )
                if chunk_future_loss is not None:
                    raise RuntimeError(
                        "Chunked backbone forward cannot aggregate future-video loss"
                    )
                hidden_chunks.append(chunk_hidden)
            # Cosmos is frozen and stateless per decision. Concatenation keeps
            # the existing B-major/K-minor scan order while bounding peak memory.
            last_hidden = torch.cat(hidden_chunks, dim=0)
            future_video_loss = None
        else:
            last_hidden, future_video_loss = self._forward_backbone(flat_examples)

        if self.video_fm_only:
            if future_video_loss is None:
                raise ValueError(
                    "video_fm_only is enabled (cosmos25.training='video') but "
                    "future_video_loss is None."
                )
            return {"future_video_loss": future_video_loss}

        actions = [example["action"] for example in flat_examples]
        state = (
            [example["state"] for example in flat_examples]
            if "state" in flat_examples[0]
            else None
        )
        state_mask = None
        if state is not None:
            state_mask = [
                example.get(
                    "state_mask",
                    np.ones_like(example["state"], dtype=bool),
                )
                for example in flat_examples
            ]
        action_mask = [example["action_mask"] for example in flat_examples]
        embodiment_id = None
        if "embodiment_id" in flat_examples[0]:
            embodiment_id = torch.as_tensor(
                [int(ex["embodiment_id"]) for ex in flat_examples],
                dtype=torch.long,
                device=last_hidden.device,
            )

        action_autocast_dtype = (
            torch.bfloat16 if getattr(self.action_model, "is_ode_head", False) else torch.float32
        )
        with torch.autocast("cuda", dtype=action_autocast_dtype):
            actions = torch.as_tensor(
                np.asarray(actions), device=last_hidden.device, dtype=last_hidden.dtype
            )
            actions_target = actions[:, -(self.future_action_window_size + 1):]
            action_mask = torch.from_numpy(np.stack(action_mask)).to(last_hidden.device)
            action_mask = action_mask[:, -actions_target.shape[1]:]
            state_tensor = None
            if state is not None:
                state_tensor = torch.as_tensor(
                    np.asarray(state),
                    device=last_hidden.device,
                    dtype=last_hidden.dtype,
                )
            state_mask_tensor = None
            if state_mask is not None:
                state_mask_tensor = torch.as_tensor(
                    np.asarray(state_mask),
                    device=last_hidden.device,
                    dtype=torch.bool,
                )

            is_ode_head = bool(getattr(self.action_model, "is_ode_head", False))
            repeated_diffusion_steps = (
                1
                if is_ode_head
                else int(self.config.trainer.repeated_diffusion_steps)
            )
            ode_train_kwargs = {}
            if is_ode_head:
                if "prev_action" in flat_examples[0]:
                    ode_train_kwargs["prev_actions"] = torch.as_tensor(
                        np.asarray([ex["prev_action"] for ex in flat_examples]),
                        device=last_hidden.device,
                        dtype=torch.float32,
                    )
                if "prev_action_mask" in flat_examples[0]:
                    ode_train_kwargs["prev_action_mask"] = torch.as_tensor(
                        np.asarray([ex["prev_action_mask"] for ex in flat_examples]),
                        device=last_hidden.device,
                        dtype=torch.bool,
                    )
                if "is_episode_start" in flat_examples[0]:
                    ode_train_kwargs["is_episode_start"] = torch.as_tensor(
                        [bool(ex["is_episode_start"]) for ex in flat_examples],
                        device=last_hidden.device,
                        dtype=torch.bool,
                    )

            if is_sequence_batch:
                last_hidden = last_hidden.reshape(
                    batch_size,
                    sequence_length,
                    last_hidden.shape[-2],
                    last_hidden.shape[-1],
                )
                actions_target = actions_target.reshape(
                    batch_size,
                    sequence_length,
                    actions_target.shape[-2],
                    actions_target.shape[-1],
                )
                action_mask = action_mask.reshape(
                    batch_size,
                    sequence_length,
                    action_mask.shape[-2],
                    action_mask.shape[-1],
                )
                if state_tensor is not None:
                    state_tensor = state_tensor.reshape(
                        batch_size,
                        sequence_length,
                        state_tensor.shape[-2],
                        state_tensor.shape[-1],
                    )
                    state_mask_tensor = state_mask_tensor.reshape(
                        batch_size,
                        sequence_length,
                        state_mask_tensor.shape[-2],
                        state_mask_tensor.shape[-1],
                    )
                if embodiment_id is not None:
                    embodiment_id = embodiment_id.reshape(
                        batch_size, sequence_length
                    )

                tail_kwargs = {}
                if "sequence_valid" in flat_examples[0]:
                    tail_kwargs["sequence_valid_mask"] = torch.as_tensor(
                        [ex["sequence_valid"] for ex in flat_examples], device=last_hidden.device,
                        dtype=torch.bool).reshape(batch_size, sequence_length)
                if "action_time_mask" in flat_examples[0]:
                    tail_kwargs["action_time_mask"] = torch.as_tensor(
                        np.stack([ex["action_time_mask"] for ex in flat_examples]),
                        device=last_hidden.device, dtype=torch.bool).reshape(batch_size, sequence_length, -1)
                if is_ode_head:
                    if "prev_actions" in ode_train_kwargs:
                        ode_train_kwargs["prev_actions"] = ode_train_kwargs["prev_actions"].reshape(
                            batch_size, sequence_length, -1
                        )
                    if "prev_action_mask" in ode_train_kwargs:
                        ode_train_kwargs["prev_action_mask"] = ode_train_kwargs["prev_action_mask"].reshape(
                            batch_size, sequence_length, -1
                        )
                    if "is_episode_start" in ode_train_kwargs:
                        ode_train_kwargs["is_episode_start"] = ode_train_kwargs["is_episode_start"].reshape(
                            batch_size, sequence_length
                        )
                    if "anchor_indices" in examples and examples["anchor_indices"] is not None:
                        ode_train_kwargs["anchor_indices"] = torch.as_tensor(
                            examples["anchor_indices"],
                            device=last_hidden.device,
                            dtype=torch.long,
                        )
                action_result = self.action_model.forward_sequence(
                    vl_embs=last_hidden,
                    actions=actions_target,
                    action_mask=action_mask,
                    state=state_tensor,
                    state_mask=state_mask_tensor,
                    embodiment_id=embodiment_id,
                    repeated_diffusion_steps=repeated_diffusion_steps,
                    return_diagnostics=True,
                    **tail_kwargs,
                    **ode_train_kwargs,
                )
            else:
                if is_ode_head:
                    action_result = self.action_model(
                        vl_embs=last_hidden,
                        actions=actions_target,
                        action_mask=action_mask,
                        state=state_tensor,
                        state_mask=state_mask_tensor,
                        embodiment_id=embodiment_id,
                        return_diagnostics=True,
                        **ode_train_kwargs,
                    )
                else:
                    actions_target = actions_target.repeat(
                        repeated_diffusion_steps, 1, 1
                    )
                    repeated_hidden = last_hidden.repeat(
                        repeated_diffusion_steps, 1, 1
                    )
                    action_mask = action_mask.repeat(
                        repeated_diffusion_steps, 1, 1
                    )
                    repeated_state = (
                        state_tensor.repeat(repeated_diffusion_steps, 1, 1)
                        if state_tensor is not None
                        else None
                    )
                    repeated_state_mask = (
                        state_mask_tensor.repeat(repeated_diffusion_steps, 1, 1)
                        if state_mask_tensor is not None
                        else None
                    )
                    repeated_embodiment_id = (
                        embodiment_id.repeat(repeated_diffusion_steps)
                        if embodiment_id is not None
                        else None
                    )
                    action_result = self.action_model(
                        vl_embs=repeated_hidden,
                        actions=actions_target,
                        action_mask=action_mask,
                        state=repeated_state,
                        state_mask=repeated_state_mask,
                        embodiment_id=repeated_embodiment_id,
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

    def _forward_backbone(self, flat_examples):
        """Encode a flat list of decision-time examples with Cosmos."""
        batch_images = [example["image"] for example in flat_examples]
        instructions = [example["lang"] for example in flat_examples]

        backbone_mask_kwargs = {}
        if "video_frame_mask" in flat_examples[0]:
            backbone_mask_kwargs["video_frame_masks"] = [
                ex["video_frame_mask"] for ex in flat_examples
            ]
        backbone_inputs = self.backbone_interface.build_cosmos_inputs(
            images=batch_images,
            instructions=instructions,
            **backbone_mask_kwargs,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_outputs = self.backbone_interface(
                **backbone_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = (
                backbone_outputs.hidden_states[-1]
                if not self.video_fm_only
                else None
            )
            future_video_loss = getattr(
                backbone_outputs, "future_video_loss", None
            )
        return last_hidden, future_video_loss

    # MotionTTT performs a real inner-loop gradient with torch.func.grad while
    # predicting.  inference_mode would suppress that update and advance only
    # the state's step counter; no_grad still avoids building the outer graph
    # while allowing the functional gradient transform to run.
    @torch.no_grad()
    def predict_action(
        self,
        examples: List[dict],
        ttt_states=None,
        return_ttt_states: bool = False,
        ttt_update_mode: Optional[str] = None,
        **kwargs: str,
    ):
        """
        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with backbone (hidden states retained)
          6. Return normalized action trajectory
        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        if type(examples) is not list:
            examples = [examples]
        batch_images = []
        for ex in examples:
            img = ex["image"]
            if isinstance(img, (list, tuple)) and len(img) > 0:
                batch_images.append(img)
            else:
                batch_images.append([img])
        instructions = [example["lang"] for example in examples]  # [B, str]
    
        state = [example["state"] for example in examples] if "state" in examples[0] else None  # [B, 1, state_dim]

        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)

        # Step 1: backbone input format
        backbone_mask_kwargs = {}
        if "video_frame_mask" in examples[0]:
            backbone_mask_kwargs["video_frame_masks"] = [ex["video_frame_mask"] for ex in examples]
        backbone_inputs = self.backbone_interface.build_cosmos_inputs(
            images=batch_images, instructions=instructions, **backbone_mask_kwargs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_outputs = self.backbone_interface(
                **backbone_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

            # last_hidden_state: [B, seq_len, H]
            last_hidden = backbone_outputs.hidden_states[-1]   # [B, L, H]

        state = torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype) if state is not None else None

        # Stage-2 multi-embodiment: pick up embodiment_id if the caller provided it.
        embodiment_id = None
        if "embodiment_id" in examples[0]:
            embodiment_id = torch.as_tensor(
                [int(ex["embodiment_id"]) for ex in examples],
                dtype=torch.long,
                device=last_hidden.device,
            )

        prediction_kwargs = {}
        if ttt_update_mode is not None:
            prediction_kwargs["ttt_update_mode"] = ttt_update_mode
        if "sequence_valid" in examples[0]:
            prediction_kwargs["sequence_valid_mask"] = torch.as_tensor(
                [ex["sequence_valid"] for ex in examples], dtype=torch.bool, device=last_hidden.device)
        if "action_time_mask" in examples[0]:
            prediction_kwargs["action_time_mask"] = torch.as_tensor(
                np.stack([ex["action_time_mask"] for ex in examples]), dtype=torch.bool, device=last_hidden.device)
        is_ode_head = bool(getattr(self.action_model, "is_ode_head", False))
        return_velocities = bool(kwargs.get("return_velocities", False)) if is_ode_head else False
        if is_ode_head:
            if "state_mask" in examples[0]:
                prediction_kwargs["state_mask"] = torch.as_tensor(
                    np.asarray([ex["state_mask"] for ex in examples]),
                    dtype=torch.bool,
                    device=last_hidden.device,
                )
            if "action_dim_mask" not in kwargs or kwargs["action_dim_mask"] is None:
                derived_dim_masks = []
                for ex in examples:
                    if "action_dim_mask" in ex and ex["action_dim_mask"] is not None:
                        dm_arr = np.asarray(ex["action_dim_mask"], dtype=bool)
                    elif "prev_action_mask" in ex and ex["prev_action_mask"] is not None:
                        dm_arr = np.asarray(ex["prev_action_mask"], dtype=bool)
                    elif "action_mask" in ex and ex["action_mask"] is not None:
                        am_arr = np.asarray(ex["action_mask"], dtype=bool)
                        dm_arr = am_arr.any(axis=0) if am_arr.ndim >= 2 else am_arr
                    else:
                        dm_arr = None
                    derived_dim_masks.append(dm_arr)
                if all(m is not None for m in derived_dim_masks):
                    prediction_kwargs["action_dim_mask"] = torch.as_tensor(
                        np.asarray(derived_dim_masks),
                        dtype=torch.bool,
                        device=last_hidden.device,
                    )
            if "prev_action" in examples[0] and "prev_action" not in kwargs and "committed_last_action" not in kwargs:
                prediction_kwargs["prev_action"] = torch.as_tensor(
                    np.asarray([ex["prev_action"] for ex in examples]),
                    dtype=torch.float32,
                    device=last_hidden.device,
                )
            if "prev_action_known_mask" in examples[0] and "prev_action_known_mask" not in kwargs:
                prediction_kwargs["prev_action_known_mask"] = torch.as_tensor(
                    np.asarray([ex["prev_action_known_mask"] for ex in examples]),
                    dtype=torch.bool,
                    device=last_hidden.device,
                )
            if "raw_state" in examples[0] and "raw_state" not in kwargs:
                prediction_kwargs["raw_state"] = torch.as_tensor(
                    np.asarray([ex["raw_state"] for ex in examples]),
                    dtype=torch.float32,
                    device=last_hidden.device,
                )
            ode_passthrough_keys = (
                "action_dim_mask",
                "prev_action",
                "committed_last_action",
                "prev_action_known_mask",
                "prev_executed_steps",
                "advance_steps",
                "execution_horizon",
                "deploy_hz",
                "target_control_hz",
                "infer_horizon",
                "infer_solver",
                "infer_stride",
                "infer_substeps",
                "raw_state",
                "norm_stats",
                "unnorm_key",
                "diversity_infer_mode",
                "return_velocities",
            )
            for key in ode_passthrough_keys:
                if key in kwargs and kwargs[key] is not None:
                    val = kwargs[key]
                    if key in ("prev_action", "committed_last_action", "raw_state"):
                        val = (
                            val.to(device=last_hidden.device, dtype=torch.float32)
                            if torch.is_tensor(val)
                            else torch.as_tensor(np.asarray(val), dtype=torch.float32, device=last_hidden.device)
                        )
                    elif key in ("prev_action_known_mask", "action_dim_mask"):
                        val = (
                            val.to(device=last_hidden.device, dtype=torch.bool)
                            if torch.is_tensor(val)
                            else torch.as_tensor(np.asarray(val), dtype=torch.bool, device=last_hidden.device)
                        )
                    prediction_kwargs[key] = val
            if "norm_stats" not in prediction_kwargs and getattr(self, "norm_stats", None) is not None:
                prediction_kwargs["norm_stats"] = self.norm_stats

        # Step 4: Action Expert Forward
        action_autocast_dtype = (
            torch.bfloat16 if getattr(self.action_model, "is_ode_head", False) else torch.float32
        )
        with torch.autocast("cuda", dtype=action_autocast_dtype):
            action_result = self.action_model.predict_action(
                last_hidden,
                state,
                embodiment_id=embodiment_id,
                ttt_states=ttt_states,
                return_ttt_states=return_ttt_states,
                **prediction_kwargs,
            )

        next_ttt_states = None
        pred_velocities = None
        if return_velocities:
            if return_ttt_states:
                pred_actions, pred_velocities, next_ttt_states = action_result
            else:
                pred_actions, pred_velocities = action_result
        elif return_ttt_states:
            pred_actions, next_ttt_states = action_result
        else:
            pred_actions = action_result

        normalized_actions = pred_actions.detach().cpu().numpy()
        result = {"normalized_actions": normalized_actions}
        if pred_velocities is not None:
            result["action_velocities"] = pred_velocities.detach().cpu().numpy()
        if return_ttt_states:
            # Keep GPU fast weights out of transport dictionaries.  The policy
            # server owns them and only serializes ``result`` to clients.
            return result, next_ttt_states
        return result
