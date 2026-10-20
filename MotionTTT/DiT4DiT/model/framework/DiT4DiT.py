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

        batch_images = [example["image"] for example in flat_examples]
        instructions = [example["lang"] for example in flat_examples]

        # Cosmos sees B*K independent decision-time videos. Its output is then
        # reshaped back to [B, K, L, C] for the recurrent Action DiT scan.
        backbone_inputs = self.backbone_interface.build_cosmos_inputs(
            images=batch_images, instructions=instructions
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            backbone_outputs = self.backbone_interface(
                **backbone_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            if not self.video_fm_only:
                last_hidden = backbone_outputs.hidden_states[-1]
            else:
                last_hidden = None
            future_video_loss = getattr(backbone_outputs, "future_video_loss", None)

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

        with torch.autocast("cuda", dtype=torch.float32):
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

            repeated_diffusion_steps = int(
                self.config.trainer.repeated_diffusion_steps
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

                action_result = self.action_model.forward_sequence(
                    vl_embs=last_hidden,
                    actions=actions_target,
                    action_mask=action_mask,
                    state=state_tensor,
                    state_mask=state_mask_tensor,
                    embodiment_id=embodiment_id,
                    repeated_diffusion_steps=repeated_diffusion_steps,
                    return_diagnostics=True,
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
        ttt_update_mode: str = "per_decision",
        rtc_committed_actions=None,
        rtc_soft_commit_steps: int = 0,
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
        backbone_inputs = self.backbone_interface.build_cosmos_inputs(images=batch_images, instructions=instructions)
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

        # Match the expert's parameter dtype; a bf16 backbone can condition an
        # fp32 expert/fast-memory without relying on unsupported fp32 autocast.
        expert_dtype = next(self.action_model.parameters(), last_hidden).dtype
        last_hidden = last_hidden.to(dtype=expert_dtype)
        if state is not None:
            state = state.to(dtype=expert_dtype)
        action_mask = None
        if any("action_mask" in ex for ex in examples):
            if not all("action_mask" in ex for ex in examples):
                raise ValueError("Every example must provide action_mask when masking is enabled")
            action_mask = torch.as_tensor(
                np.stack([ex["action_mask"] for ex in examples]),
                device=last_hidden.device, dtype=torch.bool,
            )
        prediction_options = {}
        if action_mask is not None:
            prediction_options["action_mask"] = action_mask
        if ttt_update_mode != "per_decision":
            prediction_options["ttt_update_mode"] = ttt_update_mode
        if rtc_committed_actions is not None:
            rtc_tensor = torch.as_tensor(
                np.asarray(rtc_committed_actions),
                device=last_hidden.device, dtype=expert_dtype,
            )
            if rtc_tensor.ndim == 2:
                rtc_tensor = rtc_tensor.unsqueeze(0)
            prediction_options["rtc_committed_actions"] = rtc_tensor
            prediction_options["rtc_soft_commit_steps"] = int(rtc_soft_commit_steps)
        # Step 4: Action Expert Forward
        with torch.autocast("cuda", enabled=False):
            action_result = self.action_model.predict_action(
                last_hidden,
                state,
                embodiment_id=embodiment_id,
                ttt_states=ttt_states,
                return_ttt_states=return_ttt_states,
                **prediction_options,
            )

        next_ttt_states = None
        if return_ttt_states:
            pred_actions, next_ttt_states = action_result
        else:
            pred_actions = action_result

        normalized_actions = pred_actions.detach().float().cpu().numpy()
        result = {"normalized_actions": normalized_actions}
        if return_ttt_states:
            # Keep GPU fast weights out of transport dictionaries.  The policy
            # server owns them and only serializes ``result`` to clients.
            return result, next_ttt_states
        return result
