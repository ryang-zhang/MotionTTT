# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025]. 
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].
# Action repeat is inspired by CogACT
# Modified by [Teli Ma/ HKUST GZ] in [2025]. 
# Modification: [modify to match with DiT4DiT].


from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature
import os

from DiT4DiT.model.modules.action_model.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)

from DiT4DiT.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)



class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(actions)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x

    @torch.no_grad()
    def prepare_fast_inference(self, timesteps_discretized: Sequence[int]) -> int:
        """Precompute step-specific fused (layer1 + layer2 + sinusoidal time) weights."""
        device = self.layer1.weight.device
        dtype = self.layer1.weight.dtype
        w = self.hidden_size

        w1 = self.layer1.weight.detach()
        b1 = self.layer1.bias.detach() if self.layer1.bias is not None else None
        w2 = self.layer2.weight.detach()
        w2_a = w2[:, :w]
        w2_tau = w2[:, w:]
        b2 = self.layer2.bias.detach() if self.layer2.bias is not None else None

        # layer1 -> layer2 has no activation in between, so fold W2_a @ W1 and per-step tau bias.
        w12 = torch.matmul(w2_a, w1).contiguous()  # (w, action_dim)
        base_bias = (
            torch.matmul(w2_a, b1)
            if b1 is not None
            else torch.zeros(w, device=device, dtype=dtype)
        )
        if b2 is not None:
            base_bias = base_bias + b2

        t_tensor = torch.tensor(list(timesteps_discretized), dtype=torch.long, device=device).unsqueeze(1)
        tau_embs = self.pos_encoding(t_tensor).to(dtype=dtype).squeeze(1)  # (num_steps, w)
        tau_proj = F.linear(tau_embs, w2_tau)  # (num_steps, w)
        step_biases = tuple((base_bias + tau_proj[s]).contiguous() for s in range(len(timesteps_discretized)))

        self._fast_w12 = w12
        self._fast_b12_steps = step_biases

        cache_bytes = w12.numel() * w12.element_size()
        for b in step_biases:
            cache_bytes += b.numel() * b.element_size()
        return cache_bytes

    def forward_fast(self, actions: torch.Tensor, step_idx: int) -> torch.Tensor:
        """CUDA-Graph-safe action encoding for precomputed step index ``step_idx``."""
        x = F.silu(F.linear(actions, self._fast_w12, self._fast_b12_steps[step_idx]))
        return self.layer3(x)



class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x

    @torch.no_grad()
    def prepare_fast_inference(self, timesteps_discretized: Sequence[int]) -> int:
        """Precompute step-specific fused (W1 + W2 + sinusoidal time) per-embodiment tables."""
        device = self.W1.W.device
        dtype = self.W1.W.dtype
        w = self.hidden_size

        w1_w = self.W1.W.detach()         # (E, d, w)
        w1_b = self.W1.b.detach()         # (E, w)
        w2_w = self.W2.W.detach()         # (E, 2w, w)
        w2_b = self.W2.b.detach()         # (E, w)
        w2_a = w2_w[:, :w, :]             # (E, w, w)
        w2_tau = w2_w[:, w:, :]           # (E, w, w)

        w12 = torch.bmm(w1_w, w2_a).contiguous()                         # (E, d, w)
        base_bias = torch.bmm(w1_b.unsqueeze(1), w2_a).squeeze(1) + w2_b  # (E, w)

        t_tensor = torch.tensor(list(timesteps_discretized), dtype=torch.long, device=device).unsqueeze(1)
        tau_embs = self.pos_encoding(t_tensor).to(dtype=dtype).squeeze(1)  # (num_steps, w)
        step_biases = tuple(
            (base_bias + torch.einsum("w,ewh->eh", tau_embs[s], w2_tau)).contiguous()
            for s in range(len(timesteps_discretized))
        )

        self._fast_W12 = w12
        self._fast_b12_steps = step_biases

        cache_bytes = w12.numel() * w12.element_size()
        for b in step_biases:
            cache_bytes += b.numel() * b.element_size()
        return cache_bytes

    def forward_fast(
        self,
        actions: torch.Tensor,
        step_idx: int,
        cat_ids: torch.Tensor,
    ) -> torch.Tensor:
        """CUDA-Graph-safe per-embodiment action encoding for precomputed step ``step_idx``."""
        w12 = self._fast_W12[cat_ids]
        b12 = self._fast_b12_steps[step_idx][cat_ids]
        x = F.silu(torch.bmm(actions, w12) + b12.unsqueeze(1))
        return self.W3(x, cat_ids)


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}

class FlowmatchingActionHead(nn.Module):
    """Flow-matching action head with optional per-embodiment projection heads.

    If ``framework.action_model.multi_embodiment`` is True (stage-2 setup), the
    three projection layers (action encoder, state encoder, action decoder)
    become ``CategorySpecificMLP``/``MultiEmbodimentActionEncoder`` instances
    indexed by ``embodiment_id`` (LongTensor of shape (B,)). The DiT trunk and
    position embedding stay shared across all embodiments -- that's where
    cross-embodiment knowledge transfer happens.

    If ``multi_embodiment`` is False (legacy stage-1/joint behavior), the head
    behaves exactly as before with shared MLP projections.
    """

    def __init__(
        self,
        full_config,
    ):
        super().__init__()
        config = full_config.framework.action_model
        self.hidden_size = config.hidden_size
        self.full_config = full_config
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]

        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]
        diffusion_model_cfg = config.diffusion_model_cfg
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        self.model = DiT(**diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.future_action_window_size + 1
        self.num_inference_timesteps = config.num_inference_timesteps

        # Multi-embodiment toggle: per-embodiment action/state/decoder projections.
        self.multi_embodiment = bool(getattr(config, "multi_embodiment", False))
        self.num_embodiments = int(getattr(config, "max_num_embodiments", 32))

        if self.multi_embodiment:
            self.state_encoder = CategorySpecificMLP(
                num_categories=self.num_embodiments,
                input_dim=config.state_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim,
            ) if config.state_dim else None

            self.action_encoder = MultiEmbodimentActionEncoder(
                action_dim=config.action_dim,
                hidden_size=self.input_embedding_dim,
                num_embodiments=self.num_embodiments,
            )
            self.action_decoder = CategorySpecificMLP(
                num_categories=self.num_embodiments,
                input_dim=self.model.config.output_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.action_dim,
            )
        else:
            self.state_encoder = MLP(
                input_dim=config.state_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.input_embedding_dim,
            ) if config.state_dim else None

            self.action_encoder = ActionEncoder(
                action_dim=config.action_dim,
                hidden_size=self.input_embedding_dim,
            )
            self.action_decoder = MLP(
                input_dim=self.model.config.output_dim,
                hidden_dim=self.hidden_size,
                output_dim=self.action_dim,
            )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.share_cross_attn_kv = bool(getattr(config, "share_cross_attn_kv", False))
        self.config = config

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return sample / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    # ---- Per-embodiment projection helpers (thin wrappers that hide the
    # ---- cat_ids argument so forward() stays readable in both modes) ----

    def _encode_action(self, noisy_trajectory, t_discretized, embodiment_id):
        if self.multi_embodiment:
            return self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)
        return self.action_encoder(noisy_trajectory, t_discretized)

    def _encode_state(self, state, embodiment_id):
        if self.state_encoder is None or state is None:
            return None
        if self.multi_embodiment:
            return self.state_encoder(state, embodiment_id)
        return self.state_encoder(state)

    def _decode_action(self, model_output, embodiment_id):
        if self.multi_embodiment:
            return self.action_decoder(model_output, embodiment_id)
        return self.action_decoder(model_output)

    def forward(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask=None,
        embodiment_id: torch.Tensor = None,
        return_diagnostics: bool = False,
        vl_embs_repeat_factor: int = 1,
    ):
        """
        vl_embs: shape (B, seq_length, feature_dim) or (R*B, seq_length, feature_dim)
        actions: shape (R*B, future_action_window_size, D_action)
        embodiment_id: LongTensor shape (R*B,), required when multi_embodiment=True
        """
        device = vl_embs.device
        if self.multi_embodiment and embodiment_id is None:
            raise ValueError(
                "FlowmatchingActionHead is in multi_embodiment mode; "
                "pass `embodiment_id` (LongTensor of shape (B,))."
            )

        # Handle shared K/V across repeated diffusion steps (B3):
        # - If caller passed un-repeated vl_embs (B) with repeated actions (R*B):
        #   keep un-repeated when share_cross_attn_kv=True, or repeat when False.
        # - If caller passed repeated vl_embs (R*B) with vl_embs_repeat_factor=R:
        #   slice to un-repeated (B) when share_cross_attn_kv=True.
        if vl_embs.shape[0] < actions.shape[0]:
            rep = actions.shape[0] // vl_embs.shape[0]
            if vl_embs.shape[0] * rep != actions.shape[0]:
                raise ValueError(
                    f"actions batch {actions.shape[0]} is not a multiple of vl_embs batch {vl_embs.shape[0]}"
                )
            if not self.share_cross_attn_kv:
                vl_embs = vl_embs.repeat(rep, 1, 1)
                if encoder_attention_mask is not None and encoder_attention_mask.shape[0] != actions.shape[0]:
                    encoder_attention_mask = encoder_attention_mask.repeat(rep, 1)
        elif (
            self.share_cross_attn_kv
            and vl_embs_repeat_factor is not None
            and int(vl_embs_repeat_factor) > 1
            and vl_embs.shape[0] == actions.shape[0]
        ):
            base_b = vl_embs.shape[0] // int(vl_embs_repeat_factor)
            if base_b * int(vl_embs_repeat_factor) == vl_embs.shape[0]:
                vl_embs = vl_embs[:base_b]
                if encoder_attention_mask is not None and encoder_attention_mask.shape[0] == actions.shape[0]:
                    encoder_attention_mask = encoder_attention_mask[:base_b]

        # Embed noised action trajectory.
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * actions + t * noise
        velocity = noise - actions

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self._encode_action(noisy_trajectory, t_discretized, embodiment_id)

        # embed state (can be None)
        state_features = self._encode_state(state, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        sa_embs = torch.cat((state_features, action_features), dim=1) \
            if state_features is not None else action_features

        # Join VLM features with state and action embedding along sequence dimension.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )

        pred = self._decode_action(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]

        # Slice out only the action portion of pred and target.
        squared_error = (pred_actions - velocity) ** 2
        masked_error = squared_error * action_mask
        loss = masked_error.sum() / action_mask.sum().clamp_min(1.0)

        if return_diagnostics:
            diagnostics = {}
            # G1 dex3+head contract: body/WBC [0:36], head [yaw, pitch] [36:38].
            if actions.shape[-1] >= 38:
                body_mask = action_mask[..., :36]
                head_mask = action_mask[..., 36:38]
                diagnostics["body_action_loss"] = (
                    (squared_error[..., :36] * body_mask).sum()
                    / body_mask.sum().clamp_min(1.0)
                ).detach()
                diagnostics["head_action_loss"] = (
                    (squared_error[..., 36:38] * head_mask).sum()
                    / head_mask.sum().clamp_min(1.0)
                ).detach()
            return loss, diagnostics
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs: torch.Tensor,
        state: torch.Tensor = None,
        embodiment_id: torch.Tensor = None,
    ) -> torch.Tensor:
        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        if self.multi_embodiment and embodiment_id is None:
            raise ValueError(
                "predict_action in multi_embodiment mode requires `embodiment_id`."
            )
        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        state_features = self._encode_state(state, embodiment_id)

        # Run denoising steps (t goes from 1 -> 0, i.e. noise -> clean).
        for t in range(num_steps):
            t_cont = 1.0 - t / float(num_steps)  # e.g. goes 1, (N-1)/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self._encode_action(actions, timesteps_tensor, embodiment_id)
            # Maybe add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = torch.cat((state_features, action_features), dim=1) \
                if state_features is not None else action_features

            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps_tensor,
            )
            pred = self._decode_action(model_output, embodiment_id)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration (stepping from noise toward clean).
            actions = actions - dt * pred_velocity
        return actions

    @torch.no_grad()
    def prepare_fast_inference(
        self,
        dtype: torch.dtype = torch.float32,
    ) -> dict:
        """Prepare zero-compile, mathematically equivalent fast inference caches.

        1. Permanently converts ``self`` to ``dtype`` (default ``torch.float32``)
           so inference runs natively in FP32 without per-call ``bf16->fp32``
           autocast weight casting.
        2. Precomputes static per-step denoising constants (discrete timesteps,
           ``ActionEncoder`` time-fused weights, position embeddings, DiT
           ``TimestepEncoder`` / ``AdaLayerNorm`` / ``proj_out_1`` tables).
        3. Builds post-load fused self-attention QKV weights on DiT self-attn
           blocks without altering ``state_dict()`` or training paths.
        """
        self.to(dtype=dtype)

        device = self.device
        action_horizon = int(
            self.action_horizon
            if self.action_horizon is not None
            else int(self.config.future_action_window_size) + 1
        )
        self.action_horizon = action_horizon
        num_steps = int(self.num_inference_timesteps)
        num_buckets = int(self.num_timestep_buckets)

        timesteps_discretized = [
            int((1.0 - t / float(num_steps)) * num_buckets)
            for t in range(num_steps)
        ]

        cache_bytes = 0
        cache_bytes += self.action_encoder.prepare_fast_inference(timesteps_discretized)

        if getattr(self.config, "add_pos_embed", False) and hasattr(self, "position_embedding"):
            pos_ids = torch.arange(action_horizon, dtype=torch.long, device=device)
            self._fast_pos_embs = (
                self.position_embedding(pos_ids).unsqueeze(0).to(dtype=dtype).contiguous()
            )
            cache_bytes += self._fast_pos_embs.numel() * self._fast_pos_embs.element_size()
        else:
            self._fast_pos_embs = None

        dit_info = self.model.prepare_fast_inference(timesteps_discretized)
        cache_bytes += dit_info["cache_bytes"]

        self._fast_dtype = dtype
        self._fast_num_steps = num_steps
        self._fast_dt = 1.0 / float(num_steps)
        self._fast_timesteps_discretized = tuple(timesteps_discretized)
        self._fast_inference_prepared = True

        return {
            "num_steps": num_steps,
            "action_horizon": action_horizon,
            "action_dim": int(self.action_dim),
            "dtype": dtype,
            "num_cross_attn_blocks": int(dit_info["num_cross_attn_blocks"]),
            "num_self_attn_blocks": int(dit_info["num_self_attn_blocks"]),
            "static_cache_mb": float(cache_bytes) / (1024.0 * 1024.0),
        }

    @torch.no_grad()
    def predict_action_fast(
        self,
        vl_embs: torch.Tensor,
        state: Optional[torch.Tensor],
        init_noise: torch.Tensor,
        embodiment_id: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero-compile, CUDA-Graph-safe fast action denoising inference.

        Args:
            vl_embs: CUDA tensor of shape ``(B, S_vl, D_vl)``, e.g. ``(1, 588, 2048)``.
            state: CUDA tensor of shape ``(B, 1, D_state)`` (e.g. ``(1, 1, 68)``) or ``None``.
            init_noise: CUDA tensor of shape ``(B, action_horizon, action_dim)`` (e.g. ``(1, 50, 38)``).
            embodiment_id: Optional CUDA ``torch.long`` tensor of shape ``(B,)`` when
                ``multi_embodiment=True``.

        Returns:
            CUDA tensor of shape ``(B, action_horizon, action_dim)`` in ``self._fast_dtype``.
        """
        if not getattr(self, "_fast_inference_prepared", False):
            raise RuntimeError(
                "FlowmatchingActionHead.predict_action_fast() requires prepare_fast_inference() first."
            )
        if self.multi_embodiment and embodiment_id is None:
            raise ValueError(
                "predict_action_fast in multi_embodiment mode requires `embodiment_id`."
            )

        fast_dtype = self._fast_dtype
        if vl_embs.dtype != fast_dtype:
            vl_embs = vl_embs.to(dtype=fast_dtype)

        if state is not None:
            if state.ndim == 2:
                state = state.unsqueeze(1)
            if state.dtype != fast_dtype:
                state = state.to(dtype=fast_dtype)

        actions = init_noise.to(dtype=fast_dtype) if init_noise.dtype != fast_dtype else init_noise

        state_features = self._encode_state(state, embodiment_id)

        # Measure #3: compute invariant cross-attention (K_vl, V_vl) once for all Euler steps.
        cached_cross_kv = self.model.precompute_cross_attn_kv(vl_embs)

        num_steps = self._fast_num_steps
        neg_dt = -self._fast_dt
        pos_embs = self._fast_pos_embs
        action_horizon = self.action_horizon
        action_encoder = self.action_encoder
        dit = self.model
        is_multi_emb = self.multi_embodiment

        for step_idx in range(num_steps):
            if is_multi_emb:
                action_features = action_encoder.forward_fast(actions, step_idx, embodiment_id)
            else:
                action_features = action_encoder.forward_fast(actions, step_idx)

            if pos_embs is not None:
                action_features = action_features + pos_embs

            if state_features is not None:
                sa_embs = torch.cat((state_features, action_features), dim=1)
            else:
                sa_embs = action_features

            model_output = dit.forward_fast(
                sa_embs,
                step_idx=step_idx,
                cached_cross_kv=cached_cross_kv,
                output_last_k=action_horizon,
            )
            pred_velocity = self._decode_action(model_output, embodiment_id)
            actions = torch.add(actions, pred_velocity, alpha=neg_dt)

        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype



def get_action_model(config=None):
    """
    Factory: build FlowmatchingActionHead from global framework config.
    
    Args:
        config: Global config (expects config.framework.action_model namespace).

    Returns:
        FlowmatchingActionHead: Initialized FlowMatchingActionHead.
    """
    return FlowmatchingActionHead(
        full_config=config
    )


if __name__ == "__main__":
    pass
