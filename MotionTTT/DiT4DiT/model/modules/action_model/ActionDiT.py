# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025]. 
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].
# Action repeat is inspired by CogACT
# Modified by [Teli Ma/ HKUST GZ] in [2025]. 
# Modification: [modify to match with DiT4DiT].


from dataclasses import dataclass, field, replace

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
from DiT4DiT.model.masked_losses import valid_element_mean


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
    ttt_update_mode: str = field(
        default="per_denoise",
        metadata={"help": "Inference TTT updates: per_denoise or per_decision."},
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
        self.num_register_tokens = int(getattr(config, "num_register_tokens", 0))
        if self.num_register_tokens < 0:
            raise ValueError("num_register_tokens must be non-negative")
        if self.num_register_tokens > 0:
            self.register_tokens = nn.Parameter(
                torch.empty(1, self.num_register_tokens, self.input_embedding_dim)
            )
            nn.init.normal_(self.register_tokens, mean=0.0, std=0.02)
        else:
            self.register_tokens = None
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

    @staticmethod
    def _build_masked_flow_inputs(actions, action_mask, noise, t):
        """Build flow-matching inputs/targets without leaking padded DoFs.

        Invalid dimensions are removed before the action encoder sees them.
        ``torch.where`` is intentional: unlike multiplication by zero, it also
        prevents NaN/Inf values in padded source columns from propagating.
        """
        if action_mask.shape != actions.shape:
            raise ValueError(
                f"action_mask must match actions, got {tuple(action_mask.shape)} "
                f"versus {tuple(actions.shape)}"
            )
        if noise.shape != actions.shape:
            raise ValueError(
                f"noise must match actions, got {tuple(noise.shape)} "
                f"versus {tuple(actions.shape)}"
            )

        valid_mask = action_mask.to(device=actions.device, dtype=torch.bool)
        zeros = torch.zeros_like(actions)
        masked_actions = torch.where(valid_mask, actions, zeros)
        masked_noise = torch.where(valid_mask, noise, zeros)
        noisy_trajectory = torch.where(
            valid_mask,
            (1 - t) * masked_actions + t * masked_noise,
            zeros,
        )
        velocity = torch.where(
            valid_mask,
            masked_noise - masked_actions,
            zeros,
        )
        return noisy_trajectory, velocity, valid_mask

    @staticmethod
    def _apply_state_mask(state, state_mask):
        """Zero padded state DoFs before state projection."""
        if state is None:
            return None
        if state_mask is None:
            return state
        if state_mask.shape != state.shape:
            raise ValueError(
                f"state_mask must match state, got {tuple(state_mask.shape)} "
                f"versus {tuple(state.shape)}"
            )
        valid_mask = state_mask.to(device=state.device, dtype=torch.bool)
        return torch.where(valid_mask, state, torch.zeros_like(state))

    def _prepend_register_tokens(self, sa_embs):
        if self.register_tokens is None:
            return sa_embs
        registers = self.register_tokens.to(dtype=sa_embs.dtype).expand(
            sa_embs.shape[0], -1, -1
        )
        return torch.cat((registers, sa_embs), dim=1)

    def forward(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        state: torch.Tensor = None,
        state_mask: torch.Tensor = None,
        encoder_attention_mask=None,
        embodiment_id: torch.Tensor = None,
        return_diagnostics: bool = False,
    ):
        """
        vl_embs: shape (B, seq_length, feature_dim)
        actions: shape (B, future_action_window_size, D_action)
        embodiment_id: LongTensor shape (B,), required when multi_embodiment=True
        """
        device = vl_embs.device
        if self.multi_embodiment and embodiment_id is None:
            raise ValueError(
                "FlowmatchingActionHead is in multi_embodiment mode; "
                "pass `embodiment_id` (LongTensor of shape (B,))."
            )
        if state is None and state_mask is not None:
            raise ValueError("state_mask was provided but state is None")

        # Embed noised action trajectory.
        noise = torch.randn_like(actions)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory, velocity, action_mask = self._build_masked_flow_inputs(
            actions, action_mask, noise, t
        )

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self._encode_action(noisy_trajectory, t_discretized, embodiment_id)

        # embed state (can be None)
        state = self._apply_state_mask(state, state_mask)
        state_features = self._encode_state(state, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # state and action embedding along sequence dimension.
        sa_embs = torch.cat((state_features, action_features), dim=1) \
            if state_features is not None else action_features
        sa_embs = self._prepend_register_tokens(sa_embs)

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
        masked_error = torch.where(action_mask, squared_error, torch.zeros_like(squared_error))
        loss = valid_element_mean(masked_error.sum(), action_mask.sum())

        if return_diagnostics:
            diagnostics = {"valid_action_count": action_mask.sum().detach()}
            # G1 dex3+head contract: body/WBC [0:36], head [yaw, pitch] [36:38].
            if actions.shape[-1] >= 38:
                body_mask = action_mask[..., :36]
                head_mask = action_mask[..., 36:38]
                diagnostics["body_valid_count"] = body_mask.sum().detach()
                diagnostics["head_valid_count"] = head_mask.sum().detach()
                diagnostics["body_action_loss"] = (
                    torch.where(
                        body_mask,
                        squared_error[..., :36],
                        torch.zeros_like(squared_error[..., :36]),
                    ).sum()
                    / body_mask.sum().clamp_min(1.0)
                ).detach()
                diagnostics["head_action_loss"] = (
                    torch.where(
                        head_mask,
                        squared_error[..., 36:38],
                        torch.zeros_like(squared_error[..., 36:38]),
                    ).sum()
                    / head_mask.sum().clamp_min(1.0)
                ).detach()
            return loss, diagnostics
        return loss

    def forward_sequence(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        state: torch.Tensor = None,
        state_mask: torch.Tensor = None,
        encoder_attention_mask=None,
        embodiment_id: torch.Tensor = None,
        repeated_diffusion_steps: int = 1,
        return_diagnostics: bool = False,
        sequence_valid_mask: torch.Tensor = None,
        action_time_mask: torch.Tensor = None,
    ):
        """Sequence action forcing over K robot decisions.

        Every (batch, repeat, decision) item receives independent flow noise and
        time. TTT state is carried only along K for each independent (batch,
        repeat) trajectory, with full BPTT through the sequence.
        """
        if actions.ndim != 4:
            raise ValueError(
                "actions must have shape (B, K, H, D), "
                f"got {tuple(actions.shape)}"
            )
        if vl_embs.ndim != 4:
            raise ValueError(
                "vl_embs must have shape (B, K, L, C), "
                f"got {tuple(vl_embs.shape)}"
            )
        batch_size, sequence_length, action_horizon, action_dim = actions.shape
        repeats = int(repeated_diffusion_steps)
        if repeats <= 0:
            raise ValueError("repeated_diffusion_steps must be positive")
        if action_horizon != self.action_horizon or action_dim != self.action_dim:
            raise ValueError(
                f"Expected action shape (*, *, {self.action_horizon}, {self.action_dim}), "
                f"got {tuple(actions.shape)}"
            )
        if vl_embs.shape[:2] != (batch_size, sequence_length):
            raise ValueError("Action and VL sequences must share B and K")
        if action_mask.shape != actions.shape:
            raise ValueError(
                f"action_mask must match actions, got {tuple(action_mask.shape)} "
                f"versus {tuple(actions.shape)}"
            )
        if self.multi_embodiment and embodiment_id is None:
            raise ValueError(
                "FlowmatchingActionHead is in multi_embodiment mode; "
                "pass embodiment_id with shape (B, K)."
            )

        if sequence_valid_mask is None:
            sequence_valid_mask = torch.ones((batch_size, sequence_length), dtype=torch.bool, device=actions.device)
        else:
            sequence_valid_mask = sequence_valid_mask.to(device=actions.device, dtype=torch.bool)
        if sequence_valid_mask.shape != (batch_size, sequence_length):
            raise ValueError("sequence_valid_mask must have shape (B, K)")
        if action_time_mask is None:
            action_time_mask = action_mask.any(dim=-1)
        else:
            action_time_mask = action_time_mask.to(device=actions.device, dtype=torch.bool)
        if action_time_mask.shape != actions.shape[:3]:
            raise ValueError("action_time_mask must have shape (B, K, H)")
        action_time_mask = action_time_mask & sequence_valid_mask[..., None]
        action_mask = action_mask.bool() & action_time_mask[..., None]

        # Layout before flattening is [B, R, K, ...], so every (b, r) owns one
        # recurrent TTT trajectory and K is the only recurrent axis.
        expanded_actions = actions[:, None].expand(
            batch_size, repeats, sequence_length, action_horizon, action_dim
        )
        flat_actions = expanded_actions.reshape(
            batch_size * repeats * sequence_length, action_horizon, action_dim
        )
        expanded_mask = action_mask[:, None].expand(
            batch_size, repeats, sequence_length, action_horizon, action_dim
        ).reshape_as(flat_actions)
        noise = torch.randn_like(flat_actions)
        flat_t = self.sample_time(
            flat_actions.shape[0], device=actions.device, dtype=actions.dtype
        )
        noisy_trajectory, velocity, expanded_mask = self._build_masked_flow_inputs(
            flat_actions,
            expanded_mask,
            noise,
            flat_t[:, None, None],
        )
        flat_t_discretized = (flat_t * self.num_timestep_buckets).long()

        flat_embodiment_id = None
        if embodiment_id is not None:
            if embodiment_id.shape != (batch_size, sequence_length):
                raise ValueError(
                    "embodiment_id must have shape (B, K), "
                    f"got {tuple(embodiment_id.shape)}"
                )
            flat_embodiment_id = embodiment_id[:, None].expand(
                batch_size, repeats, sequence_length
            ).reshape(-1)

        action_features = self._encode_action(
            noisy_trajectory, flat_t_discretized, flat_embodiment_id
        )
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_horizon, dtype=torch.long, device=actions.device)
            action_features = action_features + self.position_embedding(pos_ids).unsqueeze(0)

        state_features = None
        if state is not None:
            if state.shape[:2] != (batch_size, sequence_length):
                raise ValueError("state must have leading shape (B, K)")
            if state_mask is not None and state_mask.shape != state.shape:
                raise ValueError(
                    f"state_mask must match state, got {tuple(state_mask.shape)} "
                    f"versus {tuple(state.shape)}"
                )
            expanded_state = state[:, None].expand(
                batch_size, repeats, *state.shape[1:]
            )
            flat_state = expanded_state.reshape(
                batch_size * repeats * sequence_length, *state.shape[2:]
            )
            flat_state_mask = None
            if state_mask is not None:
                flat_state_mask = state_mask[:, None].expand(
                    batch_size, repeats, *state_mask.shape[1:]
                ).reshape(
                    batch_size * repeats * sequence_length,
                    *state_mask.shape[2:],
                )
            flat_state = self._apply_state_mask(flat_state, flat_state_mask)
            state_features = self._encode_state(flat_state, flat_embodiment_id)
        elif state_mask is not None:
            raise ValueError("state_mask was provided but state is None")

        sa_embs = (
            torch.cat((state_features, action_features), dim=1)
            if state_features is not None
            else action_features
        )
        sa_embs = self._prepend_register_tokens(sa_embs)
        sa_embs = sa_embs.reshape(
            batch_size * repeats,
            sequence_length,
            sa_embs.shape[-2],
            sa_embs.shape[-1],
        )

        expanded_vl = vl_embs[:, None].expand(
            batch_size, repeats, *vl_embs.shape[1:]
        )
        sequence_vl = expanded_vl.reshape(
            batch_size * repeats,
            sequence_length,
            vl_embs.shape[-2],
            vl_embs.shape[-1],
        )
        sequence_t = flat_t_discretized.reshape(
            batch_size * repeats, sequence_length
        )

        sequence_attention_mask = None
        if encoder_attention_mask is not None:
            if encoder_attention_mask.shape[:2] != (batch_size, sequence_length):
                raise ValueError("encoder_attention_mask must have leading shape (B, K)")
            sequence_attention_mask = encoder_attention_mask[:, None].expand(
                batch_size, repeats, *encoder_attention_mask.shape[1:]
            ).reshape(
                batch_size * repeats,
                sequence_length,
                *encoder_attention_mask.shape[2:],
            )

        prefix_length = sa_embs.shape[-2] - action_horizon
        token_mask = torch.cat((
            sequence_valid_mask[..., None].expand(-1, -1, prefix_length), action_time_mask,
        ), dim=-1)
        token_mask = token_mask[:, None].expand(batch_size, repeats, *token_mask.shape[1:]).reshape(
            batch_size * repeats, sequence_length, -1)
        sequence_valid = sequence_valid_mask[:, None].expand(batch_size, repeats, sequence_length).reshape(
            batch_size * repeats, sequence_length)

        model_output, _ = self.model.forward_sequence(
            hidden_states=sa_embs,
            encoder_hidden_states=sequence_vl,
            encoder_attention_mask=sequence_attention_mask,
            timestep=sequence_t,
            token_valid_mask=token_mask,
            sequence_valid_mask=sequence_valid,
        )
        flat_model_output = model_output.reshape(
            batch_size * repeats * sequence_length,
            model_output.shape[-2],
            model_output.shape[-1],
        )
        pred = self._decode_action(flat_model_output, flat_embodiment_id)
        pred_actions = pred[:, -action_horizon:]

        squared_error = (pred_actions - velocity) ** 2
        masked_error = torch.where(
            expanded_mask, squared_error, torch.zeros_like(squared_error)
        )
        loss = valid_element_mean(masked_error.sum(), expanded_mask.sum())

        if return_diagnostics:
            diagnostics = {"valid_action_count": expanded_mask.sum().detach()}
            if action_dim >= 38:
                body_mask = expanded_mask[..., :36]
                head_mask = expanded_mask[..., 36:38]
                diagnostics["body_valid_count"] = body_mask.sum().detach()
                diagnostics["head_valid_count"] = head_mask.sum().detach()
                diagnostics["body_action_loss"] = (
                    torch.where(
                        body_mask,
                        squared_error[..., :36],
                        torch.zeros_like(squared_error[..., :36]),
                    ).sum()
                    / body_mask.sum().clamp_min(1.0)
                ).detach()
                diagnostics["head_action_loss"] = (
                    torch.where(
                        head_mask,
                        squared_error[..., 36:38],
                        torch.zeros_like(squared_error[..., 36:38]),
                    ).sum()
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
        ttt_states=None,
        return_ttt_states: bool = False,
        sequence_valid_mask: torch.Tensor = None,
        action_time_mask: torch.Tensor = None,
        ttt_update_mode: str | None = None,
    ):
        """Denoise one action chunk and optionally return its committed TTT state.

        ``per_denoise`` carries updated fast weights between solver evaluations
        while keeping temporal RoPE at the current robot decision. The fallback
        ``per_decision`` starts every evaluation from the same history state.
        Both commit the final candidate, advancing the step once per valid
        decision. The argument overrides config; missing config defaults to
        ``per_denoise``, including for older checkpoints.
        """
        if ttt_update_mode is None:
            ttt_update_mode = getattr(self.config, "ttt_update_mode", "per_denoise")
        if ttt_update_mode not in ("per_denoise", "per_decision"):
            raise ValueError(
                "ttt_update_mode must be 'per_denoise' or 'per_decision', "
                f"got {ttt_update_mode!r}"
            )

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

        token_mask = None
        if sequence_valid_mask is not None or action_time_mask is not None:
            if sequence_valid_mask is None:
                sequence_valid_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            else:
                sequence_valid_mask = sequence_valid_mask.to(device=device, dtype=torch.bool)
            if action_time_mask is None:
                action_time_mask = sequence_valid_mask[:, None].expand(-1, self.action_horizon)
            else:
                action_time_mask = action_time_mask.to(device=device, dtype=torch.bool) & sequence_valid_mask[:, None]
            actions = torch.where(action_time_mask[..., None], actions, torch.zeros_like(actions))

        num_steps = self.num_inference_timesteps
        if num_steps <= 0:
            raise ValueError("num_inference_timesteps must be positive")
        dt = 1.0 / num_steps

        state_features = self._encode_state(state, embodiment_id)
        solver_ttt_states = ttt_states
        decision_steps = None
        if ttt_update_mode == "per_denoise":
            decision_steps = (
                [s.step if s is not None else 0 for s in ttt_states]
                if ttt_states is not None
                else [0] * self.model.num_ttt_layers
            )
        committed_ttt_states = None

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
            sa_embs = self._prepend_register_tokens(sa_embs)

            mask_kwargs = {}
            if sequence_valid_mask is not None:
                prefix_length = sa_embs.shape[-2] - self.action_horizon
                token_mask = torch.cat((sequence_valid_mask[:, None].expand(-1, prefix_length), action_time_mask), dim=-1)
                mask_kwargs = {"token_valid_mask": token_mask, "ttt_update_mask": sequence_valid_mask}

            # Run model forward.
            model_output, candidate_ttt_states = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps_tensor,
                ttt_states=solver_ttt_states,
                return_ttt_states=True,
                **mask_kwargs,
            )
            pred = self._decode_action(model_output, embodiment_id)

            pred_velocity = pred[:, -self.action_horizon :]

            # Update actions using euler integration (stepping from noise toward clean).
            actions = actions - dt * pred_velocity
            if action_time_mask is not None:
                actions = torch.where(action_time_mask[..., None], actions, torch.zeros_like(actions))

            if ttt_update_mode == "per_denoise":
                # Carry fast weights at the original inner LR, but keep RoPE
                # fixed for every solver evaluation of this robot decision.
                solver_ttt_states = [
                    replace(candidate, step=step)
                    for candidate, step in zip(candidate_ttt_states, decision_steps)
                ]

            # Commit the original final candidate: valid examples advance by
            # one decision, while masked examples keep their previous step.
            if t == num_steps - 1:
                committed_ttt_states = candidate_ttt_states

        if committed_ttt_states is None:
            raise RuntimeError("Denoising completed without producing TTT states")
        committed_ttt_states = [
            ttt_state.detach() for ttt_state in committed_ttt_states
        ]

        if return_ttt_states:
            return actions, committed_ttt_states
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype



def get_action_model(config=None):
    """
    Factory: build action head from global framework config.

    Selects ``FlowmatchingActionHead`` (default, ``action_head_type="flow_matching"``)
    or ``ODEActionHead`` (``action_head_type="ode"``).
    """
    action_cfg = getattr(getattr(config, "framework", None), "action_model", None)
    head_type = "flow_matching"
    if action_cfg is not None:
        raw_type = (
            action_cfg.get("action_head_type", "flow_matching")
            if hasattr(action_cfg, "get")
            else getattr(action_cfg, "action_head_type", "flow_matching")
        )
        if raw_type is not None:
            head_type = str(raw_type).lower()
    if head_type == "ode":
        from DiT4DiT.model.modules.action_model.ode_head import ODEActionHead

        return ODEActionHead(full_config=config)
    if head_type == "flow_matching":
        return FlowmatchingActionHead(full_config=config)
    raise ValueError(
        f"Unsupported framework.action_model.action_head_type: {head_type!r} "
        "(expected 'flow_matching' or 'ode')"
    )


if __name__ == "__main__":
    pass
