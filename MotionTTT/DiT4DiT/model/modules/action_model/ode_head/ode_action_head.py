"""ODEActionHead: Continuous-time action dynamics (arXiv:2611.01729) for MotionTTT."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any, Iterator, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from DiT4DiT.model.masked_losses import valid_element_mean
from DiT4DiT.model.modules.action_model.ActionDiT import (
    CategorySpecificMLP,
    DiTConfig,
    MLP,
)
from DiT4DiT.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT
from DiT4DiT.model.modules.action_model.flow_matching_head.ttt_layer import TTTState
from DiT4DiT.model.modules.action_model.ode_head.diversity_head import (
    DetachedGMMDiversityHead,
)
from DiT4DiT.model.modules.action_model.ode_head.ode_solver import (
    advance_ode_step,
    build_compiled_ode_chunk_fn,
    build_compiled_ode_step_fn,
    integrate_ode_chunk,
    integrate_ode_random_phase,
)

logger = logging.getLogger(__name__)
from DiT4DiT.model.modules.action_model.ode_head.state_init import (
    infer_initial_action_from_state,
)
from DiT4DiT.model.modules.action_model.ode_head.vector_field import (
    ConditionReadout,
    FiLMVectorField,
    InitActionHead,
    PrecomputedFieldContext,
)


@dataclass(frozen=True)
class ODERolloutState:
    """Immutable GPU-resident rollout state carrying both TTT fast weights and ODE continuity."""

    ttt_states: Optional[list[TTTState]] = None
    last_commanded_action: Optional[Tensor] = None  # (B, D_a) fp32 normalized
    last_chunk: Optional[Tensor] = None  # (B, H_infer, D_a) fp32 normalized
    action_dim_mask: Optional[Tensor] = None  # (B, D_a) bool
    decision_count: int = 0

    @property
    def last_action(self) -> Optional[Tensor]:
        """Alias for ``last_commanded_action``."""
        return self.last_commanded_action

    def detach(self) -> "ODERolloutState":
        return ODERolloutState(
            ttt_states=(
                None
                if self.ttt_states is None
                else [None if s is None else s.detach() for s in self.ttt_states]
            ),
            last_commanded_action=(
                None if self.last_commanded_action is None else self.last_commanded_action.detach()
            ),
            last_chunk=None if self.last_chunk is None else self.last_chunk.detach(),
            action_dim_mask=(
                None if self.action_dim_mask is None else self.action_dim_mask.detach()
            ),
            decision_count=int(self.decision_count),
        )


# Backward-friendly alias matching design_carbon naming.
MotionTTTRolloutState = ODERolloutState


@dataclass(frozen=True)
class ODEDecisionContext:
    """Precomputed single-decision ODE context returned by ``encode_decision`` for streaming."""

    field_ctx: PrecomputedFieldContext
    z_k: Tensor
    a_start: Tensor  # (B, D_a) fp32
    dof_mask: Tensor  # (B, D_a) bool (includes sequence_valid_mask)
    base_dof_mask: Tensor  # (B, D_a) bool (embodiment valid channels, independent of sequence_valid_mask)
    total_time: float
    diversity_vel_fn: Optional[Any] = None
    infer_action_clamp: Optional[tuple[float, float]] = None


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


class ODEActionHead(nn.Module):
    """MotionTTT continuous-time ODE action head.

    Replaces multi-step noisy flow denoising with:
      1. Clean 1-pass ``ActionDiT + 8x TTTLayer`` encoding at canonical ``timestep=0``
         (zero noisy action tokens, exact 1:1 train/inference TTT update parity).
      2. Precomputed multi-embodiment 4-layer ``FiLMVectorField`` in FP32 with
         zero-subspace DoF masking and smooth velocity bounding.
      3. Coarse-stride FSAL C^1 Cubic Hermite dense output (or random-phase / fine-step)
         integration with physical-time contractive perturbation.
      4. Detached ``InitActionHead`` + optional detached GMM ``DiversityHead``.
    """

    is_ode_head: bool = True

    def __init__(self, full_config: Any) -> None:
        super().__init__()
        config = full_config.framework.action_model
        self.full_config = full_config
        self.config = config
        self.norm_stats: Optional[Mapping[str, Any]] = None

        self.hidden_size = int(config.hidden_size)
        action_model_type = config.action_model_type
        action_model_cfg = DiTConfig[action_model_type]

        diffusion_model_cfg = dict(config.diffusion_model_cfg)
        diffusion_model_cfg = {**action_model_cfg, **diffusion_model_cfg}
        self.input_embedding_dim = int(diffusion_model_cfg["input_embedding_dim"])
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

        self.action_dim = int(config.action_dim)
        self.state_dim = int(getattr(config, "state_dim", 0) or 0)
        self.action_horizon = int(config.future_action_window_size) + 1
        self.multi_embodiment = bool(getattr(config, "multi_embodiment", False))
        self.num_embodiments = int(getattr(config, "max_num_embodiments", 32))

        # Access all ode_cfg fields explicitly so AccessTrackedConfig persists them!
        ode_cfg = _cfg_get(config, "ode_cfg", None)
        state_in_dit_raw = _cfg_get(ode_cfg, "state_in_dit", None)
        proprio_mode = _cfg_get(ode_cfg, "proprio_mode", None)
        if state_in_dit_raw is not None:
            self.state_in_dit = bool(state_in_dit_raw)
        elif proprio_mode is not None:
            self.state_in_dit = str(proprio_mode).lower() != "field_only"
        else:
            self.state_in_dit = True

        self.num_query_tokens = int(_cfg_get(ode_cfg, "num_query_tokens", 0))
        if self.num_query_tokens < 0:
            raise ValueError("ode_cfg.num_query_tokens must be non-negative")
        if self.num_register_tokens == 0 and self.num_query_tokens == 0:
            # Always keep clean readout tokens even if register_tokens are disabled.
            self.num_query_tokens = 4
        if self.num_query_tokens > 0:
            self.ode_query_tokens = nn.Parameter(
                torch.empty(1, self.num_query_tokens, self.input_embedding_dim)
            )
            nn.init.normal_(self.ode_query_tokens, mean=0.0, std=0.02)
        else:
            self.ode_query_tokens = None

        self.z_dim = int(_cfg_get(ode_cfg, "z_dim", 512))
        default_slot_dim = 256 if self.num_query_tokens > 0 else 64
        self.cond_slot_dim = int(_cfg_get(ode_cfg, "cond_slot_dim", default_slot_dim))
        self.vf_width = int(_cfg_get(ode_cfg, "vf_width", 768))
        self.vf_num_layers = int(_cfg_get(ode_cfg, "vf_num_layers", 4))
        v_max_raw = _cfg_get(ode_cfg, "velocity_max", 10.0)
        self.velocity_max = None if v_max_raw is None else float(v_max_raw)
        self.use_chunk_phase = bool(_cfg_get(ode_cfg, "use_chunk_phase", False))
        self.phase_embed_dim = int(_cfg_get(ode_cfg, "phase_embed_dim", 32))

        self.train_hz = float(_cfg_get(ode_cfg, "train_hz", 50.0))
        if self.train_hz <= 0.0:
            raise ValueError(f"ode_cfg.train_hz must be positive, got {self.train_hz}")
        self.dt_train = 1.0 / self.train_hz

        self.train_solver = str(_cfg_get(ode_cfg, "train_solver", "rk2")).lower()
        self.train_stride = int(_cfg_get(ode_cfg, "train_stride", 5))
        self.train_substeps = int(_cfg_get(ode_cfg, "train_substeps", 1))
        self.dense_output_mode = str(_cfg_get(ode_cfg, "dense_output_mode", "hermite")).lower()
        if self.dense_output_mode not in ("hermite", "random_phase"):
            raise ValueError(
                f"ode_cfg.dense_output_mode must be 'hermite' or 'random_phase', got {self.dense_output_mode!r}"
            )
        self.ode_checkpoint_segments = int(_cfg_get(ode_cfg, "ode_checkpoint_segments", 0))

        # Contractive perturbation (rate-invariant physical half-life calibration).
        self.perturb_prob = float(_cfg_get(ode_cfg, "perturb_prob", 0.5))
        self.perturb_sigma = _cfg_get(ode_cfg, "perturb_sigma", 0.04)
        self.perturb_half_life_sec = float(_cfg_get(ode_cfg, "perturb_half_life_sec", 0.10))
        if self.perturb_half_life_sec <= 0.0:
            raise ValueError("ode_cfg.perturb_half_life_sec must be positive")
        self.contraction_rate = math.log(2.0) / self.perturb_half_life_sec
        self.on_policy_perturb_prob = float(_cfg_get(ode_cfg, "on_policy_perturb_prob", 0.0))

        # Detached InitActionHead configuration.
        self.use_init_action_head = bool(_cfg_get(ode_cfg, "use_init_action_head", True))
        self.init_action_hidden_dim = int(_cfg_get(ode_cfg, "init_action_hidden_dim", 512))
        self.init_action_loss_weight = float(_cfg_get(ode_cfg, "init_action_loss_weight", 0.1))
        self.init_episode_start_weight = float(_cfg_get(ode_cfg, "init_episode_start_weight", 3.0))
        self.init_start_sub_prob = float(_cfg_get(ode_cfg, "init_start_sub_prob", 0.05))

        # Optional Tier-0 horizon-rebalanced Huber + smoothed velocity supervision (off by default for parity).
        huber_delta_raw = _cfg_get(ode_cfg, "path_huber_delta", None)
        self.path_huber_delta: Optional[float] = (
            None if huber_delta_raw is None else float(huber_delta_raw)
        )
        self.exec_horizon_loss_weight = float(_cfg_get(ode_cfg, "exec_horizon_loss_weight", 1.0))
        self.tail_horizon_loss_weight = float(_cfg_get(ode_cfg, "tail_horizon_loss_weight", 1.0))
        self.vel_loss_weight = float(_cfg_get(ode_cfg, "vel_loss_weight", 0.0))
        self.vel_loss_stride = int(_cfg_get(ode_cfg, "vel_loss_stride", 3))
        self.vel_huber_delta = float(_cfg_get(ode_cfg, "vel_huber_delta", 1.0))

        # Optional Detached GMM DiversityHead configuration.
        self.use_diversity_head = bool(_cfg_get(ode_cfg, "use_diversity_head", False))
        self.num_gmm_components = int(_cfg_get(ode_cfg, "num_gmm_components", 12))
        self.diversity_hidden_dim = int(_cfg_get(ode_cfg, "diversity_hidden_dim", 512))
        self.diversity_loss_weight = float(_cfg_get(ode_cfg, "diversity_loss_weight", 1.0))
        self.diversity_infer_mode = str(
            _cfg_get(ode_cfg, "diversity_infer_mode", "component_mean")
        ).lower()

        # Inference defaults.
        self.infer_solver = str(_cfg_get(ode_cfg, "infer_solver", "rk2")).lower()
        self.infer_stride = int(_cfg_get(ode_cfg, "infer_stride", 1))
        self.infer_substeps = int(_cfg_get(ode_cfg, "infer_substeps", 1))
        self.infer_execution_horizon = int(
            _cfg_get(ode_cfg, "infer_execution_horizon", min(30, self.action_horizon))
        )
        clamp_raw = _cfg_get(ode_cfg, "infer_action_clamp", (-1.0, 1.0))
        if clamp_raw is None:
            self.infer_action_clamp: Optional[tuple[float, float]] = None
        else:
            clamp_seq = list(clamp_raw)
            if len(clamp_seq) != 2:
                raise ValueError(f"infer_action_clamp must be a 2-element range or None, got {clamp_raw}")
            self.infer_action_clamp = (float(clamp_seq[0]), float(clamp_seq[1]))

        self.embodiment_layout = str(_cfg_get(ode_cfg, "embodiment_layout", "g1_dex3_head")).lower()
        self.sincos_layout = str(_cfg_get(ode_cfg, "sincos_layout", "per_key_ttt_pretrain")).lower()
        self.reset_mode = str(_cfg_get(ode_cfg, "reset_mode", "hybrid_analytical")).lower()
        self.hand_joint_slice = tuple(int(x) for x in _cfg_get(ode_cfg, "hand_joint_slice", (64, 78)))
        state_hand_slice_raw = _cfg_get(ode_cfg, "state_hand_slice", None)
        self.state_hand_slice = (
            None if state_hand_slice_raw is None else tuple(int(x) for x in state_hand_slice_raw)
        )

        # Stage-4 compute optimization flags (opt-in, graceful fallback on CPU/dynamic/errors).
        self.compile_ode_solver = bool(_cfg_get(ode_cfg, "compile_ode_solver", False))
        self.compile_dit_infer = bool(_cfg_get(ode_cfg, "compile_dit_infer", False))
        self.compile_mode = str(_cfg_get(ode_cfg, "compile_mode", "reduce-overhead"))
        self._compiled_ode_chunk_cache: dict = {}
        self._compiled_ode_step_cache: dict = {}
        self._scalar_tensor_cache: dict[tuple[float, torch.device], Tensor] = {}
        self._ode_compile_warned: bool = False

        # Pretrained state_encoder kept under identical key `action_model.state_encoder.*`
        # when state_in_dit=True for 100% strict Stage-1 checkpoint reuse.
        state_enc_hidden = int(_cfg_get(ode_cfg, "state_encoder_hidden_dim", self.hidden_size))
        if self.state_in_dit and self.state_dim > 0:
            if self.multi_embodiment:
                self.state_encoder: Optional[nn.Module] = CategorySpecificMLP(
                    num_categories=self.num_embodiments,
                    input_dim=self.state_dim,
                    hidden_dim=state_enc_hidden,
                    output_dim=self.input_embedding_dim,
                )
            else:
                self.state_encoder = MLP(
                    input_dim=self.state_dim,
                    hidden_dim=state_enc_hidden,
                    output_dim=self.input_embedding_dim,
                )
        else:
            self.state_encoder = None

        self.cond_readout = ConditionReadout(
            dit_output_dim=int(self.model.config.output_dim),
            num_registers=self.num_register_tokens,
            num_queries=self.num_query_tokens,
            slot_dim=self.cond_slot_dim,
            z_dim=self.z_dim,
        )
        self.vector_field = FiLMVectorField(
            action_dim=self.action_dim,
            state_dim=self.state_dim,
            z_dim=self.z_dim,
            width=self.vf_width,
            depth=self.vf_num_layers,
            v_max=self.velocity_max,
            use_chunk_phase=self.use_chunk_phase,
            phase_embed_dim=self.phase_embed_dim,
            multi_embodiment=self.multi_embodiment,
            num_embodiments=self.num_embodiments,
        )
        self.init_action_head = (
            InitActionHead(
                action_dim=self.action_dim,
                state_dim=self.state_dim,
                z_dim=self.z_dim,
                hidden_dim=self.init_action_hidden_dim,
                multi_embodiment=self.multi_embodiment,
                num_embodiments=self.num_embodiments,
            )
            if self.use_init_action_head
            else None
        )
        self.diversity_head = (
            DetachedGMMDiversityHead(
                feature_dim=self.vf_width,
                action_dim=self.action_dim,
                num_rate_knots=self.action_horizon,
                num_components=self.num_gmm_components,
                hidden_dim=self.diversity_hidden_dim,
                multi_embodiment=self.multi_embodiment,
                num_embodiments=self.num_embodiments,
            )
            if self.use_diversity_head
            else None
        )

    def _apply(self, fn, recurse: bool = True):
        if hasattr(self, "_compiled_ode_chunk_cache"):
            self._compiled_ode_chunk_cache.clear()
        if hasattr(self, "_compiled_ode_step_cache"):
            self._compiled_ode_step_cache.clear()
        if hasattr(self, "_scalar_tensor_cache"):
            self._scalar_tensor_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _cached_fp32_scalar(self, val: float, device: torch.device) -> Tensor:
        key = (float(val), device)
        t = self._scalar_tensor_cache.get(key)
        if t is not None:
            return t
        t = torch.tensor(float(val), device=device, dtype=torch.float32)
        if len(self._scalar_tensor_cache) >= 128:
            self._scalar_tensor_cache.clear()
        self._scalar_tensor_cache[key] = t
        return t

    def _integrate_ode_chunk_compiled(
        self,
        ctx: ODEDecisionContext,
        *,
        horizon: int,
        dt_fine: float,
        stride: int,
        substeps: int,
        solver: str,
        return_velocities: bool,
    ):
        vf = self.vector_field
        fctx = ctx.field_ctx
        fp32_w = fctx.fp32_weights if fctx.fp32_weights is not None else vf.get_fp32_weights()
        w_flat = fp32_w.flat_tensors()
        device = ctx.a_start.device
        cache_key = (
            int(horizon),
            int(stride),
            int(substeps),
            str(solver).lower(),
            ctx.infer_action_clamp,
            bool(return_velocities),
            int(ctx.a_start.shape[0]),
            device,
            self.compile_mode,
        )
        compiled_fn = self._compiled_ode_chunk_cache.get(cache_key)
        if compiled_fn is None:
            compiled_fn = build_compiled_ode_chunk_fn(
                horizon=int(horizon),
                stride=int(stride),
                substeps=int(substeps),
                solver=str(solver).lower(),
                clamp_range=ctx.infer_action_clamp,
                return_velocities=bool(return_velocities),
                width=vf.width,
                depth=vf.depth,
                eps=vf.out_norm.eps,
                v_max=vf.v_max,
                has_action_bias=fp32_w.action_b is not None,
                multi_embodiment=vf.multi_embodiment,
                use_chunk_phase=vf.use_chunk_phase,
                has_phase_bias=fp32_w.phase_proj_b is not None,
                device=device,
                compile_mode=self.compile_mode,
            )
            self._compiled_ode_chunk_cache[cache_key] = compiled_fn

        dt_fine_t = self._cached_fp32_scalar(dt_fine, device)
        phase_freqs = (
            None
            if (not vf.use_chunk_phase or vf.phase_freqs is None)
            else vf.phase_freqs.to(device=device, dtype=torch.float32)
        )
        with torch.autocast(device_type=device.type, enabled=False):
            torch.compiler.cudagraph_mark_step_begin()
            out = compiled_fn(
                ctx.a_start.float(),
                fctx.u_state.float(),
                ctx.dof_mask,
                dt_fine_t,
                fctx.embodiment_id,
                phase_freqs,
                fctx.gammas,
                fctx.betas,
                w_flat,
            )
        # Clone out of CUDAGraph static buffers so saved chunks/rollout state never alias.
        if return_velocities:
            return out[0].clone(), out[1].clone()
        return out.clone()

    def _step_action_compiled(
        self,
        a_curr: Tensor,
        ctx: ODEDecisionContext,
        *,
        dt: float,
        t_curr: float,
        solver: str,
        substeps: int,
        return_velocity: bool,
    ):
        vf = self.vector_field
        fctx = ctx.field_ctx
        fp32_w = fctx.fp32_weights if fctx.fp32_weights is not None else vf.get_fp32_weights()
        w_flat = fp32_w.flat_tensors()
        device = a_curr.device
        cache_key = (
            int(substeps),
            str(solver).lower(),
            ctx.infer_action_clamp,
            bool(return_velocity),
            int(a_curr.shape[0]),
            device,
            self.compile_mode,
        )
        compiled_fn = self._compiled_ode_step_cache.get(cache_key)
        if compiled_fn is None:
            compiled_fn = build_compiled_ode_step_fn(
                substeps=int(substeps),
                solver=str(solver).lower(),
                clamp_range=ctx.infer_action_clamp,
                return_velocity=bool(return_velocity),
                width=vf.width,
                depth=vf.depth,
                eps=vf.out_norm.eps,
                v_max=vf.v_max,
                has_action_bias=fp32_w.action_b is not None,
                multi_embodiment=vf.multi_embodiment,
                use_chunk_phase=vf.use_chunk_phase,
                has_phase_bias=fp32_w.phase_proj_b is not None,
                compile_mode=self.compile_mode,
            )
            self._compiled_ode_step_cache[cache_key] = compiled_fn

        dt_t = self._cached_fp32_scalar(dt, device)
        t_curr_t = torch.tensor(float(t_curr), device=device, dtype=torch.float32)
        inv_total_t = self._cached_fp32_scalar(1.0 / max(float(ctx.total_time), 1e-12), device)
        phase_freqs = (
            None
            if (not vf.use_chunk_phase or vf.phase_freqs is None)
            else vf.phase_freqs.to(device=device, dtype=torch.float32)
        )
        with torch.autocast(device_type=device.type, enabled=False):
            torch.compiler.cudagraph_mark_step_begin()
            out = compiled_fn(
                a_curr.float(),
                fctx.u_state.float(),
                ctx.dof_mask,
                dt_t,
                t_curr_t,
                inv_total_t,
                fctx.embodiment_id,
                phase_freqs,
                fctx.gammas,
                fctx.betas,
                w_flat,
            )
        if return_velocity:
            return out[0].clone(), out[1].clone()
        return out.clone()

    @property
    def device(self) -> torch.device:
        return next(iter(self.parameters())).device

    @property
    def dtype(self) -> torch.dtype:
        return next(iter(self.parameters())).dtype

    @staticmethod
    def _apply_state_mask(
        state: Optional[Tensor], state_mask: Optional[Tensor]
    ) -> Optional[Tensor]:
        if state is None:
            return None
        if state_mask is None:
            return state
        if state_mask.shape != state.shape:
            raise ValueError(
                f"state_mask must match state, got {tuple(state_mask.shape)} vs {tuple(state.shape)}"
            )
        valid_mask = state_mask.to(device=state.device, dtype=torch.bool)
        return torch.where(valid_mask, state, torch.zeros_like(state))

    def _encode_state(
        self, state: Optional[Tensor], embodiment_id: Optional[Tensor]
    ) -> Optional[Tensor]:
        if self.state_encoder is None or state is None:
            return None
        s = state.unsqueeze(1) if state.ndim == 2 else state
        if self.multi_embodiment:
            return self.state_encoder(s, embodiment_id)
        return self.state_encoder(s)

    def _build_clean_dit_tokens(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        state: Optional[Tensor] = None,
        state_mask: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Assemble clean noise-free DiT tokens [registers, optional state, optional queries]."""
        masked_state = self._apply_state_mask(state, state_mask)
        parts: list[Tensor] = []
        if self.register_tokens is not None:
            parts.append(
                self.register_tokens.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
            )
        if self.state_encoder is not None and masked_state is not None:
            s_tok = self._encode_state(masked_state.to(device=device, dtype=dtype), embodiment_id)
            parts.append(s_tok)
        if self.ode_query_tokens is not None:
            parts.append(
                self.ode_query_tokens.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
            )
        if not parts:
            raise RuntimeError("ODEActionHead has zero tokens to feed into ActionDiT.")
        return torch.cat(parts, dim=1), masked_state

    def _sigma_tensor(self, device: torch.device) -> Tensor:
        if isinstance(self.perturb_sigma, (list, tuple)):
            sig = torch.tensor(self.perturb_sigma, device=device, dtype=torch.float32)
            if sig.shape != (self.action_dim,):
                raise ValueError(
                    f"perturb_sigma list length {sig.shape} must match action_dim={self.action_dim}"
                )
            return sig.unsqueeze(0)
        return torch.full((1, self.action_dim), float(self.perturb_sigma), device=device, dtype=torch.float32)

    def _resolve_training_prev_action(
        self,
        actions: Tensor,
        prev_actions: Optional[Tensor],
        prev_action_mask: Optional[Tensor],
        action_mask: Tensor,
        sequence_valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return clean FP32 ``(prev_action [N, D], dof_mask [N, D])``."""
        device = actions.device
        # action_mask has shape (N, H, D)
        dim_valid = action_mask.any(dim=1) & sequence_valid_mask[:, None]
        if prev_actions is None:
            # Graceful fallback when dataloader has not yet enabled include_prev_action:
            # use frame 0 of each chunk as the start point.
            a_prev = actions[:, 0, :].float()
        else:
            a_prev = prev_actions.to(device=device, dtype=torch.float32)
            if prev_action_mask is not None:
                dim_valid = dim_valid & prev_action_mask.to(device=device, dtype=torch.bool)
        a_prev = torch.where(dim_valid, a_prev, torch.zeros_like(a_prev))
        return a_prev, dim_valid

    def _compute_ode_training_losses(
        self,
        z_flat: Tensor,
        state_flat: Optional[Tensor],
        state_mask_flat: Optional[Tensor],
        actions_flat: Tensor,
        action_mask_flat: Tensor,
        prev_actions_flat: Optional[Tensor],
        prev_action_mask_flat: Optional[Tensor],
        is_episode_start_flat: Optional[Tensor],
        sequence_valid_flat: Tensor,
        embodiment_id_flat: Optional[Tensor],
        batch_size: int,
        sequence_length: int,
        anchor_indices: Optional[Tensor] = None,
        return_diagnostics: bool = False,
    ):
        """Run vectorized (B*K) FP32 ODE rollout, contractive targets, and auxiliary detached heads."""
        device = z_flat.device
        n_total, horizon, d_a = actions_flat.shape

        with torch.autocast(device_type=device.type, enabled=False):
            actions_fp32 = actions_flat.float()
            mask_bool = action_mask_flat.to(device=device, dtype=torch.bool)
            seq_valid = sequence_valid_flat.to(device=device, dtype=torch.bool)

            a_prev_clean, dof_mask = self._resolve_training_prev_action(
                actions_fp32, prev_actions_flat, prev_action_mask_flat, mask_bool, seq_valid
            )
            # Restrict action_mask to channels whose start point is also valid.
            eff_action_mask = mask_bool & dof_mask.unsqueeze(1)
            safe_actions = torch.where(eff_action_mask, actions_fp32, torch.zeros_like(actions_fp32))

            field_ctx = self.vector_field.precompute_context(
                z_k=z_flat.float(),
                state_k=None if state_flat is None else state_flat.float(),
                state_mask=state_mask_flat,
                dof_mask=dof_mask,
                embodiment_id=embodiment_id_flat,
            )

            # ---- Detached InitActionHead ----
            init_loss: Optional[Tensor] = None
            init_pred: Optional[Tensor] = None
            if self.init_action_head is not None:
                init_pred = self.init_action_head(
                    z_k=z_flat,
                    state_k=state_flat,
                    state_mask=state_mask_flat,
                    dof_mask=dof_mask,
                    embodiment_id=embodiment_id_flat,
                )
                init_sq = (init_pred - a_prev_clean).square()
                if is_episode_start_flat is not None and self.init_episode_start_weight != 1.0:
                    ep_start = is_episode_start_flat.to(device=device, dtype=torch.bool)
                    weights = torch.where(
                        ep_start[:, None],
                        torch.full_like(init_sq, self.init_episode_start_weight),
                        torch.ones_like(init_sq),
                    )
                    init_num = torch.where(dof_mask, weights * init_sq, torch.zeros_like(init_sq)).sum()
                    init_den = torch.where(dof_mask, weights, torch.zeros_like(weights)).sum()
                else:
                    init_num = torch.where(dof_mask, init_sq, torch.zeros_like(init_sq)).sum()
                    init_den = dof_mask.sum()
                init_loss = valid_element_mean(init_num, init_den)

            # ---- Contractive Perturbation (NO train clamping!) ----
            sigma = self._sigma_tensor(device)
            if self.training and self.perturb_prob > 0.0:
                is_perturbed = (
                    torch.rand((n_total,), device=device) < self.perturb_prob
                ) & seq_valid
                raw_delta = torch.randn((n_total, d_a), device=device, dtype=torch.float32) * sigma
                delta = torch.where(
                    dof_mask & is_perturbed[:, None], raw_delta, torch.zeros_like(raw_delta)
                )
            else:
                is_perturbed = torch.zeros((n_total,), device=device, dtype=torch.bool)
                delta = torch.zeros((n_total, d_a), device=device, dtype=torch.float32)

            # Optional 2-pass batched detached on-policy handoff perturbation (Stage-2 polish).
            if (
                self.training
                and self.on_policy_perturb_prob > 0.0
                and sequence_length > 1
                and anchor_indices is not None
            ):
                with torch.no_grad():
                    clean_pred = integrate_ode_chunk(
                        lambda a, tau: self.vector_field.eval_velocity(a, field_ctx, tau_rel=tau),
                        a_prev_clean,
                        horizon=horizon,
                        dt_fine=self.dt_train,
                        stride=self.train_stride,
                        substeps=self.train_substeps,
                        solver=self.train_solver,
                        dof_mask=dof_mask,
                    ).view(batch_size, sequence_length, horizon, d_a)
                    anc = anchor_indices.to(device=device, dtype=torch.long)
                    strides = anc[:, 1:] - anc[:, :-1]  # (B, K-1)
                    prev_valid = seq_valid.view(batch_size, sequence_length)[:, :-1]
                    curr_valid = seq_valid.view(batch_size, sequence_length)[:, 1:]
                    eligible = (strides >= 1) & (strides <= horizon) & prev_valid & curr_valid
                    safe_idx = (strides - 1).clamp(0, horizon - 1)
                    b_idx = torch.arange(batch_size, device=device)[:, None].expand_as(safe_idx)
                    k_idx = torch.arange(sequence_length - 1, device=device)[None, :].expand_as(safe_idx)
                    handoff_pred = clean_pred[b_idx, k_idx, safe_idx]  # (B, K-1, D)
                    gt_prev_next = a_prev_clean.view(batch_size, sequence_length, d_a)[:, 1:]
                    handoff_err = torch.clamp(handoff_pred - gt_prev_next, -3.0 * sigma, 3.0 * sigma)
                    use_handoff = (
                        (torch.rand((batch_size, sequence_length - 1), device=device) < self.on_policy_perturb_prob)
                        & eligible
                    )
                    delta_bk = delta.view(batch_size, sequence_length, d_a).clone()
                    pert_bk = is_perturbed.view(batch_size, sequence_length).clone()
                    dof_next = dof_mask.view(batch_size, sequence_length, d_a)[:, 1:]
                    delta_bk[:, 1:] = torch.where(
                        use_handoff[:, :, None] & dof_next, handoff_err.detach(), delta_bk[:, 1:]
                    )
                    pert_bk[:, 1:] = pert_bk[:, 1:] | use_handoff
                    delta = delta_bk.reshape(n_total, d_a)
                    is_perturbed = pert_bk.reshape(n_total)

            # Optional episode-start InitActionHead residual substitution so f_theta learns cold-start contraction.
            if (
                self.training
                and init_pred is not None
                and self.init_start_sub_prob > 0.0
                and is_episode_start_flat is not None
            ):
                ep_start = is_episode_start_flat.to(device=device, dtype=torch.bool) & seq_valid
                sub_mask = (torch.rand((n_total,), device=device) < self.init_start_sub_prob) & ep_start
                init_err = torch.clamp(init_pred.detach() - a_prev_clean, -3.0 * sigma, 3.0 * sigma)
                delta = torch.where(sub_mask[:, None] & dof_mask, init_err, delta)
                is_perturbed = is_perturbed | sub_mask

            a_start = torch.where(dof_mask, a_prev_clean + delta, torch.zeros_like(a_prev_clean))

            # ---- Vectorized (B*K) Physical-Time ODE Integration ----
            def _vf_fn(a_state: Tensor, tau_rel: float) -> Tensor:
                return self.vector_field.eval_velocity(a_state, field_ctx, tau_rel=tau_rel)

            if self.dense_output_mode == "random_phase" and self.train_stride > 1:
                pred_traj, target_indices, elapsed_times = integrate_ode_random_phase(
                    _vf_fn,
                    a_start,
                    horizon=horizon,
                    dt_fine=self.dt_train,
                    stride=self.train_stride,
                    solver=self.train_solver,
                    dof_mask=dof_mask,
                    checkpoint_segments=self.ode_checkpoint_segments,
                )
                target_base = safe_actions[:, target_indices, :]
                sup_mask = eff_action_mask[:, target_indices, :]
                # Step durations between selected knots.
                dt_steps = torch.empty_like(elapsed_times)
                dt_steps[0] = elapsed_times[0]
                if elapsed_times.shape[0] > 1:
                    dt_steps[1:] = elapsed_times[1:] - elapsed_times[:-1]
            else:
                pred_traj = integrate_ode_chunk(
                    _vf_fn,
                    a_start,
                    horizon=horizon,
                    dt_fine=self.dt_train,
                    stride=self.train_stride,
                    substeps=self.train_substeps,
                    solver=self.train_solver,
                    checkpoint_segments=self.ode_checkpoint_segments,
                    dof_mask=dof_mask,
                )
                target_base = safe_actions
                sup_mask = eff_action_mask
                elapsed_times = (
                    torch.arange(1, horizon + 1, device=device, dtype=torch.float32) * self.dt_train
                )
                dt_steps = torch.full((horizon,), self.dt_train, device=device, dtype=torch.float32)

            decay = torch.exp(-self.contraction_rate * elapsed_times).view(1, -1, 1)
            contractive_targets = torch.where(
                sup_mask,
                target_base + decay * delta.unsqueeze(1),
                torch.zeros_like(target_base),
            )
            diff = pred_traj - contractive_targets
            sq_err = diff.square()
            if self.path_huber_delta is not None and self.path_huber_delta > 0.0:
                # 2 * Huber matches MSE scale (x^2) inside |x| <= delta while bounding outliers linearly.
                elem_err = 2.0 * F.huber_loss(
                    pred_traj, contractive_targets, reduction="none", delta=self.path_huber_delta
                )
            else:
                elem_err = sq_err

            if self.exec_horizon_loss_weight != 1.0 or self.tail_horizon_loss_weight != 1.0:
                exec_h = min(int(self.infer_execution_horizon), int(elem_err.shape[1]))
                h_weights = torch.full(
                    (1, elem_err.shape[1], 1),
                    self.tail_horizon_loss_weight,
                    device=device,
                    dtype=torch.float32,
                )
                h_weights[:, :exec_h, :] = self.exec_horizon_loss_weight
                w_mask = torch.where(sup_mask, h_weights.expand_as(elem_err), torch.zeros_like(elem_err))
                path_loss = valid_element_mean((elem_err * w_mask).sum(), w_mask.sum())
            else:
                masked_err = torch.where(sup_mask, elem_err, torch.zeros_like(elem_err))
                path_loss = valid_element_mean(masked_err.sum(), sup_mask.sum())

            if self.vel_loss_weight > 0.0 and pred_traj.shape[1] > self.vel_loss_stride:
                s_v = int(self.vel_loss_stride)
                dt_v = float(s_v) * self.dt_train
                pred_v = (pred_traj[:, s_v:] - pred_traj[:, :-s_v]) / dt_v
                tgt_v = (contractive_targets[:, s_v:] - contractive_targets[:, :-s_v]) / dt_v
                v_mask = sup_mask[:, s_v:] & sup_mask[:, :-s_v]
                v_err = F.huber_loss(pred_v, tgt_v, reduction="none", delta=self.vel_huber_delta)
                v_err = torch.where(v_mask, v_err, torch.zeros_like(v_err))
                vel_loss = valid_element_mean(v_err.sum(), v_mask.sum())
                path_loss = path_loss + self.vel_loss_weight * vel_loss

            # ---- Optional Detached GMM Diversity Head ----
            div_loss: Optional[Tensor] = None
            if self.diversity_head is not None:
                with torch.no_grad():
                    _, h_start = self.vector_field.eval_velocity(
                        a_start, field_ctx, tau_rel=0.0, return_features=True
                    )
                div_loss = self.diversity_head.compute_loss(
                    h_start=h_start.detach(),
                    target_actions=contractive_targets.detach(),
                    pred_actions=pred_traj.detach(),
                    action_mask=sup_mask,
                    dt_steps=dt_steps,
                    total_time=float(horizon) * self.dt_train,
                    elapsed_times=elapsed_times,
                    valid_decision_mask=seq_valid,
                    is_perturbed=is_perturbed,
                    embodiment_id=embodiment_id_flat,
                )

            total_loss = path_loss
            if init_loss is not None and self.init_action_loss_weight != 0.0:
                total_loss = total_loss + self.init_action_loss_weight * init_loss
            if div_loss is not None and self.diversity_loss_weight != 0.0:
                total_loss = total_loss + self.diversity_loss_weight * div_loss

            if not return_diagnostics:
                return total_loss

            with torch.no_grad():
                v0_diag = self.vector_field.eval_velocity(a_start, field_ctx, tau_rel=0.0)
                v0_masked = torch.where(dof_mask, v0_diag, torch.zeros_like(v0_diag))
                vel_rms = torch.sqrt(
                    v0_masked.square().sum() / dof_mask.sum().clamp_min(1.0)
                )
                vel_max = v0_masked.abs().max() if v0_masked.numel() > 0 else torch.tensor(0.0, device=device)
                step0_mask = sup_mask[:, 0, :]
                step_end_mask = sup_mask[:, -1, :]
                step0_mse = (
                    torch.where(step0_mask, sq_err[:, 0, :], torch.zeros_like(sq_err[:, 0, :])).sum()
                    / step0_mask.sum().clamp_min(1.0)
                )
                step_end_mse = (
                    torch.where(step_end_mask, sq_err[:, -1, :], torch.zeros_like(sq_err[:, -1, :])).sum()
                    / step_end_mask.sum().clamp_min(1.0)
                )

                diagnostics: dict[str, Tensor] = {
                    "valid_action_count": sup_mask.sum().detach(),
                    "ode_path_loss": path_loss.detach(),
                    "ode_vel_rms": vel_rms.detach(),
                    "ode_vel_max": vel_max.detach(),
                    "ode_step0_mse": step0_mse.detach(),
                    "ode_step_end_mse": step_end_mse.detach(),
                }
                if init_loss is not None:
                    diagnostics["ode_init_loss"] = init_loss.detach()
                if div_loss is not None:
                    diagnostics["ode_div_loss"] = div_loss.detach()
                if d_a >= 38:
                    body_mask = sup_mask[..., :36]
                    head_mask = sup_mask[..., 36:38]
                    diagnostics["body_valid_count"] = body_mask.sum().detach()
                    diagnostics["head_valid_count"] = head_mask.sum().detach()
                    diagnostics["body_action_loss"] = (
                        torch.where(
                            body_mask,
                            sq_err[..., :36],
                            torch.zeros_like(sq_err[..., :36]),
                        ).sum()
                        / body_mask.sum().clamp_min(1.0)
                    ).detach()
                    diagnostics["head_action_loss"] = (
                        torch.where(
                            head_mask,
                            sq_err[..., 36:38],
                            torch.zeros_like(sq_err[..., 36:38]),
                        ).sum()
                        / head_mask.sum().clamp_min(1.0)
                    ).detach()
            return total_loss, diagnostics

    def forward(
        self,
        vl_embs: Tensor,
        actions: Tensor,
        action_mask: Tensor,
        state: Optional[Tensor] = None,
        state_mask: Optional[Tensor] = None,
        encoder_attention_mask: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
        return_diagnostics: bool = False,
        prev_actions: Optional[Tensor] = None,
        prev_action_mask: Optional[Tensor] = None,
        is_episode_start: Optional[Tensor] = None,
    ):
        """Single-decision (K=1) ODE training forward pass."""
        device = vl_embs.device
        batch_size = vl_embs.shape[0]
        if self.multi_embodiment and embodiment_id is None:
            raise ValueError(
                "ODEActionHead is in multi_embodiment mode; pass embodiment_id of shape (B,)."
            )
        if state is None and state_mask is not None:
            raise ValueError("state_mask was provided but state is None")

        sa_embs, masked_state = self._build_clean_dit_tokens(
            batch_size=batch_size,
            device=device,
            dtype=vl_embs.dtype,
            state=state,
            state_mask=state_mask,
            embodiment_id=embodiment_id,
        )
        # Canonical clean timestep t=0 keeps AdaLayerNorm, timestep_encoder, and proj_out active.
        timesteps = torch.zeros((batch_size,), dtype=torch.long, device=device)
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=timesteps,
            return_all_hidden_states=False,
        )
        seq_valid = torch.ones((batch_size,), dtype=torch.bool, device=device)
        z_k = self.cond_readout(model_output, valid_mask=seq_valid)

        return self._compute_ode_training_losses(
            z_flat=z_k,
            state_flat=masked_state,
            state_mask_flat=state_mask,
            actions_flat=actions,
            action_mask_flat=action_mask,
            prev_actions_flat=prev_actions,
            prev_action_mask_flat=prev_action_mask,
            is_episode_start_flat=is_episode_start,
            sequence_valid_flat=seq_valid,
            embodiment_id_flat=embodiment_id,
            batch_size=batch_size,
            sequence_length=1,
            anchor_indices=None,
            return_diagnostics=return_diagnostics,
        )

    def forward_sequence(
        self,
        vl_embs: Tensor,
        actions: Tensor,
        action_mask: Tensor,
        state: Optional[Tensor] = None,
        state_mask: Optional[Tensor] = None,
        encoder_attention_mask: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
        repeated_diffusion_steps: int = 1,  # Ignored/unused for deterministic ODE; kept for API parity
        return_diagnostics: bool = False,
        sequence_valid_mask: Optional[Tensor] = None,
        action_time_mask: Optional[Tensor] = None,
        prev_actions: Optional[Tensor] = None,
        prev_action_mask: Optional[Tensor] = None,
        is_episode_start: Optional[Tensor] = None,
        anchor_indices: Optional[Tensor] = None,
    ):
        """Sequence training over K robot decisions with clean 1-pass TTT and vectorized (B*K) ODE."""
        _ = repeated_diffusion_steps  # Deterministic clean ActionDiT needs 1 pass only.
        if actions.ndim != 4:
            raise ValueError(f"actions must have shape (B, K, H, D), got {tuple(actions.shape)}")
        if vl_embs.ndim != 4:
            raise ValueError(f"vl_embs must have shape (B, K, L, C), got {tuple(vl_embs.shape)}")

        batch_size, seq_len, action_horizon, action_dim = actions.shape
        device = vl_embs.device
        if action_horizon != self.action_horizon or action_dim != self.action_dim:
            raise ValueError(
                f"Expected action shape (*, *, {self.action_horizon}, {self.action_dim}), "
                f"got {tuple(actions.shape)}"
            )
        if vl_embs.shape[:2] != (batch_size, seq_len):
            raise ValueError("Action and VL sequences must share B and K")
        if action_mask.shape != actions.shape:
            raise ValueError(
                f"action_mask must match actions, got {tuple(action_mask.shape)} vs {tuple(actions.shape)}"
            )
        if self.multi_embodiment and embodiment_id is None:
            raise ValueError("ODEActionHead in multi_embodiment mode requires embodiment_id of shape (B, K).")

        if sequence_valid_mask is None:
            sequence_valid_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        else:
            sequence_valid_mask = sequence_valid_mask.to(device=device, dtype=torch.bool)
        if sequence_valid_mask.shape != (batch_size, seq_len):
            raise ValueError("sequence_valid_mask must have shape (B, K)")

        if action_time_mask is None:
            action_time_mask = action_mask.any(dim=-1)
        else:
            action_time_mask = action_time_mask.to(device=device, dtype=torch.bool)
        if action_time_mask.shape != actions.shape[:3]:
            raise ValueError("action_time_mask must have shape (B, K, H)")

        action_time_mask = action_time_mask & sequence_valid_mask[..., None]
        action_mask = action_mask.to(device=device, dtype=torch.bool) & action_time_mask[..., None]

        n_total = batch_size * seq_len
        flat_embodiment_id = None
        if embodiment_id is not None:
            if embodiment_id.shape != (batch_size, seq_len):
                raise ValueError(
                    f"embodiment_id must have shape (B, K), got {tuple(embodiment_id.shape)}"
                )
            flat_embodiment_id = embodiment_id.reshape(n_total)

        flat_state = None
        flat_state_mask = None
        if state is not None:
            if state.shape[:2] != (batch_size, seq_len):
                raise ValueError("state must have leading shape (B, K)")
            flat_state = state.reshape(n_total, *state.shape[2:])
            if state_mask is not None:
                if state_mask.shape != state.shape:
                    raise ValueError(
                        f"state_mask must match state, got {tuple(state_mask.shape)} vs {tuple(state.shape)}"
                    )
                flat_state_mask = state_mask.reshape(n_total, *state_mask.shape[2:])
        elif state_mask is not None:
            raise ValueError("state_mask was provided but state is None")

        sa_embs_flat, masked_state_flat = self._build_clean_dit_tokens(
            batch_size=n_total,
            device=device,
            dtype=vl_embs.dtype,
            state=flat_state,
            state_mask=flat_state_mask,
            embodiment_id=flat_embodiment_id,
        )
        t_dit = sa_embs_flat.shape[1]
        sa_embs = sa_embs_flat.reshape(batch_size, seq_len, t_dit, sa_embs_flat.shape[-1])
        timesteps = torch.zeros((batch_size, seq_len), dtype=torch.long, device=device)
        token_mask = sequence_valid_mask[..., None].expand(batch_size, seq_len, t_dit)

        model_output, _ = self.model.forward_sequence(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=timesteps,
            token_valid_mask=token_mask,
            sequence_valid_mask=sequence_valid_mask,
        )

        flat_output = model_output.reshape(n_total, t_dit, model_output.shape[-1])
        flat_seq_valid = sequence_valid_mask.reshape(n_total)
        z_flat = self.cond_readout(flat_output, valid_mask=flat_seq_valid)

        flat_prev_actions = (
            None if prev_actions is None else prev_actions.reshape(n_total, action_dim)
        )
        flat_prev_mask = (
            None if prev_action_mask is None else prev_action_mask.reshape(n_total, action_dim)
        )
        flat_ep_start = (
            None if is_episode_start is None else is_episode_start.reshape(n_total)
        )

        return self._compute_ode_training_losses(
            z_flat=z_flat,
            state_flat=masked_state_flat,
            state_mask_flat=flat_state_mask,
            actions_flat=actions.reshape(n_total, action_horizon, action_dim),
            action_mask_flat=action_mask.reshape(n_total, action_horizon, action_dim),
            prev_actions_flat=flat_prev_actions,
            prev_action_mask_flat=flat_prev_mask,
            is_episode_start_flat=flat_ep_start,
            sequence_valid_flat=flat_seq_valid,
            embodiment_id_flat=flat_embodiment_id,
            batch_size=batch_size,
            sequence_length=seq_len,
            anchor_indices=anchor_indices,
            return_diagnostics=return_diagnostics,
        )

    @staticmethod
    def _unpack_rollout_state(
        ttt_states: Any,
    ) -> tuple[Optional[list[TTTState]], Optional[ODERolloutState]]:
        if ttt_states is None:
            return None, None
        if isinstance(ttt_states, ODERolloutState):
            return ttt_states.ttt_states, ttt_states
        # Compatibility if a caller passes raw list[TTTState]
        return ttt_states, ODERolloutState(ttt_states=ttt_states)

    @torch.no_grad()
    def reset_initial_action(
        self,
        *,
        z_k: Tensor,
        state: Optional[Tensor],
        state_mask: Optional[Tensor],
        dof_mask: Tensor,
        embodiment_id: Optional[Tensor] = None,
        prev_action: Optional[Tensor] = None,
        prev_action_known_mask: Optional[Tensor] = None,
        raw_state: Optional[Tensor] = None,
        norm_stats: Optional[Mapping[str, Any]] = None,
        unnorm_key: Optional[str] = None,
    ) -> Tensor:
        """Resolve episode-start action a_{-1} via 3-tier priority fusion.

        Tier 1: Explicit caller ``prev_action`` with all-known mask (or ``None`` mask).
        Tier 2: Hybrid partial fusion combining known channels (from caller mask OR
                analytical state-to-action mapper) with detached ``InitActionHead``.
        Tier 3: Detached ``InitActionHead(z_0, s_0)`` fallback (or zeros if disabled).
        """
        batch_size = z_k.shape[0]
        device = z_k.device
        dm = dof_mask.to(device=device, dtype=torch.bool)

        init_pred = (
            self.init_action_head(
                z_k=z_k,
                state_k=state,
                state_mask=state_mask,
                dof_mask=dm,
                embodiment_id=embodiment_id,
            )
            if self.init_action_head is not None
            else torch.zeros((batch_size, self.action_dim), device=device, dtype=torch.float32)
        )

        # Tier 1 & Tier 2a: Caller provided prev_action (and optional known mask).
        if prev_action is not None:
            pa = prev_action.to(device=device, dtype=torch.float32)
            if pa.ndim == 1:
                pa = pa.unsqueeze(0).expand(batch_size, -1)
            if prev_action_known_mask is None:
                return torch.where(dm, pa, torch.zeros_like(pa))
            km = prev_action_known_mask.to(device=device, dtype=torch.bool)
            if km.ndim == 1:
                km = km.unsqueeze(0).expand(batch_size, -1)
            fused = torch.where(km, pa, init_pred)
            return torch.where(dm, fused, torch.zeros_like(fused))

        # Tier 2b: Analytical hybrid state-to-action mapping when norm_stats are available.
        stats = norm_stats if norm_stats is not None else self.norm_stats
        if self.reset_mode == "hybrid_analytical" and stats is not None:
            rs_t = None if raw_state is None else torch.as_tensor(raw_state, device=device, dtype=torch.float32)
            analytical = infer_initial_action_from_state(
                action_dim=self.action_dim,
                embodiment_layout=self.embodiment_layout,
                raw_state=rs_t,
                sincos_state=state,
                sincos_layout=self.sincos_layout,
                norm_stats=stats,
                unnorm_key=unnorm_key,
                hand_joint_slice=self.hand_joint_slice,
                state_hand_slice=self.state_hand_slice,
            )
            if analytical is not None:
                a_anal, anal_known = analytical
                fused = torch.where(anal_known, a_anal, init_pred)
                return torch.where(dm, fused, torch.zeros_like(fused))

        # Tier 3: Learned InitActionHead or zero fallback.
        if self.reset_mode == "zero":
            return torch.zeros((batch_size, self.action_dim), device=device, dtype=torch.float32)
        return torch.where(dm, init_pred, torch.zeros_like(init_pred))

    def _resolve_inference_start_action(
        self,
        *,
        rollout_state: Optional[ODERolloutState],
        z_k: Tensor,
        state: Optional[Tensor],
        state_mask: Optional[Tensor],
        dof_mask: Tensor,
        embodiment_id: Optional[Tensor],
        prev_action: Optional[Tensor],
        prev_action_known_mask: Optional[Tensor],
        prev_executed_steps: Optional[int | Tensor],
        raw_state: Optional[Tensor],
        norm_stats: Optional[Mapping[str, Any]],
        unnorm_key: Optional[str],
    ) -> Tensor:
        batch_size = z_k.shape[0]
        device = z_k.device
        dm = dof_mask.to(device=device, dtype=torch.bool)

        # Continuation chunk (k >= 1): prioritize explicit override -> prev_executed_steps -> cached last_commanded_action.
        if rollout_state is not None and (
            rollout_state.last_commanded_action is not None or rollout_state.last_chunk is not None
        ):
            if prev_action is not None:
                pa = prev_action.to(device=device, dtype=torch.float32)
                if pa.ndim == 1:
                    pa = pa.unsqueeze(0).expand(batch_size, -1)
                if prev_action_known_mask is not None and rollout_state.last_commanded_action is not None:
                    km = prev_action_known_mask.to(device=device, dtype=torch.bool)
                    if km.ndim == 1:
                        km = km.unsqueeze(0).expand(batch_size, -1)
                    pa = torch.where(km, pa, rollout_state.last_commanded_action.to(device=device, dtype=torch.float32))
                return torch.where(dm, pa, torch.zeros_like(pa))

            if prev_executed_steps is not None and rollout_state.last_chunk is not None:
                chunk = rollout_state.last_chunk.to(device=device, dtype=torch.float32)
                h_prev = chunk.shape[1]
                if torch.is_tensor(prev_executed_steps):
                    step_idx = (prev_executed_steps.to(device=device, dtype=torch.long) - 1).clamp(0, h_prev - 1)
                    if step_idx.ndim == 0:
                        step_idx = step_idx.expand(batch_size)
                    selected = chunk[torch.arange(batch_size, device=device), step_idx]
                else:
                    idx = max(0, min(int(prev_executed_steps) - 1, h_prev - 1))
                    selected = chunk[:, idx, :]
                return torch.where(dm, selected, torch.zeros_like(selected))

            if rollout_state.last_commanded_action is not None:
                last_a = rollout_state.last_commanded_action.to(device=device, dtype=torch.float32)
                return torch.where(dm, last_a, torch.zeros_like(last_a))

        # Episode start (k == 0).
        return self.reset_initial_action(
            z_k=z_k,
            state=state,
            state_mask=state_mask,
            dof_mask=dm,
            embodiment_id=embodiment_id,
            prev_action=prev_action,
            prev_action_known_mask=prev_action_known_mask,
            raw_state=raw_state,
            norm_stats=norm_stats,
            unnorm_key=unnorm_key,
        )

    @torch.no_grad()
    def encode_decision(
        self,
        vl_embs: Tensor,
        state: Optional[Tensor] = None,
        *,
        state_mask: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
        ttt_states: Any = None,
        sequence_valid_mask: Optional[Tensor] = None,
        action_dim_mask: Optional[Tensor] = None,
        prev_action: Optional[Tensor] = None,
        committed_last_action: Optional[Tensor] = None,
        prev_action_known_mask: Optional[Tensor] = None,
        prev_executed_steps: Optional[int | Tensor] = None,
        advance_steps: Optional[int | Tensor] = None,
        raw_state: Optional[Tensor] = None,
        norm_stats: Optional[Mapping[str, Any]] = None,
        unnorm_key: Optional[str] = None,
        total_time: Optional[float] = None,
        diversity_infer_mode: Optional[str] = None,
    ) -> tuple[ODEDecisionContext, list[TTTState]]:
        """Run clean 1-pass ActionDiT + 8x TTTLayer and precompute FiLM/state context once."""
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        if self.multi_embodiment and embodiment_id is None:
            raise ValueError("encode_decision in multi_embodiment mode requires embodiment_id.")

        raw_ttt_states, rollout_state = self._unpack_rollout_state(ttt_states)
        seq_valid = (
            torch.ones((batch_size,), dtype=torch.bool, device=device)
            if sequence_valid_mask is None
            else sequence_valid_mask.to(device=device, dtype=torch.bool)
        )

        if action_dim_mask is not None:
            base_dof_mask = action_dim_mask.to(device=device, dtype=torch.bool)
            if base_dof_mask.ndim == 1:
                base_dof_mask = base_dof_mask.unsqueeze(0).expand(batch_size, -1)
        elif rollout_state is not None and rollout_state.action_dim_mask is not None:
            base_dof_mask = rollout_state.action_dim_mask.to(device=device, dtype=torch.bool)
        else:
            base_dof_mask = torch.ones((batch_size, self.action_dim), dtype=torch.bool, device=device)
        dof_mask = base_dof_mask & seq_valid[:, None]

        sa_embs, masked_state = self._build_clean_dit_tokens(
            batch_size=batch_size,
            device=device,
            dtype=vl_embs.dtype,
            state=state,
            state_mask=state_mask,
            embodiment_id=embodiment_id,
        )
        t_dit = sa_embs.shape[1]
        timesteps = torch.zeros((batch_size,), dtype=torch.long, device=device)
        mask_kwargs: dict[str, Any] = {}
        if sequence_valid_mask is not None:
            mask_kwargs["token_valid_mask"] = seq_valid[:, None].expand(batch_size, t_dit)
            mask_kwargs["ttt_update_mask"] = seq_valid

        if (
            self.compile_dit_infer
            and not self.training
            and not torch.is_grad_enabled()
            and vl_embs.is_cuda
        ):
            model_output, next_ttt_states = self.model.forward_compiled_infer(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps,
                ttt_states=raw_ttt_states,
                **mask_kwargs,
            )
        else:
            model_output, next_ttt_states = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps,
                ttt_states=raw_ttt_states,
                return_ttt_states=True,
                **mask_kwargs,
            )
        next_ttt_states = [s.detach() for s in next_ttt_states]
        z_k = self.cond_readout(model_output, valid_mask=seq_valid)

        field_ctx = self.vector_field.precompute_context(
            z_k=z_k.float(),
            state_k=None if masked_state is None else masked_state.float(),
            state_mask=state_mask,
            dof_mask=dof_mask,
            embodiment_id=embodiment_id,
        )

        override_prev = prev_action if prev_action is not None else committed_last_action
        exec_steps = prev_executed_steps if prev_executed_steps is not None else advance_steps
        a_start = self._resolve_inference_start_action(
            rollout_state=rollout_state,
            z_k=z_k,
            state=masked_state,
            state_mask=state_mask,
            dof_mask=dof_mask,
            embodiment_id=embodiment_id,
            prev_action=override_prev,
            prev_action_known_mask=prev_action_known_mask,
            prev_executed_steps=exec_steps,
            raw_state=raw_state,
            norm_stats=norm_stats,
            unnorm_key=unnorm_key,
        )

        chunk_total_time = (
            float(total_time) if total_time is not None else float(self.action_horizon) * self.dt_train
        )
        div_fn = None
        if self.diversity_head is not None:
            div_mode = self.diversity_infer_mode if diversity_infer_mode is None else diversity_infer_mode
            _, h_start = self.vector_field.eval_velocity(
                a_start, field_ctx, tau_rel=0.0, return_features=True
            )
            div_fn = self.diversity_head.make_velocity_offset_fn(
                h_start,
                total_time=chunk_total_time,
                mode=div_mode,
                dof_mask=dof_mask,
                embodiment_id=embodiment_id,
            )

        decision_ctx = ODEDecisionContext(
            field_ctx=field_ctx,
            z_k=z_k.float(),
            a_start=a_start.float(),
            dof_mask=dof_mask,
            base_dof_mask=base_dof_mask,
            total_time=chunk_total_time,
            diversity_vel_fn=div_fn,
            infer_action_clamp=self.infer_action_clamp,
        )
        return decision_ctx, next_ttt_states

    @torch.no_grad()
    def step_action(
        self,
        a_curr: Tensor,
        ctx: ODEDecisionContext,
        *,
        dt: Optional[float] = None,
        t_curr: float = 0.0,
        solver: Optional[str] = None,
        substeps: Optional[int] = None,
        return_velocity: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Integrate a single streaming control step from ``a_curr`` using precomputed ``ctx``."""
        step_dt = self.dt_train if dt is None else float(dt)
        step_solver = self.infer_solver if solver is None else str(solver).lower()
        n_sub = self.infer_substeps if substeps is None else int(substeps)
        dt_sub = step_dt / float(n_sub)

        if (
            self.compile_ode_solver
            and not self.training
            and not torch.is_grad_enabled()
            and a_curr.is_cuda
            and ctx.diversity_vel_fn is None
        ):
            try:
                return self._step_action_compiled(
                    a_curr,
                    ctx,
                    dt=step_dt,
                    t_curr=t_curr,
                    solver=step_solver,
                    substeps=n_sub,
                    return_velocity=return_velocity,
                )
            except Exception as exc:
                if not self._ode_compile_warned:
                    logger.warning("Compiled ODE step_action failed (%s); falling back to eager.", exc)
                    self._ode_compile_warned = True

        inv_total = 1.0 / max(ctx.total_time, 1e-12)

        def _vf(a_s: Tensor, t_phys: float) -> Tensor:
            v = self.vector_field.eval_velocity(a_s, ctx.field_ctx, tau_rel=t_phys * inv_total)
            if v.dtype != torch.float32:
                v = v.float()
            if ctx.diversity_vel_fn is not None:
                v = v + ctx.diversity_vel_fn(t_phys).float()
                v = torch.where(ctx.dof_mask, v, 0.0)
            return v

        with torch.autocast(device_type=a_curr.device.type, enabled=False):
            p = a_curr.float()
            v: Optional[Tensor] = None
            for s_idx in range(n_sub):
                is_last = s_idx == (n_sub - 1)
                need_v = return_velocity or (not is_last)
                p, v = advance_ode_step(
                    _vf,
                    p,
                    t_curr + s_idx * dt_sub,
                    dt_sub,
                    solver=step_solver,
                    v0=v,
                    need_next_v=need_v,
                    clamp_range=ctx.infer_action_clamp,
                    dof_mask=ctx.dof_mask,
                )
            if return_velocity:
                assert v is not None
                return p, v
            return p

    @torch.no_grad()
    def predict_action_stream(
        self,
        vl_embs: Tensor,
        state: Optional[Tensor] = None,
        *,
        state_mask: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
        ttt_states: Any = None,
        sequence_valid_mask: Optional[Tensor] = None,
        action_dim_mask: Optional[Tensor] = None,
        prev_action: Optional[Tensor] = None,
        committed_last_action: Optional[Tensor] = None,
        prev_action_known_mask: Optional[Tensor] = None,
        prev_executed_steps: Optional[int | Tensor] = None,
        advance_steps: Optional[int | Tensor] = None,
        deploy_hz: Optional[float] = None,
        target_control_hz: Optional[float] = None,
        infer_horizon: Optional[int] = None,
        infer_solver: Optional[str] = None,
        infer_substeps: Optional[int] = None,
        raw_state: Optional[Tensor] = None,
        norm_stats: Optional[Mapping[str, Any]] = None,
        unnorm_key: Optional[str] = None,
        diversity_infer_mode: Optional[str] = None,
    ) -> tuple[Iterator[tuple[int, Tensor]], ODERolloutState]:
        """Streaming generator yielding ``(step_idx, action_step [B, D])`` immediately per step."""
        hz = deploy_hz if deploy_hz is not None else target_control_hz
        eff_hz = self.train_hz if hz is None else float(hz)
        if eff_hz <= 0.0:
            raise ValueError(f"deploy_hz must be positive, got {eff_hz}")
        dt_emit = 1.0 / eff_hz
        train_total_time = float(self.action_horizon) * self.dt_train
        h_infer = (
            int(infer_horizon)
            if infer_horizon is not None
            else max(1, int(round(train_total_time * eff_hz)))
        )
        total_time = float(h_infer) * dt_emit

        _, prev_rollout = self._unpack_rollout_state(ttt_states)
        ctx, next_ttt_states = self.encode_decision(
            vl_embs,
            state,
            state_mask=state_mask,
            embodiment_id=embodiment_id,
            ttt_states=ttt_states,
            sequence_valid_mask=sequence_valid_mask,
            action_dim_mask=action_dim_mask,
            prev_action=prev_action,
            committed_last_action=committed_last_action,
            prev_action_known_mask=prev_action_known_mask,
            prev_executed_steps=prev_executed_steps,
            advance_steps=advance_steps,
            raw_state=raw_state,
            norm_stats=norm_stats,
            unnorm_key=unnorm_key,
            total_time=total_time,
            diversity_infer_mode=diversity_infer_mode,
        )

        solver_name = self.infer_solver if infer_solver is None else str(infer_solver).lower()
        n_sub = self.infer_substeps if infer_substeps is None else int(infer_substeps)
        prev_count = 0 if prev_rollout is None else int(prev_rollout.decision_count)
        next_action_dim_mask = ctx.base_dof_mask.detach()
        if (
            sequence_valid_mask is not None
            and prev_rollout is not None
            and prev_rollout.action_dim_mask is not None
        ):
            sv = sequence_valid_mask.to(device=ctx.a_start.device, dtype=torch.bool)
            next_action_dim_mask = torch.where(
                sv[:, None],
                next_action_dim_mask,
                prev_rollout.action_dim_mask.to(device=ctx.a_start.device, dtype=torch.bool),
            )
        provisional_state = ODERolloutState(
            ttt_states=next_ttt_states,
            last_commanded_action=ctx.a_start,
            last_chunk=None,
            action_dim_mask=next_action_dim_mask,
            decision_count=prev_count + 1,
        )

        def _gen() -> Iterator[tuple[int, Tensor]]:
            a_curr = ctx.a_start
            t_curr = 0.0
            for step_idx in range(h_infer):
                a_curr = self.step_action(
                    a_curr,
                    ctx,
                    dt=dt_emit,
                    t_curr=t_curr,
                    solver=solver_name,
                    substeps=n_sub,
                    return_velocity=False,
                )
                t_curr += dt_emit
                yield step_idx, a_curr

        return _gen(), provisional_state

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs: Tensor,
        state: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
        ttt_states: Any = None,
        return_ttt_states: bool = False,
        sequence_valid_mask: Optional[Tensor] = None,
        action_time_mask: Optional[Tensor] = None,
        ttt_update_mode: Optional[str] = None,  # Ignored: ODE always does 1 clean update per decision
        *,
        state_mask: Optional[Tensor] = None,
        action_dim_mask: Optional[Tensor] = None,
        prev_action: Optional[Tensor] = None,
        committed_last_action: Optional[Tensor] = None,
        prev_action_known_mask: Optional[Tensor] = None,
        prev_executed_steps: Optional[int | Tensor] = None,
        advance_steps: Optional[int | Tensor] = None,
        execution_horizon: Optional[int] = None,
        deploy_hz: Optional[float] = None,
        target_control_hz: Optional[float] = None,
        infer_horizon: Optional[int] = None,
        infer_solver: Optional[str] = None,
        infer_stride: Optional[int] = None,
        infer_substeps: Optional[int] = None,
        raw_state: Optional[Tensor] = None,
        norm_stats: Optional[Mapping[str, Any]] = None,
        unnorm_key: Optional[str] = None,
        diversity_infer_mode: Optional[str] = None,
        return_velocities: bool = False,
    ):
        """Integrate one continuous action chunk with seamless cross-chunk handoff."""
        _ = ttt_update_mode  # Clean 1-pass TTT makes per_denoise/per_decision obsolete.
        hz = deploy_hz if deploy_hz is not None else target_control_hz
        eff_hz = self.train_hz if hz is None else float(hz)
        if eff_hz <= 0.0:
            raise ValueError(f"deploy_hz must be positive, got {eff_hz}")
        dt_emit = 1.0 / eff_hz
        train_total_time = float(self.action_horizon) * self.dt_train
        h_infer = (
            int(infer_horizon)
            if infer_horizon is not None
            else max(1, int(round(train_total_time * eff_hz)))
        )
        total_time = float(h_infer) * dt_emit

        _, prev_rollout = self._unpack_rollout_state(ttt_states)
        ctx, next_ttt_states = self.encode_decision(
            vl_embs,
            state,
            state_mask=state_mask,
            embodiment_id=embodiment_id,
            ttt_states=ttt_states,
            sequence_valid_mask=sequence_valid_mask,
            action_dim_mask=action_dim_mask,
            prev_action=prev_action,
            committed_last_action=committed_last_action,
            prev_action_known_mask=prev_action_known_mask,
            prev_executed_steps=prev_executed_steps,
            advance_steps=advance_steps,
            raw_state=raw_state,
            norm_stats=norm_stats,
            unnorm_key=unnorm_key,
            total_time=total_time,
            diversity_infer_mode=diversity_infer_mode,
        )

        solver_name = self.infer_solver if infer_solver is None else str(infer_solver).lower()
        stride_i = self.infer_stride if infer_stride is None else int(infer_stride)
        n_sub = self.infer_substeps if infer_substeps is None else int(infer_substeps)

        integrated = None
        if (
            self.compile_ode_solver
            and not self.training
            and not torch.is_grad_enabled()
            and ctx.a_start.is_cuda
            and ctx.diversity_vel_fn is None
        ):
            try:
                integrated = self._integrate_ode_chunk_compiled(
                    ctx,
                    horizon=h_infer,
                    dt_fine=dt_emit,
                    stride=stride_i,
                    substeps=n_sub,
                    solver=solver_name,
                    return_velocities=return_velocities,
                )
            except Exception as exc:
                if not self._ode_compile_warned:
                    logger.warning("Compiled ODE chunk solver failed (%s); falling back to eager.", exc)
                    self._ode_compile_warned = True
                integrated = None

        if integrated is None:
            def _vf(a_s: Tensor, tau_rel: float) -> Tensor:
                return self.vector_field.eval_velocity(a_s, ctx.field_ctx, tau_rel=tau_rel)

            integrated = integrate_ode_chunk(
                _vf,
                ctx.a_start,
                horizon=h_infer,
                dt_fine=dt_emit,
                stride=stride_i,
                substeps=n_sub,
                solver=solver_name,
                diversity_vel_fn=ctx.diversity_vel_fn,
                checkpoint_segments=0,
                clamp_range=ctx.infer_action_clamp,
                dof_mask=ctx.dof_mask,
                return_velocities=return_velocities,
            )

        if return_velocities:
            pred_actions, pred_vels = integrated
        else:
            pred_actions, pred_vels = integrated, None

        if action_time_mask is not None:
            atm = action_time_mask.to(device=pred_actions.device, dtype=torch.bool)
            if atm.shape[1] == h_infer:
                pred_actions = torch.where(atm[..., None], pred_actions, torch.zeros_like(pred_actions))
                if pred_vels is not None:
                    pred_vels = torch.where(atm[..., None], pred_vels, torch.zeros_like(pred_vels))

        exec_h = (
            int(execution_horizon)
            if execution_horizon is not None
            else min(self.infer_execution_horizon, h_infer)
        )
        exec_idx = max(0, min(exec_h - 1, h_infer - 1))
        next_last_action = pred_actions[:, exec_idx, :].detach()
        if sequence_valid_mask is not None and prev_rollout is not None and prev_rollout.last_commanded_action is not None:
            sv = sequence_valid_mask.to(device=pred_actions.device, dtype=torch.bool)
            next_last_action = torch.where(
                sv[:, None],
                next_last_action,
                prev_rollout.last_commanded_action.to(device=pred_actions.device, dtype=torch.float32),
            )

        next_last_chunk = pred_actions.detach()
        if sequence_valid_mask is not None and prev_rollout is not None and prev_rollout.last_chunk is not None:
            sv = sequence_valid_mask.to(device=pred_actions.device, dtype=torch.bool)
            if prev_rollout.last_chunk.shape == next_last_chunk.shape:
                next_last_chunk = torch.where(
                    sv[:, None, None],
                    next_last_chunk,
                    prev_rollout.last_chunk.to(device=pred_actions.device, dtype=torch.float32),
                )

        next_action_dim_mask = ctx.base_dof_mask.detach()
        if (
            sequence_valid_mask is not None
            and prev_rollout is not None
            and prev_rollout.action_dim_mask is not None
        ):
            sv = sequence_valid_mask.to(device=pred_actions.device, dtype=torch.bool)
            next_action_dim_mask = torch.where(
                sv[:, None],
                next_action_dim_mask,
                prev_rollout.action_dim_mask.to(device=pred_actions.device, dtype=torch.bool),
            )

        prev_count = 0 if prev_rollout is None else int(prev_rollout.decision_count)
        next_rollout_state = ODERolloutState(
            ttt_states=next_ttt_states,
            last_commanded_action=next_last_action,
            last_chunk=next_last_chunk,
            action_dim_mask=next_action_dim_mask,
            decision_count=prev_count + 1,
        )

        if return_velocities:
            if return_ttt_states:
                return pred_actions, pred_vels, next_rollout_state
            return pred_actions, pred_vels
        if return_ttt_states:
            return pred_actions, next_rollout_state
        return pred_actions
