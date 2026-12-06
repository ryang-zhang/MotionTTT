"""Core neural modules for MotionTTT-ODE: ConditionReadout, FiLMVectorField, InitActionHead."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from DiT4DiT.model.modules.action_model.ActionDiT import CategorySpecificLinear


def _fp32_linear(x: Tensor, layer: nn.Linear) -> Tensor:
    """Apply nn.Linear in true FP32 even when weights are stored in bfloat16 (DeepSpeed bf16)."""
    if layer.weight.dtype == torch.float32 and (layer.bias is None or layer.bias.dtype == torch.float32):
        return layer(x)
    bias = None if layer.bias is None else layer.bias.float()
    return F.linear(x, layer.weight.float(), bias)


def _fp32_layer_norm(x: Tensor, layer: nn.LayerNorm) -> Tensor:
    """Apply nn.LayerNorm in true FP32 even when affine params are stored in bfloat16."""
    if not layer.elementwise_affine or (
        layer.weight.dtype == torch.float32 and (layer.bias is None or layer.bias.dtype == torch.float32)
    ):
        return layer(x)
    weight = None if layer.weight is None else layer.weight.float()
    bias = None if layer.bias is None else layer.bias.float()
    return F.layer_norm(x, layer.normalized_shape, weight, bias, layer.eps)


def _fp32_cat_linear(
    x: Tensor, layer: CategorySpecificLinear, embodiment_id: Tensor
) -> Tensor:
    """Apply CategorySpecificLinear to (N, in_dim) in true FP32 even with bfloat16 weights."""
    if layer.W.dtype == torch.float32 and layer.b.dtype == torch.float32:
        return layer(x.unsqueeze(1), embodiment_id).squeeze(1)
    selected_w = layer.W[embodiment_id].float()
    selected_b = layer.b[embodiment_id].float()
    return torch.bmm(x.unsqueeze(1), selected_w).squeeze(1) + selected_b


class ConditionReadout(nn.Module):
    """Pool clean ActionDiT output tokens into a compact episodic condition vector z_k.

    Preserves slot identity across specialized register/query tokens via a per-slot
    bottleneck while keeping a direct residual mean-pool gradient highway across
    all output tokens (including register tokens and optional state token).
    """

    def __init__(
        self,
        dit_output_dim: int = 2560,
        num_registers: int = 16,
        num_queries: int = 0,
        slot_dim: int = 64,
        z_dim: int = 512,
    ) -> None:
        super().__init__()
        self.dit_output_dim = int(dit_output_dim)
        self.num_registers = int(num_registers)
        self.num_queries = int(num_queries)
        self.slot_dim = int(slot_dim)
        self.z_dim = int(z_dim)

        self.in_norm = nn.LayerNorm(self.dit_output_dim)
        if self.num_queries > 0:
            self.num_slots = self.num_queries
            self.slot_source = "queries"
        elif self.num_registers > 0:
            self.num_slots = self.num_registers
            self.slot_source = "registers"
        else:
            self.num_slots = 0
            self.slot_source = "mean_only"

        if self.num_slots > 0:
            self.slot_proj = nn.Linear(self.dit_output_dim, self.slot_dim)
            self.merge_proj = nn.Linear(self.num_slots * self.slot_dim, self.z_dim)
        else:
            self.slot_proj = None
            self.merge_proj = None

        self.skip_proj = nn.Linear(self.dit_output_dim, self.z_dim)
        self.out_norm = nn.LayerNorm(self.z_dim)

    def forward(
        self,
        dit_out: Tensor,
        valid_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Read out z_k from ActionDiT output tokens.

        Args:
            dit_out: Tensor of shape ``(N, T_dit, dit_output_dim)``.
            valid_mask: Optional bool Tensor of shape ``(N,)``. Masked rows are
                zeroed with ``torch.where``.

        Returns:
            Tensor of shape ``(N, z_dim)``.
        """
        if not torch.is_autocast_enabled() and dit_out.dtype != self.in_norm.weight.dtype:
            dit_out = dit_out.to(dtype=self.in_norm.weight.dtype)
        normed = self.in_norm(dit_out)
        mean_skip = self.skip_proj(normed.mean(dim=1))

        if self.slot_source == "queries":
            slot_tokens = normed[:, -self.num_queries :, :]
            slot_feat = F.gelu(self.slot_proj(slot_tokens)).flatten(1, 2)
            z = self.out_norm(self.merge_proj(slot_feat) + mean_skip)
        elif self.slot_source == "registers":
            slot_tokens = normed[:, : self.num_registers, :]
            slot_feat = F.gelu(self.slot_proj(slot_tokens)).flatten(1, 2)
            z = self.out_norm(self.merge_proj(slot_feat) + mean_skip)
        else:
            z = self.out_norm(mean_skip)

        if valid_mask is not None:
            vm = valid_mask.to(device=z.device, dtype=torch.bool)
            z = torch.where(vm.unsqueeze(-1), z, 0.0)
        return z


@dataclass(frozen=True)
class _FiLMBlockFP32Weights:
    """Cached FP32 parameter views for a single FiLMResidualBlock."""

    norm1_w: Tensor
    norm1_b: Tensor
    fc1_w: Tensor
    fc1_b: Tensor
    norm2_w: Tensor
    norm2_b: Tensor
    fc2_w: Tensor
    fc2_b: Tensor


@dataclass(frozen=True)
class _FiLMFP32Weights:
    """Cached FP32 weight views for FiLMVectorField.eval_velocity.

    For FP32 modules these are zero-copy references to the underlying parameters.
    For BF16/FP16 modules (e.g. DeepSpeed bf16 or ``--use_bf16`` deployment):
      - During ``eval()`` + ``no_grad()``, cached across decisions and validated by
        ``(data_ptr, _version, dtype, device)`` + cleared on ``.train()`` / ``_apply()``
        / ``_load_from_state_dict()``.
      - During training / ``grad_enabled()``, materialized once per ``precompute_context``
        call (preserving the full autograd graph and single ZeRO-2 hook fire per step)
        instead of recasting on every ODE NFE.
    """

    action_w: Tensor
    action_b: Optional[Tensor]
    blocks: tuple[_FiLMBlockFP32Weights, ...]
    out_norm_w: Tensor
    out_norm_b: Tensor
    vel_w: Tensor
    vel_b: Tensor
    phase_proj_w: Optional[Tensor] = None
    phase_proj_b: Optional[Tensor] = None

    def flat_tensors(self) -> tuple[Tensor, ...]:
        """Return a deterministic flat tuple of non-None FP32 weight tensors for torch.compile."""
        items: list[Tensor] = [self.action_w]
        if self.action_b is not None:
            items.append(self.action_b)
        for blk in self.blocks:
            items.extend(
                (
                    blk.norm1_w,
                    blk.norm1_b,
                    blk.fc1_w,
                    blk.fc1_b,
                    blk.norm2_w,
                    blk.norm2_b,
                    blk.fc2_w,
                    blk.fc2_b,
                )
            )
        items.extend((self.out_norm_w, self.out_norm_b, self.vel_w, self.vel_b))
        if self.phase_proj_w is not None:
            items.append(self.phase_proj_w)
            if self.phase_proj_b is not None:
                items.append(self.phase_proj_b)
        return tuple(items)


@dataclass(frozen=True)
class PrecomputedFieldContext:
    """Chunk-constant conditioning cache precomputed once per robot decision."""

    u_state: Tensor
    gammas: tuple[Tensor, ...]
    betas: tuple[Tensor, ...]
    dof_mask: Tensor
    embodiment_id: Optional[Tensor]
    fp32_weights: Optional[_FiLMFP32Weights] = None


class FiLMResidualBlock(nn.Module):
    """Deterministic FiLM-modulated residual MLP block (dropout=0 strictly)."""

    def __init__(self, width: int, cond_dim: int) -> None:
        super().__init__()
        self.width = int(width)
        self.norm1 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.norm_mod = nn.LayerNorm(width, elementwise_affine=False)
        self.film = nn.Linear(cond_dim, 2 * width)
        self.norm2 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)

        # Small-scale FiLM (near-identity modulation at step 0) and small residual output
        # so the ODE Jacobian starts near identity while keeping dL/d(cond) live from Step 0.
        nn.init.normal_(self.film.weight, mean=0.0, std=2e-2)
        nn.init.zeros_(self.film.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=2e-2)
        nn.init.zeros_(self.fc2.bias)

    def precompute_film(self, cond: Tensor) -> tuple[Tensor, Tensor]:
        gamma, beta = _fp32_linear(cond, self.film).chunk(2, dim=-1)
        return gamma, beta

    def forward(
        self,
        h: Tensor,
        gamma: Tensor,
        beta: Tensor,
        fp32_w: Optional[_FiLMBlockFP32Weights] = None,
    ) -> Tensor:
        if fp32_w is not None:
            shape = (self.width,)
            u = F.layer_norm(
                F.linear(
                    F.layer_norm(h, shape, fp32_w.norm1_w, fp32_w.norm1_b, self.norm1.eps),
                    fp32_w.fc1_w,
                    fp32_w.fc1_b,
                ),
                shape,
                None,
                None,
                self.norm_mod.eps,
            )
            u = F.silu((1.0 + gamma) * u + beta)
            return h + F.linear(
                F.layer_norm(u, shape, fp32_w.norm2_w, fp32_w.norm2_b, self.norm2.eps),
                fp32_w.fc2_w,
                fp32_w.fc2_b,
            )
        u = self.norm_mod(_fp32_linear(_fp32_layer_norm(h, self.norm1), self.fc1))
        u = F.silu((1.0 + gamma) * u + beta)
        return h + _fp32_linear(_fp32_layer_norm(u, self.norm2), self.fc2)


class FiLMVectorField(nn.Module):
    """Physical-time neural ODE vector field f_theta(a(t'), s_k, z_k).

    Key invariants:
      - Precomputes state stem u_state, all L FiLM (gamma, beta) pairs, and FP32
        weight views once per chunk.
      - Enforces strict torch.where zero-subspace DoF masking on state input, action
        input, and velocity output (NaN/Inf-immune for variable 36/38/78-D action masks).
      - Runs in FP32 (disabling outer bf16 autocast) so small 50 Hz increments never
        suffer bfloat16 ULP quantization stall.
      - Near-zero vel_out initialization (N(0, 3e-3), bias=0) gives near-identity start
        without blocking Step-0 upstream gradients into FiLM / ActionDiT / TTTLayer.
      - Smooth velocity cap v_max * tanh(v_raw / v_max) guarantees bounded Lipschitz
        extrapolation over long 50 Hz horizons.
    """

    def __init__(
        self,
        action_dim: int,
        state_dim: int,
        z_dim: int = 512,
        width: int = 768,
        depth: int = 4,
        v_max: Optional[float] = 10.0,
        use_chunk_phase: bool = False,
        phase_embed_dim: int = 32,
        multi_embodiment: bool = False,
        num_embodiments: int = 32,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.z_dim = int(z_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.v_max = None if v_max is None else float(v_max)
        if self.v_max is not None and self.v_max <= 0.0:
            raise ValueError(f"v_max must be positive or None, got {v_max}")
        self.use_chunk_phase = bool(use_chunk_phase)
        self.phase_embed_dim = int(phase_embed_dim)
        if self.use_chunk_phase and (self.phase_embed_dim <= 0 or self.phase_embed_dim % 2 != 0):
            raise ValueError(f"phase_embed_dim must be a positive even int, got {phase_embed_dim}")
        self.multi_embodiment = bool(multi_embodiment)
        self.num_embodiments = int(num_embodiments)

        if self.multi_embodiment:
            self.action_in = CategorySpecificLinear(self.num_embodiments, self.action_dim, self.width)
            self.state_in = (
                CategorySpecificLinear(self.num_embodiments, self.state_dim, self.width)
                if self.state_dim > 0
                else None
            )
            self.vel_out = CategorySpecificLinear(self.num_embodiments, self.width, self.action_dim)
            with torch.no_grad():
                nn.init.normal_(self.vel_out.W, mean=0.0, std=3e-3)
                self.vel_out.b.zero_()
        else:
            self.action_in = nn.Linear(self.action_dim, self.width, bias=False)
            self.state_in = nn.Linear(self.state_dim, self.width, bias=True) if self.state_dim > 0 else None
            self.vel_out = nn.Linear(self.width, self.action_dim)
            nn.init.normal_(self.vel_out.weight, mean=0.0, std=3e-3)
            nn.init.zeros_(self.vel_out.bias)

        self.cond_norm = nn.LayerNorm(self.z_dim)
        self.state_to_cond = nn.Linear(self.width, self.z_dim) if self.state_dim > 0 else None
        self.blocks = nn.ModuleList(
            [FiLMResidualBlock(self.width, self.z_dim) for _ in range(self.depth)]
        )
        self.out_norm = nn.LayerNorm(self.width)

        if self.use_chunk_phase:
            half = self.phase_embed_dim // 2
            freqs = torch.exp(
                torch.linspace(0.0, math.log(16.0), steps=half, dtype=torch.float32)
            ) * math.pi
            self.register_buffer("phase_freqs", freqs, persistent=False)
            self.phase_proj = nn.Linear(self.phase_embed_dim, self.width, bias=False)
        else:
            self.phase_freqs = None
            self.phase_proj = None

        # Non-persistent eval FP32 weight cache (automatically invalidated on train/apply/load/mutation).
        self._fp32_eval_cache: Optional[tuple[tuple, _FiLMFP32Weights]] = None

    def invalidate_fp32_cache(self) -> None:
        """Drop any cached eval FP32 weight views."""
        self._fp32_eval_cache = None

    def train(self, mode: bool = True) -> "FiLMVectorField":
        if mode:
            self._fp32_eval_cache = None
        return super().train(mode)

    def _apply(self, fn, recurse: bool = True):
        self._fp32_eval_cache = None
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        self._fp32_eval_cache = None
        return super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _eval_weight_signature(self) -> tuple:
        sig: list[tuple[int, int, torch.dtype, torch.device]] = []
        if self.multi_embodiment:
            sig.append((self.action_in.W.data_ptr(), self.action_in.W._version, self.action_in.W.dtype, self.action_in.W.device))
            sig.append((self.action_in.b.data_ptr(), self.action_in.b._version, self.action_in.b.dtype, self.action_in.b.device))
            sig.append((self.vel_out.W.data_ptr(), self.vel_out.W._version, self.vel_out.W.dtype, self.vel_out.W.device))
            sig.append((self.vel_out.b.data_ptr(), self.vel_out.b._version, self.vel_out.b.dtype, self.vel_out.b.device))
        else:
            sig.append((self.action_in.weight.data_ptr(), self.action_in.weight._version, self.action_in.weight.dtype, self.action_in.weight.device))
            if self.action_in.bias is not None:
                sig.append((self.action_in.bias.data_ptr(), self.action_in.bias._version, self.action_in.bias.dtype, self.action_in.bias.device))
            sig.append((self.vel_out.weight.data_ptr(), self.vel_out.weight._version, self.vel_out.weight.dtype, self.vel_out.weight.device))
            sig.append((self.vel_out.bias.data_ptr(), self.vel_out.bias._version, self.vel_out.bias.dtype, self.vel_out.bias.device))
        for blk in self.blocks:
            for p in (
                blk.norm1.weight,
                blk.norm1.bias,
                blk.fc1.weight,
                blk.fc1.bias,
                blk.norm2.weight,
                blk.norm2.bias,
                blk.fc2.weight,
                blk.fc2.bias,
            ):
                sig.append((p.data_ptr(), p._version, p.dtype, p.device))
        sig.append((self.out_norm.weight.data_ptr(), self.out_norm.weight._version, self.out_norm.weight.dtype, self.out_norm.weight.device))
        sig.append((self.out_norm.bias.data_ptr(), self.out_norm.bias._version, self.out_norm.bias.dtype, self.out_norm.bias.device))
        if self.phase_proj is not None:
            sig.append((self.phase_proj.weight.data_ptr(), self.phase_proj.weight._version, self.phase_proj.weight.dtype, self.phase_proj.weight.device))
            if self.phase_proj.bias is not None:
                sig.append((self.phase_proj.bias.data_ptr(), self.phase_proj.bias._version, self.phase_proj.bias.dtype, self.phase_proj.bias.device))
        return tuple(sig)

    @staticmethod
    def _to_fp32_view(t: Tensor) -> Tensor:
        return t if t.dtype == torch.float32 else t.float()

    def _extract_fp32_weights(self) -> _FiLMFP32Weights:
        to_f = self._to_fp32_view
        if self.multi_embodiment:
            action_w = to_f(self.action_in.W)
            action_b: Optional[Tensor] = to_f(self.action_in.b)
            vel_w = to_f(self.vel_out.W)
            vel_b = to_f(self.vel_out.b)
        else:
            action_w = to_f(self.action_in.weight)
            action_b = None if self.action_in.bias is None else to_f(self.action_in.bias)
            vel_w = to_f(self.vel_out.weight)
            vel_b = to_f(self.vel_out.bias)

        block_weights = tuple(
            _FiLMBlockFP32Weights(
                norm1_w=to_f(blk.norm1.weight),
                norm1_b=to_f(blk.norm1.bias),
                fc1_w=to_f(blk.fc1.weight),
                fc1_b=to_f(blk.fc1.bias),
                norm2_w=to_f(blk.norm2.weight),
                norm2_b=to_f(blk.norm2.bias),
                fc2_w=to_f(blk.fc2.weight),
                fc2_b=to_f(blk.fc2.bias),
            )
            for blk in self.blocks
        )
        phase_w = None if self.phase_proj is None else to_f(self.phase_proj.weight)
        phase_b = (
            None
            if (self.phase_proj is None or self.phase_proj.bias is None)
            else to_f(self.phase_proj.bias)
        )
        return _FiLMFP32Weights(
            action_w=action_w,
            action_b=action_b,
            blocks=block_weights,
            out_norm_w=to_f(self.out_norm.weight),
            out_norm_b=to_f(self.out_norm.bias),
            vel_w=vel_w,
            vel_b=vel_b,
            phase_proj_w=phase_w,
            phase_proj_b=phase_b,
        )

    def get_fp32_weights(self) -> _FiLMFP32Weights:
        """Return FP32 weight views, caching in eval+no_grad mode with version checks."""
        if not self.training and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            sig = self._eval_weight_signature()
            cached = self._fp32_eval_cache
            if cached is not None and cached[0] == sig:
                return cached[1]
            weights = self._extract_fp32_weights()
            self._fp32_eval_cache = (sig, weights)
            return weights
        return self._extract_fp32_weights()

    @property
    def _param_dtype(self) -> torch.dtype:
        return self.vel_out.W.dtype if self.multi_embodiment else self.vel_out.weight.dtype

    def _project_emb(self, layer: nn.Module, x: Tensor, embodiment_id: Optional[Tensor]) -> Tensor:
        if self.multi_embodiment:
            if embodiment_id is None:
                raise ValueError("FiLMVectorField is in multi_embodiment mode; embodiment_id is required.")
            return _fp32_cat_linear(x, layer, embodiment_id)
        return _fp32_linear(x, layer)

    def _project_emb_cached(
        self,
        x: Tensor,
        w: Tensor,
        b: Optional[Tensor],
        embodiment_id: Optional[Tensor],
    ) -> Tensor:
        if self.multi_embodiment:
            if embodiment_id is None:
                raise ValueError("FiLMVectorField is in multi_embodiment mode; embodiment_id is required.")
            return torch.bmm(x.unsqueeze(1), w[embodiment_id]).squeeze(1) + b[embodiment_id]
        return F.linear(x, w, b)

    def _encode_phase(
        self,
        tau_rel: float,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        phase_proj_w: Optional[Tensor] = None,
        phase_proj_b: Optional[Tensor] = None,
    ) -> Tensor:
        angles = self.phase_freqs.to(device=device, dtype=torch.float32) * float(tau_rel)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).to(dtype=dtype)
        if phase_proj_w is not None:
            return F.linear(emb, phase_proj_w, phase_proj_b).unsqueeze(0).expand(batch_size, -1)
        return _fp32_linear(emb, self.phase_proj).unsqueeze(0).expand(batch_size, -1)

    def precompute_context(
        self,
        z_k: Tensor,
        state_k: Optional[Tensor],
        state_mask: Optional[Tensor],
        dof_mask: Tensor,
        embodiment_id: Optional[Tensor] = None,
    ) -> PrecomputedFieldContext:
        """Precompute state stem, all L FiLM (gamma, beta) tensors, and FP32 weight views once."""
        device = z_k.device
        with torch.autocast(device_type=device.type, enabled=False):
            z = z_k.float()
            if self.state_in is not None and state_k is not None:
                s = state_k.squeeze(1) if state_k.ndim == 3 else state_k
                s = s.to(device=device, dtype=torch.float32)
                if state_mask is not None:
                    sm = state_mask.squeeze(1) if state_mask.ndim == 3 else state_mask
                    sm = sm.to(device=device, dtype=torch.bool)
                    s = torch.where(sm, s, 0.0)
                u_state = self._project_emb(self.state_in, s, embodiment_id)
                cond = F.silu(
                    _fp32_layer_norm(z, self.cond_norm)
                    + _fp32_linear(F.silu(u_state), self.state_to_cond)
                )
            else:
                u_state = torch.zeros((z.shape[0], self.width), device=device, dtype=torch.float32)
                cond = F.silu(_fp32_layer_norm(z, self.cond_norm))

            films = [blk.precompute_film(cond) for blk in self.blocks]
            gammas = tuple(g for g, _ in films)
            betas = tuple(b for _, b in films)
            fp32_weights = self.get_fp32_weights()
            return PrecomputedFieldContext(
                u_state=u_state,
                gammas=gammas,
                betas=betas,
                dof_mask=dof_mask.to(device=device, dtype=torch.bool),
                embodiment_id=embodiment_id,
                fp32_weights=fp32_weights,
            )

    def _eval_velocity_fp32(
        self,
        a: Tensor,
        ctx: PrecomputedFieldContext,
        tau_rel: float = 0.0,
        return_features: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Inner FP32 velocity evaluation assuming outer autocast is already disabled."""
        device = a.device
        a_work = a if a.dtype == torch.float32 else a.float()
        a_masked = torch.where(ctx.dof_mask, a_work, 0.0)
        w = ctx.fp32_weights if ctx.fp32_weights is not None else self.get_fp32_weights()
        u_act = self._project_emb_cached(a_masked, w.action_w, w.action_b, ctx.embodiment_id)
        u_state = ctx.u_state if ctx.u_state.dtype == torch.float32 else ctx.u_state.float()
        pre_act = u_act + u_state
        if self.use_chunk_phase and self.phase_proj is not None:
            pre_act = pre_act + self._encode_phase(
                tau_rel,
                a_work.shape[0],
                device=device,
                dtype=torch.float32,
                phase_proj_w=w.phase_proj_w,
                phase_proj_b=w.phase_proj_b,
            )
        h = F.silu(pre_act)
        for blk, gamma, beta, blk_w in zip(self.blocks, ctx.gammas, ctx.betas, w.blocks):
            h = blk(h, gamma, beta, fp32_w=blk_w)
        h_out = F.layer_norm(h, (self.width,), w.out_norm_w, w.out_norm_b, self.out_norm.eps)
        v_raw = self._project_emb_cached(h_out, w.vel_w, w.vel_b, ctx.embodiment_id)
        if self.v_max is not None:
            v_bounded = self.v_max * torch.tanh(v_raw / self.v_max)
        else:
            v_bounded = v_raw
        vel = torch.where(ctx.dof_mask, v_bounded, 0.0)
        if return_features:
            return vel, h_out
        return vel

    def eval_velocity(
        self,
        a: Tensor,
        ctx: PrecomputedFieldContext,
        tau_rel: float = 0.0,
        return_features: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Evaluate bounded, zero-subspace-masked action velocity in true FP32."""
        device = a.device
        if torch.is_autocast_enabled(device.type):
            with torch.autocast(device_type=device.type, enabled=False):
                return self._eval_velocity_fp32(
                    a, ctx, tau_rel=tau_rel, return_features=return_features
                )
        return self._eval_velocity_fp32(
            a, ctx, tau_rel=tau_rel, return_features=return_features
        )


class InitActionHead(nn.Module):
    """Detached episode-start action predictor g_phi(sg(z_k), sg(s_k)) -> a_{-1}.

    Used for cold starts where some or all action channels are not directly
    measured in proprioception (e.g., HUMANO 64-D continuous SONIC latent +
    14-D Dex3 hands, or legacy zero-modification clients). Because both inputs
    are strictly detached, training this head exerts exact zero gradient on
    ActionDiT, TTTLayer, ConditionReadout, and FiLMVectorField.
    """

    def __init__(
        self,
        action_dim: int,
        state_dim: int,
        z_dim: int = 512,
        hidden_dim: int = 512,
        multi_embodiment: bool = False,
        num_embodiments: int = 32,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.z_dim = int(z_dim)
        self.hidden_dim = int(hidden_dim)
        self.multi_embodiment = bool(multi_embodiment)
        self.num_embodiments = int(num_embodiments)

        in_dim = self.z_dim + self.state_dim
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        self.mid_norm = nn.LayerNorm(self.hidden_dim)
        if self.multi_embodiment:
            self.out_proj = CategorySpecificLinear(
                self.num_embodiments, self.hidden_dim, self.action_dim
            )
        else:
            self.out_proj = nn.Linear(self.hidden_dim, self.action_dim)

    @property
    def _param_dtype(self) -> torch.dtype:
        return self.fc1.weight.dtype

    def forward(
        self,
        z_k: Tensor,
        state_k: Optional[Tensor] = None,
        state_mask: Optional[Tensor] = None,
        dof_mask: Optional[Tensor] = None,
        embodiment_id: Optional[Tensor] = None,
    ) -> Tensor:
        """Predict normalized initial action a_{-1} in true FP32 with strict stop-gradient."""
        device = z_k.device
        with torch.autocast(device_type=device.type, enabled=False):
            z_det = z_k.detach().float()
            if self.state_dim > 0:
                if state_k is not None:
                    s = state_k.detach()
                    s = s.squeeze(1) if s.ndim == 3 else s
                    s = s.to(device=device, dtype=torch.float32)
                    if state_mask is not None:
                        sm = state_mask.squeeze(1) if state_mask.ndim == 3 else state_mask
                        sm = sm.to(device=device, dtype=torch.bool)
                        s = torch.where(sm, s, 0.0)
                else:
                    s = torch.zeros((z_det.shape[0], self.state_dim), device=device, dtype=torch.float32)
                feat = torch.cat([z_det, s], dim=-1)
            else:
                feat = z_det

            h = _fp32_layer_norm(
                F.silu(_fp32_linear(_fp32_layer_norm(feat, self.in_norm), self.fc1)),
                self.mid_norm,
            )
            if self.multi_embodiment:
                if embodiment_id is None:
                    raise ValueError("InitActionHead is in multi_embodiment mode; embodiment_id is required.")
                pred = _fp32_cat_linear(h, self.out_proj, embodiment_id).float()
            else:
                pred = _fp32_linear(h, self.out_proj).float()

            if dof_mask is not None:
                dm = dof_mask.to(device=device, dtype=torch.bool)
                pred = torch.where(dm, pred, 0.0)
            return pred
