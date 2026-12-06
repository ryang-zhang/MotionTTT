"""FP32 physical-time ODE integrators with FSAL C^1 Cubic Hermite dense output."""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)

# Bounded cache of immutable FP32 Cubic Hermite basis tensors keyed by (num_steps, device).
# Stores (h00, h10, h01, h11, dh00_unit, dh10, dh01_unit, dh11), where dh00 = dh00_unit / dt.
_HERMITE_BASIS_CACHE: dict[tuple[int, torch.device], tuple[Tensor, ...]] = {}
_HERMITE_BASIS_MAX_ENTRIES = 64


def _compute_hermite_basis(num_steps: int, device: torch.device) -> tuple[Tensor, ...]:
    u = (
        torch.arange(1, num_steps + 1, device=device, dtype=torch.float32)
        / float(num_steps)
    ).view(1, num_steps, 1)
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    dh00_unit = 6.0 * u2 - 6.0 * u
    dh10 = 3.0 * u2 - 4.0 * u + 1.0
    dh01_unit = -6.0 * u2 + 6.0 * u
    dh11 = 3.0 * u2 - 2.0 * u
    return h00, h10, h01, h11, dh00_unit, dh10, dh01_unit, dh11


def _get_hermite_basis(num_steps: int, device: torch.device) -> tuple[Tensor, ...]:
    key = (int(num_steps), device)
    cached = _HERMITE_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    if torch.compiler.is_compiling():
        return _compute_hermite_basis(num_steps, device)
    basis = _compute_hermite_basis(num_steps, device)
    if len(_HERMITE_BASIS_CACHE) >= _HERMITE_BASIS_MAX_ENTRIES:
        _HERMITE_BASIS_CACHE.clear()
    _HERMITE_BASIS_CACHE[key] = basis
    return basis


def hermite_dense_output(
    p0: Tensor,
    v0: Tensor,
    p1: Tensor,
    v1: Tensor,
    dt_coarse: float,
    num_steps: int,
    return_velocities: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Reconstruct ``num_steps`` fine steps in (t0, t0 + dt_coarse] with O(dt^4) C^1 accuracy.

    When ``num_steps == 1``, reduces identically to ``p1`` (and ``v1``).
    """
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if num_steps == 1:
        if return_velocities:
            return p1.unsqueeze(1), v1.unsqueeze(1)
        return p1.unsqueeze(1)

    h00, h10, h01, h11, dh00_unit, dh10, dh01_unit, dh11 = _get_hermite_basis(
        num_steps, p0.device
    )

    dt = float(dt_coarse)
    pos = (
        h00 * p0.unsqueeze(1)
        + h10 * (dt * v0).unsqueeze(1)
        + h01 * p1.unsqueeze(1)
        + h11 * (dt * v1).unsqueeze(1)
    )
    if not return_velocities:
        return pos

    # Exact analytical time derivative dp/dt = (1 / dt) * dp/du.
    inv_dt = 1.0 / max(dt, 1e-12)
    dh00 = dh00_unit * inv_dt
    dh01 = dh01_unit * inv_dt
    vel = (
        dh00 * p0.unsqueeze(1)
        + dh10 * v0.unsqueeze(1)
        + dh01 * p1.unsqueeze(1)
        + dh11 * v1.unsqueeze(1)
    )
    return pos, vel


def _apply_clamp_and_mask(
    a: Tensor,
    clamp_range: Optional[tuple[float, float]],
    dof_mask: Optional[Tensor],
) -> Tensor:
    out = a
    if clamp_range is not None:
        out = torch.clamp(out, min=float(clamp_range[0]), max=float(clamp_range[1]))
    if dof_mask is not None:
        out = torch.where(dof_mask, out, 0.0)
    return out


def _advance_ode_step_fp32(
    vf_fn: Callable[[Tensor, float], Tensor],
    p_fp32: Tensor,
    t0_f: float,
    dt_f: float,
    *,
    solver_name: str,
    v0: Optional[Tensor],
    need_next_v: bool,
    clamp_range: Optional[tuple[float, float]],
    dof_mask: Optional[Tensor],
) -> tuple[Tensor, Optional[Tensor]]:
    k1 = vf_fn(p_fp32, t0_f) if v0 is None else v0
    if k1.dtype != torch.float32:
        k1 = k1.float()

    if solver_name == "euler":
        p_next = p_fp32 + dt_f * k1
    elif solver_name == "rk2":
        p_mid = p_fp32 + 0.5 * dt_f * k1
        if dof_mask is not None:
            p_mid = torch.where(dof_mask, p_mid, 0.0)
        k2 = vf_fn(p_mid, t0_f + 0.5 * dt_f)
        if k2.dtype != torch.float32:
            k2 = k2.float()
        p_next = p_fp32 + dt_f * k2
    elif solver_name == "rk4":
        p2 = p_fp32 + 0.5 * dt_f * k1
        if dof_mask is not None:
            p2 = torch.where(dof_mask, p2, 0.0)
        k2 = vf_fn(p2, t0_f + 0.5 * dt_f)
        if k2.dtype != torch.float32:
            k2 = k2.float()
        p3 = p_fp32 + 0.5 * dt_f * k2
        if dof_mask is not None:
            p3 = torch.where(dof_mask, p3, 0.0)
        k3 = vf_fn(p3, t0_f + 0.5 * dt_f)
        if k3.dtype != torch.float32:
            k3 = k3.float()
        p4 = p_fp32 + dt_f * k3
        if dof_mask is not None:
            p4 = torch.where(dof_mask, p4, 0.0)
        k4 = vf_fn(p4, t0_f + dt_f)
        if k4.dtype != torch.float32:
            k4 = k4.float()
        p_next = p_fp32 + (dt_f / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    else:
        raise ValueError(f"Unsupported ODE solver: {solver_name!r} (expected 'euler', 'rk2', or 'rk4')")

    p_next = _apply_clamp_and_mask(p_next, clamp_range, dof_mask)
    if need_next_v:
        v_next = vf_fn(p_next, t0_f + dt_f)
        if v_next.dtype != torch.float32:
            v_next = v_next.float()
    else:
        v_next = None
    return p_next, v_next


def advance_ode_step(
    vf_fn: Callable[[Tensor, float], Tensor],
    p: Tensor,
    t0: float,
    dt: float,
    *,
    solver: str = "rk2",
    v0: Optional[Tensor] = None,
    need_next_v: bool = False,
    clamp_range: Optional[tuple[float, float]] = None,
    dof_mask: Optional[Tensor] = None,
) -> tuple[Tensor, Optional[Tensor]]:
    """Advance one explicit physical-time ODE step [t0, t0 + dt] strictly in FP32.

    Supports FSAL reuse when ``v0 = vf_fn(p, t0)`` is already available.
    """
    solver_name = str(solver).lower()
    p_fp32 = p if p.dtype == torch.float32 else p.float()
    dt_f = float(dt)
    t0_f = float(t0)

    if torch.is_autocast_enabled(p_fp32.device.type):
        with torch.autocast(device_type=p_fp32.device.type, enabled=False):
            return _advance_ode_step_fp32(
                vf_fn,
                p_fp32,
                t0_f,
                dt_f,
                solver_name=solver_name,
                v0=v0,
                need_next_v=need_next_v,
                clamp_range=clamp_range,
                dof_mask=dof_mask,
            )
    return _advance_ode_step_fp32(
        vf_fn,
        p_fp32,
        t0_f,
        dt_f,
        solver_name=solver_name,
        v0=v0,
        need_next_v=need_next_v,
        clamp_range=clamp_range,
        dof_mask=dof_mask,
    )


def _build_interval_widths(horizon: int, stride: int) -> list[int]:
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    widths = [stride] * (horizon // stride)
    rem = horizon % stride
    if rem > 0:
        widths.append(rem)
    return widths


def integrate_ode_chunk(
    vf_fn: Callable[[Tensor, float], Tensor],
    a_init: Tensor,
    *,
    horizon: int,
    dt_fine: float,
    stride: int = 1,
    substeps: int = 1,
    solver: str = "rk2",
    diversity_vel_fn: Optional[Callable[[float], Tensor]] = None,
    checkpoint_segments: int = 0,
    clamp_range: Optional[tuple[float, float]] = None,
    dof_mask: Optional[Tensor] = None,
    return_velocities: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Integrate f_theta over physical time [0, horizon * dt_fine] in strict FP32.

    Uses FSAL velocity reuse + exact C^1 Cubic Hermite dense output whenever
    ``stride > 1``, supervising all ``horizon`` fine steps with 0 extra NFE.
    When ``stride == 1``, reduces identically to standard step-by-step integration.
    """
    if substeps <= 0:
        raise ValueError(f"substeps must be positive, got {substeps}")
    if dt_fine <= 0.0:
        raise ValueError(f"dt_fine must be positive, got {dt_fine}")

    widths = _build_interval_widths(int(horizon), int(stride))
    total_time = float(horizon) * float(dt_fine)
    inv_total_time = 1.0 / max(total_time, 1e-12)
    dof_mask_bool = None if dof_mask is None else dof_mask.to(device=a_init.device, dtype=torch.bool)
    solver_name = str(solver).lower()

    if diversity_vel_fn is None:
        def augmented_vf(a_state: Tensor, t_phys: float) -> Tensor:
            vel = vf_fn(a_state, t_phys * inv_total_time)
            return vel if vel.dtype == torch.float32 else vel.float()
    else:
        def augmented_vf(a_state: Tensor, t_phys: float) -> Tensor:
            vel = vf_fn(a_state, t_phys * inv_total_time)
            if vel.dtype != torch.float32:
                vel = vel.float()
            vel = vel + diversity_vel_fn(t_phys).float()
            if dof_mask_bool is not None:
                vel = torch.where(dof_mask_bool, vel, 0.0)
            return vel

    with torch.autocast(device_type=a_init.device.type, enabled=False):
        p = a_init if a_init.dtype == torch.float32 else a_init.float()
        if dof_mask_bool is not None:
            p = torch.where(dof_mask_bool, p, 0.0)
        v = augmented_vf(p, 0.0)

        pos_pieces: list[Tensor] = []
        vel_pieces: list[Tensor] = []
        num_intervals = len(widths)
        t_cursor = 0.0

        use_ckpt = int(checkpoint_segments) > 0 and torch.is_grad_enabled()
        seg_len = max(1, int(checkpoint_segments)) if use_ckpt else num_intervals

        idx = 0
        while idx < num_intervals:
            end_idx = min(idx + seg_len, num_intervals)
            seg_widths = widths[idx:end_idx]
            seg_t0 = t_cursor

            def _run_segment(
                p_in: Tensor,
                v_in: Tensor,
                *,
                _widths: list[int] = seg_widths,
                _t0: float = seg_t0,
                _start_idx: int = idx,
            ):
                pc, vc = p_in, v_in
                tc = _t0
                seg_pos: list[Tensor] = []
                seg_vel: list[Tensor] = []
                for local_i, w in enumerate(_widths):
                    global_i = _start_idx + local_i
                    is_last_interval = global_i == (num_intervals - 1)
                    dt_coarse = float(w) * float(dt_fine)
                    dt_sub = dt_coarse / float(substeps)
                    p_start_blk, v_start_blk = pc, vc
                    for sub_i in range(substeps):
                        is_last_overall = is_last_interval and (sub_i == substeps - 1)
                        need_v = (
                            (w > 1)
                            or return_velocities
                            or (not is_last_overall)
                        )
                        pc, vc_next = _advance_ode_step_fp32(
                            augmented_vf,
                            pc,
                            tc + sub_i * dt_sub,
                            dt_sub,
                            solver_name=solver_name,
                            v0=vc,
                            need_next_v=need_v,
                            clamp_range=clamp_range,
                            dof_mask=dof_mask_bool,
                        )
                        vc = vc_next if vc_next is not None else vc
                    if return_velocities:
                        blk_pos, blk_vel = hermite_dense_output(
                            p_start_blk,
                            v_start_blk,
                            pc,
                            vc,
                            dt_coarse,
                            w,
                            return_velocities=True,
                        )
                        seg_pos.append(blk_pos)
                        seg_vel.append(blk_vel)
                    else:
                        blk_pos = hermite_dense_output(
                            p_start_blk,
                            v_start_blk,
                            pc,
                            vc,
                            dt_coarse,
                            w,
                            return_velocities=False,
                        )
                        seg_pos.append(blk_pos)
                    tc += dt_coarse
                cat_pos = torch.cat(seg_pos, dim=1)
                if return_velocities:
                    cat_vel = torch.cat(seg_vel, dim=1)
                    return pc, vc, cat_pos, cat_vel
                return pc, vc, cat_pos

            if use_ckpt and (p.requires_grad or v.requires_grad):
                seg_out = checkpoint(_run_segment, p, v, use_reentrant=False)
            else:
                seg_out = _run_segment(p, v)

            if return_velocities:
                p, v, seg_pos_t, seg_vel_t = seg_out
                pos_pieces.append(seg_pos_t)
                vel_pieces.append(seg_vel_t)
            else:
                p, v, seg_pos_t = seg_out
                pos_pieces.append(seg_pos_t)

            t_cursor += sum(seg_widths) * float(dt_fine)
            idx = end_idx

        pred_actions = torch.cat(pos_pieces, dim=1)
        pred_actions = _apply_clamp_and_mask(
            pred_actions,
            clamp_range,
            None if dof_mask_bool is None else dof_mask_bool.unsqueeze(1),
        )
        if return_velocities:
            pred_vels = torch.cat(vel_pieces, dim=1)
            if dof_mask_bool is not None:
                pred_vels = torch.where(dof_mask_bool.unsqueeze(1), pred_vels, 0.0)
            return pred_actions, pred_vels
        return pred_actions


def integrate_ode_random_phase(
    vf_fn: Callable[[Tensor, float], Tensor],
    a_init: Tensor,
    *,
    horizon: int,
    dt_fine: float,
    stride: int = 5,
    solver: str = "rk2",
    phase: Optional[int] = None,
    dof_mask: Optional[Tensor] = None,
    checkpoint_segments: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Random-Phase Coarse-Strided integration ablation (Neon formulation).

    Samples phase ``r in {0, ..., stride - 1}`` and integrates knots at target
    frame indices ``j_m = r + m * stride`` with ``dt_0 = (r + 1) * dt_fine`` and
    ``dt_m = stride * dt_fine`` for ``m >= 1``.

    Returns:
        ``(pred_knots [N, H_ode, D], target_indices [H_ode], elapsed_times [H_ode])``.
    """
    stride_i = max(1, int(stride))
    horizon_i = int(horizon)
    if phase is None:
        r = int(torch.randint(0, stride_i, (1,), device="cpu").item()) if stride_i > 1 else 0
    else:
        r = int(phase) % stride_i

    indices = list(range(r, horizon_i, stride_i))
    if not indices:
        indices = [0]

    dts = [float(indices[0] + 1) * float(dt_fine)]
    for prev_j, curr_j in zip(indices[:-1], indices[1:]):
        dts.append(float(curr_j - prev_j) * float(dt_fine))

    total_time = float(horizon_i) * float(dt_fine)
    inv_total_time = 1.0 / max(total_time, 1e-12)
    dof_mask_bool = None if dof_mask is None else dof_mask.to(device=a_init.device, dtype=torch.bool)
    solver_name = str(solver).lower()

    def scaled_vf(a_state: Tensor, t_phys: float) -> Tensor:
        vel = vf_fn(a_state, t_phys * inv_total_time)
        return vel if vel.dtype == torch.float32 else vel.float()

    with torch.autocast(device_type=a_init.device.type, enabled=False):
        p = a_init if a_init.dtype == torch.float32 else a_init.float()
        if dof_mask_bool is not None:
            p = torch.where(dof_mask_bool, p, 0.0)
        v = scaled_vf(p, 0.0)
        knots: list[Tensor] = []
        t_curr = 0.0
        use_ckpt = int(checkpoint_segments) > 0 and torch.is_grad_enabled()

        for step_idx, dt_step in enumerate(dts):
            is_last = step_idx == (len(dts) - 1)
            t_start = t_curr

            def _one_step(
                p_in: Tensor,
                v_in: Tensor,
                _t: float = t_start,
                _dt: float = dt_step,
                _need_v: bool = not is_last,
            ) -> tuple[Tensor, Tensor]:
                pn, vn = _advance_ode_step_fp32(
                    scaled_vf,
                    p_in,
                    _t,
                    _dt,
                    solver_name=solver_name,
                    v0=v_in,
                    need_next_v=_need_v,
                    clamp_range=None,
                    dof_mask=dof_mask_bool,
                )
                return pn, (vn if vn is not None else v_in)

            if use_ckpt and (p.requires_grad or v.requires_grad):
                p, v = checkpoint(_one_step, p, v, use_reentrant=False)
            else:
                p, v = _one_step(p, v)
            knots.append(p)
            t_curr += dt_step

        pred_knots = torch.stack(knots, dim=1)
        if dof_mask_bool is not None:
            pred_knots = torch.where(dof_mask_bool.unsqueeze(1), pred_knots, 0.0)
        target_indices = torch.tensor(indices, device=a_init.device, dtype=torch.long)
        elapsed_times = (target_indices.float() + 1.0) * float(dt_fine)
        return pred_knots, target_indices, elapsed_times


# ---------------------------------------------------------------------------
# Compiled / CUDA-Graph Inference Runners for FiLMVectorField ODE Integration
# ---------------------------------------------------------------------------


def _eval_film_vf_pure(
    a: Tensor,
    u_state: Tensor,
    dof_mask: Tensor,
    gammas: tuple[Tensor, ...],
    betas: tuple[Tensor, ...],
    w_flat: tuple[Tensor, ...],
    embodiment_id: Optional[Tensor],
    tau_rel: Tensor | float,
    *,
    width: int,
    depth: int,
    eps: float,
    v_max: Optional[float],
    has_action_bias: bool,
    multi_embodiment: bool,
    use_chunk_phase: bool,
    has_phase_bias: bool,
    phase_freqs: Optional[Tensor],
) -> Tensor:
    """Pure-tensor FP32 FiLMVectorField evaluation for zero-graph-break torch.compile."""
    idx = 0
    action_w = w_flat[idx]
    idx += 1
    if has_action_bias:
        action_b: Optional[Tensor] = w_flat[idx]
        idx += 1
    else:
        action_b = None

    a_masked = torch.where(dof_mask, a, 0.0)
    if multi_embodiment:
        assert embodiment_id is not None and action_b is not None
        u_act = torch.bmm(a_masked.unsqueeze(1), action_w[embodiment_id]).squeeze(1) + action_b[embodiment_id]
    else:
        u_act = F.linear(a_masked, action_w, action_b)

    pre_act = u_act + u_state
    # Unpack block weights first so phase_proj sits deterministically at the tail of w_flat.
    blk_start = idx
    idx += depth * 8
    out_nw = w_flat[idx]
    out_nb = w_flat[idx + 1]
    vel_w = w_flat[idx + 2]
    vel_b = w_flat[idx + 3]
    idx += 4

    if use_chunk_phase and phase_freqs is not None:
        phase_w = w_flat[idx]
        phase_b = w_flat[idx + 1] if has_phase_bias else None
        angles = phase_freqs * tau_rel
        emb = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        pre_act = pre_act + F.linear(emb, phase_w, phase_b).unsqueeze(0)

    h = F.silu(pre_act)
    shape = (width,)
    for bi in range(depth):
        o = blk_start + bi * 8
        u = F.layer_norm(
            F.linear(
                F.layer_norm(h, shape, w_flat[o], w_flat[o + 1], eps),
                w_flat[o + 2],
                w_flat[o + 3],
            ),
            shape,
            None,
            None,
            eps,
        )
        u = F.silu((1.0 + gammas[bi]) * u + betas[bi])
        h = h + F.linear(
            F.layer_norm(u, shape, w_flat[o + 4], w_flat[o + 5], eps),
            w_flat[o + 6],
            w_flat[o + 7],
        )

    h_out = F.layer_norm(h, shape, out_nw, out_nb, eps)
    if multi_embodiment:
        assert embodiment_id is not None
        v_raw = torch.bmm(h_out.unsqueeze(1), vel_w[embodiment_id]).squeeze(1) + vel_b[embodiment_id]
    else:
        v_raw = F.linear(h_out, vel_w, vel_b)

    if v_max is not None:
        v_bounded = v_max * torch.tanh(v_raw / v_max)
    else:
        v_bounded = v_raw
    return torch.where(dof_mask, v_bounded, 0.0)


def _advance_pure_step(
    p: Tensor,
    v0: Optional[Tensor],
    tau_start: Tensor | float,
    dt_step: Tensor,
    dtau_step: Tensor | float,
    *,
    solver_name: str,
    need_next_v: bool,
    clamp_range: Optional[tuple[float, float]],
    u_state: Tensor,
    dof_mask: Tensor,
    gammas: tuple[Tensor, ...],
    betas: tuple[Tensor, ...],
    w_flat: tuple[Tensor, ...],
    embodiment_id: Optional[Tensor],
    vf_meta: dict,
) -> tuple[Tensor, Optional[Tensor]]:
    k1 = (
        _eval_film_vf_pure(p, u_state, dof_mask, gammas, betas, w_flat, embodiment_id, tau_start, **vf_meta)
        if v0 is None
        else v0
    )
    if solver_name == "euler":
        p_next = p + dt_step * k1
    elif solver_name == "rk2":
        p_mid = torch.where(dof_mask, p + (0.5 * dt_step) * k1, 0.0)
        k2 = _eval_film_vf_pure(
            p_mid, u_state, dof_mask, gammas, betas, w_flat, embodiment_id, tau_start + 0.5 * dtau_step, **vf_meta
        )
        p_next = p + dt_step * k2
    elif solver_name == "rk4":
        p2 = torch.where(dof_mask, p + (0.5 * dt_step) * k1, 0.0)
        k2 = _eval_film_vf_pure(
            p2, u_state, dof_mask, gammas, betas, w_flat, embodiment_id, tau_start + 0.5 * dtau_step, **vf_meta
        )
        p3 = torch.where(dof_mask, p + (0.5 * dt_step) * k2, 0.0)
        k3 = _eval_film_vf_pure(
            p3, u_state, dof_mask, gammas, betas, w_flat, embodiment_id, tau_start + 0.5 * dtau_step, **vf_meta
        )
        p4 = torch.where(dof_mask, p + dt_step * k3, 0.0)
        k4 = _eval_film_vf_pure(
            p4, u_state, dof_mask, gammas, betas, w_flat, embodiment_id, tau_start + dtau_step, **vf_meta
        )
        p_next = p + (dt_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    else:
        raise ValueError(f"Unsupported ODE solver: {solver_name!r}")

    if clamp_range is not None:
        p_next = torch.clamp(p_next, min=float(clamp_range[0]), max=float(clamp_range[1]))
    p_next = torch.where(dof_mask, p_next, 0.0)
    if need_next_v:
        v_next: Optional[Tensor] = _eval_film_vf_pure(
            p_next, u_state, dof_mask, gammas, betas, w_flat, embodiment_id, tau_start + dtau_step, **vf_meta
        )
    else:
        v_next = None
    return p_next, v_next


def build_compiled_ode_chunk_fn(
    *,
    horizon: int,
    stride: int,
    substeps: int,
    solver: str,
    clamp_range: Optional[tuple[float, float]],
    return_velocities: bool,
    width: int,
    depth: int,
    eps: float,
    v_max: Optional[float],
    has_action_bias: bool,
    multi_embodiment: bool,
    use_chunk_phase: bool,
    has_phase_bias: bool,
    device: torch.device,
    compile_mode: str = "reduce-overhead",
):
    """Build a static-shape ``torch.compile`` CUDA-Graph runner for whole-chunk ODE rollout.

    All dynamic tensors (``a_start``, ``u_state``, ``dof_mask``, ``dt_fine_t``,
    ``gammas``, ``betas``, ``fp32_weights``, optional ``embodiment_id`` & ``phase_freqs``)
    are passed explicitly as arguments so weight updates or ``deploy_hz`` changes
    never become stale in captured CUDA graphs.
    """
    widths = _build_interval_widths(int(horizon), int(stride))
    solver_name = str(solver).lower()
    num_intervals = len(widths)
    inv_horizon = 1.0 / max(float(horizon), 1e-12)

    # Pre-materialize Hermite basis constants on target device before tracing.
    bases: dict[int, tuple[Tensor, ...]] = {}
    for w in set(widths):
        if w > 1:
            bases[w] = _get_hermite_basis(w, device)

    def _run_chunk(
        a_start: Tensor,
        u_state: Tensor,
        dof_mask: Tensor,
        dt_fine_t: Tensor,
        embodiment_id: Optional[Tensor],
        phase_freqs: Optional[Tensor],
        gammas: tuple[Tensor, ...],
        betas: tuple[Tensor, ...],
        w_flat: tuple[Tensor, ...],
    ):
        vf_meta = dict(
            width=width,
            depth=depth,
            eps=eps,
            v_max=v_max,
            has_action_bias=has_action_bias,
            multi_embodiment=multi_embodiment,
            use_chunk_phase=use_chunk_phase,
            has_phase_bias=has_phase_bias,
            phase_freqs=phase_freqs,
        )
        p = torch.where(dof_mask, a_start, 0.0)
        v = _eval_film_vf_pure(
            p, u_state, dof_mask, gammas, betas, w_flat, embodiment_id, 0.0, **vf_meta
        )
        pos_pieces: list[Tensor] = []
        vel_pieces: list[Tensor] = []
        step_cursor = 0
        for idx, w in enumerate(widths):
            is_last_interval = idx == (num_intervals - 1)
            dt_coarse = dt_fine_t * float(w)
            dt_sub = dt_coarse / float(substeps)
            dtau_sub = (float(w) / float(substeps)) * inv_horizon
            p0, v0 = p, v
            for sub_i in range(substeps):
                is_last_overall = is_last_interval and (sub_i == substeps - 1)
                need_v = (w > 1) or return_velocities or (not is_last_overall)
                tau_sub = float(step_cursor) * inv_horizon + float(sub_i) * dtau_sub
                p, v_next = _advance_pure_step(
                    p,
                    v,
                    tau_sub,
                    dt_sub,
                    dtau_sub,
                    solver_name=solver_name,
                    need_next_v=need_v,
                    clamp_range=clamp_range,
                    u_state=u_state,
                    dof_mask=dof_mask,
                    gammas=gammas,
                    betas=betas,
                    w_flat=w_flat,
                    embodiment_id=embodiment_id,
                    vf_meta=vf_meta,
                )
                if v_next is not None:
                    v = v_next
            if w == 1:
                pos_pieces.append(p.unsqueeze(1))
                if return_velocities:
                    vel_pieces.append(v.unsqueeze(1))
            else:
                h00, h10, h01, h11, dh00_u, dh10, dh01_u, dh11 = bases[w]
                blk_pos = (
                    h00 * p0.unsqueeze(1)
                    + h10 * (dt_coarse * v0).unsqueeze(1)
                    + h01 * p.unsqueeze(1)
                    + h11 * (dt_coarse * v).unsqueeze(1)
                )
                pos_pieces.append(blk_pos)
                if return_velocities:
                    inv_dt = 1.0 / torch.clamp(dt_coarse, min=1e-12)
                    blk_vel = (
                        (dh00_u * inv_dt) * p0.unsqueeze(1)
                        + dh10 * v0.unsqueeze(1)
                        + (dh01_u * inv_dt) * p.unsqueeze(1)
                        + dh11 * v.unsqueeze(1)
                    )
                    vel_pieces.append(blk_vel)
            step_cursor += w

        pred_actions = torch.cat(pos_pieces, dim=1)
        if clamp_range is not None:
            pred_actions = torch.clamp(
                pred_actions, min=float(clamp_range[0]), max=float(clamp_range[1])
            )
        pred_actions = torch.where(dof_mask.unsqueeze(1), pred_actions, 0.0)
        if return_velocities:
            pred_vels = torch.cat(vel_pieces, dim=1)
            pred_vels = torch.where(dof_mask.unsqueeze(1), pred_vels, 0.0)
            return pred_actions, pred_vels
        return pred_actions

    return torch.compile(_run_chunk, mode=compile_mode, fullgraph=True)


def build_compiled_ode_step_fn(
    *,
    substeps: int,
    solver: str,
    clamp_range: Optional[tuple[float, float]],
    return_velocity: bool,
    width: int,
    depth: int,
    eps: float,
    v_max: Optional[float],
    has_action_bias: bool,
    multi_embodiment: bool,
    use_chunk_phase: bool,
    has_phase_bias: bool,
    compile_mode: str = "reduce-overhead",
):
    """Build a static-shape ``torch.compile`` CUDA-Graph runner for streaming ``step_action``."""
    solver_name = str(solver).lower()

    def _run_step(
        a_curr: Tensor,
        u_state: Tensor,
        dof_mask: Tensor,
        dt_t: Tensor,
        t_curr_t: Tensor,
        inv_total_time_t: Tensor,
        embodiment_id: Optional[Tensor],
        phase_freqs: Optional[Tensor],
        gammas: tuple[Tensor, ...],
        betas: tuple[Tensor, ...],
        w_flat: tuple[Tensor, ...],
    ):
        vf_meta = dict(
            width=width,
            depth=depth,
            eps=eps,
            v_max=v_max,
            has_action_bias=has_action_bias,
            multi_embodiment=multi_embodiment,
            use_chunk_phase=use_chunk_phase,
            has_phase_bias=has_phase_bias,
            phase_freqs=phase_freqs,
        )
        p = a_curr
        v: Optional[Tensor] = None
        dt_sub = dt_t / float(substeps)
        dtau_sub = dt_sub * inv_total_time_t
        tau_curr = t_curr_t * inv_total_time_t
        for s_idx in range(substeps):
            is_last = s_idx == (substeps - 1)
            need_v = return_velocity or (not is_last)
            p, v = _advance_pure_step(
                p,
                v,
                tau_curr + float(s_idx) * dtau_sub,
                dt_sub,
                dtau_sub,
                solver_name=solver_name,
                need_next_v=need_v,
                clamp_range=clamp_range,
                u_state=u_state,
                dof_mask=dof_mask,
                gammas=gammas,
                betas=betas,
                w_flat=w_flat,
                embodiment_id=embodiment_id,
                vf_meta=vf_meta,
            )
        if return_velocity:
            assert v is not None
            return p, v
        return p

    return torch.compile(_run_step, mode=compile_mode, fullgraph=True)
