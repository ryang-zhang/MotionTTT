"""Comprehensive verification suite for MotionTTT-ODE (arXiv:2611.01729)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import types
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn as nn

from DiT4DiT.model.modules.action_model.ActionDiT import (
    FlowmatchingActionHead,
    get_action_model,
)
from DiT4DiT.model.modules.action_model.ode_head import (
    DetachedGMMDiversityHead,
    FiLMVectorField,
    ODEActionHead,
    ODERolloutState,
    advance_ode_step,
    hermite_dense_output,
    infer_initial_action_from_state,
    integrate_ode_chunk,
    recover_raw_state_from_sincos,
)
from DiT4DiT.training.trainer_utils.config_tracker import wrap_config
from DiT4DiT.training.trainer_utils.trainer_tools import (
    TrainerUtils,
    build_param_lr_groups,
)


def _make_config(
    *,
    action_head_type: str = "ode",
    action_dim: int = 38,
    state_dim: int = 16,
    action_horizon: int = 20,
    num_layers: int = 4,
    num_register_tokens: int = 4,
    multi_embodiment: bool = False,
    gradient_checkpointing: bool = False,
    ttt_tbptt_chunk_size: int | None = None,
    ode_overrides: dict | None = None,
):
    ode_cfg = {
        "state_in_dit": True,
        "num_query_tokens": 0,
        "z_dim": 64,
        "cond_slot_dim": 16,
        "vf_width": 64,
        "vf_num_layers": 2,
        "velocity_max": 10.0,
        "use_chunk_phase": False,
        "train_hz": 50.0,
        "train_solver": "rk2",
        "train_stride": 5,
        "train_substeps": 1,
        "dense_output_mode": "hermite",
        "ode_checkpoint_segments": 0,
        "perturb_prob": 0.5,
        "perturb_sigma": 0.04,
        "perturb_half_life_sec": 0.10,
        "on_policy_perturb_prob": 0.0,
        "use_init_action_head": True,
        "init_action_hidden_dim": 64,
        "init_action_loss_weight": 0.1,
        "init_episode_start_weight": 3.0,
        "init_start_sub_prob": 0.0,
        "use_diversity_head": False,
        "num_gmm_components": 4,
        "diversity_hidden_dim": 64,
        "diversity_loss_weight": 1.0,
        "diversity_infer_mode": "component_mean",
        "infer_solver": "rk2",
        "infer_stride": 1,
        "infer_substeps": 1,
        "infer_execution_horizon": min(12, action_horizon),
        "infer_action_clamp": [-1.0, 1.0],
        "embodiment_layout": "g1_dex3_head",
        "sincos_layout": "per_key_ttt_pretrain",
        "reset_mode": "hybrid_analytical",
        "state_encoder_hidden_dim": 64,
    }
    if ode_overrides:
        ode_cfg.update(ode_overrides)

    raw = {
        "framework": {
            "action_model": {
                "action_head_type": action_head_type,
                "action_model_type": "DiT-B",
                "hidden_size": 64,
                "num_register_tokens": num_register_tokens,
                "add_pos_embed": True,
                "max_seq_len": 128,
                "action_dim": action_dim,
                "state_dim": state_dim,
                "future_action_window_size": action_horizon - 1,
                "action_horizon": action_horizon,
                "past_action_window_size": 0,
                "repeated_diffusion_steps": 1,
                "noise_beta_alpha": 1.5,
                "noise_beta_beta": 1.0,
                "noise_s": 0.999,
                "num_timestep_buckets": 1000,
                "num_inference_timesteps": 4,
                "multi_embodiment": multi_embodiment,
                "max_num_embodiments": 8,
                "diffusion_model_cfg": {
                    "cross_attention_dim": 32,
                    "dropout": 0.0,
                    "final_dropout": False,
                    "interleave_self_attention": True,
                    "norm_type": "ada_norm",
                    "num_layers": num_layers,
                    "output_dim": 64,
                    "positional_embeddings": None,
                    "ttt_enabled": True,
                    "ttt_memory_hidden_dim": 32,
                    "ttt_base_inner_lr": 0.1,
                    "ttt_gate_init": 0.05,
                    "ttt_rope_theta": 10000.0,
                    "ttt_qk_norm": True,
                    "ttt_out_norm": True,
                    "gradient_checkpointing": gradient_checkpointing,
                    "ttt_tbptt_chunk_size": ttt_tbptt_chunk_size,
                },
                "ode_cfg": ode_cfg,
            }
        }
    }
    # Small DiT-B override for fast CPU/GPU unit tests while keeping real class structure.
    cfg = OmegaConf.create(raw)
    return cfg


def _build_small_head(cfg):
    # Temporarily patch DiTConfig["DiT-B"] width for fast unit tests? No, use real DiT-B
    # or check speed: real DiT-B with num_layers=4, dim=768 is ~15M params, fast on CPU/GPU.
    return get_action_model(cfg)


# ---------------------------------------------------------------------------
# 1. Factory & Backward Compatibility
# ---------------------------------------------------------------------------


def test_backward_compat_flow_matching_factory():
    cfg_default = _make_config(action_head_type="flow_matching", num_layers=2)
    del cfg_default.framework.action_model["action_head_type"]
    head_default = get_action_model(cfg_default)
    assert isinstance(head_default, FlowmatchingActionHead)
    assert not getattr(head_default, "is_ode_head", False)

    cfg_ode = _make_config(action_head_type="ode", num_layers=2)
    head_ode = get_action_model(cfg_ode)
    assert isinstance(head_ode, ODEActionHead)
    assert head_ode.is_ode_head is True

    cfg_bad = _make_config(action_head_type="unknown_head", num_layers=2)
    with pytest.raises(ValueError, match="action_head_type"):
        get_action_model(cfg_bad)


# ---------------------------------------------------------------------------
# 2. Single-step & K-sequence Forward/Backward + Zero Dead Params (ZeRO-2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state_in_dit", [True, False])
@pytest.mark.parametrize("multi_embodiment", [False, True])
@pytest.mark.parametrize("dense_output_mode", ["hermite", "random_phase"])
def test_single_step_and_k_sequence_forward_backward_no_dead_params(
    state_in_dit: bool, multi_embodiment: bool, dense_output_mode: str
):
    torch.manual_seed(7)
    cfg = _make_config(
        action_dim=12,
        state_dim=10,
        action_horizon=15,
        num_layers=2,
        num_register_tokens=4,
        multi_embodiment=multi_embodiment,
        ode_overrides={
            "state_in_dit": state_in_dit,
            "dense_output_mode": dense_output_mode,
            "train_stride": 5,
            "use_init_action_head": True,
            "use_diversity_head": True,
            "on_policy_perturb_prob": 0.5,
        },
    )
    head = get_action_model(cfg)
    head.train()

    B, K, H, D, S = 2, 3, 15, 12, 10
    vl = torch.randn(B, K, 6, 32, requires_grad=True)
    actions = torch.randn(B, K, H, D) * 0.5
    prev_actions = torch.randn(B, K, D) * 0.5
    action_mask = torch.ones(B, K, H, D, dtype=torch.bool)
    prev_action_mask = torch.ones(B, K, D, dtype=torch.bool)
    state = torch.randn(B, K, 1, S)
    state_mask = torch.ones(B, K, 1, S, dtype=torch.bool)
    seq_valid = torch.tensor([[True, True, True], [True, True, False]])
    anchors = torch.tensor([[0, 10, 20], [0, 10, 20]], dtype=torch.long)
    is_ep_start = torch.tensor([[True, False, False], [True, False, False]])
    emb_id = torch.tensor([[1, 1, 1], [2, 2, 2]], dtype=torch.long) if multi_embodiment else None

    # K-sequence forward + backward
    loss, diag = head.forward_sequence(
        vl_embs=vl,
        actions=actions,
        action_mask=action_mask,
        state=state,
        state_mask=state_mask,
        embodiment_id=emb_id,
        sequence_valid_mask=seq_valid,
        prev_actions=prev_actions,
        prev_action_mask=prev_action_mask,
        is_episode_start=is_ep_start,
        anchor_indices=anchors,
        return_diagnostics=True,
    )
    assert torch.isfinite(loss)
    assert "ode_path_loss" in diag and "ode_init_loss" in diag and "ode_div_loss" in diag
    loss.backward()

    # Every single active parameter MUST receive a finite gradient (zero dead ZeRO-2 params)
    # and core non-category params must have non-zero grad on Step 0!
    dead_params = [name for name, p in head.named_parameters() if p.requires_grad and p.grad is None]
    assert dead_params == [], f"Found dead parameters with None grad: {dead_params}"
    for name, p in head.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
    assert head.register_tokens.grad.abs().sum().item() > 0.0
    assert head.cond_readout.skip_proj.weight.grad.abs().sum().item() > 0.0
    assert head.vector_field.blocks[0].film.weight.grad.abs().sum().item() > 0.0
    assert vl.grad is not None and vl.grad[0, 0].abs().sum().item() > 0.0
    assert vl.grad[1, 2].count_nonzero().item() == 0

    # Single-step (K=1) forward + backward
    head.zero_grad(set_to_none=True)
    loss1, diag1 = head(
        vl_embs=vl[:, 0].detach().requires_grad_(True),
        actions=actions[:, 0],
        action_mask=action_mask[:, 0],
        state=state[:, 0],
        state_mask=state_mask[:, 0],
        embodiment_id=None if emb_id is None else emb_id[:, 0],
        prev_actions=prev_actions[:, 0],
        prev_action_mask=prev_action_mask[:, 0],
        is_episode_start=is_ep_start[:, 0],
        return_diagnostics=True,
    )
    assert torch.isfinite(loss1)
    loss1.backward()
    dead_1 = [name for name, p in head.named_parameters() if p.requires_grad and p.grad is None]
    assert dead_1 == [], f"Single-step dead parameters: {dead_1}"


# ---------------------------------------------------------------------------
# 3. Exact 1:1 Train/Inference TTTState Equivalence & Zero Perturbation Leakage
# ---------------------------------------------------------------------------


def test_exact_train_inference_ttt_equivalence_and_no_perturbation_leakage():
    torch.manual_seed(11)
    cfg = _make_config(
        action_dim=10,
        state_dim=8,
        action_horizon=10,
        num_layers=4,
        ode_overrides={
            "train_stride": 1,
            "infer_stride": 1,
            "train_solver": "rk2",
            "infer_solver": "rk2",
            "perturb_prob": 0.0,
            "infer_action_clamp": None,
        },
    )
    head = get_action_model(cfg)
    head.eval()

    B, K, H, D, S = 2, 4, 10, 10, 8
    vl = torch.randn(B, K, 5, 32)
    state = torch.randn(B, K, 1, S)
    prev_actions = torch.randn(B, K, D) * 0.3

    # Run clean 1-pass ActionDiT in forward_sequence path
    sa_flat, _ = head._build_clean_dit_tokens(B * K, vl.device, vl.dtype, state=state.reshape(B * K, 1, S))
    t_dit = sa_flat.shape[1]
    out_seq, states_seq = head.model.forward_sequence(
        hidden_states=sa_flat.reshape(B, K, t_dit, -1),
        encoder_hidden_states=vl,
        timestep=torch.zeros(B, K, dtype=torch.long),
    )

    # Compare with K sequential predict_action calls (1 clean TTT update per decision)
    rollout_state = None
    for k in range(K):
        _, rollout_state = head.predict_action(
            vl[:, k],
            state[:, k],
            ttt_states=rollout_state,
            return_ttt_states=True,
            prev_action=prev_actions[:, k],
        )
        assert isinstance(rollout_state, ODERolloutState)
        assert rollout_state.decision_count == k + 1
        for s_layer in rollout_state.ttt_states:
            step_val = int(s_layer.step.item()) if torch.is_tensor(s_layer.step) else int(s_layer.step)
            assert step_val == k + 1

    assert len(states_seq) == len(rollout_state.ttt_states)
    for s_tr, s_inf in zip(states_seq, rollout_state.ttt_states):
        for w_name in s_tr.fast_weights:
            torch.testing.assert_close(
                s_tr.fast_weights[w_name], s_inf.fast_weights[w_name], rtol=1e-5, atol=1e-6
            )

    # Verify contractive perturbation NEVER alters TTTState or z_k!
    head.train()
    captured_states = []
    orig_fwd_seq = head.model.forward_sequence

    def _spy(*args, **kwargs):
        out, st = orig_fwd_seq(*args, **kwargs)
        captured_states.append(st)
        return out, st

    head.model.forward_sequence = _spy
    actions = torch.randn(B, K, H, D) * 0.3
    amask = torch.ones(B, K, H, D, dtype=torch.bool)
    head.perturb_prob = 0.0
    head.forward_sequence(vl, actions, amask, state=state, prev_actions=prev_actions)
    head.perturb_prob = 1.0
    head.perturb_sigma = 0.5
    head.forward_sequence(vl, actions, amask, state=state, prev_actions=prev_actions)

    for s0, s1 in zip(captured_states[0], captured_states[1]):
        for w_name in s0.fast_weights:
            torch.testing.assert_close(s0.fast_weights[w_name], s1.fast_weights[w_name], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 4. FP32 ODE Integration Precision (Preventing BF16 ULP Stall)
# ---------------------------------------------------------------------------


def test_fp32_ode_integration_avoids_bf16_ulp_stall():
    # Near a=1.0, bf16 ULP is 2^-7 = 0.0078125 (half-ULP = 0.00390625).
    # A 50 Hz increment of 0.003 stalls completely at 1.0 in bf16!
    a0_bf16 = torch.ones(2, 4, dtype=torch.bfloat16)
    v_const = 0.15  # 0.15 * 0.02 = 0.003 < 0.00390625 half-ULP -> rounds to 0 in bf16!

    # Confirm naive bf16 indeed stalls completely at 1.0!
    naive = a0_bf16.clone()
    for _ in range(50):
        naive = naive + torch.tensor(0.02, dtype=torch.bfloat16) * torch.tensor(v_const, dtype=torch.bfloat16)
    assert float(naive[0, 0].float().item()) == 1.0

    # Our ODE integrator MUST run strictly in FP32 even inside bf16 autocast!
    with torch.autocast("cpu", dtype=torch.bfloat16):
        pred = integrate_ode_chunk(
            lambda a, tau: torch.full_like(a, v_const),
            a0_bf16,
            horizon=50,
            dt_fine=0.02,
            stride=1,
            solver="euler",
        )
    assert pred.dtype == torch.float32
    expected_end = 1.0 + 50 * 0.02 * v_const  # 1.15
    torch.testing.assert_close(
        pred[:, -1, :],
        torch.full((2, 4), expected_end, dtype=torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 5. FSAL Cubic Hermite Analytical Exactness & Exact NFE Count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon,stride", [(50, 5), (40, 5), (50, 2), (48, 5), (10, 1)])
def test_fsal_hermite_polynomial_exactness_and_nfe_count(horizon: int, stride: int):
    # Analytical cubic trajectory: a(t) = t^3 - 0.5*t^2 + 0.2*t + 0.1
    # Derivative: da/dt = 3*t^2 - t + 0.2 (degree 2 polynomial -> RK4 + Cubic Hermite is EXACT!)
    dt_fine = 0.02
    total_time = horizon * dt_fine
    nfe = [0]

    def vf(a: torch.Tensor, tau_rel: float) -> torch.Tensor:
        nfe[0] += 1
        t = tau_rel * total_time
        return torch.full_like(a, 3.0 * t * t - t + 0.2)

    a0 = torch.full((2, 3), 0.1, dtype=torch.float32)
    pred, vels = integrate_ode_chunk(
        vf,
        a0,
        horizon=horizon,
        dt_fine=dt_fine,
        stride=stride,
        solver="rk4",
        return_velocities=True,
    )
    ts = torch.arange(1, horizon + 1, dtype=torch.float32) * dt_fine
    expected_pos = (ts**3 - 0.5 * ts**2 + 0.2 * ts + 0.1).view(1, horizon, 1).expand_as(pred)
    expected_vel = (3.0 * ts**2 - ts + 0.2).view(1, horizon, 1).expand_as(vels)

    torch.testing.assert_close(pred, expected_pos, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(vels, expected_vel, rtol=1e-5, atol=1e-5)

    num_coarse = (horizon + stride - 1) // stride
    # FSAL: 1 initial eval + 4 evals per coarse block (k2, k3, k4 + v_next) = 4*num_coarse + 1
    assert nfe[0] == 4 * num_coarse + 1


# ---------------------------------------------------------------------------
# 6. Precomputed FiLM + State Cache Exact Mathematical Equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("multi_embodiment", [False, True])
def test_precomputed_film_state_cache_exact_equivalence(multi_embodiment: bool):
    torch.manual_seed(21)
    vf = FiLMVectorField(
        action_dim=12,
        state_dim=10,
        z_dim=32,
        width=48,
        depth=3,
        v_max=10.0,
        multi_embodiment=multi_embodiment,
        num_embodiments=6,
    )
    # Give non-zero film weights so modulation is strongly exercised
    for blk in vf.blocks:
        nn.init.normal_(blk.film.weight, std=0.2)
        nn.init.normal_(blk.film.bias, std=0.1)

    B = 4
    z = torch.randn(B, 32)
    s = torch.randn(B, 10)
    s_mask = torch.ones(B, 10, dtype=torch.bool)
    s_mask[:, -2:] = False
    dof_mask = torch.ones(B, 12, dtype=torch.bool)
    dof_mask[:, -2:] = False
    emb_id = torch.tensor([0, 2, 4, 1], dtype=torch.long) if multi_embodiment else None
    a = torch.randn(B, 12)

    ctx = vf.precompute_context(z, s, s_mask, dof_mask, emb_id)
    v_cached = vf.eval_velocity(a, ctx)

    # Naive uncached reference computation
    s_clean = torch.where(s_mask, s, torch.zeros_like(s))
    a_clean = torch.where(dof_mask, a, torch.zeros_like(a))
    if multi_embodiment:
        u_s = vf.state_in(s_clean.unsqueeze(1), emb_id).squeeze(1)
        u_a = vf.action_in(a_clean.unsqueeze(1), emb_id).squeeze(1)
    else:
        u_s = vf.state_in(s_clean)
        u_a = vf.action_in(a_clean)
    cond = torch.nn.functional.silu(vf.cond_norm(z) + vf.state_to_cond(torch.nn.functional.silu(u_s)))
    h = torch.nn.functional.silu(u_a + u_s)
    for blk in vf.blocks:
        g, b = blk.film(cond).chunk(2, dim=-1)
        h = blk(h, g, b)
    h = vf.out_norm(h)
    v_raw = vf.vel_out(h.unsqueeze(1), emb_id).squeeze(1) if multi_embodiment else vf.vel_out(h)
    v_ref = torch.where(dof_mask, 10.0 * torch.tanh(v_raw / 10.0), torch.zeros_like(v_raw))

    torch.testing.assert_close(v_cached, v_ref, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. Zero-Subspace DoF Masking Invariance & NaN/Inf Immunity (36/38/78-D)
# ---------------------------------------------------------------------------


def test_zero_subspace_dof_mask_invariance_and_nan_immunity():
    torch.manual_seed(33)
    cfg = _make_config(
        action_dim=38,
        state_dim=16,
        action_horizon=15,
        num_layers=2,
        ode_overrides={"train_stride": 5, "use_init_action_head": True, "use_diversity_head": True},
    )
    head = get_action_model(cfg)
    head.train()

    B, H, D, S = 2, 15, 38, 16
    vl = torch.randn(B, 5, 32)
    actions_clean = torch.randn(B, H, D) * 0.3
    prev_clean = torch.randn(B, D) * 0.3
    state_clean = torch.randn(B, 1, S) * 0.3

    # SIMPLE 36-D valid, [36:38] padded invalid; state [14:16] padded invalid
    action_mask = torch.ones(B, H, D, dtype=torch.bool)
    action_mask[..., 36:38] = False
    prev_mask = torch.ones(B, D, dtype=torch.bool)
    prev_mask[..., 36:38] = False
    state_mask = torch.ones(B, 1, S, dtype=torch.bool)
    state_mask[..., 14:16] = False

    actions_nan = actions_clean.clone()
    actions_nan[..., 36:38] = float("nan")
    prev_nan = prev_clean.clone()
    prev_nan[..., 36:38] = float("inf")
    state_nan = state_clean.clone()
    state_nan[..., 14:16] = float("nan")

    # Run clean vs NaN-padded with identical RNG seed
    torch.manual_seed(101)
    loss_clean = head(
        vl, actions_clean, action_mask, state=state_clean, state_mask=state_mask,
        prev_actions=prev_clean, prev_action_mask=prev_mask,
    )
    loss_clean.backward()
    grads_clean = {n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None}

    head.zero_grad(set_to_none=True)
    torch.manual_seed(101)
    loss_nan = head(
        vl, actions_nan, action_mask, state=state_nan, state_mask=state_mask,
        prev_actions=prev_nan, prev_action_mask=prev_mask,
    )
    assert torch.isfinite(loss_nan)
    loss_nan.backward()

    torch.testing.assert_close(loss_nan, loss_clean, rtol=1e-6, atol=1e-6)
    for n, p in head.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"NaN/Inf leaked into grad of {n}"
            torch.testing.assert_close(p.grad, grads_clean[n], rtol=1e-6, atol=1e-6)

    # Zero-subspace invariance: inactive columns of action_in and rows of vel_out MUST get exact 0 grad!
    assert head.vector_field.action_in.weight.grad[:, 36:38].count_nonzero().item() == 0
    assert head.vector_field.vel_out.weight.grad[36:38, :].count_nonzero().item() == 0
    assert head.vector_field.vel_out.bias.grad[36:38].count_nonzero().item() == 0

    # Inference: padded dims stay strictly 0.0 across ALL solver steps!
    head.eval()
    pred = head.predict_action(
        vl, state_nan, state_mask=state_mask, action_dim_mask=prev_mask, prev_action=prev_nan
    )
    assert torch.isfinite(pred).all()
    assert pred[..., 36:38].count_nonzero().item() == 0


# ---------------------------------------------------------------------------
# 8. Padded Tail Decisions Zero TTT Update & Loss
# ---------------------------------------------------------------------------


def test_padded_tail_decisions_zero_ttt_update_and_loss():
    torch.manual_seed(44)
    cfg = _make_config(action_dim=8, state_dim=8, action_horizon=10, num_layers=2, ode_overrides={"perturb_prob": 0.0})
    head = get_action_model(cfg)
    head.train()

    B, K, H, D, S = 2, 4, 10, 8, 8
    vl_a = torch.randn(B, K, 4, 32)
    actions_a = torch.randn(B, K, H, D) * 0.2
    prev_a = torch.randn(B, K, D) * 0.2
    state_a = torch.randn(B, K, 1, S) * 0.2
    amask = torch.ones(B, K, H, D, dtype=torch.bool)
    seq_valid = torch.tensor([[True, True, True, True], [True, True, False, False]])

    vl_b = vl_a.clone()
    actions_b = actions_a.clone()
    prev_b = prev_a.clone()
    state_b = state_a.clone()
    # Mutate padded tail slots wildly
    vl_b[1, 2:] = torch.randn_like(vl_b[1, 2:]) * 50.0
    actions_b[1, 2:] = torch.randn_like(actions_b[1, 2:]) * 50.0
    prev_b[1, 2:] = torch.randn_like(prev_b[1, 2:]) * 50.0
    state_b[1, 2:] = torch.randn_like(state_b[1, 2:]) * 50.0

    loss_a = head.forward_sequence(vl_a, actions_a, amask, state=state_a, sequence_valid_mask=seq_valid, prev_actions=prev_a)
    loss_a.backward()
    grads_a = {n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None}

    head.zero_grad(set_to_none=True)
    loss_b = head.forward_sequence(vl_b, actions_b, amask, state=state_b, sequence_valid_mask=seq_valid, prev_actions=prev_b)
    loss_b.backward()

    torch.testing.assert_close(loss_a, loss_b, rtol=0, atol=0)
    for n, p in head.named_parameters():
        if p.grad is not None:
            torch.testing.assert_close(p.grad, grads_a[n], rtol=1e-6, atol=1e-6)

    # Also verify inference padded tail does not advance TTTState.step!
    head.eval()
    _, st1 = head.predict_action(vl_a[:, 0], state_a[:, 0], sequence_valid_mask=torch.tensor([True, True]), return_ttt_states=True)
    _, st2 = head.predict_action(vl_b[:, 2], state_b[:, 2], ttt_states=st1, sequence_valid_mask=torch.tensor([True, False]), return_ttt_states=True)
    for l1, l2 in zip(st1.ttt_states, st2.ttt_states):
        torch.testing.assert_close(l2.step, torch.tensor([2, 1]))
        for w_key in l1.fast_weights:
            torch.testing.assert_close(l2.fast_weights[w_key][1], l1.fast_weights[w_key][1], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 9. Contractive Perturbation Convergence & No Train Clamp
# ---------------------------------------------------------------------------


def test_contractive_perturbation_learns_attractor_and_no_train_clamp():
    torch.manual_seed(55)
    # 1) Verify boundary perturbation near a=1.0 is NOT clamped in training
    vf = FiLMVectorField(action_dim=4, state_dim=4, z_dim=16, width=64, depth=2, v_max=10.0)
    opt = torch.optim.AdamW(vf.parameters(), lr=3e-3)
    z_fixed = torch.zeros(16, 16)
    s_fixed = torch.zeros(16, 4)
    dof = torch.ones(16, 4, dtype=torch.bool)
    a_star = torch.tensor([0.95, -0.95, 0.2, -0.4]).view(1, 4)
    H, dt = 30, 0.02
    lam = float(np.log(2.0) / 0.10)
    taus = torch.arange(1, H + 1, dtype=torch.float32) * dt
    decay = torch.exp(-lam * taus).view(1, H, 1)

    for _ in range(120):
        opt.zero_grad()
        # Perturbations around a_star=0.95 push past +1.0 (unclamped in training!)
        delta = torch.randn(16, 4) * 0.15
        a_start = a_star + delta
        ctx = vf.precompute_context(z_fixed, s_fixed, None, dof)
        pred = integrate_ode_chunk(
            lambda a, tau: vf.eval_velocity(a, ctx, tau_rel=tau),
            a_start,
            horizon=H,
            dt_fine=dt,
            stride=5,
            solver="rk2",
            dof_mask=dof,
        )
        targets = a_star.unsqueeze(1) + decay * delta.unsqueeze(1)
        loss = (pred - targets).square().mean()
        loss.backward()
        opt.step()

    assert loss.item() < 1e-3

    # Test contraction from a +0.25 offset beyond the boundary (+1.20 for dim 0!)
    vf.eval()
    with torch.no_grad():
        test_offset = torch.tensor([[0.25, -0.25, 0.25, -0.25]])
        test_start = a_star + test_offset
        ctx_t = vf.precompute_context(z_fixed[:1], s_fixed[:1], None, dof[:1])
        rollout = integrate_ode_chunk(
            lambda a, tau: vf.eval_velocity(a, ctx_t, tau_rel=tau),
            test_start,
            horizon=H,
            dt_fine=dt,
            stride=1,
            solver="rk2",
            dof_mask=dof[:1],
        )
        init_err = (test_start - a_star).abs().max().item()
        end_err = (rollout[0, -1] - a_star[0]).abs().max().item()
        assert end_err < 0.05 < init_err


# ---------------------------------------------------------------------------
# 10. Reentrant Checkpointing, TBPTT & ODE Segment Checkpointing Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("freeze_dit", [False, True])
def test_checkpointing_and_tbptt_parity_and_zero2_single_hook(freeze_dit: bool):
    torch.manual_seed(66)
    cfg_eager = _make_config(
        action_dim=8,
        state_dim=8,
        action_horizon=15,
        num_layers=2,
        gradient_checkpointing=False,
        ttt_tbptt_chunk_size=2,
        ode_overrides={"perturb_prob": 0.0, "ode_checkpoint_segments": 0, "train_stride": 5},
    )
    eager = get_action_model(cfg_eager)
    if freeze_dit:
        for p in eager.model.parameters():
            p.requires_grad_(False)
        if eager.register_tokens is not None:
            eager.register_tokens.requires_grad_(False)
        if eager.state_encoder is not None:
            for p in eager.state_encoder.parameters():
                p.requires_grad_(False)

    ckpted = copy.deepcopy(eager)
    ckpted.model.gradient_checkpointing = True
    ckpted.ode_checkpoint_segments = 1

    B, K, H, D, S = 2, 4, 15, 8, 8
    vl_base = torch.randn(B, K, 4, 32)
    actions = torch.randn(B, K, H, D) * 0.2
    prev_actions = torch.randn(B, K, D) * 0.2
    state = torch.randn(B, K, 1, S) * 0.2
    # Supervise ONLY final decision k=3 so TBPTT boundary at k=2 zeroes vl.grad[:, :2]!
    amask = torch.zeros(B, K, H, D, dtype=torch.bool)
    amask[:, 3] = True

    records = []
    for model in (eager, ckpted):
        vl = vl_base.clone().requires_grad_(not freeze_dit)
        hook_counts = {n: 0 for n, p in model.named_parameters() if p.requires_grad}
        handles = []
        for n, p in model.named_parameters():
            if p.requires_grad:
                def _inc(g, name=n):
                    hook_counts[name] += 1
                handles.append(p.register_hook(_inc))
        loss = model.forward_sequence(vl, actions, amask, state=state, prev_actions=prev_actions)
        loss.backward()
        for h in handles:
            h.remove()
        # ZeRO-2 invariant: every parameter's backward hook fires at most once (and once for active params)!
        assert all(c <= 1 for c in hook_counts.values()), f"Multiple backward hooks: {hook_counts}"
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        records.append((loss.detach(), grads, None if vl.grad is None else vl.grad.clone()))
        if not freeze_dit:
            assert vl.grad[:, :2].count_nonzero().item() == 0
            assert vl.grad[:, 2:].abs().sum().item() > 0

    torch.testing.assert_close(records[0][0], records[1][0], rtol=1e-5, atol=1e-6)
    for n in records[0][1]:
        torch.testing.assert_close(records[0][1][n], records[1][1][n], rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 11. Detached InitActionHead & DiversityHead Strict Gradient Isolation
# ---------------------------------------------------------------------------


def test_detached_init_and_diversity_heads_zero_backbone_grad():
    torch.manual_seed(77)
    cfg = _make_config(
        action_dim=10,
        state_dim=8,
        action_horizon=15,
        num_layers=2,
        ode_overrides={
            "perturb_prob": 0.0,
            "use_init_action_head": True,
            "use_diversity_head": True,
            "init_action_loss_weight": 0.0,
            "diversity_loss_weight": 0.0,
        },
    )
    head_plain = get_action_model(cfg)
    head_both = copy.deepcopy(head_plain)
    head_both.init_action_loss_weight = 2.5
    head_both.diversity_loss_weight = 1.5

    B, K, H, D, S = 2, 2, 15, 10, 8
    vl = torch.randn(B, K, 4, 32)
    actions = torch.randn(B, K, H, D) * 0.3
    prev_actions = torch.randn(B, K, D) * 0.3
    state = torch.randn(B, K, 1, S) * 0.3
    amask = torch.ones(B, K, H, D, dtype=torch.bool)

    l_plain = head_plain.forward_sequence(vl, actions, amask, state=state, prev_actions=prev_actions)
    l_plain.backward()
    l_both = head_both.forward_sequence(vl, actions, amask, state=state, prev_actions=prev_actions)
    l_both.backward()

    for (n1, p1), (n2, p2) in zip(head_plain.named_parameters(), head_both.named_parameters()):
        assert n1 == n2
        if n1.startswith(("init_action_head.", "diversity_head.")):
            assert p2.grad is not None and p2.grad.abs().sum().item() > 0.0
        else:
            torch.testing.assert_close(p1.grad, p2.grad, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 12. Seamless Chunking C^0 Continuity & Execution Horizon / Jitter Indexing
# ---------------------------------------------------------------------------


def test_seamless_chunking_boundary_continuity_and_execution_horizon():
    torch.manual_seed(88)
    cfg = _make_config(
        action_dim=12,
        state_dim=8,
        action_horizon=50,
        num_layers=2,
        ode_overrides={
            "infer_execution_horizon": 30,
            "infer_solver": "rk2",
            "infer_stride": 1,
            "velocity_max": 5.0,
            "infer_action_clamp": [-1.0, 1.0],
        },
    )
    head = get_action_model(cfg)
    # Give vector field non-trivial dynamics so actions move noticeably across chunks
    with torch.no_grad():
        nn.init.normal_(head.vector_field.vel_out.weight, std=0.25)
    head.eval()

    B, S = 2, 8
    vl = torch.randn(B, 5, 32)
    st = torch.randn(B, 1, S)

    # Chunk 0
    chunk0, rstate0 = head.predict_action(
        vl, st, return_ttt_states=True, prev_action=torch.zeros(B, 12)
    )
    assert chunk0.shape == (B, 50, 12)
    torch.testing.assert_close(rstate0.last_commanded_action, chunk0[:, 29, :])

    # Chunk 1 (default execution_horizon=30 -> starts from chunk0[:, 29], NOT chunk0[:, 49]!)
    chunk1, rstate1 = head.predict_action(vl, st, ttt_states=rstate0, return_ttt_states=True)
    dt = 0.02
    max_single_step_delta = dt * 5.0 + 1e-5
    boundary_jump = (chunk1[:, 0, :] - chunk0[:, 29, :]).abs().max().item()
    assert boundary_jump <= max_single_step_delta
    assert rstate1.decision_count == 2
    assert int(rstate1.ttt_states[0].step) == 2

    # Chunk 2 with jitter prev_executed_steps=27 -> starts strictly from chunk1[:, 26]!
    chunk2, _ = head.predict_action(
        vl, st, ttt_states=rstate1, return_ttt_states=True, prev_executed_steps=27
    )
    jitter_jump = (chunk2[:, 0, :] - chunk1[:, 26, :]).abs().max().item()
    assert jitter_jump <= max_single_step_delta

    # Explicit committed_last_action override (async handoff)
    custom_handoff = torch.full((B, 12), 0.42)
    chunk3, _ = head.predict_action(
        vl, st, ttt_states=rstate1, return_ttt_states=True, committed_last_action=custom_handoff
    )
    async_jump = (chunk3[:, 0, :] - custom_handoff).abs().max().item()
    assert async_jump <= max_single_step_delta


# ---------------------------------------------------------------------------
# 13. Arbitrary Control Rate Sub-Stepping & Streaming Equivalence
# ---------------------------------------------------------------------------


def test_arbitrary_control_rate_and_streaming_equivalence():
    torch.manual_seed(99)
    cfg = _make_config(
        action_dim=8,
        state_dim=6,
        action_horizon=50,
        num_layers=2,
        ode_overrides={
            "train_hz": 50.0,
            "infer_solver": "rk2",
            "infer_stride": 1,
            "infer_substeps": 1,
            "infer_action_clamp": None,
        },
    )
    head = get_action_model(cfg)
    with torch.no_grad():
        nn.init.normal_(head.vector_field.vel_out.weight, std=0.05)
    head.eval()

    vl = torch.randn(2, 4, 32)
    st = torch.randn(2, 1, 6)
    a0 = torch.zeros(2, 8)

    # Arbitrary deploy_hz: 20 Hz (20 steps), 50 Hz (50 steps), 100 Hz (100 steps) over 1.0 s!
    a_20 = head.predict_action(vl, st, prev_action=a0, deploy_hz=20.0)
    a_50, v_50 = head.predict_action(vl, st, prev_action=a0, deploy_hz=50.0, return_velocities=True)
    a_50_sub2 = head.predict_action(vl, st, prev_action=a0, deploy_hz=50.0, infer_substeps=2)
    a_100 = head.predict_action(vl, st, prev_action=a0, deploy_hz=100.0)
    assert a_20.shape == (2, 20, 8)
    assert a_50.shape == (2, 50, 8) and v_50.shape == (2, 50, 8)
    assert a_100.shape == (2, 100, 8)

    # Exact sub-stepping identity: 50 Hz with infer_substeps=2 MUST equal every 2nd step of 100 Hz!
    torch.testing.assert_close(a_50_sub2, a_100[:, 1::2, :], rtol=1e-5, atol=1e-6)

    # Compare matching physical timestamps t = 0.2, 0.4, 0.6, 0.8, 1.0 s across 20/50/100 Hz
    idx_20 = [3, 7, 11, 15, 19]
    idx_50 = [9, 19, 29, 39, 49]
    idx_100 = [19, 39, 59, 79, 99]
    torch.testing.assert_close(a_50[:, idx_50], a_100[:, idx_100], rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(a_20[:, idx_20], a_100[:, idx_100], rtol=2e-3, atol=2e-3)

    # Streaming step_action loop MUST match batched predict_action bit-for-bit!
    ctx, _ = head.encode_decision(vl, st, prev_action=a0)
    stream_steps = []
    a_curr = ctx.a_start
    for step_i in range(50):
        a_curr = head.step_action(a_curr, ctx, dt=0.02, t_curr=step_i * 0.02)
        stream_steps.append(a_curr)
    torch.testing.assert_close(torch.stack(stream_steps, dim=1), a_50, rtol=1e-5, atol=1e-6)

    # predict_action_stream generator MUST also match batched predict_action!
    gen, _ = head.predict_action_stream(vl, st, prev_action=a0, deploy_hz=50.0)
    gen_steps = [a_s for _, a_s in gen]
    torch.testing.assert_close(torch.stack(gen_steps, dim=1), a_50, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 14. Episode Reset across 38-D, 36-D SIMPLE, and 78-D HUMANO (Hybrid Cold Start)
# ---------------------------------------------------------------------------


def test_episode_reset_38d_36d_and_humano_78d():
    torch.manual_seed(111)

    # Test per-key and global SinCos recovery accuracy
    raw_34 = torch.rand(2, 34) * 1.4 - 0.7
    # Build per_key_ttt_pretrain layout: widths (7, 7, 7, 7, 3, 1, 1, 1)
    widths = (7, 7, 7, 7, 3, 1, 1, 1)
    chunks = []
    off = 0
    for w in widths:
        sl = raw_34[:, off : off + w]
        chunks.append(torch.cat([torch.sin(sl), torch.cos(sl)], dim=-1))
        off += w
    sc_per_key = torch.cat(chunks, dim=-1)
    rec_per_key = recover_raw_state_from_sincos(sc_per_key, sincos_layout="per_key_ttt_pretrain")
    torch.testing.assert_close(rec_per_key, raw_34, rtol=1e-5, atol=1e-6)

    sc_global = torch.cat([torch.sin(raw_34), torch.cos(raw_34)], dim=-1)
    rec_global = recover_raw_state_from_sincos(sc_global, sincos_layout="global", raw_dim=34)
    torch.testing.assert_close(rec_global, raw_34, rtol=1e-5, atol=1e-6)

    # 38-D g1_dex3_head analytical reset
    lo38 = np.full(38, -2.0, dtype=np.float32)
    hi38 = np.full(38, 2.0, dtype=np.float32)
    stats38 = {"g1": {"action": {"min": lo38, "max": hi38}}}
    a38, km38 = infer_initial_action_from_state(
        action_dim=38,
        embodiment_layout="g1_dex3_head",
        sincos_state=sc_per_key,
        sincos_layout="per_key_ttt_pretrain",
        norm_stats=stats38,
    )
    assert km38.all()
    # Unnormalize back and verify zero torso_vx/vy/vyaw and target_yaw == yaw (idx 30)!
    unnorm38 = 0.5 * (a38 + 1.0) * 4.0 - 2.0
    torch.testing.assert_close(unnorm38[:, :32], raw_34[:, :32], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(unnorm38[:, 32:35], torch.zeros(2, 3), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(unnorm38[:, 35], raw_34[:, 30], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(unnorm38[:, 36:38], raw_34[:, 32:34], rtol=1e-5, atol=1e-5)

    # 36-D g1_psi_simple padded to 38-D
    a36, km36 = infer_initial_action_from_state(
        action_dim=38,
        embodiment_layout="g1_psi_simple",
        raw_state=raw_34[:, :32],
        norm_stats=stats38,
    )
    assert km36[:, :36].all() and not km36[:, 36:38].any()
    assert a36[:, 36:38].count_nonzero().item() == 0

    # 78-D HUMANO: hybrid analytical Dex3 [64:78] + detached InitActionHead SONIC [0:64]
    cfg_h = _make_config(
        action_dim=78,
        state_dim=43,
        action_horizon=10,
        num_layers=2,
        ode_overrides={
            "embodiment_layout": "humano_sonic78",
            "hand_joint_slice": [64, 78],
            "reset_mode": "hybrid_analytical",
            "use_init_action_head": True,
        },
    )
    head_h = get_action_model(cfg_h)
    head_h.eval()
    lo78 = np.full(78, -1.0, dtype=np.float32)
    hi78 = np.full(78, 1.0, dtype=np.float32)
    stats78 = {"humano": {"action": {"min": lo78, "max": hi78}}}

    raw_humano_state = torch.rand(2, 43) * 1.6 - 0.8  # last 14 dims are Dex3 hands within [-1, 1]
    z_h = torch.randn(2, 64)
    dof_78 = torch.ones(2, 78, dtype=torch.bool)
    a_init_h = head_h.reset_initial_action(
        z_k=z_h,
        state=raw_humano_state,
        state_mask=None,
        dof_mask=dof_78,
        raw_state=raw_humano_state,
        norm_stats=stats78,
    )
    expected_init_pred = head_h.init_action_head(z_h, raw_humano_state, None, dof_78)
    # [0:64] comes strictly from InitActionHead; [64:78] comes strictly from measured Dex3 hands!
    torch.testing.assert_close(a_init_h[:, :64], expected_init_pred[:, :64], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(a_init_h[:, 64:78], raw_humano_state[:, -14:], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 15. FM -> ODE Checkpoint Migration & Depth-Sorted build_param_lr_groups
# ---------------------------------------------------------------------------


def test_fm_to_ode_checkpoint_migration_and_lr_groups(tmp_path: Path):
    torch.manual_seed(123)

    class _DummyFramework(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.backbone_interface = nn.Linear(4, 4)
            self.action_model = get_action_model(cfg)

    cfg_fm = _make_config(action_head_type="flow_matching", num_layers=4, num_register_tokens=4)
    cfg_ode = _make_config(action_head_type="ode", num_layers=4, num_register_tokens=4)
    fm_model = _DummyFramework(cfg_fm)
    ode_model = _DummyFramework(cfg_ode)

    ckpt_path = tmp_path / "stage1_fm_qknorm.pt"
    torch.save(fm_model.state_dict(), ckpt_path)

    # Strict FM -> ODE migration must transfer 100% of shared backbone, DiT+TTT, register_tokens, state_encoder!
    TrainerUtils.load_pretrained_backbones(
        ode_model, str(ckpt_path), checkpoint_load_mode="fm_to_ode_migration"
    )
    fm_sd = fm_model.state_dict()
    ode_sd = ode_model.state_dict()
    for key, val in fm_sd.items():
        if key.startswith(("backbone_interface.", "action_model.model.", "action_model.state_encoder.")) or key == "action_model.register_tokens":
            assert key in ode_sd, f"Shared key missing from ODE model: {key}"
            torch.testing.assert_close(ode_sd[key], val, rtol=0, atol=0)

    # Single-emb MLP state_encoder -> multi-emb CategorySpecificMLP warm-start!
    cfg_ode_multi = _make_config(
        action_head_type="ode", num_layers=4, num_register_tokens=4, multi_embodiment=True
    )
    ode_multi = _DummyFramework(cfg_ode_multi)
    TrainerUtils.load_pretrained_backbones(
        ode_multi, str(ckpt_path), checkpoint_load_mode="fm_to_ode_migration"
    )
    torch.testing.assert_close(
        ode_multi.action_model.state_encoder.layer1.W[0],
        fm_model.action_model.state_encoder.layer1.weight.transpose(0, 1),
        rtol=0,
        atol=0,
    )

    # Corrupted/missing TTTLayer key MUST raise loudly!
    bad_sd = {k: v for k, v in fm_sd.items() if ".ttt.gate" not in k}
    bad_path = tmp_path / "corrupt_fm.pt"
    torch.save(bad_sd, bad_path)
    with pytest.raises(RuntimeError, match="FM->ODE checkpoint migration verification failed"):
        TrainerUtils.load_pretrained_backbones(
            _DummyFramework(cfg_ode), str(bad_path), checkpoint_load_mode="fm_to_ode_migration"
        )

    # Partial reload_modules supporting nn.Parameter (action_model.register_tokens)
    fresh_ode = _DummyFramework(cfg_ode)
    TrainerUtils.load_pretrained_backbones(
        fresh_ode, str(ckpt_path), reload_modules="action_model.register_tokens"
    )
    torch.testing.assert_close(
        fresh_ode.action_model.register_tokens, fm_model.action_model.register_tokens, rtol=0, atol=0
    )

    # Test build_param_lr_groups: parent listed BEFORE child + nn.Parameter target -> NO duplicate params!
    lr_cfg = OmegaConf.create(
        {
            "trainer": {
                "freeze_modules": "backbone_interface",
                "learning_rate": {
                    "base": 1.0e-5,
                    "action_model": 2.0e-5,  # intentionally BEFORE child paths!
                    "action_model.vector_field": 1.0e-4,
                    "action_model.cond_readout": 1.0e-4,
                    "action_model.register_tokens": 5.0e-5,
                },
            }
        }
    )
    groups = build_param_lr_groups(ode_model, lr_cfg)
    # Constructing AdamW immediately raises ValueError if any parameter appears in >1 group!
    opt = torch.optim.AdamW(groups)
    assert len(opt.param_groups) == 4
    by_name = {g["name"]: g for g in groups}
    assert by_name["action_model.vector_field"]["lr"] == 1.0e-4
    assert by_name["action_model.register_tokens"]["lr"] == 5.0e-5
    assert by_name["action_model"]["lr"] == 2.0e-5
    assert ode_model.action_model.register_tokens in by_name["action_model.register_tokens"]["params"]


# ---------------------------------------------------------------------------
# 16. Dataloader prev_action Contract & Padded Tail Zeroing
# ---------------------------------------------------------------------------


def test_prev_action_dataloader_boundary_and_tail_zeroing():
    import pandas as pd
    from DiT4DiT.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset

    # Create a minimal mock LeRobotSingleDataset instance to exercise _attach_prev_action_if_enabled directly
    ds = object.__new__(LeRobotSingleDataset)
    ds.data_cfg = {"include_prev_action": True, "sequence_length": 4}
    ds._modality_keys = {"action": ["action.arm", "action.head"]}
    ds._trajectory_lengths = np.array([10], dtype=np.int64)
    ds.get_trajectory_index = lambda tid: 0
    ds._native_action_mask = np.array([True, True, True, False], dtype=bool)
    ds._lerobot_modality_meta = SimpleNamespace(
        action={
            "arm": SimpleNamespace(original_key="action", start=0, end=2),
            "head": SimpleNamespace(original_key="action", start=2, end=4),
        }
    )
    # 10 rows of non-zero actions so frame 0 != 0.0
    rows = [np.array([10.0 + t, 20.0 + t, 30.0 + t, 40.0 + t], dtype=np.float32) for t in range(10)]
    ds.curr_traj_data = pd.DataFrame({"action": rows})

    # Case A: base_index = 0 (episode start -> front-clamped to row 0, NOT 0.0!)
    data0 = {
        "action.arm": np.stack([r[:2] for r in rows[:4]], axis=0),
        "action.head": np.stack([r[2:4] for r in rows[:4]], axis=0),
    }
    ds._attach_prev_action_if_enabled(data0, trajectory_id=0, base_index=0)
    assert data0["_has_prepended_prev_action"] is True
    assert data0["_is_episode_start"] is True
    assert data0["_has_prev_action"] is False
    assert data0["action.arm"].shape == (5, 2)
    np.testing.assert_allclose(data0["action.arm"][0], np.array([10.0, 20.0], dtype=np.float32))
    np.testing.assert_array_equal(data0["_prev_action_mask"], np.array([True, True, True, False]))

    # Case B: base_index = 5 -> exact row 4!
    data5 = {
        "action.arm": np.stack([r[:2] for r in rows[5:9]], axis=0),
        "action.head": np.stack([r[2:4] for r in rows[5:9]], axis=0),
    }
    ds._attach_prev_action_if_enabled(data5, trajectory_id=0, base_index=5)
    assert data5["_is_episode_start"] is False
    assert data5["_has_prev_action"] is True
    np.testing.assert_allclose(data5["action.arm"][0], np.array([14.0, 24.0], dtype=np.float32))

    # Case C: out-of-bounds padded tail anchor base_index = 12 -> mask all False, clamped safely!
    data12 = {
        "action.arm": np.zeros((4, 2), dtype=np.float32),
        "action.head": np.zeros((4, 2), dtype=np.float32),
    }
    ds._attach_prev_action_if_enabled(data12, trajectory_id=0, base_index=12)
    assert data12["_has_prev_action"] is False
    assert data12["_is_episode_start"] is False
    assert not data12["_prev_action_mask"].any()


# ---------------------------------------------------------------------------
# 17. Policy Servers (ZMQ & Websocket) Carry ODERolloutState Atomically
# ---------------------------------------------------------------------------


def test_policy_servers_carry_ode_rollout_state_retry_and_reset(monkeypatch):
    if importlib.util.find_spec("zmq") is None:
        monkeypatch.setitem(sys.modules, "zmq", types.ModuleType("zmq"))
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    from deployment.model_server.tools.zmq_policy_server import ZmqPolicyServer

    torch.manual_seed(141)
    cfg = _make_config(action_dim=8, state_dim=6, action_horizon=10, num_layers=2)
    head = get_action_model(cfg)
    head.eval()

    class _MockPolicy:
        def __init__(self, action_head):
            self.head = action_head
            self.calls = 0

        def predict_action(self, examples, ttt_states=None, return_ttt_states=False, **kwargs):
            self.calls += 1
            b = len(examples)
            vl = torch.zeros(b, 4, 32)
            st = torch.zeros(b, 1, 6)
            pred, next_state = self.head.predict_action(
                vl, st, ttt_states=ttt_states, return_ttt_states=True, **kwargs
            )
            out = {"normalized_actions": pred.cpu().numpy()}
            return (out, next_state) if return_ttt_states else out

    # Test ZmqPolicyServer session handling without binding a network socket
    zmq_policy = _MockPolicy(head)
    zmq_srv = object.__new__(ZmqPolicyServer)
    zmq_srv._policy = zmq_policy
    zmq_srv._rollout_sessions = {}
    zmq_srv._max_cached_decisions = 16

    req1 = {
        "session_id": "robot_0",
        "episode_id": "ep_0",
        "decision_id": "d_0",
        "examples": [{"lang": "test"}],
    }
    res1 = zmq_srv._handle_inference(req1)
    assert res1["ok"] is True
    assert isinstance(zmq_srv._rollout_sessions["robot_0"].ttt_states, ODERolloutState)
    assert zmq_srv._rollout_sessions["robot_0"].ttt_states.decision_count == 1
    assert zmq_policy.calls == 1

    # Duplicate decision_id retry must NOT re-run policy or advance ODERolloutState!
    res1_retry = zmq_srv._handle_inference(req1)
    assert res1_retry["ok"] is True
    assert zmq_policy.calls == 1
    assert zmq_srv._rollout_sessions["robot_0"].ttt_states.decision_count == 1

    # Second decision advances ODERolloutState seamlessly
    req2 = {
        "session_id": "robot_0",
        "episode_id": "ep_0",
        "decision_id": "d_1",
        "examples": [{"lang": "test"}],
        "prev_executed_steps": 6,
    }
    res2 = zmq_srv._handle_inference(req2)
    assert res2["ok"] is True
    assert zmq_srv._rollout_sessions["robot_0"].ttt_states.decision_count == 2

    # Episode change resets ODERolloutState back to decision_count=1
    req3 = {
        "session_id": "robot_0",
        "episode_id": "ep_1",
        "decision_id": "d_0",
        "examples": [{"lang": "test"}],
    }
    res3 = zmq_srv._handle_inference(req3)
    assert res3["ok"] is True
    assert zmq_srv._rollout_sessions["robot_0"].ttt_states.decision_count == 1

    # Test WebsocketPolicyServer routing identically
    ws_policy = _MockPolicy(head)
    ws_srv = object.__new__(WebsocketPolicyServer)
    ws_srv._policy = ws_policy
    ws_srv._rollout_sessions = {}
    ws_srv._max_cached_decisions = 16
    ws_res1 = ws_srv._route_message(
        {
            "type": "infer",
            "session_id": "ws_0",
            "episode_id": "ep_0",
            "decision_id": "0",
            "examples": [{"lang": "test"}],
        }
    )
    assert ws_res1["ok"] is True
    assert ws_srv._rollout_sessions["ws_0"].ttt_states.decision_count == 1
    ws_srv._route_message({"type": "reset", "session_id": "ws_0", "episode_id": "ep_1"})
    assert ws_srv._rollout_sessions["ws_0"].ttt_states is None


# ---------------------------------------------------------------------------
# 18. AccessTrackedConfig Persistence & Real gpu4 YAML Config Validation
# ---------------------------------------------------------------------------


def test_access_tracked_config_and_gpu4_yamls_valid(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    yaml_paths = [
        repo_root / "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_ode_k64_qknorm_gpu4.yaml",
        repo_root / "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_ode_full_gpu4.yaml",
    ]
    for yp in yaml_paths:
        assert yp.is_file(), f"Missing ODE YAML config: {yp}"
        cfg = OmegaConf.load(yp)
        assert cfg.framework.action_model.action_head_type == "ode"
        assert cfg.datasets.vla_data.include_prev_action is True
        assert cfg.trainer.repeated_diffusion_steps == 1
        assert cfg.framework.action_model.ode_cfg.infer_stride == 5
        assert cfg.framework.action_model.ode_cfg.compile_ode_solver is True
        assert cfg.framework.action_model.ode_cfg.compile_dit_infer is True
        assert cfg.framework.action_model.diffusion_model_cfg.compile_dit_step is True

    # Verify AccessTrackedConfig captures action_head_type and ode_cfg keys on build!
    tracked = wrap_config(
        _make_config(
            action_head_type="ode",
            num_layers=2,
            ode_overrides={"compile_ode_solver": True, "compile_dit_infer": True},
        )
    )
    _ = get_action_model(tracked)
    saved = tmp_path / "accessed_config.yaml"
    tracked.save_accessed_config(saved, use_original_values=False)
    reloaded = OmegaConf.load(saved)
    assert reloaded.framework.action_model.action_head_type == "ode"
    assert reloaded.framework.action_model.ode_cfg.train_solver == "rk2"
    assert reloaded.framework.action_model.ode_cfg.train_stride == 5
    assert reloaded.framework.action_model.ode_cfg.dense_output_mode == "hermite"
    assert reloaded.framework.action_model.ode_cfg.perturb_half_life_sec == 0.10
    assert reloaded.framework.action_model.ode_cfg.compile_ode_solver is True
    assert reloaded.framework.action_model.ode_cfg.compile_dit_infer is True


# ---------------------------------------------------------------------------
# 19. Real CUDA GPU Forward/Backward & BF16 Autocast Convergence Smoke Test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU smoke test")
def test_gpu_cuda_k8_h50_bf16_autocast_convergence_smoke():
    torch.manual_seed(2026)
    device = torch.device("cuda")
    cfg = _make_config(
        action_dim=38,
        state_dim=68,
        action_horizon=50,
        num_layers=4,
        num_register_tokens=16,
        gradient_checkpointing=True,
        ode_overrides={
            "train_stride": 5,
            "train_solver": "rk2",
            "dense_output_mode": "hermite",
            "perturb_prob": 0.5,
            "perturb_sigma": 0.04,
            "use_init_action_head": True,
            "use_diversity_head": False,
        },
    )
    head = get_action_model(cfg).to(device)
    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)

    B, K, H, D, S = 2, 8, 50, 38, 68
    vl = torch.randn(B, K, 16, 32, device=device)
    state = torch.randn(B, K, 1, S, device=device)
    # Smooth 50 Hz non-self-intersecting trajectory in [-0.6, 0.6] (representable by autonomous ODE)
    t_grid = torch.linspace(0.0, 1.0, H + 1, device=device)
    phases = torch.linspace(0.0, 1.5, D, device=device)
    traj = 0.5 * torch.sin(0.5 * np.pi * t_grid[:, None] + phases[None, :])  # (51, D)
    prev_actions = traj[0].view(1, 1, D).expand(B, K, D).contiguous()
    actions = traj[1:].view(1, 1, H, D).expand(B, K, H, D).contiguous()
    action_mask = torch.ones(B, K, H, D, dtype=torch.bool, device=device)
    action_mask[..., 36:38] = False  # SIMPLE 36-D mask test on GPU!
    prev_mask = torch.ones(B, K, D, dtype=torch.bool, device=device)
    prev_mask[..., 36:38] = False

    losses = []
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, diag = head.forward_sequence(
                vl_embs=vl,
                actions=actions,
                action_mask=action_mask,
                state=state,
                prev_actions=prev_actions,
                prev_action_mask=prev_mask,
                return_diagnostics=True,
            )
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        losses.append(float(diag["ode_path_loss"].item()))

    assert losses[-1] < 0.25 * losses[0], f"ODE GPU smoke loss did not converge: {losses}"


# ---------------------------------------------------------------------------
# 20. End-to-End DiT4DiT Framework Wiring Test (K=1, K=3 Sequence, Predict)
# ---------------------------------------------------------------------------


def test_dit4dit_framework_ode_wiring_end_to_end():
    from DiT4DiT.model.framework.DiT4DiT import DiT4DiT

    torch.manual_seed(303)
    cfg = _make_config(
        action_head_type="ode",
        action_dim=12,
        state_dim=10,
        action_horizon=15,
        num_layers=2,
        num_register_tokens=4,
    )
    cfg.trainer = OmegaConf.create({"repeated_diffusion_steps": 4})
    cfg.datasets = OmegaConf.create({"vla_data": {"image_size": [32, 32]}})

    class _StubBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 32)

        def build_cosmos_inputs(self, images, instructions, **kwargs):
            return {"num_items": len(instructions)}

        def forward(self, num_items, **kwargs):
            x = torch.randn(num_items, 5, 4)
            return SimpleNamespace(hidden_states=[self.proj(x)], future_video_loss=None)

    model = object.__new__(DiT4DiT)
    nn.Module.__init__(model)
    model.config = cfg
    model.video_fm_only = False
    model.sequence_tbptt_chunk_size = None
    model.compute_future_video_loss = False
    model.backbone_interface = _StubBackbone()
    model.action_model = get_action_model(cfg)
    model.future_action_window_size = 14
    model.past_action_window_size = 0
    model.chunk_len = 15

    # Single-decision batch (K=1): verifies repeated_diffusion_steps=4 is NOT repeated for ODE!
    def _mk_ex(ep_start: bool):
        return {
            "image": [np.zeros((3, 32, 32), dtype=np.uint8)],
            "lang": "reach cup",
            "action": np.random.randn(15, 12).astype(np.float32) * 0.2,
            "action_mask": np.ones((15, 12), dtype=bool),
            "state": np.random.randn(1, 10).astype(np.float32) * 0.2,
            "state_mask": np.ones((1, 10), dtype=bool),
            "prev_action": np.random.randn(12).astype(np.float32) * 0.2,
            "prev_action_mask": np.ones((12,), dtype=bool),
            "is_episode_start": ep_start,
            "sequence_valid": True,
            "action_time_mask": np.ones((15,), dtype=bool),
        }

    out1 = model.forward([_mk_ex(True), _mk_ex(False)])
    assert torch.isfinite(out1["action_loss"])
    assert "ode_path_loss" in out1 and "ode_vel_rms" in out1

    # Sequence batch (B=2, K=3)
    seq_batch = {
        "flat_examples": [_mk_ex(k == 0) for _ in range(2) for k in range(3)],
        "batch_size": 2,
        "sequence_length": 3,
        "anchor_indices": torch.tensor([[0, 10, 20], [0, 10, 20]], dtype=torch.long),
    }
    out_seq = model.forward(seq_batch)
    assert torch.isfinite(out_seq["action_loss"])
    out_seq["action_loss"].backward()

    # Inference predict_action with return_ttt_states + return_velocities + seamless chaining
    model.eval()
    res0, st0 = model.predict_action(
        examples=[_mk_ex(True)], return_ttt_states=True, return_velocities=True, deploy_hz=50.0
    )
    assert res0["normalized_actions"].shape == (1, 15, 12)
    assert res0["action_velocities"].shape == (1, 15, 12)
    assert isinstance(st0, ODERolloutState) and st0.decision_count == 1

    res1, st1 = model.predict_action(
        examples=[{k: v for k, v in _mk_ex(False).items() if k != "prev_action"}],
        ttt_states=st0,
        return_ttt_states=True,
        prev_executed_steps=10,
    )
    assert res1["normalized_actions"].shape == (1, 15, 12)
    assert st1.decision_count == 2


# ---------------------------------------------------------------------------
# 21. Real Stage-1 Checkpoint ActionModel Key Migration Audit (Read-Only)
# ---------------------------------------------------------------------------


def test_real_stage1_checkpoint_action_model_migration_if_present(tmp_path: Path):
    real_ckpt = Path(
        "/mnt/nvme2/ruiyangz/motionwam/MotionTTT/MotionWAM/"
        "ckpts_g1_dex3_head_ttt/motionttt_stage1_k8_padhalf_ditb_20261110_110042/"
        "final_model/pytorch_model.pt"
    )
    if not real_ckpt.is_file():
        pytest.skip("Real Stage-1 checkpoint not mounted at expected read-only path")

    # Extract only action_model.* tensors to keep test fast and low-RAM (read-only!)
    full_sd = torch.load(real_ckpt, map_location="cpu", mmap=True, weights_only=False)
    action_only_sd = {k: v for k, v in full_sd.items() if k.startswith("action_model.")}
    del full_sd
    tmp_ckpt = tmp_path / "real_stage1_action_only.pt"
    torch.save(action_only_sd, tmp_ckpt)

    repo_root = Path(__file__).resolve().parent.parent
    ode_cfg = OmegaConf.load(
        repo_root / "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_ode_k64_qknorm_gpu4.yaml"
    )

    class _ActionOnlyWrapper(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.action_model = get_action_model(cfg)

    wrapper = _ActionOnlyWrapper(ode_cfg)
    TrainerUtils.load_pretrained_backbones(
        wrapper, str(tmp_ckpt), checkpoint_load_mode="fm_to_ode_migration"
    )
    loaded_sd = wrapper.state_dict()
    retired_prefixes = (
        "action_model.action_encoder.",
        "action_model.action_decoder.",
        "action_model.position_embedding.",
        "action_model.future_tokens.",
    )
    shared_checked = 0
    retired_checked = 0
    for k, v in action_only_sd.items():
        if k.startswith(retired_prefixes):
            assert k not in loaded_sd, f"Retired FM key unexpectedly present in ODE head: {k}"
            retired_checked += 1
        else:
            assert k in loaded_sd, f"Shared key missing from ODE head: {k}"
            torch.testing.assert_close(loaded_sd[k], v.to(loaded_sd[k].dtype), rtol=0, atol=0)
            shared_checked += 1
    assert retired_checked == 11, f"Expected 11 retired FM keys, got {retired_checked}"
    assert shared_checked == 309, f"Expected all 309 shared ActionDiT+8xTTT+register+state keys, got {shared_checked}"
    assert retired_checked + shared_checked == len(action_only_sd)


# ---------------------------------------------------------------------------
# 22. Stage-3 Audit Regression Tests (Bugs 1-6)
# ---------------------------------------------------------------------------


def test_eval_action_model_ode_boundary_jump_ratio_exact_linear_trajectory():
    """Bug 1 regression: NumPy fancy indexing must not transpose (H, D_valid) to (D_valid, H)."""
    from DiT4DiT.training.train import VLATrainer

    B, K, H, D = 2, 3, 50, 38
    stride = 30
    dm = np.zeros((D,), dtype=bool)
    dm[:36] = True

    # Continuous linear trajectory: 0.01/step with distinct joint offsets 0.5*d.
    # True boundary jump == inside step == 0.01 * sqrt(36) == 0.06 -> ratio == 1.0 exactly.
    offsets = np.arange(D, dtype=np.float64)[None, :] * 0.5
    chunks = np.zeros((B, K, H, D), dtype=np.float64)
    for b in range(B):
        for k in range(K):
            t_grid = (np.arange(H, dtype=np.float64) + k * stride)[:, None] * 0.01
            chunks[b, k] = t_grid + offsets + b * 0.25

    class _DummyActionModel:
        is_ode_head = True

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.action_model = _DummyActionModel()
            self._call_idx = 0

        def predict_action(self, examples, ttt_states=None, return_ttt_states=False, **kwargs):
            k = self._call_idx
            self._call_idx += 1
            out = {"normalized_actions": chunks[:, k].astype(np.float32)}
            return (out, f"state_{k}") if return_ttt_states else out

    class _DummyAccelerator:
        device = torch.device("cpu")

        def unwrap_model(self, m):
            return m

        def reduce(self, t, reduction="sum"):
            return t

    trainer = object.__new__(VLATrainer)
    trainer.model = _DummyModel()
    trainer.accelerator = _DummyAccelerator()

    flat_examples = []
    for b in range(B):
        for k in range(K):
            am = np.zeros((H, D), dtype=bool)
            am[:, :36] = True
            flat_examples.append(
                {
                    "action": chunks[b, k].astype(np.float32),
                    "action_mask": am,
                    "sequence_valid": True,
                }
            )

    batch = {
        "flat_examples": flat_examples,
        "batch_size": B,
        "sequence_length": K,
        "anchor_indices": np.array([[0, 30, 60], [0, 30, 60]], dtype=np.int64),
    }
    trainer._get_next_batch = lambda: batch
    metrics = trainer.eval_action_model({})
    assert "ode_boundary_jump_ratio" in metrics
    assert abs(metrics["ode_boundary_jump_ratio"] - 1.0) < 1e-4, (
        f"Expected ode_boundary_jump_ratio == 1.0, got {metrics['ode_boundary_jump_ratio']}"
    )


@pytest.mark.parametrize("multi_embodiment", [False, True])
def test_deepspeed_bf16_params_full_ode_head_diversity_and_no_ulp_stall(multi_embodiment: bool):
    """Bug 2 regression: bf16 params (DeepSpeed bf16 / --use_bf16) must not crash DiversityHead
    or quantize ODE state a to bf16 before action_in."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17)
    cfg = _make_config(
        action_dim=12,
        state_dim=10,
        action_horizon=15,
        num_layers=2,
        num_register_tokens=4,
        multi_embodiment=multi_embodiment,
        ode_overrides={
            "train_stride": 5,
            "use_init_action_head": True,
            "use_diversity_head": True,
            "use_chunk_phase": True,
            "perturb_prob": 0.5,
        },
    )
    head = ODEActionHead(cfg).to(device=device, dtype=torch.bfloat16)

    B, K, L, C, H, D, S = 2, 3, 6, 32, 15, 12, 10
    vl = torch.randn(B, K, L, C, device=device, dtype=torch.bfloat16)
    st = torch.randn(B, K, 1, S, device=device, dtype=torch.bfloat16) * 0.3
    act = torch.randn(B, K, H, D, device=device, dtype=torch.bfloat16) * 0.4
    am = torch.ones(B, K, H, D, device=device, dtype=torch.bool)
    am[..., 10:] = False
    pa = torch.randn(B, K, D, device=device, dtype=torch.bfloat16) * 0.4
    eid = torch.zeros(B, K, device=device, dtype=torch.long) if multi_embodiment else None

    loss = head.forward_sequence(
        vl, act, am, state=st, prev_actions=pa, embodiment_id=eid
    )
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in head.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert p.grad.dtype == torch.bfloat16, f"Grad dtype mismatch on {name}: {p.grad.dtype}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    # Verify FiLMVectorField retains true FP32 input sensitivity near |a|=1.0 even with bf16 weights!
    head.eval()
    with torch.no_grad():
        dof = torch.ones(1, D, device=device, dtype=torch.bool)
        z = torch.randn(1, 64, device=device, dtype=torch.bfloat16)
        s1 = torch.randn(1, S, device=device, dtype=torch.bfloat16)
        e1 = torch.zeros(1, device=device, dtype=torch.long) if multi_embodiment else None
        ctx = head.vector_field.precompute_context(z, s1, None, dof, embodiment_id=e1)
        a_lo = torch.full((1, D), 1.000, device=device, dtype=torch.float32)
        a_hi = torch.full((1, D), 1.003, device=device, dtype=torch.float32)
        v_lo = head.vector_field.eval_velocity(a_lo, ctx)
        v_hi = head.vector_field.eval_velocity(a_hi, ctx)
        # In bf16, float32(1.003) rounds to 1.000 exactly (ULP=0.0078125), giving 0 diff;
        # true FP32 evaluation must produce strictly non-zero velocity difference!
        assert (v_hi - v_lo).abs().max().item() > 1e-6, (
            "BF16 ULP blindness detected in FiLMVectorField with bf16 weights"
        )

        out = head.predict_action(
            vl[:, 0], state=st[:, 0], prev_action=pa[:, 0], embodiment_id=(eid[:, 0] if eid is not None else None)
        )
        assert out.shape == (B, H, D) and torch.isfinite(out).all()


def test_dit4dit_predict_action_derives_action_dim_mask_and_preserves_on_padded_row():
    """Bug 3 regression: DiT4DiT.predict_action derives action_dim_mask from prev_action_mask /
    action_mask (preventing padded-channel drift) and ODERolloutState preserves action_dim_mask
    across sequence_valid_mask=False padded rows."""
    from DiT4DiT.model.framework.DiT4DiT import DiT4DiT

    torch.manual_seed(7)
    cfg = _make_config(
        action_dim=12,
        state_dim=10,
        action_horizon=15,
        num_layers=2,
        num_register_tokens=4,
        ode_overrides={"infer_stride": 1},
    )
    cfg.datasets = OmegaConf.create({"vla_data": {"include_state": True}})

    class _DetStubBackbone(nn.Module):
        def build_cosmos_inputs(self, images, instructions, **kwargs):
            return {"num_items": len(instructions)}

        def forward(self, num_items, **kwargs):
            h = torch.linspace(-0.5, 0.5, 5 * 32).view(1, 5, 32).expand(num_items, -1, -1).clone()
            return SimpleNamespace(hidden_states=[h], future_video_loss=None)

    model = object.__new__(DiT4DiT)
    nn.Module.__init__(model)
    model.config = cfg
    model.video_fm_only = False
    model.sequence_tbptt_chunk_size = None
    model.compute_future_video_loss = False
    model.backbone_interface = _DetStubBackbone()
    model.action_model = get_action_model(cfg)
    model.future_action_window_size = 14
    model.past_action_window_size = 0
    model.chunk_len = 15
    with torch.no_grad():
        model.action_model.vector_field.vel_out.weight.normal_(0.0, 0.3)
    model.eval()

    am_10 = np.zeros((15, 12), dtype=bool)
    am_10[:, :10] = True
    prev_10 = np.zeros((12,), dtype=np.float32)
    prev_10[:10] = 0.25
    st_arr = np.full((1, 10), 0.1, dtype=np.float32)

    ex_with_action_mask = {
        "image": [np.zeros((3, 16, 16), dtype=np.uint8)],
        "lang": "reach",
        "action_mask": am_10,
        "prev_action": prev_10,
        "state": st_arr,
        "sequence_valid": True,
    }
    res_auto, st_auto = model.predict_action(examples=[ex_with_action_mask], return_ttt_states=True)
    res_explicit, _ = model.predict_action(
        examples=[ex_with_action_mask],
        action_dim_mask=am_10[0:1],
        return_ttt_states=True,
    )
    # Padded channels [10:12] must be strictly 0 and valid channels must match explicit mask identically.
    assert np.all(res_auto["normalized_actions"][:, :, 10:] == 0.0)
    np.testing.assert_allclose(
        res_auto["normalized_actions"], res_explicit["normalized_actions"], rtol=0, atol=1e-6
    )

    # Padded sequence_valid=False step must preserve st_auto.action_dim_mask (10/12 True), not wipe to all-False!
    ex_padded = {
        "image": [np.zeros((3, 16, 16), dtype=np.uint8)],
        "lang": "reach",
        "action_mask": np.zeros((15, 12), dtype=bool),
        "prev_action_mask": np.zeros((12,), dtype=bool),
        "state": st_arr,
        "sequence_valid": False,
    }
    _, st_after_pad = model.predict_action(
        examples=[ex_padded], ttt_states=st_auto, return_ttt_states=True
    )
    assert st_after_pad.action_dim_mask is not None
    assert torch.equal(st_after_pad.action_dim_mask.cpu(), torch.as_tensor(am_10[0:1]))

    # Also verify predict_action_stream stores base_dof_mask and preserves across padded rows!
    vl_pad = torch.zeros(1, 5, 32)
    st_pad = torch.zeros(1, 1, 10)
    _, stream_state = model.action_model.predict_action_stream(
        vl_pad,
        st_pad,
        ttt_states=st_auto,
        sequence_valid_mask=torch.tensor([False]),
        action_dim_mask=torch.zeros(1, 12, dtype=torch.bool),
    )
    assert torch.equal(stream_state.action_dim_mask.cpu(), torch.as_tensor(am_10[0:1]))


def test_hermite_interior_points_respect_infer_action_clamp():
    """Bug 4 regression: Cubic Hermite interior points must obey clamp_range when stride > 1."""
    torch.manual_seed(0)
    a0 = torch.full((2, 8), 0.98, dtype=torch.float32)
    dof = torch.ones(2, 8, dtype=torch.bool)
    dof[:, 6:] = False

    def oscillatory_vf(a: Tensor, tau_rel: float) -> Tensor:
        # Steep oscillatory velocity designed to cause cubic Hermite overshoot past +-1.0.
        v = 8.0 * torch.cos(10.0 * tau_rel + a)
        return torch.where(dof, v, torch.zeros_like(v))

    pred = integrate_ode_chunk(
        oscillatory_vf,
        a0,
        horizon=50,
        dt_fine=0.02,
        stride=5,
        solver="rk2",
        clamp_range=(-1.0, 1.0),
        dof_mask=dof,
    )
    assert pred.min().item() >= -1.0
    assert pred.max().item() <= 1.0
    assert torch.all(pred[:, :, 6:] == 0.0)


def test_single_dataset_getitem_slices_prepended_prev_action():
    """Bug 5 regression: LeRobotSingleDataset.__getitem__ must slice prepended prev_action
    so action.shape == action_mask.shape == (H, D) and prev_action fields are present."""
    from DiT4DiT.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset

    ds = object.__new__(LeRobotSingleDataset)
    ds._modality_keys = {
        "video": ["video.cam"],
        "language": ["annotation.lang"],
        "action": ["action.arm", "action.hand"],
    }
    ds._all_steps = [(0, 5)]

    H, D_arm, D_hand = 10, 4, 2
    D = D_arm + D_hand

    def _fake_get_step_data(trajectory_id: int, base_index: int) -> dict:
        return {
            "video.cam": np.zeros((1, 8, 8, 3), dtype=np.uint8),
            "annotation.lang": ["pick object"],
            "action.arm": np.arange((H + 1) * D_arm, dtype=np.float32).reshape(H + 1, D_arm),
            "action.hand": np.arange((H + 1) * D_hand, dtype=np.float32).reshape(H + 1, D_hand) + 100.0,
            "action_mask": np.ones((H, D), dtype=bool),
            "_has_prepended_prev_action": True,
            "_prev_action_mask": np.array([True, True, True, True, False, False], dtype=bool),
            "_has_prev_action": True,
            "_is_episode_start": False,
        }

    ds.get_step_data = _fake_get_step_data
    item = ds[0]
    assert item["action"].shape == (H, D)
    assert item["action_mask"].shape == (H, D)
    assert item["prev_action"].shape == (D,)
    assert item["prev_action_mask"].shape == (D,)
    assert item["has_prev_action"] is True
    assert item["is_episode_start"] is False
    # Row 0 of each key became prev_action; rows 1..H became action.
    np.testing.assert_allclose(item["prev_action"][:D_arm], np.arange(D_arm, dtype=np.float32))
    np.testing.assert_allclose(item["prev_action"][D_arm:], np.arange(D_hand, dtype=np.float32) + 100.0)
    np.testing.assert_allclose(item["action"][0, :D_arm], np.arange(D_arm, 2 * D_arm, dtype=np.float32))


def test_ode_head_custom_input_embedding_dim_override():
    """Bug 6 regression: diffusion_model_cfg.input_embedding_dim override must propagate to
    ODEActionHead.input_embedding_dim, register_tokens, and state_encoder."""
    cfg = _make_config(action_dim=12, state_dim=10, action_horizon=10, num_layers=2, num_register_tokens=4)
    cfg.framework.action_model.diffusion_model_cfg.input_embedding_dim = 128
    cfg.framework.action_model.diffusion_model_cfg.num_attention_heads = 4
    cfg.framework.action_model.diffusion_model_cfg.attention_head_dim = 32
    head = ODEActionHead(cfg)
    assert head.input_embedding_dim == 128
    assert head.model.inner_dim == 128
    assert head.register_tokens.shape[-1] == 128
    assert head.state_encoder.layer2.out_features == 128
# ---------------------------------------------------------------------------
# 22. Stage-4 Optimization Tests: FP32 Eval Cache Safety, Hermite Cache & Compiled Parity
# ---------------------------------------------------------------------------


def test_bf16_eval_fp32_weight_cache_invalidation_on_mutation_train_and_load():
    """Verify FiLMVectorField eval FP32 weight cache invalidates on mutation, .train(), and load_state_dict."""
    torch.manual_seed(2027)
    vf = FiLMVectorField(
        action_dim=12, state_dim=16, z_dim=32, width=48, depth=2, multi_embodiment=False
    ).to(dtype=torch.bfloat16).eval()

    z = torch.randn(2, 32, dtype=torch.float32)
    s = torch.randn(2, 16, dtype=torch.float32)
    dm = torch.ones(2, 12, dtype=torch.bool)
    a = torch.randn(2, 12, dtype=torch.float32)

    with torch.no_grad():
        ctx1 = vf.precompute_context(z, s, None, dm)
        assert vf._fp32_eval_cache is not None
        cached_w1 = ctx1.fp32_weights
        assert cached_w1 is not None and cached_w1.vel_w.dtype == torch.float32
        v1 = vf.eval_velocity(a, ctx1)

        # Second call in eval() reuses exact cached FP32 tensor objects (zero recast!)
        ctx2 = vf.precompute_context(z, s, None, dm)
        assert ctx2.fp32_weights is cached_w1

        # In-place weight mutation must trigger version-checked invalidation automatically!
        vf.vel_out.weight.add_(0.25)
        ctx3 = vf.precompute_context(z, s, None, dm)
        assert ctx3.fp32_weights is not cached_w1
        v3 = vf.eval_velocity(a, ctx3)
        assert (v3 - v1).abs().max().item() > 1e-3

        # load_state_dict must invalidate cache and match fresh reference!
        saved_sd = {k: v.clone() for k, v in vf.state_dict().items()}
        vf.vel_out.weight.zero_()
        ctx_zero = vf.precompute_context(z, s, None, dm)
        v_zero = vf.eval_velocity(a, ctx_zero)
        assert v_zero.abs().max().item() < 1e-6

        vf.load_state_dict(saved_sd)
        assert vf._fp32_eval_cache is None
        ctx_restored = vf.precompute_context(z, s, None, dm)
        v_restored = vf.eval_velocity(a, ctx_restored)
        torch.testing.assert_close(v_restored, v3, rtol=0, atol=0)

    # Switching to .train() immediately clears eval FP32 cache so training never holds extra buffers.
    vf.train()
    assert vf._fp32_eval_cache is None


def test_hermite_basis_cache_exact_equivalence_and_cpu_compile_fallback():
    """Verify cached Hermite basis preserves exact O(dt^4) parity and compile flags safely fall back on CPU."""
    torch.manual_seed(2028)
    cfg = _make_config(
        action_head_type="ode",
        action_dim=12,
        state_dim=16,
        num_layers=2,
        ode_overrides={
            "infer_stride": 5,
            "compile_ode_solver": True,
            "compile_dit_infer": True,
        },
    )
    cfg.framework.action_model.diffusion_model_cfg.compile_dit_step = True
    head = get_action_model(cfg).eval()
    vl = torch.randn(1, 8, 32)
    st = torch.randn(1, 16)
    pa = torch.zeros(1, 12)
    with torch.no_grad():
        # Must gracefully run eager on CPU without raising.
        pred_c, vel_c, roll_c = head.predict_action(
            vl, state=st, prev_action=pa, return_velocities=True, return_ttt_states=True
        )
    head.compile_ode_solver = False
    head.compile_dit_infer = False
    with torch.no_grad():
        pred_e, vel_e, roll_e = head.predict_action(
            vl, state=st, prev_action=pa, return_velocities=True, return_ttt_states=True
        )
    torch.testing.assert_close(pred_c, pred_e, rtol=0, atol=0)
    torch.testing.assert_close(vel_c, vel_e, rtol=0, atol=0)
    assert [s.step for s in roll_c.ttt_states] == [s.step for s in roll_e.ttt_states]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compiled GPU parity tests")
@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16])
def test_gpu_compiled_inference_ode_and_dit_parity_and_mutation_safety(param_dtype):
    """Verify CUDA-Graphed compiled ODE solver & ActionDiT+TTT match eager across chained rollouts and weight updates."""
    torch._dynamo.reset()
    torch.manual_seed(2029)
    device = torch.device("cuda")
    cfg = _make_config(
        action_head_type="ode",
        action_dim=12,
        state_dim=16,
        num_layers=4,
        ode_overrides={"infer_stride": 5, "use_chunk_phase": True},
    )
    m_eager = get_action_model(cfg).to(device=device, dtype=param_dtype).eval()
    m_comp = copy.deepcopy(m_eager)
    m_comp.compile_ode_solver = True
    m_comp.compile_dit_infer = True

    dm = torch.ones(1, 12, device=device, dtype=torch.bool)
    dm[:, 10:] = False
    roll_e, roll_c = None, None
    tol_a = 2e-3 if param_dtype == torch.float32 else 2e-2
    tol_v = 5e-3 if param_dtype == torch.float32 else 5e-2

    with torch.no_grad():
        for k in range(3):
            vl_k = torch.randn(1, 8, 32, device=device, dtype=param_dtype)
            st_k = torch.randn(1, 16, device=device, dtype=param_dtype)
            kw = dict(
                state=st_k,
                action_dim_mask=dm,
                return_ttt_states=True,
                return_velocities=True,
                infer_stride=5 if k != 1 else 1,
                infer_solver="rk2" if k < 2 else "euler",
            )
            if k == 0:
                kw["prev_action"] = torch.zeros(1, 12, device=device)
            else:
                kw["prev_executed_steps"] = 10
            ae, ve, roll_e = m_eager.predict_action(vl_k, ttt_states=roll_e, **kw)
            ac, vc, roll_c = m_comp.predict_action(vl_k, ttt_states=roll_c, **kw)
            assert (ae - ac).abs().max().item() < tol_a
            assert (ve - vc).abs().max().item() < tol_v
            assert [s.step for s in roll_e.ttt_states] == [s.step for s in roll_c.ttt_states]

        # Streaming step_action parity
        ctx_e, _ = m_eager.encode_decision(vl_k, state=st_k, action_dim_mask=dm, prev_action=torch.zeros(1, 12, device=device))
        ctx_c, _ = m_comp.encode_decision(vl_k, state=st_k, action_dim_mask=dm, prev_action=torch.zeros(1, 12, device=device))
        sa_e, sv_e = m_eager.step_action(ctx_e.a_start, ctx_e, dt=0.02, t_curr=0.04, solver="rk2", return_velocity=True)
        sa_c, sv_c = m_comp.step_action(ctx_c.a_start, ctx_c, dt=0.02, t_curr=0.04, solver="rk2", return_velocity=True)
        assert (sa_e - sa_c).abs().max().item() < tol_a
        assert (sv_e - sv_c).abs().max().item() < tol_v

        # Weight mutation freshness through compiled CUDAGraph & FP32 cache
        for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
            pe.add_(0.05)
            pc.add_(0.05)
        ae_mut = m_eager.predict_action(vl_k, state=st_k, action_dim_mask=dm, prev_action=torch.zeros(1, 12, device=device))
        ac_mut = m_comp.predict_action(vl_k, state=st_k, action_dim_mask=dm, prev_action=torch.zeros(1, 12, device=device))
        assert (ae_mut - ac_mut).abs().max().item() < tol_a
        assert (ac_mut - ac).abs().max().item() > 1e-4
        assert not m_comp.model._compile_warned
        assert not m_comp._ode_compile_warned


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compiled training parity test")
@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_gpu_compiled_dit_training_grad_parity_and_zero2_single_hook(grad_ckpt):
    """Verify fullgraph compiled DiT+TTT training preserves exact gradients and 1/1 ZeRO-2 hooks."""
    torch._dynamo.reset()
    torch.manual_seed(2030)
    device = torch.device("cuda")
    cfg = _make_config(
        action_head_type="ode",
        action_dim=12,
        state_dim=16,
        action_horizon=20,
        num_layers=4,
        gradient_checkpointing=grad_ckpt,
        ode_overrides={"perturb_prob": 0.0, "train_stride": 5},
    )
    m_eager = get_action_model(cfg).to(device).train()
    m_comp = copy.deepcopy(m_eager)
    m_comp.model.compile_dit_step = True

    B, K, H = 2, 4, 20
    vl = torch.randn(B, K, 8, 32, device=device, dtype=torch.bfloat16)
    st = torch.randn(B, K, 16, device=device, dtype=torch.bfloat16)
    act = torch.randn(B, K, H, 12, device=device) * 0.3
    amask = torch.ones(B, K, H, 12, device=device, dtype=torch.bool)
    amask[..., 10:] = False
    pact = torch.randn(B, K, 12, device=device) * 0.3
    pmask = torch.ones(B, K, 12, device=device, dtype=torch.bool)
    pmask[..., 10:] = False
    svm = torch.tensor([[True, True, True, True], [True, True, False, False]], device=device)

    hook_counts = {n: 0 for n, p in m_comp.named_parameters() if p.requires_grad}
    post_counts = {n: 0 for n, p in m_comp.named_parameters() if p.requires_grad}
    handles = []
    for n, p in m_comp.named_parameters():
        if p.requires_grad:
            handles.append(p.register_hook(lambda g, name=n: hook_counts.__setitem__(name, hook_counts[name] + 1)))
            handles.append(p.register_post_accumulate_grad_hook(lambda param, name=n: post_counts.__setitem__(name, post_counts[name] + 1)))

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_e = m_eager.forward_sequence(vl, act, amask, state=st, sequence_valid_mask=svm, prev_actions=pact, prev_action_mask=pmask)
    l_e.backward()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_c = m_comp.forward_sequence(vl, act, amask, state=st, sequence_valid_mask=svm, prev_actions=pact, prev_action_mask=pmask)
    l_c.backward()

    for h in handles:
        h.remove()

    assert set(hook_counts.values()) == {1}, f"Expected 1 hook fire per param, got {set(hook_counts.values())}"
    assert set(post_counts.values()) == {1}, f"Expected 1 post-acc hook fire per param, got {set(post_counts.values())}"
    assert (l_e - l_c).abs().item() < 1e-4
    max_gdiff = max(
        (pe.grad - pc.grad).abs().max().item()
        for pe, pc in zip(m_eager.parameters(), m_comp.parameters())
        if pe.grad is not None
    )
    assert not m_comp.model._compile_warned
    assert max_gdiff < 2e-3, f"Compiled vs eager max grad diff too large: {max_gdiff}"
