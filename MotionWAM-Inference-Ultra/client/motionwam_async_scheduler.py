#!/usr/bin/env python3
"""Zero-phase-lag asynchronous action-chunk scheduler for MotionWAM (38-D G1).

Implements Long-WAM's ``Schedule(H, R, S)`` asynchronous overlapping rollout
contract (``R/2 <= S <= R <= H``, overlap ``O = R - S``) adapted for continuous
real-robot deployment on Unitree G1 + SONIC:

  * **Zero phase lag**: Chunk ``k+1`` is requested at step ``S`` of chunk ``k``
    and handed off at step ``R``. Its already-elapsed prefix ``[0 : O]`` is
    discarded so execution enters at ``New[O]`` (or exact continuous wall-clock
    phase ``tau = (t - t_obs) * policy_hz``), matching the physical timestamp
    of ``Old[R]`` with 0 ms phase lag.
  * **Dual control-loop modes** (switchable via ``ctrl_mode``):
      - ``"50hz_interp"``: 50 Hz control loop (or custom ``ctrl_hz``) sampling
        the 30 Hz action trajectory with continuous linear interpolation.
      - ``"30hz_native"``: 30 Hz native discrete step loop (1:1 aligned with
        Long-WAM's ``g1_driver.py``).
  * **Zero-phase-lag same-phase cosine handoff blending (``K`` steps)**:
    Uses the unused tail ``Old[R : R+K]`` and same-timestamp ``New[O : O+K]``
    to suppress inter-chunk discontinuities without introducing phase lag
    (``K = 0`` reduces strictly to Long-WAM hard switching).
  * **Non-blocking late-handoff grace window**: If inference exceeds
    ``O / policy_hz``, plays ``Old[R : R + late_grace_steps]`` without blocking
    the control loop (protecting SONIC's 300 ms ``manager_state`` watchdog),
    then enters ``New`` at its true elapsed phase when it arrives.
  * **Generation tagging (``episode_id``)**: Pause/resume or timeout resets
    invalidate stale in-flight replies cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

# 19 continuous joints used for Long-WAM Appendix E E_ovlp / Jerk diagnostics:
# left_arm[0:7] + right_arm[7:14] + waist[28:31] + head[36:38]
CONT_JOINT_INDICES: tuple[int, ...] = tuple(list(range(0, 14)) + [28, 29, 30, 36, 37])


@dataclass(frozen=True)
class AsyncScheduleConfig:
    """Validated parameters for Long-WAM-style zero-phase-lag async scheduling."""

    horizon: int = 50
    execute_horizon: int = 32
    stride: int = 28
    policy_hz: float = 30.0
    ctrl_mode: str = "50hz_interp"  # "50hz_interp" | "30hz_native"
    ctrl_hz: float | None = None
    handoff_blend_steps: int = 6
    late_grace_steps: int = 6
    camera_latency_comp_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.ctrl_mode not in ("50hz_interp", "30hz_native"):
            raise ValueError(
                f"ctrl_mode must be '50hz_interp' or '30hz_native', got {self.ctrl_mode!r}"
            )
        if self.policy_hz <= 0.0:
            raise ValueError(f"policy_hz must be > 0, got {self.policy_hz}")
        if self.horizon < 2:
            raise ValueError(f"horizon (H) must be >= 2, got {self.horizon}")
        if not (1 <= self.stride <= self.execute_horizon <= self.horizon):
            raise ValueError(
                f"Invalid schedule (H={self.horizon}, R={self.execute_horizon}, S={self.stride}): "
                f"must satisfy 1 <= S <= R <= H"
            )
        if 2 * self.stride < self.execute_horizon:
            raise ValueError(
                f"Invalid schedule (R={self.execute_horizon}, S={self.stride}): "
                f"single in-flight request invariant requires S >= R/2 (2*S >= R)"
            )
        spare = self.horizon - self.execute_horizon
        if not (0 <= self.handoff_blend_steps <= spare):
            raise ValueError(
                f"handoff_blend_steps (K={self.handoff_blend_steps}) must be in "
                f"[0, H - R = {spare}]"
            )
        if self.late_grace_steps < 0:
            raise ValueError(f"late_grace_steps must be >= 0, got {self.late_grace_steps}")
        if self.camera_latency_comp_ms < 0.0:
            raise ValueError(
                f"camera_latency_comp_ms must be >= 0, got {self.camera_latency_comp_ms}"
            )
        if self.ctrl_hz is not None:
            if self.ctrl_hz <= 0.0:
                raise ValueError(f"ctrl_hz must be > 0, got {self.ctrl_hz}")
            if self.ctrl_mode == "30hz_native" and abs(self.ctrl_hz - self.policy_hz) > 1e-6:
                raise ValueError(
                    f"ctrl_mode='30hz_native' requires ctrl_hz == policy_hz ({self.policy_hz}), "
                    f"got {self.ctrl_hz}. Use ctrl_mode='50hz_interp' for custom loop rates."
                )

    @property
    def overlap(self) -> int:
        return self.execute_horizon - self.stride

    @property
    def overlap_ms(self) -> float:
        return (self.overlap / self.policy_hz) * 1000.0

    @property
    def spare_tail_steps(self) -> int:
        return self.horizon - self.execute_horizon

    @property
    def effective_ctrl_hz(self) -> float:
        if self.ctrl_hz is not None:
            return float(self.ctrl_hz)
        return 50.0 if self.ctrl_mode == "50hz_interp" else float(self.policy_hz)

    @property
    def effective_late_grace_steps(self) -> int:
        # Never index past H - 1 during late grace
        return min(self.late_grace_steps, max(0, self.horizon - 1 - self.execute_horizon))

    @property
    def step_inc(self) -> float:
        return self.policy_hz / self.effective_ctrl_hz

    @property
    def is_native_discrete(self) -> bool:
        return self.ctrl_mode == "30hz_native"

    def describe(self) -> str:
        return (
            f"mode={self.ctrl_mode} ({self.effective_ctrl_hz:.1f}Hz loop / {self.policy_hz:.1f}Hz policy), "
            f"H={self.horizon}, R={self.execute_horizon}, S={self.stride}, "
            f"O={self.overlap} ({self.overlap_ms:.1f}ms deadline), "
            f"K={self.handoff_blend_steps} blend, grace={self.effective_late_grace_steps} "
            f"({self.effective_late_grace_steps / self.policy_hz * 1000.0:.1f}ms), "
            f"replan={self.policy_hz / self.stride:.2f}Hz ({self.stride / self.policy_hz * 1000.0:.1f}ms)"
        )


@dataclass
class PendingChunkRequest:
    req_id: int
    episode_id: int
    anchor_step: int
    t_obs_mono: float
    t_submit_mono: float
    is_cold_start: bool


@dataclass
class ChunkResult:
    request: PendingChunkRequest
    actions: np.ndarray | None
    rtt_ms: float
    infer_ms: float
    ok: bool = True
    error: str = ""


@dataclass
class ActiveChunk:
    req_id: int
    episode_id: int
    anchor_step: int
    t_zero_mono: float
    actions: np.ndarray  # (H, action_dim) float32
    rtt_ms: float
    infer_ms: float
    triggered_next: bool = False
    counted_late: bool = False


@dataclass
class StepOutput:
    action38: np.ndarray | None
    status: str  # "waiting_initial" | "running" | "blending" | "late_grace" | "timeout_hold"
    active_req_id: int = -1
    tau: float = 0.0
    blend_weight: float = 1.0
    handoff_occurred: bool = False
    last_e_ovlp_rad: float | None = None
    handoff_jump_rad: float | None = None
    need_reblend_from_state: bool = False


@dataclass
class SchedulerMetrics:
    requests_submitted: int = 0
    chunks_received: int = 0
    request_errors: int = 0
    handoffs: int = 0
    late_handoffs: int = 0
    stale_drops: int = 0
    timeout_holds: int = 0
    episode_resets: int = 0
    total_late_wait_ms: float = 0.0
    rtt_ms_history: list[float] = field(default_factory=list)
    infer_ms_history: list[float] = field(default_factory=list)
    e_ovlp_history: list[float] = field(default_factory=list)
    handoff_jump_history: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        def _stats(vals: list[float]) -> dict[str, float] | None:
            if not vals:
                return None
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "count": int(arr.size),
                "mean": float(np.mean(arr)),
                "p50": float(np.median(arr)),
                "p95": float(np.percentile(arr, 95)),
                "max": float(np.max(arr)),
            }

        return {
            "requests_submitted": self.requests_submitted,
            "chunks_received": self.chunks_received,
            "request_errors": self.request_errors,
            "handoffs": self.handoffs,
            "late_handoffs": self.late_handoffs,
            "stale_drops": self.stale_drops,
            "timeout_holds": self.timeout_holds,
            "episode_resets": self.episode_resets,
            "total_late_wait_ms": float(self.total_late_wait_ms),
            "rtt_ms": _stats(self.rtt_ms_history),
            "infer_ms": _stats(self.infer_ms_history),
            "e_ovlp_rad": _stats(self.e_ovlp_history),
            "handoff_jump_rad": _stats(self.handoff_jump_history),
        }


def sample_chunk_linear(actions: np.ndarray, tau: float) -> np.ndarray:
    """Sample ``actions[H, D]`` at continuous 30 Hz step index ``tau`` via linear interpolation."""
    max_idx = actions.shape[0] - 1
    tau_c = min(max(float(tau), 0.0), float(max_idx))
    i0 = int(math.floor(tau_c))
    i1 = min(i0 + 1, max_idx)
    frac = tau_c - i0
    if frac <= 1e-6 or i0 == i1:
        return actions[i0].copy()
    return ((1.0 - frac) * actions[i0] + frac * actions[i1]).astype(np.float32)


def compute_overlap_rmse(
    old_actions: np.ndarray,
    new_actions: np.ndarray,
    *,
    stride: int,
    execute_horizon: int,
    joint_indices: tuple[int, ...] = CONT_JOINT_INDICES,
) -> float | None:
    """Compute Long-WAM Appendix E overlap RMSE ``E_ovlp`` over ``old[S:R]`` vs ``new[0:O]``."""
    overlap = execute_horizon - stride
    if overlap <= 0:
        return None
    if stride + overlap > old_actions.shape[0] or overlap > new_actions.shape[0]:
        return None
    diff = old_actions[stride : stride + overlap, joint_indices] - new_actions[0:overlap, joint_indices]
    return float(np.sqrt(np.mean(diff.astype(np.float64) ** 2)))


def cosine_blend_weight(elapsed_steps: float, blend_steps: int, step_inc: float) -> float:
    """Smooth C1 cosine weight matching discrete ``(j+1)/(K+1)`` at 30 Hz and continuous at 50 Hz."""
    if blend_steps <= 0:
        return 1.0
    u = min(1.0, max(0.0, (elapsed_steps + step_inc) / (float(blend_steps) + step_inc)))
    return 0.5 * (1.0 - math.cos(math.pi * u))


def apply_feedback_delta_guard(
    target38: np.ndarray,
    state34: np.ndarray,
    *,
    max_arm_delta: float = 0.0,
    max_waist_delta: float = 0.0,
    max_hand_delta: float = 0.0,
    max_head_delta: float = 0.0,
) -> tuple[np.ndarray, float, list[str]]:
    """Clamp joint targets relative to measured ``state34`` when positive limits are configured.

    Schema alignment:
      * ``target38[0:14]``  <-> ``state34[0:14]``  (left/right arms)
      * ``target38[14:28]`` <-> ``state34[14:28]`` (left/right Dex3 hands)
      * ``target38[28:31]`` <-> ``state34[28:31]`` (waist roll/pitch/yaw)
      * ``target38[36:38]`` <-> ``state34[32:34]`` (head yaw/pitch)
    """
    out = target38.copy()
    max_clip = 0.0
    clipped_groups: list[str] = []

    checks = (
        ("arm", slice(0, 14), slice(0, 14), max_arm_delta),
        ("hand", slice(14, 28), slice(14, 28), max_hand_delta),
        ("waist", slice(28, 31), slice(28, 31), max_waist_delta),
        ("head", slice(36, 38), slice(32, 34), max_head_delta),
    )
    for name, act_sl, st_sl, limit in checks:
        if limit <= 0.0:
            continue
        ref = state34[st_sl]
        lo = ref - limit
        hi = ref + limit
        clamped = np.clip(out[act_sl], lo, hi)
        excess = float(np.max(np.abs(out[act_sl] - clamped)))
        if excess > 1e-6:
            out[act_sl] = clamped
            max_clip = max(max_clip, excess)
            clipped_groups.append(name)
    return out, max_clip, clipped_groups


class AsyncChunkScheduler:
    """Stateful zero-phase-lag async action chunk scheduler for real-robot & dry-run control."""

    def __init__(self, config: AsyncScheduleConfig) -> None:
        self.cfg = config
        self.metrics = SchedulerMetrics()
        self.episode_id: int = 0
        self._next_req_id: int = 0

        self.active: ActiveChunk | None = None
        self.prev_chunk: ActiveChunk | None = None
        self.pending: PendingChunkRequest | None = None
        self.ready_next: ActiveChunk | None = None

        # Discrete step counter (used by 30hz_native) and continuous timing (50hz_interp)
        self.policy_step: int = 0
        self._episode_start_mono: float | None = None
        self._handoff_mono: float = 0.0
        self._handoff_step: int = 0
        self._last_output38: np.ndarray | None = None
        self._last_e_ovlp_rad: float | None = None
        self._late_start_mono: float | None = None

    def reset(self, *, count_reset: bool = True) -> None:
        """Invalidate in-flight chunks and reset playback state (e.g., on pause or timeout)."""
        self.episode_id += 1
        if count_reset:
            self.metrics.episode_resets += 1
        self.active = None
        self.prev_chunk = None
        self.pending = None
        self.ready_next = None
        self.policy_step = 0
        self._episode_start_mono = None
        self._handoff_mono = 0.0
        self._handoff_step = 0
        self._late_start_mono = None

    @property
    def has_active_chunk(self) -> bool:
        return self.active is not None

    @property
    def last_rtt_ms(self) -> float:
        return self.metrics.rtt_ms_history[-1] if self.metrics.rtt_ms_history else 0.0

    def elapsed_policy_seconds(self, tick_mono: float) -> float:
        """Elapsed playback time in policy seconds since Chunk 0 activated (0.0 before start)."""
        if self.active is None:
            return 0.0
        if self.cfg.is_native_discrete:
            return float(self.policy_step) / self.cfg.policy_hz
        if self._episode_start_mono is None:
            return 0.0
        return max(0.0, tick_mono - self._episode_start_mono)

    def current_tau(self, tick_mono: float) -> float:
        if self.active is None:
            return 0.0
        if self.cfg.is_native_discrete:
            return float(self.policy_step - self.active.anchor_step)
        return max(0.0, (tick_mono - self.active.t_zero_mono) * self.cfg.policy_hz)

    def on_chunk_received(self, result: ChunkResult) -> bool:
        """Ingest a worker reply on the main thread. Returns True if accepted."""
        req = result.request
        if self.pending is not None and self.pending.req_id == req.req_id:
            self.pending = None

        if req.episode_id != self.episode_id:
            self.metrics.stale_drops += 1
            return False

        if not result.ok or result.actions is None:
            self.metrics.request_errors += 1
            # Allow retry on next tick if active chunk was waiting for this request
            if self.active is not None:
                self.active.triggered_next = False
            return False

        actions = np.asarray(result.actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[0] < self.cfg.execute_horizon or not np.all(np.isfinite(actions)):
            self.metrics.request_errors += 1
            if self.active is not None:
                self.active.triggered_next = False
            return False

        self.metrics.chunks_received += 1
        self.metrics.rtt_ms_history.append(float(result.rtt_ms))
        self.metrics.infer_ms_history.append(float(result.infer_ms))

        self.ready_next = ActiveChunk(
            req_id=req.req_id,
            episode_id=req.episode_id,
            anchor_step=req.anchor_step,
            t_zero_mono=req.t_obs_mono,
            actions=actions,
            rtt_ms=float(result.rtt_ms),
            infer_ms=float(result.infer_ms),
        )
        return True

    def poll_trigger(self, tick_mono: float) -> PendingChunkRequest | None:
        """Check whether a new async inference request should be launched on this tick.

        If triggered, returns the ``PendingChunkRequest`` that the caller should
        immediately enqueue for the background inference worker.
        """
        if self.pending is not None or self.ready_next is not None:
            return None

        comp_s = self.cfg.camera_latency_comp_ms / 1000.0

        # Cold start: no active chunk yet
        if self.active is None:
            req = PendingChunkRequest(
                req_id=self._next_req_id,
                episode_id=self.episode_id,
                anchor_step=0,
                t_obs_mono=tick_mono,
                t_submit_mono=tick_mono,
                is_cold_start=True,
            )
            self._next_req_id += 1
            self.pending = req
            self.metrics.requests_submitted += 1
            return req

        # Steady state: trigger once active chunk reaches step S
        cur_tau = self.current_tau(tick_mono)
        if not self.active.triggered_next and (cur_tau + 1e-6 >= float(self.cfg.stride)):
            if self.cfg.is_native_discrete:
                anchor_step = self.policy_step
            else:
                anchor_step = self.active.anchor_step + self.cfg.stride
            req = PendingChunkRequest(
                req_id=self._next_req_id,
                episode_id=self.episode_id,
                anchor_step=anchor_step,
                t_obs_mono=tick_mono - comp_s,
                t_submit_mono=tick_mono,
                is_cold_start=False,
            )
            self._next_req_id += 1
            self.active.triggered_next = True
            self.pending = req
            self.metrics.requests_submitted += 1
            return req

        return None

    def _sample(self, chunk: ActiveChunk, tau: float) -> np.ndarray:
        if self.cfg.is_native_discrete:
            idx = min(max(int(round(tau)), 0), chunk.actions.shape[0] - 1)
            return chunk.actions[idx].copy()
        return sample_chunk_linear(chunk.actions, tau)

    def step(self, tick_mono: float) -> StepOutput:
        """Advance scheduler by one control tick and compute the 38-D action target."""
        # 1. Cold-start activation
        if self.active is None:
            if self.ready_next is None:
                return StepOutput(action38=None, status="waiting_initial")
            chunk0 = self.ready_next
            self.ready_next = None
            chunk0.anchor_step = 0
            chunk0.t_zero_mono = tick_mono  # Chunk 0 starts smoothly at tau = 0.0
            self.active = chunk0
            self.prev_chunk = None
            self.policy_step = 0
            self._episode_start_mono = tick_mono
            self._late_start_mono = None

            act = self._sample(self.active, 0.0)
            self._last_output38 = act.copy()
            if self.cfg.is_native_discrete:
                self.policy_step += 1
            return StepOutput(
                action38=act,
                status="running",
                active_req_id=self.active.req_id,
                tau=0.0,
                blend_weight=1.0,
            )

        # 2. Check handoff or late grace at step >= R
        cur_tau = self.current_tau(tick_mono)
        handoff_occurred = False
        e_ovlp_now: float | None = None
        handoff_jump: float | None = None

        if cur_tau + 1e-6 >= float(self.cfg.execute_horizon):
            if self.ready_next is not None:
                # Verify incoming chunk isn't already completely stale
                if self.cfg.is_native_discrete:
                    candidate_tau = float(self.policy_step - self.ready_next.anchor_step)
                else:
                    candidate_tau = (tick_mono - self.ready_next.t_zero_mono) * self.cfg.policy_hz

                if candidate_tau + 1e-6 >= float(self.cfg.execute_horizon):
                    # Too stale to execute cleanly -> drop & fall through to grace/timeout
                    self.metrics.stale_drops += 1
                    self.ready_next = None
                    self.active.triggered_next = False
                else:
                    # Record accumulated late wait if we were in late grace
                    if self._late_start_mono is not None:
                        self.metrics.total_late_wait_ms += max(
                            0.0, (tick_mono - self._late_start_mono) * 1000.0
                        )
                        self._late_start_mono = None

                    old_chunk = self.active
                    new_chunk = self.ready_next
                    self.ready_next = None

                    e_ovlp_now = compute_overlap_rmse(
                        old_chunk.actions,
                        new_chunk.actions,
                        stride=self.cfg.stride,
                        execute_horizon=self.cfg.execute_horizon,
                    )
                    if e_ovlp_now is not None:
                        self._last_e_ovlp_rad = e_ovlp_now
                        self.metrics.e_ovlp_history.append(e_ovlp_now)

                    self.prev_chunk = old_chunk if self.cfg.handoff_blend_steps > 0 else None
                    self.active = new_chunk
                    self._handoff_mono = tick_mono
                    self._handoff_step = self.policy_step
                    self.metrics.handoffs += 1
                    handoff_occurred = True
                    cur_tau = self.current_tau(tick_mono)

            if not handoff_occurred:
                # Next chunk not ready yet -> check non-blocking late grace window
                max_grace_tau = float(self.cfg.execute_horizon + self.cfg.effective_late_grace_steps)
                if cur_tau + 1e-6 < max_grace_tau and cur_tau <= float(self.active.actions.shape[0] - 1):
                    if not self.active.counted_late:
                        self.active.counted_late = True
                        self.metrics.late_handoffs += 1
                        self._late_start_mono = tick_mono
                    act = self._sample(self.active, cur_tau)
                    self._last_output38 = act.copy()
                    if self.cfg.is_native_discrete:
                        self.policy_step += 1
                    return StepOutput(
                        action38=act,
                        status="late_grace",
                        active_req_id=self.active.req_id,
                        tau=cur_tau,
                        blend_weight=1.0,
                        last_e_ovlp_rad=self._last_e_ovlp_rad,
                    )
                else:
                    # Exceeded grace window -> reset cleanly and hold safe IDLE pose
                    if self._late_start_mono is not None:
                        self.metrics.total_late_wait_ms += max(
                            0.0, (tick_mono - self._late_start_mono) * 1000.0
                        )
                    self.metrics.timeout_holds += 1
                    self.reset(count_reset=False)
                    return StepOutput(
                        action38=None,
                        status="timeout_hold",
                        need_reblend_from_state=True,
                        last_e_ovlp_rad=self._last_e_ovlp_rad,
                    )

        # 3. Sample active chunk (with optional zero-phase-lag same-phase cosine blend)
        act_new = self._sample(self.active, cur_tau)
        blend_w = 1.0
        status = "running"

        if self.prev_chunk is not None and self.cfg.handoff_blend_steps > 0:
            if self.cfg.is_native_discrete:
                elapsed_steps = float(self.policy_step - self._handoff_step)
                prev_tau = float(self.policy_step - self.prev_chunk.anchor_step)
            else:
                elapsed_steps = max(0.0, (tick_mono - self._handoff_mono) * self.cfg.policy_hz)
                prev_tau = max(0.0, (tick_mono - self.prev_chunk.t_zero_mono) * self.cfg.policy_hz)

            if (
                elapsed_steps + 1e-6 < float(self.cfg.handoff_blend_steps)
                and prev_tau <= float(self.prev_chunk.actions.shape[0] - 1)
            ):
                blend_w = cosine_blend_weight(
                    elapsed_steps, self.cfg.handoff_blend_steps, self.cfg.step_inc
                )
                act_old = self._sample(self.prev_chunk, prev_tau)
                act = ((1.0 - blend_w) * act_old + blend_w * act_new).astype(np.float32)
                status = "blending"
            else:
                self.prev_chunk = None
                act = act_new
        else:
            act = act_new

        if handoff_occurred and self._last_output38 is not None:
            handoff_jump = float(
                np.max(np.abs(act[list(CONT_JOINT_INDICES)] - self._last_output38[list(CONT_JOINT_INDICES)]))
            )
            self.metrics.handoff_jump_history.append(handoff_jump)

        self._last_output38 = act.copy()
        if self.cfg.is_native_discrete:
            self.policy_step += 1

        return StepOutput(
            action38=act,
            status=status,
            active_req_id=self.active.req_id,
            tau=cur_tau,
            blend_weight=blend_w,
            handoff_occurred=handoff_occurred,
            last_e_ovlp_rad=e_ovlp_now if e_ovlp_now is not None else self._last_e_ovlp_rad,
            handoff_jump_rad=handoff_jump,
        )


def simulate_async_rollout_30hz(
    chunks: list[np.ndarray],
    *,
    execute_horizon: int = 32,
    stride: int = 28,
    handoff_blend_steps: int = 6,
    joint_indices: tuple[int, ...] = CONT_JOINT_INDICES,
) -> dict[str, Any]:
    """Deterministically stitch a list of strided 30 Hz chunks using ``AsyncChunkScheduler``.

    Assumes ``chunks[k]`` was predicted from observation at global step ``k * stride``.
    Returns stitched trajectory plus Long-WAM continuity metrics (``E_ovlp``,
    cross-handoff ``Jerk``, and single-step max joint jump across handoffs).
    """
    if not chunks:
        raise ValueError("chunks must be non-empty")
    horizon = int(chunks[0].shape[0])
    cfg = AsyncScheduleConfig(
        horizon=horizon,
        execute_horizon=execute_horizon,
        stride=stride,
        policy_hz=30.0,
        ctrl_mode="30hz_native",
        handoff_blend_steps=handoff_blend_steps,
    )
    sched = AsyncChunkScheduler(cfg)
    dt = 1.0 / cfg.policy_hz
    total_steps = (len(chunks) - 1) * stride + execute_horizon

    traj: list[np.ndarray] = []
    handoff_steps: list[int] = []
    chunk_idx = 0
    pending_delivery: tuple[int, ChunkResult] | None = None

    for step_i in range(total_steps):
        t = step_i * dt

        # Deliver chunk just before handoff (simulating zero-late async inference)
        if pending_delivery is not None and step_i >= pending_delivery[0]:
            sched.on_chunk_received(pending_delivery[1])
            pending_delivery = None

        req = sched.poll_trigger(t)
        if req is not None:
            if chunk_idx < len(chunks):
                res = ChunkResult(request=req, actions=chunks[chunk_idx], rtt_ms=0.0, infer_ms=0.0)
                chunk_idx += 1
                if req.is_cold_start:
                    sched.on_chunk_received(res)
                else:
                    deliver_step = step_i + max(1, cfg.overlap)
                    pending_delivery = (deliver_step, res)

        out = sched.step(t)
        if out.handoff_occurred:
            handoff_steps.append(step_i)
        assert out.action38 is not None, f"Unexpected None action at step {step_i}: {out.status}"
        traj.append(out.action38)

    traj_arr = np.stack(traj, axis=0)  # (T, 38)
    idx_list = list(joint_indices)

    # Cross-handoff 3rd-difference Jerk around each handoff window [h-2 .. h+K+1]
    jerks: list[float] = []
    max_jumps: list[float] = []
    for h in handoff_steps:
        win_end = min(len(traj_arr) - 4, h + max(1, handoff_blend_steps) + 1)
        for w0 in range(max(0, h - 2), win_end + 1):
            q = traj_arr[w0 : w0 + 4, idx_list].astype(np.float64)
            j3 = q[3] - 3.0 * q[2] + 3.0 * q[1] - q[0]
            jerks.append(float(np.sqrt(np.mean(j3 ** 2))))
        if 0 < h < len(traj_arr):
            jump_end = min(len(traj_arr), h + max(1, handoff_blend_steps))
            seg_jumps = [
                float(np.max(np.abs(traj_arr[t_i, idx_list] - traj_arr[t_i - 1, idx_list])))
                for t_i in range(h, jump_end)
            ]
            max_jumps.append(max(seg_jumps))

    e_ovlp_vals = sched.metrics.e_ovlp_history
    return {
        "trajectory": traj_arr,
        "handoff_steps": handoff_steps,
        "e_ovlp_rad_mean": float(np.mean(e_ovlp_vals)) if e_ovlp_vals else None,
        "handoff_jerk_mean": float(np.mean(jerks)) if jerks else None,
        "handoff_max_jump_rad_mean": float(np.mean(max_jumps)) if max_jumps else None,
        "handoff_max_jump_rad_p95": float(np.percentile(max_jumps, 95)) if max_jumps else None,
        "num_handoffs": len(handoff_steps),
    }
