"""Verified analytical episode-start initial action helpers across G1 embodiments."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor


# Verified per-key raw widths matching DiT4DiT/dataloader/gr00t_lerobot/data_config.py:
#   left_arm(7), right_arm(7), left_hand(7), right_hand(7), rpy(3), height(1), head(2 or 1+1)
_PER_KEY_SINCOS_LAYOUTS: dict[str, tuple[int, ...]] = {
    "per_key_ttt_pretrain": (7, 7, 7, 7, 3, 1, 1, 1),
    "per_key_dex3_head": (7, 7, 7, 7, 3, 1, 2),
    "per_key_psi_simple": (7, 7, 7, 7, 3, 1),
}


def recover_raw_state_from_sincos(
    sincos_state: Tensor,
    *,
    sincos_layout: str = "per_key_ttt_pretrain",
    raw_dim: Optional[int] = None,
) -> Tensor:
    """Invert sin/cos state encoding back to raw state values in (-pi, pi).

    Supports BOTH:
      - ``"global"``: ``[sin(s_0..s_{d-1}), cos(s_0..s_{d-1})]`` (as produced by
        ``ContinuousActionPolicyWrapper._sincos_pad_state``).
      - ``"per_key_ttt_pretrain"`` / ``"per_key_dex3_head"`` / ``"per_key_psi_simple"``:
        block-interleaved ``[sin(k_i), cos(k_i)]`` per modality key (as produced by
        ``StateActionSinCosTransform`` in ``data_config.py``).
    """
    s = sincos_state.squeeze(1) if sincos_state.ndim == 3 else sincos_state
    s = s.float()
    layout = str(sincos_layout).lower()

    if layout == "global":
        d = int(raw_dim) if raw_dim is not None else (s.shape[-1] // 2)
        if 2 * d > s.shape[-1]:
            raise ValueError(f"Global sincos_state width {s.shape[-1]} too small for raw_dim={d}")
        return torch.atan2(s[..., :d], s[..., d : 2 * d])

    if layout not in _PER_KEY_SINCOS_LAYOUTS:
        raise ValueError(
            f"Unsupported sincos_layout={sincos_layout!r}; expected 'global' or one of "
            f"{sorted(_PER_KEY_SINCOS_LAYOUTS)}"
        )

    widths = _PER_KEY_SINCOS_LAYOUTS[layout]
    pieces: list[Tensor] = []
    offset = 0
    for w in widths:
        if offset + 2 * w > s.shape[-1]:
            raise ValueError(
                f"sincos_state width {s.shape[-1]} too small for layout {layout!r} at offset {offset}"
            )
        sin_part = s[..., offset : offset + w]
        cos_part = s[..., offset + w : offset + 2 * w]
        pieces.append(torch.atan2(sin_part, cos_part))
        offset += 2 * w
    return torch.cat(pieces, dim=-1)


def _extract_action_minmax(
    norm_stats: Optional[Mapping[str, Any]],
    unnorm_key: Optional[str] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Extract (min, max) arrays from framework.norm_stats if available."""
    if not norm_stats:
        return None
    if "action" in norm_stats and isinstance(norm_stats["action"], Mapping):
        action_stats = norm_stats["action"]
    else:
        key = unnorm_key
        if key is None:
            if len(norm_stats) != 1:
                return None
            key = next(iter(norm_stats.keys()))
        if key not in norm_stats:
            return None
        action_stats = norm_stats[key].get("action", {})
    if "min" not in action_stats or "max" not in action_stats:
        return None
    lo = np.asarray(action_stats["min"], dtype=np.float32)
    hi = np.asarray(action_stats["max"], dtype=np.float32)
    if lo.shape != hi.shape or lo.ndim != 1:
        return None
    return lo, hi


def _normalize_minmax(raw: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    span = hi - lo
    valid_span = span > 1e-8
    safe_span = torch.where(valid_span, span, torch.ones_like(span))
    normed = 2.0 * (raw - lo) / safe_span - 1.0
    normed = torch.clamp(normed, -1.0, 1.0)
    return torch.where(valid_span, normed, torch.zeros_like(normed))


def infer_initial_action_from_state(
    *,
    action_dim: int,
    embodiment_layout: str = "g1_dex3_head",
    raw_state: Optional[Tensor] = None,
    sincos_state: Optional[Tensor] = None,
    sincos_layout: str = "per_key_ttt_pretrain",
    norm_stats: Optional[Mapping[str, Any]] = None,
    unnorm_key: Optional[str] = None,
    hand_joint_slice: Sequence[int] = (64, 78),
    state_hand_slice: Optional[Sequence[int]] = None,
) -> Optional[tuple[Tensor, Tensor]]:
    """Analytically map episode-start proprioception to normalized ``(a_{-1}, known_mask)``.

    Returns ``None`` if neither ``raw_state`` nor ``sincos_state`` is provided or if
    normalization stats are unavailable.

    Supported ``embodiment_layout`` values:
      - ``"g1_dex3_head"`` (38-D): arms/hands/rpy/height ``[0:32]``, zero base vel
        ``[32:35]``, ``target_yaw=yaw [35]``, head yaw/pitch ``[36:38]``.
      - ``"g1_psi_simple"`` (36-D padded to ``action_dim``): ``[0:36]`` analytical,
        ``[36:]`` zeroed and marked unknown/inactive.
      - ``"humano_sonic78"`` (78-D): ``hand_joint_slice`` (default ``[64:78]``)
        normalized analytically from measured Dex3 hand joints; remaining channels
        (64-D SONIC latent ``[0:64]``) marked ``known_mask=False`` for fusion with
        ``InitActionHead``.
    """
    minmax = _extract_action_minmax(norm_stats, unnorm_key=unnorm_key)
    if minmax is None:
        return None

    layout = str(embodiment_layout).lower()
    if raw_state is not None:
        rs = raw_state.squeeze(1) if raw_state.ndim == 3 else raw_state
        rs = rs.float()
    elif sincos_state is not None:
        expected_raw = 32 if layout == "g1_psi_simple" else (34 if layout == "g1_dex3_head" else None)
        rs = recover_raw_state_from_sincos(
            sincos_state,
            sincos_layout=sincos_layout,
            raw_dim=expected_raw,
        )
    else:
        return None

    batch_size = rs.shape[0]
    device = rs.device
    lo_np, hi_np = minmax
    lo_all = torch.as_tensor(lo_np, device=device, dtype=torch.float32)
    hi_all = torch.as_tensor(hi_np, device=device, dtype=torch.float32)

    a_norm = torch.zeros((batch_size, action_dim), device=device, dtype=torch.float32)
    known_mask = torch.zeros((batch_size, action_dim), device=device, dtype=torch.bool)

    if layout in ("g1_dex3_head", "g1_psi_simple"):
        if rs.shape[-1] < 32:
            return None
        active_w = 38 if layout == "g1_dex3_head" else 36
        if action_dim < active_w or lo_all.shape[0] < active_w:
            return None
        raw_act = torch.zeros((batch_size, active_w), device=device, dtype=torch.float32)
        # Verified ordering: left_arm(0:7), right_arm(7:14), left_hand(14:21),
        # right_hand(21:28), rpy(28:31), height(31:32).
        raw_act[:, :32] = rs[:, :32]
        # torso_vx, torso_vy, torso_vyaw = 0 at episode start; target_yaw = current yaw (rpy[2] -> idx 30).
        raw_act[:, 32:35] = 0.0
        raw_act[:, 35] = rs[:, 30]
        if layout == "g1_dex3_head":
            if rs.shape[-1] < 34:
                return None
            raw_act[:, 36:38] = rs[:, 32:34]
        a_norm[:, :active_w] = _normalize_minmax(raw_act, lo_all[:active_w], hi_all[:active_w])
        known_mask[:, :active_w] = True
        return a_norm, known_mask

    if layout == "humano_sonic78":
        h_start, h_end = int(hand_joint_slice[0]), int(hand_joint_slice[1])
        h_width = h_end - h_start
        if h_width <= 0 or h_end > action_dim or h_end > lo_all.shape[0]:
            return None
        if state_hand_slice is not None:
            s_start, s_end = int(state_hand_slice[0]), int(state_hand_slice[1])
        else:
            # Default: Dex3 left+right hands are the last 14 dims if raw_state has >= h_width
            # (or indices [14:28] if using Psi/G1 32/34-D layout; caller can override explicitly).
            s_start = rs.shape[-1] - h_width
            s_end = rs.shape[-1]
        if s_start < 0 or s_end > rs.shape[-1] or (s_end - s_start) != h_width:
            return None
        raw_hand = rs[:, s_start:s_end]
        a_norm[:, h_start:h_end] = _normalize_minmax(
            raw_hand, lo_all[h_start:h_end], hi_all[h_start:h_end]
        )
        known_mask[:, h_start:h_end] = True
        return a_norm, known_mask

    return None
