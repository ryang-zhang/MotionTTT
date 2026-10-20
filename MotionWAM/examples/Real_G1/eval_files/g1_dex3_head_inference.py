"""Inference-side action bridge for the 38-D G1 dex3+head policy."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


ACTION_DIM = 38
LEGACY_WBC_ACTION_DIM = 36
HEAD_ACTION_SLICE = slice(36, 38)
HEAD_ACTION_ORDER = ("yaw", "pitch")


def unnormalize_g1_dex3_head_actions(
    normalized_actions: np.ndarray, action_norm_stats: dict
) -> np.ndarray:
    """Convert a normalized (..., 38) action chunk back to controller units."""
    normalized_actions = np.asarray(normalized_actions)
    if normalized_actions.ndim < 1 or normalized_actions.shape[-1] != ACTION_DIM:
        raise ValueError(
            f"Expected actions with last dimension {ACTION_DIM}, got {normalized_actions.shape}"
        )

    action_low = np.asarray(action_norm_stats["min"])
    action_high = np.asarray(action_norm_stats["max"])
    if action_low.shape != (ACTION_DIM,) or action_high.shape != (ACTION_DIM,):
        raise ValueError(
            "G1 dex3+head normalization stats must each contain exactly 38 channels"
        )

    clipped = np.clip(normalized_actions, -1.0, 1.0)
    return 0.5 * (clipped + 1.0) * (action_high - action_low) + action_low


def split_g1_dex3_head_action(action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split into legacy WBC [0:36] and head [yaw, pitch] at [36:38]."""
    action = np.asarray(action)
    if action.shape != (ACTION_DIM,):
        raise ValueError(f"Expected one ({ACTION_DIM},) action, got {action.shape}")
    return action[:LEGACY_WBC_ACTION_DIM].copy(), action[HEAD_ACTION_SLICE].copy()


def dispatch_g1_dex3_head_chunk(
    normalized_actions: np.ndarray,
    action_norm_stats: dict,
    body_sender: Callable[[np.ndarray], None],
    head_sender: Callable[[float, float], None],
    execution_horizon: int | None = None,
) -> np.ndarray:
    """Denormalize then send each action to the legacy and head controllers.

    ``body_sender`` receives the existing 36-D WBC action. ``head_sender`` is
    called as ``head_sender(yaw, pitch)``. Bind these callables to the concrete
    robot SDK in the live control process.
    """
    actions = unnormalize_g1_dex3_head_actions(normalized_actions, action_norm_stats)
    if actions.ndim != 2:
        raise ValueError(f"Expected a (T, {ACTION_DIM}) action chunk, got {actions.shape}")

    steps = actions.shape[0] if execution_horizon is None else execution_horizon
    if not 0 <= steps <= actions.shape[0]:
        raise ValueError(
            f"execution_horizon must be in [0, {actions.shape[0]}], got {steps}"
        )

    for action in actions[:steps]:
        body_action, head_action = split_g1_dex3_head_action(action)
        body_sender(body_action)
        head_yaw, head_pitch = head_action
        head_sender(float(head_yaw), float(head_pitch))
    return actions
