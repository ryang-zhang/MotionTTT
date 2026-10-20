# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from enum import Enum


class EmbodimentTag(Enum):
    GR1 = "gr1"
    """
    The GR1 dataset.
    """

    OXE_DROID = "oxe_droid"
    """
    The OxE Droid dataset.
    """

    OXE_BRIDGE = "oxe_bridge"
    """
    The OxE Bridge dataset.
    """

    OXE_RT1 = "oxe_rt1"
    """
    The OxE RT-1 dataset.
    """

    AGIBOT_GENIE1 = "agibot_genie1"
    """
    The AgiBot Genie-1 with gripper dataset.
    """

    NEW_EMBODIMENT = "new_embodiment"
    """
    Any new embodiment for finetuning.
    """

    FRANKA = 'franka'
    """
    The Franka Emika Panda robot.
    """

    # -------- Stage-2 multi-embodiment mix (DiT4DiT) --------

    G1_PSI_36 = "g1_psi_36"
    """
    Unitree G1 + 7-DoF end-effector/hand as used by Psi. 36-dim action
    (L/R hand 7, L/R arm 7, rpy 3, height 1, torso_vx/vy/vyaw 3, target_yaw 1).
    Sources: psi_real, psi_simple.
    """

    G1_UNIFOLM_36 = "g1_unifolm_36"
    """
    Unitree G1 whole-body targets from UnifoLM_WBT (36-dim robot_q_desired,
    semantics distinct from G1_PSI_36 despite same dim). Independent projector.
    """

    G1_DEX3_Upper = "g1_dex3_upper"
    """
    G1edu-u3 educational G1 (RoboCOIN): 28-dim action, 4x7 joints
    (L-arm, R-arm, L-hand, R-hand). Drops RoboCOIN dims 28-29 (unlabeled).
    """

    G1_DEX1_Upper = "g1_dex1_upper"
    """
    Humanoid-Everyday G1 subset only (4064 episodes), 28-dim
    (L-hand 7, R-hand 7, L-arm sol_q 7, R-arm sol_q 7). H1 is excluded.
    """

    G1_DEX3_WBC = "g1_dex3_wbc"

    G1_DEX3_WBC_SIM = "g1_dex3_wbc_sim"

    G1_DEX1_WBC = "g1_dex1_wbc"

    G1_DEX3_HEAD_WBC = "g1_dex3_head_wbc"
    """
    Unitree G1 WBC with two 7-DoF hands and head pitch/yaw. The first 36
    action channels retain G1_DEX3_WBC semantics; head controls are appended.
    """

    G1_UNIFOLM_MOTION_TOKEN_64 = "g1_unifolm_motion_token_64"
    """
    Unitree G1 UnifoLM_WBT_moto motion-token target. Action is the 64-dim
    `action.motion_token` column (discrete float steps in [-0.5625, 0.5]),
    state is 36-dim `observation.state.robot_q_current`. Distinct from
    G1_UNIFOLM_36 because the action lives in a token domain instead of joint
    angles -- needs its own projector slab.
    """


# Embodiment tag string: to projector index in the Action Expert Module.
# Existing tags keep their historical indices so checkpoints and downstream
# code remain compatible. New embodiments receive previously unused indices.
EMBODIMENT_TAG_MAPPING = {
    # Stage-2 DiT4DiT embodiments (contiguous low indices for clarity)
    EmbodimentTag.GR1.value: 0,
    EmbodimentTag.G1_DEX3_Upper.value: 1,
    EmbodimentTag.G1_DEX1_Upper.value: 2,
    EmbodimentTag.G1_DEX3_WBC.value: 3,
    EmbodimentTag.G1_DEX3_WBC_SIM.value: 5,
    EmbodimentTag.G1_DEX1_WBC.value: 4,
    EmbodimentTag.G1_UNIFOLM_36.value: 6,
    EmbodimentTag.G1_UNIFOLM_MOTION_TOKEN_64.value: 7,
    EmbodimentTag.G1_DEX3_HEAD_WBC.value: 8,
    # Legacy tags (kept for backward compatibility with existing configs/ckpts)
    EmbodimentTag.OXE_DROID.value: 17,
    EmbodimentTag.OXE_BRIDGE.value: 18,
    EmbodimentTag.OXE_RT1.value: 19,
    # EmbodimentTag.GR1.value: 24,
    EmbodimentTag.FRANKA.value: 25,
    EmbodimentTag.AGIBOT_GENIE1.value: 26,
    EmbodimentTag.NEW_EMBODIMENT.value: 31,
}

# Robot type to embodiment tag mapping
ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "libero_franka": EmbodimentTag.FRANKA,
    "oxe_droid": EmbodimentTag.OXE_DROID,
    "oxe_bridge": EmbodimentTag.OXE_BRIDGE,
    "oxe_rt1": EmbodimentTag.OXE_RT1,
    "demo_sim_franka_delta_joints": EmbodimentTag.FRANKA,
    "custom_robot_config": EmbodimentTag.NEW_EMBODIMENT,
    "fourier_gr1_arms_waist": EmbodimentTag.GR1,
    "robotwin50": EmbodimentTag.NEW_EMBODIMENT,
    "g1_body29_aloha_arms_only": EmbodimentTag.G1_DEX1_Upper,
    "g1_body29_aloha_wbc": EmbodimentTag.G1_DEX1_WBC,
    "g1_robocoin": EmbodimentTag.G1_DEX3_Upper,
    "g1_psi_real": EmbodimentTag.G1_DEX3_WBC,
    "g1_psi_sim": EmbodimentTag.G1_DEX3_WBC_SIM,
    "g1_dex3_head_wbc": EmbodimentTag.G1_DEX3_HEAD_WBC,
    "g1_ttt_pretrain_rs_view": EmbodimentTag.G1_DEX3_HEAD_WBC,
    "g1_ttt_pretrain_egocentric_stereo": EmbodimentTag.G1_DEX3_HEAD_WBC,
    "g1_ttt_pretrain_head_stereo": EmbodimentTag.G1_DEX3_HEAD_WBC,
    "g1_unifolm": EmbodimentTag.G1_UNIFOLM_36,
    "g1_unifolm_motion_token": EmbodimentTag.G1_UNIFOLM_MOTION_TOKEN_64,
    "g1_cus_sonic_token": EmbodimentTag.G1_UNIFOLM_MOTION_TOKEN_64,
}
