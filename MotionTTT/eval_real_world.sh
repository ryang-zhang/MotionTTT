#!/bin/bash

# Evaluation script for DiT4DiT models trained with run_real.sh
# Usage: bash eval_real.sh

export PYTHONPATH=$(pwd)
export CUDA_VISIBLE_DEVICES=0

# ============== Configuration ==============
# Dataset configuration
data_root=/data/nas_ray/project/rx/dataset/real_robot/sonic
dataset_name=pnp_bottle_latent


# Evaluation parameters
action_horizon=50
num_trajs=1           # Number of trajectories to evaluate
start_traj=0          # Starting trajectory index
steps_per_traj=300    # Max steps per trajectory

# Output configuration
output_dir=.



# ============== Run Evaluation ==============
python eval_policy.py \
    --model_path ckpts/cfm_pretrain_v2/dit4dit_bottle_cfm_8g_bs8_step14k_warm700_vlm1e-5_ahead1e-4_v2_pretrain/final_model/pytorch_model.pt \
    --dataset_path "${data_root}/${dataset_name}" \
    --data_config g1_cus_sonic_token \
    --embodiment_tag g1_unifolm_motion_token_64 \
    --action_horizon ${action_horizon} \
    --trajs ${num_trajs} \
    --start_traj ${start_traj} \
    --steps ${steps_per_traj} \
    --save_plot_path test.png \
    --modality_keys motion_token left_gripper right_gripper \
    --video_backend decord \
    --lerobot_version v2.0
