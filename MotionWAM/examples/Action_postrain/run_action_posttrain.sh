#!/usr/bin/env bash
# Stage-2 multi-embodiment action posttraining.
#
# Config: DiT4DiT/config/action_pretrain/mixture_action_posttrain.yaml
#   - framework.cosmos25.training: joint            (action + future-video)
#   - framework.action_model.multi_embodiment: true (CategorySpecificMLP per embodiment)
#   - dataset_py: lerobot_datasets, data_mix: all_data
#     (note: this is the OLD lerobot path; uses DATASET_NAMED_MIXTURES["all_data"]
#      which now expands to g1_teleop_tabletop + g1_teleop_wbc + robocoin_g1
#      + psi_real + psi_sim + unifolm_wbt; humanoid_everyday is commented out.)
#
# Backbone is initialized from the stage-1 video-only checkpoint via
# trainer.pretrained_checkpoint + trainer.reload_modules=["backbone_interface"].

set -euo pipefail

# --- credentials & path ------------------------------------------------------
# Configure WANDB_API_KEY in the environment before enabling online W&B logging.
export PYTHONPATH=$(pwd)
export WANDB_MODE=${WANDB_MODE:-online}

# --- paths -------------------------------------------------------------------
Framework_name=DiT4DiT
base_vlm=/data/nas_ray/project/rx/model/Cosmos-Predict2.5-2B
DIT_TYPE="DiT-B"

# Root containing the LeRobot-style task subdirectories referenced from
# DATASET_NAMED_MIXTURES["all_data"] (paths like real_robot/..., RoboCOIN/...,
# psi/real/..., psi/simple/..., UnifoLM_WBT_teli_v2/...).
data_root_dir=/data/nas_ray/project/rx/dataset
data_mix=all_data

# Stage-1 video-pretrain checkpoint to seed the Cosmos backbone.
# Only `backbone_interface` is reloaded; action head & DiT trunk are fresh.
pretrained_ckpt=/data/nas_ray/home/teli.ma/Code/DiT4DiT/playground/Checkpoints_pretrain/dit4dit_pretrain_v1/final_model/pytorch_model.pt

# Freeze the heavy frozen pieces of the backbone (text encoder + VAE);
# DiT trunk + action head remain trainable.
freeze_module_list="backbone_interface.extractor.text_encoder,backbone_interface.extractor.vae"

# --- run id / output ---------------------------------------------------------
run_root_dir=./ckpts
run_id=dit4dit_action_posttrain_v1

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
# Snapshot this script into the run dir for reproducibility.
cp "$0" "${output_dir}/"

# --- launch ------------------------------------------------------------------
# Single-node 8-GPU launch by default. For multi-node (e.g. ray worker fleet),
# replace `--num_processes 8` with the cluster's chosen world size and set
# the appropriate accelerate / deepspeed multi-node flags upstream.
accelerate launch \
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 8 \
  DiT4DiT/training/train.py \
  --config_yaml ./DiT4DiT/config/action_pretrain/mixture_action_posttrain.yaml \
  --framework.name ${Framework_name} \
  --framework.cosmos25.base_model ${base_vlm} \
  --framework.action_model.action_model_type ${DIT_TYPE} \
  --datasets.vla_data.data_root_dir ${data_root_dir} \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 8 \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.pretrained_checkpoint ${pretrained_ckpt} \
  --trainer.reload_modules backbone_interface \
  --trainer.max_train_steps 100000 \
  --trainer.save_interval 5000 \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval 1000000 \
  --trainer.num_warmup_steps 2000 \
  --trainer.learning_rate.base 1e-5 \
  --trainer.learning_rate.backbone_interface 1e-5 \
  --trainer.learning_rate.action_model 1e-4 \
  --framework.cosmos25.extract_layer 17 \
  --framework.cosmos25.flow_matching.time_distribution uniform \
  --framework.cosmos25.flow_matching.high_sigma_ratio null \
  --framework.cosmos25.flow_matching.high_sigma_min null \
  --trainer.framework.cosmos25.conditional_frame_timestep 0.0001 \
  --datasets.vla_data.action_video_freq_ratio 2 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project DiT4DiT_action_posttrain \
  --wandb_entity jiazheng \

