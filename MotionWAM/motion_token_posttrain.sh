#!/usr/bin/env bash
# Stage-2 single-embodiment smoke test for the new motion-token target.
#
# Same backbone setup as debug_action_posttrain.sh, but:
#   - data_mix=unifolm_wbt_motion_token
#       => UnifoLM_WBT_moto/G1_WBT_Brainco_Collect_Plates_Into_Dishwasher only
#   - robot_type=g1_unifolm_motion_token
#       => EmbodimentTag.G1_UNIFOLM_MOTION_TOKEN_64 (idx 7)
#   - 64-dim action.motion_token zero-padded to max_action_dim=66
#       (yaml: framework.action_model.action_dim=66, datasets.vla_data.max_action_dim=66)
#
# Backbone-only weights come from stage-1 video pretrain. The action head is
# brand new at action_dim=66, so no checkpoint shape conflict.

set -euo pipefail

# --- credentials & path ------------------------------------------------------
# Configure WANDB_API_KEY in the environment before enabling online W&B logging.
export PYTHONPATH=$(pwd)
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=5

# --- paths -------------------------------------------------------------------
Framework_name=DiT4DiT
base_vlm=/data/nas_ray/project/rx/model/Cosmos-Predict2.5-2B
DIT_TYPE="DiT-B"

data_root_dir=/data/nas_ray/project/rx/dataset
data_mix=all_data

pretrained_ckpt=/data/nas_ray/home/teli.ma/Code/DiT4DiT/playground/Checkpoints_pretrain/dit4dit_pretrain_v1/final_model/pytorch_model.pt

freeze_module_list="backbone_interface.extractor.text_encoder,backbone_interface.extractor.vae"
# freeze_module_list="backbone_interface"

# --- run id / output ---------------------------------------------------------
run_root_dir=./ckpts
run_id=debug_motion_token

output_dir=${run_root_dir}/${run_id}
mkdir -p ${output_dir}
cp "$0" "${output_dir}/"

# --- launch ------------------------------------------------------------------
/opt/miniforge/envs/starvla/bin/accelerate launch \
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes 1 \
  DiT4DiT/training/train.py \
  --config_yaml ./DiT4DiT/config/action_pretrain/mixture_action_posttrain.yaml \
  --framework.name ${Framework_name} \
  --framework.cosmos25.base_model ${base_vlm} \
  --framework.action_model.action_model_type ${DIT_TYPE} \
  --datasets.vla_data.data_root_dir ${data_root_dir} \
  --datasets.vla_data.data_mix ${data_mix} \
  --datasets.vla_data.per_device_batch_size 1 \
  --trainer.freeze_modules ${freeze_module_list} \
  --trainer.pretrained_checkpoint ${pretrained_ckpt} \
  --trainer.reload_modules backbone_interface \
  --trainer.max_train_steps 100000 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 1 \
  --trainer.eval_interval 1000000 \
  --trainer.num_warmup_steps 5000 \
  --trainer.learning_rate.base 1e-5 \
  --trainer.learning_rate.backbone_interface 1e-5 \
  --trainer.learning_rate.action_model 1e-4 \
  --trainer.loss_scale.future_video 1.0 \
  --trainer.loss_scale.future_video_warmup_steps 10000 \
  --trainer.loss_scale.future_video_start 0.2 \
  --framework.cosmos25.extract_layer 17 \
  --framework.cosmos25.flow_matching.time_distribution uniform \
  --framework.cosmos25.flow_matching.high_sigma_ratio null \
  --framework.cosmos25.flow_matching.high_sigma_min null \
  --trainer.framework.cosmos25.conditional_frame_timestep 0.0001 \
  --run_root_dir ${run_root_dir} \
  --run_id ${run_id} \
  --wandb_project DiT4DiT_motion_token_sec_pretrain \
  --wandb_entity jiazheng \
