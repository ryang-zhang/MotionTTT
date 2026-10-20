#!/usr/bin/env bash
set -euo pipefail

# Hyperparameter-search launcher for the fixed-seed SIMPLE A.5 5% subset.
# Run it from the ``ttt`` conda environment so accelerate and the project
# dependencies resolve consistently: ``conda activate ttt``.
g1_script_path="$(realpath -- "${BASH_SOURCE[0]}")"
g1_script_dir="$(dirname -- "${g1_script_path}")"
workspace_root="$(cd -- "${g1_script_dir}/../.." && pwd)"
cd -- "${g1_script_dir}"

export PYTHONPATH="${g1_script_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DIT4DIT_DEEPSPEED_CONFIG="${g1_script_dir}/DiT4DiT/config/deepseeds/ds_config_ga4.yaml"
gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS:-4}"
export DIT4DIT_GRADIENT_ACCUMULATION_STEPS="${gradient_accumulation_steps}"
export WANDB_MODE="${WANDB_MODE:-offline}"

framework_name="DiT4DiT"
base_vlm="${BASE_VLM:-${workspace_root}/trained_models/Cosmos-Predict2.5-2B}"
freeze_module_list="${FREEZE_MODULES:-backbone_interface.extractor.text_encoder,backbone_interface.extractor.vae}"
dit_type="${DIT_TYPE:-DiT-B}"
data_root_dir="${DATA_ROOT_DIR:-/home/ruiyangz/eval/data}"
data_mix="${DATA_MIX:-simple_a5_5pct}"
simple_task_indices="${SIMPLE_TASK_INDICES:-[0,1,2,5,6,7,9,10,11,12,13,14,16,17,18,23]}"

# Keep the same interface as the stage-2 Psi checkpoint and the full SIMPLE
# launcher.  The action config currently constructs a 50-step target/mask.
action_horizon="${ACTION_HORIZON:-50}"
future_action_window_size="${FUTURE_ACTION_WINDOW_SIZE:-49}"
action_video_freq_ratio="${ACTION_VIDEO_FREQ_RATIO:-4}"

run_root_dir="${RUN_ROOT_DIR:-${g1_script_dir}/ckpts}"
run_id="${RUN_ID:-dit4dit_psi_simple_a5_5pct_4g_bs4_ga4_step300_rep1_ah${action_horizon}}"
pretrained_ckpt="${PRETRAINED_CKPT:-${workspace_root}/trained_models/pretrain/stage2_psi0/final_model/pytorch_model.pt}"
per_device_batch_size="${PER_DEVICE_BATCH_SIZE:-2}"
max_train_steps="${MAX_TRAIN_STEPS:-300}"
repeated_diffusion_steps="${REPEATED_DIFFUSION_STEPS:-4}"
warmup_steps="${WARMUP_STEPS:-100}"
save_interval="${SAVE_INTERVAL:-500}"
eval_interval="${EVAL_INTERVAL:-250}"
logging_frequency="${LOGGING_FREQUENCY:-10}"
num_processes="${NUM_PROCESSES:-4}"
flow_time_distribution="${FLOW_TIME_DISTRIBUTION:-uniform}"
flow_high_sigma_ratio="${FLOW_HIGH_SIGMA_RATIO:-null}"
flow_high_sigma_min="${FLOW_HIGH_SIGMA_MIN:-null}"
base_lr="${BASE_LR:-3e-5}"
backbone_lr="${BACKBONE_LR:-1e-5}"
action_lr="${ACTION_LR:-1e-4}"
reload_modules="${RELOAD_MODULES:-}"
resume_training="${RESUME_TRAINING:-0}"

if [[ ! -f "${base_vlm}/model_index.json" ]]; then
  echo "Cosmos base model not found: ${base_vlm}" >&2
  exit 2
fi
if [[ ! -f "${pretrained_ckpt}" ]]; then
  echo "Pretrained checkpoint not found: ${pretrained_ckpt}" >&2
  exit 2
fi
subset_dataset="${data_root_dir}/simple-a5-5pct"
if [[ "${data_mix}" == "simple_a5_5pct" && ! -f "${subset_dataset}/meta/info.json" ]]; then
  echo "5% SIMPLE subset not found: ${subset_dataset}" >&2
  echo "Run tools/create_simple_a5_5pct.py first." >&2
  exit 2
fi

output_dir="${run_root_dir}/${run_id}"

train_cmd=(
  accelerate launch
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2_ga4.yaml
  --num_processes "${num_processes}"
  DiT4DiT/training/train.py
  --config_yaml ./DiT4DiT/config/real_robot/dit4dit_g1.yaml
  --framework.name "${framework_name}"
  --framework.cosmos25.base_model "${base_vlm}"
  --framework.action_model.action_model_type "${dit_type}"
  --framework.action_model.action_horizon "${action_horizon}"
  --framework.action_model.future_action_window_size "${future_action_window_size}"
  --framework.cosmos25.flow_matching.time_distribution "${flow_time_distribution}"
  --framework.cosmos25.flow_matching.high_sigma_ratio "${flow_high_sigma_ratio}"
  --framework.cosmos25.flow_matching.high_sigma_min "${flow_high_sigma_min}"
  --datasets.vla_data.data_root_dir "${data_root_dir}"
  --datasets.vla_data.data_mix "${data_mix}"
  --datasets.vla_data.allowed_task_indices "${simple_task_indices}"
  --datasets.vla_data.action_video_freq_ratio "${action_video_freq_ratio}"
  --datasets.vla_data.per_device_batch_size "${per_device_batch_size}"
  --trainer.freeze_modules "${freeze_module_list}"
  --trainer.pretrained_checkpoint "${pretrained_ckpt}"
  --trainer.reload_modules "${reload_modules}"
  --trainer.max_train_steps "${max_train_steps}"
  --trainer.num_warmup_steps "${warmup_steps}"
  --trainer.gradient_accumulation_steps "${gradient_accumulation_steps}"
  --trainer.repeated_diffusion_steps "${repeated_diffusion_steps}"
  --trainer.save_interval "${save_interval}"
  --trainer.logging_frequency "${logging_frequency}"
  --trainer.eval_interval "${eval_interval}"
  --trainer.learning_rate.base "${base_lr}"
  --trainer.learning_rate.backbone_interface "${backbone_lr}"
  --trainer.learning_rate.action_model "${action_lr}"
  --run_root_dir "${run_root_dir}"
  --run_id "${run_id}"
  --wandb_project DiT4DiT_playground
  --wandb_entity jiazheng
  --framework.cosmos25.extract_layer 17
)

# Set RESUME_TRAINING=1 to restore the newest SAVE_INTERVAL checkpoint in the
# same RUN_ID directory, including optimizer, scheduler, dataloader, and RNG.
if [[ "${resume_training}" == "1" || "${resume_training,,}" == "true" ]]; then
  train_cmd+=(--trainer.is_resume true)
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'DRY_RUN:'
  printf ' %q' "${train_cmd[@]}"
  printf '\n'
  exit 0
fi

mkdir -p -- "${output_dir}"
cp -- "${g1_script_path}" "${output_dir}/"

"${train_cmd[@]}"
