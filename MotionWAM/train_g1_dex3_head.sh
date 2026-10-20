#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")"
script_dir="$(dirname -- "${script_path}")"
cd -- "${script_dir}"

export PYTHONPATH="${script_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DIT4DIT_DEEPSPEED_CONFIG="${script_dir}/DiT4DiT/config/deepseeds/ds_config_ga4.yaml"
export DIT4DIT_GRADIENT_ACCUMULATION_STEPS=4
export WANDB_MODE="${WANDB_MODE:-offline}"

dataset_rel="${G1_DEX3_HEAD_DATASET_REL:-real_robot/pico_head2d}"
if [[ "${dataset_rel}" = /* || "${dataset_rel}" == *".."* ]]; then
  echo "G1_DEX3_HEAD_DATASET_REL must be a safe relative path: ${dataset_rel}" >&2
  exit 2
fi
export G1_DEX3_HEAD_DATASET_REL="${dataset_rel}"

framework_name=DiT4DiT
base_vlm="${BASE_VLM:-/home/ruiyangz/motionwam/trained_models/Cosmos-Predict2.5-2B}"
freeze_module_list="${FREEZE_MODULES:-backbone_interface}"
dit_type=DiT-B
data_root_dir="${G1_DEX3_HEAD_DATA_ROOT:-/home/ruiyangz/motionwam/data}"
data_mix=g1_dex3_head
dataset_dir="${data_root_dir%/}/${dataset_rel}"

# pico_head2d contains 2 episodes / 2222 frames at 50 Hz.  Keep this first
# adaptation conservative; each value can be overridden without editing the
# launcher when a larger dataset is available.
max_train_steps="${MAX_TRAIN_STEPS:-2000}"
num_warmup_steps="${NUM_WARMUP_STEPS:-200}"
save_interval="${SAVE_INTERVAL:-250}"
eval_interval="${EVAL_INTERVAL:-250}"
action_model_lr="${ACTION_MODEL_LR:-5e-5}"

run_root_dir="${RUN_ROOT_DIR:-${script_dir}/ckpts_g1_dex3_head}"
run_stamp="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
run_id="${RUN_ID:-dit4dit_g1_dex3_head_pico0920_a38_s68_uniform_${run_stamp}}"
pretrained_ckpt="${PRETRAINED_CKPT:-/home/ruiyangz/motionwam/trained_models/pretrain/stage2_psi0_a38_s68/final_model/pytorch_model.pt}"
output_dir="${run_root_dir}/${run_id}"

if [[ ! -d "${dataset_dir}" ]]; then
  echo "Dataset not found: ${dataset_dir}" >&2
  exit 2
fi
for required_file in meta/info.json meta/modality.json meta/stats.json; do
  if [[ ! -f "${dataset_dir}/${required_file}" ]]; then
    echo "Dataset metadata not found: ${dataset_dir}/${required_file}" >&2
    exit 2
  fi
done
if [[ ! -f "${pretrained_ckpt}" ]]; then
  echo "Expanded checkpoint not found: ${pretrained_ckpt}" >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "Refusing to reuse existing output directory: ${output_dir}" >&2
  exit 2
fi

mkdir -p -- "${output_dir}"
cp -- "${script_path}" "${output_dir}/"

accelerate launch \
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2_ga4.yaml \
  --num_processes 8 \
  DiT4DiT/training/train.py \
  --config_yaml DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc.yaml \
  --framework.name "${framework_name}" \
  --framework.cosmos25.base_model "${base_vlm}" \
  --framework.cosmos25.flow_matching.time_distribution uniform \
  --framework.action_model.action_model_type "${dit_type}" \
  --framework.action_model.action_dim 38 \
  --framework.action_model.state_dim 68 \
  --framework.action_model.action_horizon 50 \
  --framework.action_model.future_action_window_size 49 \
  --datasets.vla_data.data_root_dir "${data_root_dir}" \
  --datasets.vla_data.data_mix "${data_mix}" \
  --datasets.vla_data.max_action_dim 38 \
  --datasets.vla_data.max_state_dim 68 \
  --datasets.vla_data.per_device_batch_size 2 \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.pretrained_checkpoint "${pretrained_ckpt}" \
  --trainer.max_train_steps "${max_train_steps}" \
  --trainer.num_warmup_steps "${num_warmup_steps}" \
  --trainer.gradient_accumulation_steps 4 \
  --trainer.save_interval "${save_interval}" \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval "${eval_interval}" \
  --trainer.learning_rate.base 3e-5 \
  --trainer.learning_rate.backbone_interface 1e-5 \
  --trainer.learning_rate.action_model "${action_model_lr}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}" \
  --wandb_project "${WANDB_PROJECT:-DiT4DiT_g1_dex3_head}" \
  --wandb_entity "${WANDB_ENTITY:-offline}" \
  --framework.cosmos25.extract_layer 17
