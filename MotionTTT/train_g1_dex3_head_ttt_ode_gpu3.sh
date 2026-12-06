#!/usr/bin/env bash
set -euo pipefail

# Strictly isolated uv-only launcher for MotionTTT-ODE 4-min curriculum on gpu3 (8x RTX A6000 48 GB).
source /mnt/ssd2/ruiyangz/Yuming/activate_uv.sh

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WANDB_MODE="${WANDB_MODE:-offline}"

script_path="$(realpath -- "${BASH_SOURCE[0]}")"
script_dir="$(dirname -- "${script_path}")"
cd -- "${script_dir}"

export PYTHONPATH="${script_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export DIT4DIT_DEEPSPEED_CONFIG="${script_dir}/DiT4DiT/config/deepseeds/ds_config_ga4.yaml"

config_yaml="${CONFIG_YAML:-${script_dir}/DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_ode_k8_gpu3.yaml}"
config_values="$(python - "${config_yaml}" << "PYCONFIG"
import sys
from omegaconf import OmegaConf

cfg = OmegaConf.load(sys.argv[1])
print(int(cfg.datasets.vla_data.per_device_batch_size))
print(int(cfg.trainer.gradient_accumulation_steps))
ckpt = cfg.trainer.pretrained_checkpoint
print("" if ckpt is None else str(ckpt))
print(str(cfg.run_id))
PYCONFIG
)"
mapfile -t launch_config_values <<< "${config_values}"

num_processes="${NUM_PROCESSES:-8}"
per_device_batch_size="${PER_DEVICE_BATCH_SIZE:-${launch_config_values[0]}}"
gradient_accumulation_steps="${GRADIENT_ACCUMULATION_STEPS:-${launch_config_values[1]}}"
global_batch_size=$((per_device_batch_size * num_processes * gradient_accumulation_steps))
if (( global_batch_size != 16 && global_batch_size != 32 && global_batch_size != 64 )); then
  echo "Launcher expects global batch 16 or 64 (got ${global_batch_size}: B=${per_device_batch_size}, P=${num_processes}, GA=${gradient_accumulation_steps})." >&2
  exit 2
fi

dataset_rel="${TTT_PRETRAIN_DATASET_REL:-ttt_pretrain}"
base_vlm="${BASE_VLM:-/mnt/ssd2/ruiyangz/Yuming/trained_models/Cosmos-Predict2.5-2B}"
prompt_embeds_path="${PROMPT_EMBEDS_PATH:-/mnt/ssd2/ruiyangz/Yuming/trained_models/prompt_cache/cosmos25_ttt_pretrain_rbc_seq512_bf16}"
data_root_dir="${TTT_PRETRAIN_DATA_ROOT:-/mnt/ssd2/ruiyangz/Yuming/data}"
dataset_dir="${data_root_dir%/}/${dataset_rel}"

run_root_dir="${RUN_ROOT_DIR:-/mnt/ssd2/ruiyangz/Yuming/checkpoints}"
run_stamp="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
run_id="${RUN_ID:-${launch_config_values[3]}_${run_stamp}}"
pretrained_ckpt="${PRETRAINED_CKPT:-${launch_config_values[2]}}"
output_dir="${run_root_dir}/${run_id}"

if [[ -z "${pretrained_ckpt}" || ! -f "${pretrained_ckpt}" ]]; then
  echo "Pretrained checkpoint not found: ${pretrained_ckpt}" >&2
  exit 2
fi
if [[ ! -d "${dataset_dir}" ]]; then
  echo "Dataset not found: ${dataset_dir}" >&2
  exit 2
fi
if [[ ! -f "${prompt_embeds_path}/manifest.json" ]]; then
  echo "Prompt cache manifest not found: ${prompt_embeds_path}/manifest.json" >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "Refusing to reuse existing output directory: ${output_dir}" >&2
  exit 2
fi

mkdir -p -- "${output_dir}"
cp -- "${script_path}" "${output_dir}/"
cp -- "${config_yaml}" "${output_dir}/"

echo "=== Launching MotionTTT-ODE on gpu3 ==="
echo "Python:     $(which python)"
echo "Config:     ${config_yaml}"
echo "Run ID:     ${run_id}"
echo "Output Dir: ${output_dir}"
echo "Pretrained: ${pretrained_ckpt}"
echo "Batch:      ${num_processes} GPUs x B=${per_device_batch_size} x GA=${gradient_accumulation_steps} = GB ${global_batch_size}"

accelerate launch \
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2_ga4.yaml \
  --num_processes "${num_processes}" \
  DiT4DiT/training/train.py \
  --config_yaml "${config_yaml}" \
  --framework.cosmos25.base_model "${base_vlm}" \
  --framework.cosmos25.prompt_embeds_path "${prompt_embeds_path}" \
  --datasets.vla_data.data_root_dir "${data_root_dir}" \
  --datasets.vla_data.dataset_collection_rel "${dataset_rel}" \
  --datasets.vla_data.per_device_batch_size "${per_device_batch_size}" \
  --trainer.gradient_accumulation_steps "${gradient_accumulation_steps}" \
  --trainer.pretrained_checkpoint "${pretrained_ckpt}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}" \
  --wandb_project "${WANDB_PROJECT:-MotionTTT_ODE_4min_gpu3}" \
  --wandb_entity "${WANDB_ENTITY:-offline}" \
  "$@"
