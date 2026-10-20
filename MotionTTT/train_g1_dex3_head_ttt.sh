#!/usr/bin/env bash
set -euo pipefail

script_path="$(realpath -- "${BASH_SOURCE[0]}")"
script_dir="$(dirname -- "${script_path}")"
cd -- "${script_dir}"

export PYTHONPATH="${script_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DIT4DIT_DEEPSPEED_CONFIG="${script_dir}/DiT4DiT/config/deepseeds/ds_config_ga4.yaml"
export WANDB_MODE="${WANDB_MODE:-offline}"

num_processes="${NUM_PROCESSES:-8}"

dataset_rel="${TTT_PRETRAIN_DATASET_REL:-ttt_pretrain}"
if [[ "${dataset_rel}" = /* || "${dataset_rel}" == *".."* ]]; then
  echo "TTT_PRETRAIN_DATASET_REL must be a safe relative path: ${dataset_rel}" >&2
  exit 2
fi

base_vlm="${BASE_VLM:-/home/ruiyangz/motionwam/trained_models/Cosmos-Predict2.5-2B}"
prompt_embeds_path="${PROMPT_EMBEDS_PATH:-/home/ruiyangz/motionwam/trained_models/prompt_cache/cosmos25_ttt_pretrain_seq512_bf16}"
data_root_dir="${TTT_PRETRAIN_DATA_ROOT:-/home/ruiyangz/motionwam/data}"
dataset_dir="${data_root_dir%/}/${dataset_rel}"

run_root_dir="${RUN_ROOT_DIR:-${script_dir}/ckpts_g1_dex3_head_ttt}"
run_stamp="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
run_id="${RUN_ID:-motionttt_stage1_k16_ditb_${run_stamp}}"
# Continue from the K=8 run scheduled/started for this experiment; PRETRAINED_CKPT can override this path.
pretrained_ckpt="${PRETRAINED_CKPT:-${script_dir}/ckpts_g1_dex3_head_ttt/motionttt_stage1_k8_ditb_20261016_172647/final_model/pytorch_model.pt}"
output_dir="${run_root_dir}/${run_id}"

if [[ ! -d "${dataset_dir}" ]]; then
  echo "Dataset not found: ${dataset_dir}" >&2
  exit 2
fi
leaf_count="$(find "${dataset_dir}" -path '*/meta/info.json' -type f | wc -l)"
if (( leaf_count == 0 )); then
  echo "No LeRobot dataset leaves found below: ${dataset_dir}" >&2
  exit 2
fi
if [[ ! -f "${pretrained_ckpt}" ]]; then
  echo "Expanded checkpoint not found: ${pretrained_ckpt}" >&2
  exit 2
fi
if [[ ! -f "${prompt_embeds_path}/manifest.json" ]]; then
  echo "Complete sharded prompt cache not found: ${prompt_embeds_path}/manifest.json" >&2
  echo "Generate it before training with:" >&2
  echo "  python precompute_prompt_embeds.py --base_model ${base_vlm} --dataset_root ${dataset_dir} --output_path ${prompt_embeds_path}" >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "Refusing to reuse existing output directory: ${output_dir}" >&2
  exit 2
fi

mkdir -p -- "${output_dir}"
cp -- "${script_path}" "${output_dir}/"
cp -- DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt.yaml "${output_dir}/"

accelerate_args=(
  launch
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2_ga4.yaml
  --num_processes "${num_processes}"
  DiT4DiT/training/train.py
  --config_yaml DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt.yaml
  --framework.cosmos25.base_model "${base_vlm}"
  --framework.cosmos25.prompt_embeds_path "${prompt_embeds_path}"
  --datasets.vla_data.data_root_dir "${data_root_dir}"
  --datasets.vla_data.dataset_collection_rel "${dataset_rel}"
  --trainer.pretrained_checkpoint "${pretrained_ckpt}"
  --run_root_dir "${run_root_dir}"
  --run_id "${run_id}"
  --wandb_project "${WANDB_PROJECT:-MotionTTT_g1_dex3_head}"
  --wandb_entity "${WANDB_ENTITY:-offline}"
)
accelerate "${accelerate_args[@]}"
