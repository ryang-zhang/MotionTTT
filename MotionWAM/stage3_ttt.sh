#!/usr/bin/env bash

# Local Stage-3 launcher for the `ttt` conda environment.
# Override any uppercase variable below from the shell when needed, e.g.:
#   DATA_ROOT_DIR=/path/to/sonic PER_DEVICE_BATCH_SIZE=1 bash stage3_ttt.sh

set -euo pipefail

CHECK_ONLY=false
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=true
  shift
fi
[[ $# -eq 0 ]] || { echo "Usage: $0 [--check]" >&2; exit 2; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TTT_PREFIX="${TTT_PREFIX:-/home/ruiyangz/miniconda3/envs/ttt}"
ACCELERATE_BIN="${ACCELERATE_BIN:-${TTT_PREFIX}/bin/accelerate}"

BASE_VLM="${BASE_VLM:-/home/ruiyangz/motionwam/trained_models/Cosmos-Predict2.5-2B}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-/home/ruiyangz/motionwam/trained_models/pretrain/stage2_psi0/final_model/pytorch_model.pt}"
DATA_ROOT_DIR="${DATA_ROOT_DIR:-/home/ruiyangz/motionwam/data/real_robot/sonic}"
DATA_MIX="${DATA_MIX:-sonic_pnp_bottle}"

NUM_PROCESSES="${NUM_PROCESSES:-8}"
# The original stage3.sh uses 8 per GPU. A synthetic joint forward/backward
# peaked at 28 GiB for batch 1 and 34 GiB for batch 2 on this 48 GiB A6000;
# use 1 here to leave room for DeepSpeed optimizer state and real data.
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-14000}"
RUN_ROOT_DIR="${RUN_ROOT_DIR:-${REPO_ROOT}/ckpts}"
RUN_ID="${RUN_ID:-dit4dit_bottle_stage3_ttt}"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_MODE="${WANDB_MODE:-offline}"

[[ -x "${ACCELERATE_BIN}" ]] || { echo "Missing accelerate executable: ${ACCELERATE_BIN}" >&2; exit 1; }
[[ -f "${BASE_VLM}/model_index.json" ]] || { echo "Cosmos model is incomplete or missing: ${BASE_VLM}" >&2; exit 1; }
for required_model_file in \
  text_encoder/model-00001-of-00004.safetensors \
  text_encoder/model-00002-of-00004.safetensors \
  text_encoder/model-00003-of-00004.safetensors \
  text_encoder/model-00004-of-00004.safetensors \
  transformer/diffusion_pytorch_model.safetensors \
  vae/diffusion_pytorch_model.safetensors; do
  [[ -f "${BASE_VLM}/${required_model_file}" ]] || {
    echo "Cosmos model download is not complete: ${BASE_VLM}/${required_model_file}" >&2
    exit 1
  }
done
[[ -f "${PRETRAINED_CKPT}" ]] || { echo "Missing pretrained checkpoint: ${PRETRAINED_CKPT}" >&2; exit 1; }
[[ -d "${DATA_ROOT_DIR}/pnp_bottle_latent" ]] || {
  echo "Missing Stage-3 dataset directory: ${DATA_ROOT_DIR}/pnp_bottle_latent" >&2
  echo "Set DATA_ROOT_DIR to the directory containing pnp_bottle_latent." >&2
  exit 1
}

if [[ "${CHECK_ONLY}" == true ]]; then
  echo "Stage-3 paths and executables are present; dataset contents were not inspected."
  exit 0
fi

mkdir -p "${RUN_ROOT_DIR}/${RUN_ID}"
cp "${BASH_SOURCE[0]}" "${RUN_ROOT_DIR}/${RUN_ID}/"

cd "${REPO_ROOT}"
exec "${ACCELERATE_BIN}" launch \
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2.yaml \
  --num_processes "${NUM_PROCESSES}" \
  DiT4DiT/training/train.py \
  --config_yaml DiT4DiT/config/action_pretrain/mixture_action_posttrain.yaml \
  --framework.name DiT4DiT \
  --framework.cosmos25.base_model "${BASE_VLM}" \
  --framework.action_model.action_model_type DiT-B \
  --framework.action_model.action_horizon 50 \
  --framework.action_model.future_action_window_size 49 \
  --datasets.vla_data.data_root_dir "${DATA_ROOT_DIR}" \
  --datasets.vla_data.data_mix "${DATA_MIX}" \
  --datasets.vla_data.per_device_batch_size "${PER_DEVICE_BATCH_SIZE}" \
  --trainer.freeze_modules backbone_interface.extractor.text_encoder,backbone_interface.extractor.vae \
  --trainer.pretrained_checkpoint "${PRETRAINED_CKPT}" \
  --trainer.reload_modules backbone_interface \
  --trainer.max_train_steps "${MAX_TRAIN_STEPS}" \
  --trainer.num_warmup_steps 700 \
  --trainer.save_interval 10000 \
  --trainer.logging_frequency 10 \
  --trainer.eval_interval 200000 \
  --trainer.learning_rate.base 3e-5 \
  --trainer.learning_rate.backbone_interface 1e-5 \
  --trainer.learning_rate.action_model 1e-4 \
  --run_root_dir "${RUN_ROOT_DIR}" \
  --run_id "${RUN_ID}" \
  --wandb_project DiT4DiT_sonic \
  --wandb_entity "${WANDB_ENTITY:-local}" \
  --framework.cosmos25.extract_layer 17
