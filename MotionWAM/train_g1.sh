#!/usr/bin/env bash
set -euo pipefail

# This launcher lives in the inner MotionWAM checkout. Derive the shared
# workspace from the script location so it can be started from any directory.
g1_script_path="$(realpath -- "${BASH_SOURCE[0]}")"
g1_script_dir="$(dirname -- "${g1_script_path}")"
workspace_root="$(cd -- "${g1_script_dir}/../.." && pwd)"
cd -- "${g1_script_dir}"

export PYTHONPATH="${g1_script_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DIT4DIT_DEEPSPEED_CONFIG="${g1_script_dir}/DiT4DiT/config/deepseeds/ds_config_ga4.yaml"
export DIT4DIT_GRADIENT_ACCUMULATION_STEPS=4
export WANDB_MODE="${WANDB_MODE:-offline}"

framework_name="DiT4DiT"
python_bin="${PYTHON_BIN:-/home/ruiyangz/miniconda3/envs/ttt/bin/python}"
base_vlm="${BASE_VLM:-${workspace_root}/trained_models/Cosmos-Predict2.5-2B}"
cache_text_features="${CACHE_TEXT_FEATURES:-1}"
feature_forward_no_grad="${FEATURE_FORWARD_NO_GRAD:-true}"
feature_early_exit="${FEATURE_EARLY_EXIT:-true}"
dit_type="${DIT_TYPE:-DiT-B}"
data_root_dir="${DATA_ROOT_DIR:-/home/ruiyangz/eval/data}"
# SIMPLE-24 is one consolidated LeRobot dataset under simple-24-v20.
data_mix="${DATA_MIX:-simple_24_v20}"
# SIMPLE paper Appendix A.5 uses these 16 task indices from the 24-task
# archive.  Override with SIMPLE_TASK_INDICES='[0,1,...]' if needed.
simple_task_indices="${SIMPLE_TASK_INDICES:-[0,1,2,5,6,7,9,10,11,12,13,14,16,17,18,23]}"
# The current G1 data config emits a 50-step action/mask tensor. Keep this
# horizon aligned with it; shortening only the model horizon would mismatch the
# action mask in DiT4DiT.forward.
action_horizon="${ACTION_HORIZON:-50}"
future_action_window_size="${FUTURE_ACTION_WINDOW_SIZE:-49}"
action_video_freq_ratio="${ACTION_VIDEO_FREQ_RATIO:-4}"
resume_training="${RESUME_TRAINING:-0}"

# The checkpoint and SIMPLE both use the 36-D / 64-D Psi interface. Horizon
# is a runtime sequence length (the action head has no horizon-shaped weight),
# so the full stage-2 policy can be reused. Set RELOAD_MODULES=backbone_interface
# only when intentionally reinitializing the action head.
reload_modules="${RELOAD_MODULES:-}"

run_root_dir="${RUN_ROOT_DIR:-${g1_script_dir}/ckpts}"
run_id="${RUN_ID:-dit4dit_psi_simple_a5_16_4g_bs2_ga4_step30k_ah${action_horizon}}"
pretrained_ckpt="${PRETRAINED_CKPT:-${workspace_root}/trained_models/pretrain/stage2_psi0/final_model/pytorch_model.pt}"
per_device_batch_size="${PER_DEVICE_BATCH_SIZE:-8}"
max_train_steps="${MAX_TRAIN_STEPS:-7500}"
warmup_steps="${WARMUP_STEPS:-1500}"
save_interval="${SAVE_INTERVAL:-2000}"
eval_interval="${EVAL_INTERVAL:-500}"
logging_frequency="${LOGGING_FREQUENCY:-20}"
num_processes="${NUM_PROCESSES:-4}"
flow_time_distribution="${FLOW_TIME_DISTRIBUTION:-uniform}"
flow_high_sigma_ratio="${FLOW_HIGH_SIGMA_RATIO:-null}"
flow_high_sigma_min="${FLOW_HIGH_SIGMA_MIN:-null}"

if [[ ! -f "${base_vlm}/model_index.json" ]]; then
  echo "Cosmos base model not found: ${base_vlm}" >&2
  exit 2
fi
if [[ ! -f "${pretrained_ckpt}" ]]; then
  echo "Pretrained checkpoint not found: ${pretrained_ckpt}" >&2
  exit 2
fi
simple_dataset="${data_root_dir}/simple-24-v20"
if [[ ! -f "${simple_dataset}/meta/info.json" ]]; then
  echo "SIMPLE-24 dataset metadata not found: ${simple_dataset}" >&2
  exit 2
fi

output_dir="${run_root_dir}/${run_id}"
mkdir -p -- "${output_dir}"
cp -- "${g1_script_path}" "${output_dir}/"

prompt_cache_path=null
if [[ "${cache_text_features}" == "1" ]]; then
  prompt_cache_path="${PROMPT_EMBEDDING_CACHE_PATH:-${output_dir}/text_cache/$(basename -- "${pretrained_ckpt}")_prompts.pt}"
  # A compact checkpoint carries its frozen text features beside the run config.
  source_run_cache="$(dirname -- "${pretrained_ckpt}")/../prompt_cache.pt"
  if [[ -z "${PROMPT_EMBEDDING_CACHE_PATH:-}" && -f "${source_run_cache}" ]]; then
    prompt_cache_path="$(realpath -- "${source_run_cache}")"
  fi
  "${python_bin}" tools/build_cosmos_prompt_cache.py \
    --model-path "${base_vlm}" --checkpoint "${pretrained_ckpt}" \
    --tasks "${simple_dataset}/meta/tasks.jsonl" --task-indices "${simple_task_indices}" \
    --output "${prompt_cache_path}" --device cuda:0 --reuse-if-valid
  freeze_module_list="${FREEZE_MODULES:-backbone_interface.extractor.vae}"
else
  freeze_module_list="${FREEZE_MODULES:-backbone_interface.extractor.text_encoder,backbone_interface.extractor.vae}"
fi

resume_args=()
if [[ "${resume_training}" == "1" || "${resume_training,,}" == "true" ]]; then
  # Restore the newest SAVE_INTERVAL checkpoint in the same RUN_ID directory.
  resume_args=(--trainer.is_resume true)
fi

"${python_bin}" -m accelerate.commands.launch \
  --config_file DiT4DiT/config/deepseeds/deepspeed_zero2_ga4.yaml \
  --num_processes "${num_processes}" \
  DiT4DiT/training/train.py \
  --config_yaml ./DiT4DiT/config/real_robot/dit4dit_g1.yaml \
  --framework.name "${framework_name}" \
  --framework.cosmos25.base_model "${base_vlm}" \
  --framework.cosmos25.prompt_embedding_cache_path "${prompt_cache_path}" \
  --framework.cosmos25.feature_forward_no_grad "${feature_forward_no_grad}" \
  --framework.cosmos25.feature_early_exit "${feature_early_exit}" \
  --framework.action_model.action_model_type "${dit_type}" \
  --framework.action_model.action_horizon "${action_horizon}" \
  --framework.action_model.future_action_window_size "${future_action_window_size}" \
  --framework.cosmos25.flow_matching.time_distribution "${flow_time_distribution}" \
  --framework.cosmos25.flow_matching.high_sigma_ratio "${flow_high_sigma_ratio}" \
  --framework.cosmos25.flow_matching.high_sigma_min "${flow_high_sigma_min}" \
  --datasets.vla_data.data_root_dir "${data_root_dir}" \
  --datasets.vla_data.data_mix "${data_mix}" \
  --datasets.vla_data.allowed_task_indices "${simple_task_indices}" \
  --datasets.vla_data.action_video_freq_ratio "${action_video_freq_ratio}" \
  --datasets.vla_data.per_device_batch_size "${per_device_batch_size}" \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.pretrained_checkpoint "${pretrained_ckpt}" \
  --trainer.reload_modules "${reload_modules}" \
  --trainer.max_train_steps "${max_train_steps}" \
  --trainer.num_warmup_steps "${warmup_steps}" \
  --trainer.gradient_accumulation_steps 4 \
  --trainer.save_interval "${save_interval}" \
  --trainer.logging_frequency "${logging_frequency}" \
  --trainer.eval_interval "${eval_interval}" \
  --trainer.learning_rate.base 3e-5 \
  --trainer.learning_rate.backbone_interface 1e-5 \
  --trainer.learning_rate.action_model 1e-4 \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}" \
  --wandb_project DiT4DiT_playground \
  --wandb_entity jiazheng \
  --framework.cosmos25.extract_layer 17 \
  "${resume_args[@]}"
