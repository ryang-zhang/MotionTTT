#!/usr/bin/env bash
set -euo pipefail

# Joint Cosmos Transformer + MotionTTT Action Model fine-tuning on simple-24-v20.
# The text encoder is replaced by its offline cache; the VAE stays frozen.

script_path="$(realpath -- "${BASH_SOURCE[0]}")"
script_dir="$(dirname -- "${script_path}")"
workspace_root="$(realpath -- "${script_dir}/../..")"
cd -- "${script_dir}"

export PYTHONPATH="${script_dir}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# train.py reads this JSON payload. Accelerate takes its separate YAML wrapper.
export DIT4DIT_DEEPSPEED_CONFIG="${DIT4DIT_DEEPSPEED_CONFIG:-${script_dir}/DiT4DiT/config/deepseeds/ds_config_ga4.yaml}"
export WANDB_MODE="${WANDB_MODE:-offline}"

python_bin="${PYTHON_BIN:-python}"
config_yaml="${CONFIG_YAML:-${script_dir}/DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_full.yaml}"
accelerate_config="${ACCELERATE_CONFIG:-${script_dir}/DiT4DiT/config/deepseeds/deepspeed_zero2_ga4.yaml}"
num_processes="${NUM_PROCESSES:-8}"
dataset_rel="${SIMPLE_DATASET_REL:-simple-24-v20}"
export SIMPLE_DATASET_REL="${dataset_rel}"
run_stamp="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"

# Training parameters belong to the experiment YAML. Launcher environment
# variables only supply runtime paths/metadata when those YAML fields are null.
resolved_settings="$("${python_bin}" - "${config_yaml}" "${script_dir}" "${workspace_root}" "${run_stamp}" <<'PY'
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

cfg = OmegaConf.load(sys.argv[1])
script_dir, workspace_root = Path(sys.argv[2]), Path(sys.argv[3])

def runtime_setting(key, fallback):
    value = OmegaConf.select(cfg, key)
    return fallback if value is None or value == "" else value

data = cfg.datasets.vla_data
trainer = cfg.trainer
settings = {
    "per_device_batch_size": data.per_device_batch_size,
    "gradient_accumulation_steps": trainer.gradient_accumulation_steps,
    "sequence_length": data.sequence_length,
    "sequence_action_horizon": data.sequence_action_horizon,
    "sequence_anchor_stride": data.sequence_anchor_stride,
    "sequence_start_stride": data.sequence_start_stride,
    "max_train_steps": trainer.max_train_steps,
    "num_warmup_steps": trainer.num_warmup_steps,
    "save_interval": trainer.save_interval,
    "eval_interval": trainer.eval_interval,
    "base_vlm": runtime_setting(
        "framework.cosmos25.base_model",
        os.environ.get("BASE_VLM") or workspace_root / "trained_models/Cosmos-Predict2.5-2B",
    ),
    "prompt_embeds_path": runtime_setting(
        "framework.cosmos25.prompt_embeds_path",
        os.environ.get("PROMPT_EMBEDS_PATH") or workspace_root / "trained_models/prompt_cache/cosmos25_ttt_pretrain_seq512_bf16",
    ),
    "data_root_dir": runtime_setting(
        "datasets.vla_data.data_root_dir",
        os.environ.get("SIMPLE_DATA_ROOT") or os.environ.get("TTT_PRETRAIN_DATA_ROOT") or workspace_root / "data",
    ),
    # Continue from the compatible 38-D action / 68-D state K=4 checkpoint.
    "pretrained_ckpt": runtime_setting(
        "trainer.pretrained_checkpoint",
        os.environ.get("PRETRAINED_CKPT") or script_dir / "ckpts_g1_dex3_head_ttt/motionttt_stage1_k4_ditb_20261016_103922/final_model/pytorch_model.pt",
    ),
    "run_root_dir": runtime_setting(
        "run_root_dir", os.environ.get("RUN_ROOT_DIR") or script_dir / "ckpts_simple_24_v20_full",
    ),
    "run_id": runtime_setting(
        "run_id", os.environ.get("RUN_ID") or f"motionttt_simple_24_v20_joint_full_k{data.sequence_length}_{sys.argv[4]}",
    ),
    "wandb_project": runtime_setting(
        "wandb_project", os.environ.get("WANDB_PROJECT") or "MotionTTT_simple_24_v20_full",
    ),
    "wandb_entity": runtime_setting("wandb_entity", os.environ.get("WANDB_ENTITY") or "offline"),
}
for name, value in settings.items():
    value = str(value)
    if "\n" in value or "\r" in value:
        raise SystemExit(f"Launcher setting {name} must fit on one line.")
    print(name)
    print(value)
PY
)"
while IFS= read -r setting_name && IFS= read -r setting_value; do
  printf -v "${setting_name}" '%s' "${setting_value}"
done <<< "${resolved_settings}"
dataset_dir="${data_root_dir%/}/${dataset_rel}"
output_dir="${run_root_dir}/${run_id}"

if [[ "${dataset_rel}" = /* || "${dataset_rel}" == *".."* ]]; then
  echo "SIMPLE_DATASET_REL must be a safe relative path: ${dataset_rel}" >&2
  exit 2
fi
if [[ ! -d "${dataset_dir}" ]]; then
  echo "Dataset not found: ${dataset_dir}" >&2
  exit 2
fi
if [[ ! -f "${pretrained_ckpt}" ]]; then
  echo "Pretrained checkpoint not found: ${pretrained_ckpt}" >&2
  exit 2
fi
if [[ ! -f "${prompt_embeds_path}/manifest.json" ]]; then
  echo "Complete sharded prompt cache not found: ${prompt_embeds_path}/manifest.json" >&2
  echo "Generate it before training with the exact simple-24-v20 task prompts:" >&2
  echo "  python precompute_prompt_embeds.py --base_model ${base_vlm} --dataset_root ${dataset_dir} --output_path ${prompt_embeds_path}" >&2
  exit 2
fi
for parameter_name in num_processes per_device_batch_size gradient_accumulation_steps sequence_length sequence_action_horizon sequence_anchor_stride sequence_start_stride save_interval eval_interval; do
  if [[ ! "${!parameter_name}" =~ ^[1-9][0-9]*$ ]]; then
    echo "${parameter_name} must be a positive integer: ${!parameter_name}" >&2
    exit 2
  fi
done
if (( sequence_length < 2 )); then
  echo "datasets.vla_data.sequence_length must be at least 2 for MotionTTT sequence training." >&2
  exit 2
fi

preflight_stats="$("${python_bin}" - "${dataset_dir}" "${prompt_embeds_path}/manifest.json" "${sequence_length}" "${DIT4DIT_DEEPSPEED_CONFIG}" "${sequence_action_horizon}" "${sequence_anchor_stride}" "${sequence_start_stride}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

dataset_dir = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
sequence_length = int(sys.argv[3])
action_horizon, anchor_stride, start_stride = map(int, sys.argv[5:8])
with Path(sys.argv[4]).open(encoding="utf-8") as handle:
    json.load(handle)  # train.py requires a JSON DeepSpeed payload.
for name in ("info.json", "modality.json", "tasks.jsonl", "episodes.jsonl"):
    if not (dataset_dir / "meta" / name).is_file():
        raise SystemExit(f"Missing dataset metadata: {dataset_dir / 'meta' / name}")
info = json.loads((dataset_dir / "meta/info.json").read_text())
modality = json.loads((dataset_dir / "meta/modality.json").read_text())
if (max(v["end"] for v in modality["state"].values()),
        max(v["end"] for v in modality["action"].values())) != (32, 36):
    raise SystemExit("Expected the raw Psi G1 schema: 32-D state and 36-D action.")
dataset_prompts = {
    json.loads(line)["task"]
    for line in (dataset_dir / "meta/tasks.jsonl").read_text().splitlines() if line.strip()
}
if not dataset_prompts or any(not isinstance(p, str) or not p for p in dataset_prompts):
    raise SystemExit("Dataset task prompts must be non-empty strings.")
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
cached_prompts = {entry["prompt"]: entry for entry in manifest.get("prompts", {}).values()}
missing = sorted(dataset_prompts - cached_prompts.keys())
if missing:
    preview = ", ".join(repr(item) for item in missing[:4])
    raise SystemExit(
        f"Prompt cache is missing {len(missing)} simple-24-v20 task prompt(s): {preview}. "
        "Generate a cache with precompute_prompt_embeds.py --dataset_root for this dataset."
    )
for prompt in dataset_prompts:
    entry = cached_prompts[prompt]
    relative = Path(entry["file"])
    if (entry["prompt_sha256"] != hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            or relative.is_absolute() or ".." in relative.parts
            or not (manifest_path.parent / relative).is_file()):
        raise SystemExit(f"Invalid or missing prompt cache shard for {prompt!r}")
episodes = [json.loads(line) for line in
            (dataset_dir / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
required_steps = (sequence_length - 1) * anchor_stride + action_horizon
window_count = eligible_episodes = 0
for episode in episodes:
    count = max(0, (int(episode["length"]) - required_steps) // start_stride + 1)
    if not count:
        continue
    episode_index = int(episode["episode_index"])
    for video_key, metadata in modality["video"].items():
        original_key = metadata.get("original_key") or video_key
        candidates = [dataset_dir / info["video_path"].format(
            episode_chunk=episode_index // int(info["chunks_size"]),
            episode_index=episode_index, video_key=key,
        ) for key in {original_key, original_key.rsplit(".", 1)[-1]}]
        if not any(path.is_file() for path in candidates):
            raise SystemExit(f"Missing episode video: {candidates[0]}")
    eligible_episodes += 1
    window_count += count
if not window_count:
    raise SystemExit(f"No legal K={sequence_length} windows; need {required_steps} steps per episode.")
print(f"Prompt cache covers all {len(dataset_prompts)} dataset tasks.", file=sys.stderr)
print(window_count, eligible_episodes, len(episodes))
PY
 )"
read -r sequence_windows eligible_episodes total_episodes <<< "${preflight_stats}"
global_batch_size=$((num_processes * per_device_batch_size * gradient_accumulation_steps))
steps_per_epoch=$(((sequence_windows + global_batch_size - 1) / global_batch_size))
if [[ ! "${max_train_steps}" =~ ^[1-9][0-9]*$ || ! "${num_warmup_steps}" =~ ^[0-9]+$ ]]; then
  echo "trainer.max_train_steps must be positive; trainer.num_warmup_steps must be non-negative." >&2
  exit 2
fi
if (( num_warmup_steps > max_train_steps )); then
  echo "trainer.num_warmup_steps cannot exceed trainer.max_train_steps." >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "Refusing to reuse existing output directory: ${output_dir}" >&2
  exit 2
fi

accelerate_args=(
  launch
  --config_file "${accelerate_config}"
  --num_processes "${num_processes}"
  DiT4DiT/training/train.py
  --config_yaml "${config_yaml}"
  --framework.cosmos25.base_model "${base_vlm}"
  --framework.cosmos25.prompt_embeds_path "${prompt_embeds_path}"
  --datasets.vla_data.data_root_dir "${data_root_dir}"
  --trainer.pretrained_checkpoint "${pretrained_ckpt}"
  --run_root_dir "${run_root_dir}"
  --run_id "${run_id}"
  --wandb_project "${wandb_project}"
  --wandb_entity "${wandb_entity}"
)
printf 'Config: %s\nDataset: %s\nK=%s; windows=%s; eligible episodes=%s/%s; batch/device=%s; accumulation=%s; global batch=%s\n' \
  "${config_yaml}" "${dataset_dir}" "${sequence_length}" "${sequence_windows}" "${eligible_episodes}" "${total_episodes}" \
  "${per_device_batch_size}" "${gradient_accumulation_steps}" "${global_batch_size}"
printf 'Optimizer updates: %s; warmup: %s; checkpoint: %s\n' "${max_train_steps}" "${num_warmup_steps}" "${pretrained_ckpt}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${python_bin}" -m accelerate.commands.launch "${accelerate_args[@]:1}"
  printf '\n'
  exit 0
fi

mkdir -p -- "${output_dir}"
cp -- "${script_path}" "${output_dir}/"
cp -- "${config_yaml}" "${output_dir}/"
"${python_bin}" -m accelerate.commands.launch "${accelerate_args[@]:1}"
