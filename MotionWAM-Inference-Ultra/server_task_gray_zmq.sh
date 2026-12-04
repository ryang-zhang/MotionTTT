#!/usr/bin/env bash
# Launch the 38-D G1 Dex3 + Head MotionWAM ZMQ Policy Server.
#
# Defaults to zero-compile fast inference + native CUDA Graph (`--fast_inference --cuda_graph`),
# compatible with both RTX 5080 (16 GB) and RTX 5090 (32 GB).
# Override for A/B benchmarking via env (`FAST_INFERENCE=0`, `CUDA_GRAPH=0`) or CLI args
# (`--no_fast_inference`, `--no_cuda_graph`). Never enables `torch.compile` by default.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ -n "${PYBIN:-}" ]]; then
    PYTHON_CMD="$PYBIN"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD="$(command -v python)"
else
    echo "[server_task_gray_zmq.sh] No python executable found (set PYBIN=/path/to/python)." >&2
    exit 1
fi

if [[ ! -x "$PYTHON_CMD" ]]; then
    echo "[server_task_gray_zmq.sh] Python not executable: $PYTHON_CMD" >&2
    exit 1
fi

CKPT_PATH="${CKPT_PATH:-${SCRIPT_DIR}/models/final_model/pytorch_model.pt}"
PROMPT_EMBEDS="${PROMPT_EMBEDS:-${SCRIPT_DIR}/models/prompt_embeds.pt}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-5558}"
FAST_INFERENCE="${FAST_INFERENCE:-1}"
CUDA_GRAPH="${CUDA_GRAPH:-1}"

FAST_ARGS=()
if [[ "$FAST_INFERENCE" == "0" ]]; then
    FAST_ARGS+=(--no_fast_inference)
else
    FAST_ARGS+=(--fast_inference)
fi
if [[ "$CUDA_GRAPH" == "0" ]]; then
    FAST_ARGS+=(--no_cuda_graph)
else
    FAST_ARGS+=(--cuda_graph)
fi

EXTRA_MODEL_ARGS=(--ckpt_path "$CKPT_PATH")
if [[ -n "$PROMPT_EMBEDS" && -f "$PROMPT_EMBEDS" ]]; then
    EXTRA_MODEL_ARGS+=(--prompt_embeds_path "$PROMPT_EMBEDS")
fi

exec "$PYTHON_CMD" deployment/model_server/server_policy_g1_dex3_head.py \
    "${EXTRA_MODEL_ARGS[@]}" \
    --host "$HOST" \
    --port "$PORT" \
    "${FAST_ARGS[@]}" \
    "$@"
