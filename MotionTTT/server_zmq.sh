#!/bin/bash
# DiT4DiT sec_pretrain ZMQ Inference Server
#
# Starts the ZMQ REQ/REP inference server that serves continuous actions
# produced by the model trained with motion_token_posttrain.sh (sec_pretrain
# stage-2 fine-tune on unifolm_wbt_motion_token). The eval client queries
# this server and forwards the returned actions to the downstream controller.
#
# Port map (avoid collisions):
#   5555  camera publisher (external)
#   5556  motion-token PUB  -> C++ gear_sonic_deploy SUB  (the `pose` topic)
#   5557  g1_debug PUB       <- C++ gear_sonic_deploy
#   5558  this inference server (REQ/REP)
#
# Two-step VRAM-saving workflow (mirrors starvla_world/eval_real_world.sh):
#   1. First time, precompute the prompt embedding cache (loads the full
#      16 GB text_encoder once, dumps its output, exits):
#          bash server_zmq.sh --precompute
#   2. Then start the server using the cached embeds; the text_encoder +
#      tokenizer are dropped right after load, freeing ~16 GB of VRAM:
#          bash server_zmq.sh --use_cached
#
# Plain `bash server_zmq.sh` still works — it loads the full model including
# the text_encoder, matching the original behaviour.

export PYTHONPATH=$(pwd):${PYTHONPATH}

# Use the starvla conda env's python so transitive deps (omegaconf, diffusers)
# are available regardless of the caller's activated env.
PYBIN=${PYBIN:-/home/rl/miniconda3/envs/cosmos/bin/python}
if [ ! -x "$PYBIN" ]; then
    echo "[server_zmq.sh] $PYBIN not found; override with PYBIN=/path/to/python." >&2
    exit 1
fi

root_dir=/home/rl/model/dit4dit_sonic
model_name=trash_can
model_dir=${root_dir}/${model_name}/final_model/pytorch_model.pt

# Language instruction used at inference. Keep this in sync with the
# --language-instruction the client passes.
instruction="Throw the garbage into the trash can."
prompt_embeds_file="prompt_embeds/trash_can.pt"

# Required when the checkpoint was trained with multi_embodiment=True.
# Set to the integer embodiment id used during training; leave empty for
# single-embodiment checkpoints.
EMBODIMENT_ID=7

# ============== Parse arguments ==============
PRECOMPUTE=false
USE_CACHED=false
for arg in "$@"; do
    case $arg in
        --precompute) PRECOMPUTE=true ;;
        --use_cached) USE_CACHED=true ;;
    esac
done

# ============== Step 1: Pre-compute prompt embeddings (optional) ==============
if [ "$PRECOMPUTE" = true ]; then
    echo ">>> Pre-computing prompt embeddings..."
    "$PYBIN" precompute_prompt_embeds.py \
        --model_path ${model_dir} \
        --instruction "${instruction}" \
        --output_path ${prompt_embeds_file}
    echo ">>> Done. Saved to ${prompt_embeds_file}"
    exit 0
fi

# ============== Step 2: Run ZMQ server ==============
EXTRA_ARGS=""
if [ "$USE_CACHED" = true ]; then
    if [ ! -f "${prompt_embeds_file}" ]; then
        echo "ERROR: ${prompt_embeds_file} not found. Run 'bash server_zmq.sh --precompute' first."
        exit 1
    fi
    echo ">>> Using cached prompt embeddings: ${prompt_embeds_file}"
    EXTRA_ARGS="--prompt_embeds_path ${prompt_embeds_file}"
fi

if [ -n "${EMBODIMENT_ID}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --embodiment_id ${EMBODIMENT_ID}"
fi

"$PYBIN" deployment/model_server/server_policy_zmq.py \
    --ckpt_path ${model_dir} \
    --port 5558 \
    --use_bf16 \
    ${EXTRA_ARGS}
