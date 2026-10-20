#!/usr/bin/env bash
set -uo pipefail

# Full SIMPLE evaluation launcher for the 16-task MotionWAM checkpoint.
# Default: server GPU 0, SIMPLE simulation GPU 1, all three dr-levels, 10 episodes.
# Smoke test: SMOKE=1 bash run_motionwam_simple_eval.sh

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SIMPLE_ROOT="${SIMPLE_ROOT:-/home/ruiyangz/eval/SIMPLE}"
SIMPLE_PYTHON="${SIMPLE_PYTHON:-/home/ruiyangz/eval/miniconda3/envs/simple/bin/python}"
TTT_PYTHON="${TTT_PYTHON:-/home/ruiyangz/miniconda3/envs/ttt/bin/python}"
CHECKPOINT="${CHECKPOINT:-$ROOT_DIR/ckpts/dit4dit_psi_simple_a5_16_4g_bs2_ga4_step30k_ah50/checkpoints/steps_6000_pytorch_model.pt}"
POLICY_GPU="${POLICY_GPU:-0}"
SIM_GPU="${SIM_GPU:-1}"
PORT="${PORT:-22085}"
EPISODES="${EPISODES:-10}"
LEVELS="${LEVELS:-0 1 2}"
EVAL_DIR="${EVAL_DIR:-data/evals_motionwam}"
LOG_DIR="${LOG_DIR:-$SIMPLE_ROOT/data/motionwam_eval_logs}"
MARKER_DIR="${MARKER_DIR:-$LOG_DIR/.done}"
SAVE_VIDEO="${SAVE_VIDEO:-1}"

# train_g1.sh task indices: [0,1,2,5,6,7,9,10,11,12,13,14,16,17,18,23]
TRAINED_TASKS=(
  G1WholebodyBendHandoverTeleop-v0
  G1WholebodyBendPickAndPlaceTeleop-v0
  G1WholebodyBendPickMP-v0
  G1WholebodyBendPickTeleop-v0
  G1WholebodyCloseDoorTeleop-v0
  G1WholebodyHandoverTeleop-v0
  G1WholebodyLocomotionPickBetweenTablesTeleop-v0
  G1WholebodyOpenFaucetTeleop-v0
  G1WholebodyOpenOvenTeleop-v0
  G1WholebodyOpenTrashCanTeleop-v0
  G1WholebodyPickAndBendPlaceMP-v0
  G1WholebodyPickAndPlaceAndHugContainerTeleop-v0
  G1WholebodyPushOfficeChairTeleop-v0
  G1WholebodyTabletopGraspMP-v0
  G1WholebodyTabletopHandoverMP-v0
  G1WholebodyXMovePickTeleop-v0
)

if [[ "${SMOKE:-0}" == "1" ]]; then
  TASKS="${TASKS:-G1WholebodyBendPickMP-v0}"
  LEVELS="0"
  EPISODES="1"
fi
if [[ -n "${TASKS:-}" ]]; then
  read -r -a TASK_LIST <<<"$TASKS"
else
  TASK_LIST=("${TRAINED_TASKS[@]}")
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "dry-run tasks: ${TASK_LIST[*]}"
  echo "dry-run levels: $LEVELS episodes: $EPISODES"
  exit 0
fi

[[ -x "$TTT_PYTHON" ]] || { echo "missing MotionWAM Python: $TTT_PYTHON" >&2; exit 2; }
[[ -x "$SIMPLE_PYTHON" ]] || { echo "missing SIMPLE Python: $SIMPLE_PYTHON" >&2; exit 2; }
[[ -f "$CHECKPOINT" ]] || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 2; }

mkdir -p "$LOG_DIR" "$MARKER_DIR"
cd "$ROOT_DIR"
SERVER_LOG="${SERVER_LOG:-$LOG_DIR/motionwam_server.${PORT}.log}"
echo "checkpoint: $CHECKPOINT"
echo "server GPU: $POLICY_GPU, simulation GPU: $SIM_GPU"
echo "server log: $SERVER_LOG"

server_args=(
  --checkpoint "$CHECKPOINT"
  --host 127.0.0.1 --port "$PORT"
)

CUDA_VISIBLE_DEVICES="$POLICY_GPU" "$TTT_PYTHON" \
  "$ROOT_DIR/serve_motionwam_simple.py" \
  "${server_args[@]}" \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "waiting for MotionWAM server on port $PORT ..."
for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "MotionWAM server is ready"
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "MotionWAM server exited; inspect $SERVER_LOG" >&2
    exit 1
  fi
  sleep 2
done
curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 || {
  echo "timed out waiting for MotionWAM server; inspect $SERVER_LOG" >&2
  exit 1
}

export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="$SIM_GPU" MUJOCO_GL=egl DISPLAY=
ok=0
failed=0
skipped=0

for task in "${TASK_LIST[@]}"; do
  for level in $LEVELS; do
    split="dr-level-${level}"
    data_dir="$SIMPLE_ROOT/data/evals/simple-eval/$task/$split"
    if [[ ! -d "$data_dir" ]]; then
      echo "[SKIP] $task $split (data directory missing)"
      skipped=$((skipped + 1))
      continue
    fi
    marker="$MARKER_DIR/$task.$split.done"
    if [[ "${FORCE:-0}" != "1" && -f "$marker" ]]; then
      echo "[SKIP] $task $split (already completed; use FORCE=1 to rerun)"
      skipped=$((skipped + 1))
      continue
    fi

    log_file="$LOG_DIR/${task}.${split}.log"
    env_id="simple/$task"
    if [[ "$task" == *MP-* || "$task" == *MP ]]; then
      cli=("$SIMPLE_ROOT/src/simple/cli/eval.py" "$env_id" "psi0")
    else
      cli=("$SIMPLE_ROOT/src/simple/cli/eval_decoupled_wbc.py" "$env_id" "psi0_decoupled_wbc")
    fi

    echo "[RUN] $task $split episodes=$EPISODES"
    (
      cd "$SIMPLE_ROOT"
      eval_args=(
        --data-format lerobot --data-dir "$data_dir"
        --host 127.0.0.1 --port "$PORT" --sim-mode mujoco_isaac
        --headless --num-episodes "$EPISODES" --num-workers 1
        --eval-dir "$EVAL_DIR"
      )
      if [[ "$SAVE_VIDEO" == "0" ]]; then
        eval_args+=(--no-save-video)
      fi
      "$SIMPLE_PYTHON" "${cli[@]}" "$split" "${eval_args[@]}" \
        2>&1 | tee "$log_file"
      exit "${PIPESTATUS[0]}"
    )
    rc=$?
    if [[ $rc -eq 0 ]]; then
      echo "[ OK ] $task $split"
      : >"$marker"
      ok=$((ok + 1))
    else
      echo "[FAIL] $task $split (exit $rc); see $log_file" >&2
      failed=$((failed + 1))
    fi
  done
done

echo "summary: ok=$ok failed=$failed skipped=$skipped"
echo "stats: $SIMPLE_ROOT/$EVAL_DIR/eval_stats.txt"
echo "videos: $SIMPLE_ROOT/$EVAL_DIR/"
[[ $failed -eq 0 ]]
