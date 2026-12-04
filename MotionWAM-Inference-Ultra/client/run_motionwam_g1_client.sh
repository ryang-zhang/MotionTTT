#!/usr/bin/env bash
# Wrapper to run the 38-D MotionWAM G1 async client.
# Defaults to safe `--dry-run` unless `--live` is passed explicitly.
#
# Environment overrides (when run outside the G1 workstation tree):
#   ROBOT_WORKSPACE_ROOT  Parent workspace containing GR00T-WholeBodyControl/ and scripts/
#   WBC_ROOT              Path to GR00T-WholeBodyControl
#   ROBOT_SCRIPTS_DIR     Path to G1 helper scripts (real_teleop_common.sh, g1_head_common.py, g1_stereo_protocol.py)
#   G1_SDK_PYTHON         Python interpreter with CycloneDDS + unitree_sdk2py + pyzmq + opencv

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export MOTIONWAM_ROOT="${MOTIONWAM_ROOT:-$REPO_ROOT}"
ROBOT_WORKSPACE_ROOT="${ROBOT_WORKSPACE_ROOT:-$(cd "$REPO_ROOT/.." && pwd)}"
export ROBOT_WORKSPACE_ROOT
export ROBOT_SCRIPTS_DIR="${ROBOT_SCRIPTS_DIR:-$ROBOT_WORKSPACE_ROOT/scripts}"
export WBC_ROOT="${WBC_ROOT:-$ROBOT_WORKSPACE_ROOT/GR00T-WholeBodyControl}"

if [[ -f "$ROBOT_SCRIPTS_DIR/real_teleop_common.sh" ]]; then
    # shellcheck disable=SC1091
    source "$ROBOT_SCRIPTS_DIR/real_teleop_common.sh"
    export LD_LIBRARY_PATH="$UNITREE_DDS_LIB:/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [[ -n "${G1_SDK_PYTHON:-}" ]]; then
    CLIENT_PYTHON="$G1_SDK_PYTHON"
elif [[ -x "$WBC_ROOT/.venv_sim/bin/python" ]]; then
    CLIENT_PYTHON="$WBC_ROOT/.venv_sim/bin/python"
else
    CLIENT_PYTHON="$(command -v python3 || command -v python)"
fi

if [[ ! -x "$CLIENT_PYTHON" ]]; then
    echo "[run_motionwam_g1_client.sh] Python not found: $CLIENT_PYTHON (set G1_SDK_PYTHON=...)" >&2
    exit 1
fi

exec "$CLIENT_PYTHON" -u "$SCRIPT_DIR/run_motionwam_g1_client.py" "$@"
