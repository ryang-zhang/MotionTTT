#!/usr/bin/env bash
set -euo pipefail
motionttt_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${motionttt_root}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec "${TTT_PYTHON:-/home/ruiyangz/miniconda3/envs/ttt/bin/python}" \
  "$motionttt_root/tools/run_motionttt_simple_eval.py" "$@"
