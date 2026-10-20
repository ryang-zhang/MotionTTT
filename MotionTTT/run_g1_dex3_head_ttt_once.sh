#!/usr/bin/env bash
set -euo pipefail

# One-shot launcher installed by the scheduler for the K=16 run.
marker='motionwam-k16-once'
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
target_epoch=1792188000  # 2026-10-17 06:00:00 CST

# Remove the dated cron entry before starting so it cannot fire again next year.
existing_cron="$(/usr/bin/crontab -l 2>/dev/null || true)"
filtered_cron="$(printf '%s\n' "${existing_cron}" | /usr/bin/awk -v marker="${marker}" 'index($0, marker) == 0')"
if [[ "${filtered_cron}" != "${existing_cron}" ]]; then
  printf '%s\n' "${filtered_cron}" | /usr/bin/crontab -
fi

now_epoch="$(date +%s)"
if (( now_epoch < target_epoch )); then
  sleep "$((target_epoch - now_epoch))"
fi

export HOME="/home/ruiyangz"
export PATH="/home/ruiyangz/miniconda3/envs/ttt:/home/ruiyangz/miniconda3/envs/ttt/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
mkdir -p -- "${repo_dir}/logs"
log_path="${repo_dir}/logs/train_g1_dex3_head_ttt_k16_$(date +%Y%m%d_%H%M%S).log"

session_name='motionwam-k16'
if /usr/bin/tmux has-session -t "${session_name}" 2>/dev/null; then
  exit 0
fi

# Start detached so the training survives SSH disconnects. Keep the pane after
# exit so the final status remains visible when the session is attached later.
/usr/bin/tmux new-session -d -s "${session_name}" /bin/bash
/usr/bin/tmux set-option -t "${session_name}" remain-on-exit on
/usr/bin/tmux send-keys -t "${session_name}:0.0" \
  "set -o pipefail; exec /usr/bin/flock -n /tmp/motionwam_k16_train.lock '${repo_dir}/train_g1_dex3_head_ttt.sh' 2>&1 | /usr/bin/tee -a '${log_path}'" C-m
