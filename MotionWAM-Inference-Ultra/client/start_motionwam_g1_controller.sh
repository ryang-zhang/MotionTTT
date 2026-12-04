#!/usr/bin/env bash
# Standalone launcher for SONIC C++ whole-body controller (`g1_deploy_onnx_ref`)
# during MotionWAM policy testing (without requiring PICO VR headset / pico_manager).
#
# Safety checks:
#   - Refuses to start if PICO teleop or g1_head_teleop is running (port/servo lock conflict).
#   - Verifies Unitree 192.168.123.x interface and free port 5557.
#   - Requires interactive 'YES' confirmation before enabling physical G1 motors.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ROBOT_WORKSPACE_ROOT="${ROBOT_WORKSPACE_ROOT:-$(cd "$REPO_ROOT/.." && pwd)}"
ROBOT_SCRIPTS_DIR="${ROBOT_SCRIPTS_DIR:-$ROBOT_WORKSPACE_ROOT/scripts}"
# shellcheck disable=SC1091
source "$ROBOT_SCRIPTS_DIR/real_teleop_common.sh"

while (($#)); do
    case "$1" in
        --interface)
            [[ $# -ge 2 ]] || { echo "--interface 需要网卡名" >&2; exit 2; }
            REAL_INTERFACE="$2"
            shift 2
            ;;
        --profile)
            [[ $# -ge 2 ]] || { echo "--profile 需要 release|sonic_v1_1|low_latency" >&2; exit 2; }
            export REAL_TELEOP_POLICY_PROFILE="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1" >&2
            exit 2
            ;;
    esac
done

if tmux_session_exists || pgrep -af '[p]ico_manager_thread_server.py' >/dev/null 2>&1; then
    echo "拒绝启动：检测到 PICO 遥操作会话正在运行，请先执行 ./scripts/stop_real_teleop.sh" >&2
    exit 1
fi

if [[ -S "$PROJECT_ROOT/.run/head/control.sock" ]]; then
    echo "拒绝启动：检测到独立头部跟随服务运行中，请先执行 python3 scripts/g1_head_control.py stop" >&2
    exit 1
fi

if ss -ltn "sport = :5557" | tail -n +2 | grep -q .; then
    echo "拒绝启动：ZMQ 反馈端口 5557 已被占用（可能已有 SONIC 实例运行）。" >&2
    exit 1
fi

real_ip="$(interface_ipv4 "$REAL_INTERFACE")"
if [[ "$real_ip" != 192.168.123.* ]]; then
    echo "拒绝启动：网卡 $REAL_INTERFACE (ip=${real_ip:-none}) 不在 Unitree 192.168.123.x 网段。" >&2
    exit 1
fi

cat <<EOF

====================================================================
  即将启动实体 G1 SONIC 底层控制器 (MotionWAM VLA 模式)
  网卡: $REAL_INTERFACE ($real_ip) | 策略配置: $REAL_TELEOP_POLICY_PROFILE
  必须确认以下全部安全条件：
    1. G1 已可靠吊装/保护，周围至少 3 米净空；
    2. 独立安全员手握硬件急停；
    3. 注意：SONIC 启动后会立即用约 3 秒回到默认站姿并开合手指；
    4. 保持本终端可见，按大写 O 为软件急停（硬件急停优先级最高）。
====================================================================
EOF

read -r -p "确认满足以上全部条件并启动实体 G1 控制器？请输入 YES 继续: " confirm
if [[ "$confirm" != "YES" ]]; then
    echo "已取消启动。"
    exit 1
fi

REAL_TELEOP_GATE=G1_REAL_TELEOP_CONFIRMED \
    exec "$SCRIPT_DIR/run_real_sonic_controller.sh" "$REAL_INTERFACE"
