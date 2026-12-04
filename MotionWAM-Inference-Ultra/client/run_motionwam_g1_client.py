#!/usr/bin/env python3
"""Real-robot & dry-run G1 inference client for the 38-D MotionWAM policy (task_gray_deploy).

Bridges:
  1. ZED Mini stereo camera (`g1_stereo_protocol`, left eye -> 224x224 RGB)
  2. Unitree G1 DDS state (`rt/lowstate`, `rt/dex3/{left,right}/state`,
     `rt/odommodestate`, `rt/g1_comp_servo/raw_position/state`) -> 34-D raw state
  3. MotionWAM ZMQ Policy Server (`server_policy_g1_dex3_head.py`, port 5558) -> [50, 38] actions
  4. Zero-phase-lag async chunk scheduler (`motionwam_async_scheduler.py`, default
     H=50, R=32, S=28, O=4, K=6 same-phase cosine blend) with switchable control loops:
       * `--ctrl-mode 50hz_interp` (default): 50 Hz linear-interpolated output
       * `--ctrl-mode 30hz_native`: 30 Hz native discrete step output (Long-WAM aligned)
  5. Downstream execution (ONLY when `--live` is explicitly passed):
       * [0:36] -> SONIC `g1_deploy_onnx_ref` in PLANNER mode on ZMQ port 5556
                   (`command` + `manager_state` heartbeat + `planner`)
       * [36:38] -> G1 head DYNAMIXEL raw-position DDS (`rt/g1_comp_servo/raw_position/cmd`)

Safety defaults:
  * Defaults to `--dry-run` (zero ZMQ/DDS actuation commands sent unless `--live` is passed).
  * Even in `--live`, starts PAUSED until operator presses Enter in terminal; `p` pauses, `q` stops.
  * Locomotion defaults to stationary `IDLE` (`--enable-locomotion` unlocks walking/squatting).
  * Smooth 1.5 s joint interpolation from measured robot pose on start/resume.
  * Non-blocking late-handoff grace window protects SONIC's 300 ms watchdog.
  * Acquires exclusive head servo writer lock (`g1_head_common.acquire_servo_writer`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import select
import signal
import sys
import threading
import time
from typing import Any

import cv2
import msgpack
import numpy as np
import zmq

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PROJECT_ROOT = Path(os.environ.get("ROBOT_WORKSPACE_ROOT", str(REPO_ROOT.parent))).resolve()
WBC_ROOT = Path(os.environ.get("WBC_ROOT", str(PROJECT_ROOT / "GR00T-WholeBodyControl"))).resolve()
MOTIONWAM_ROOT = Path(os.environ.get("MOTIONWAM_ROOT", str(REPO_ROOT))).resolve()
ROBOT_SCRIPTS_DIR = Path(
    os.environ.get("ROBOT_SCRIPTS_DIR", str(PROJECT_ROOT / "scripts"))
).resolve()

for extra_path in (
    SCRIPT_DIR,
    MOTIONWAM_ROOT,
    ROBOT_SCRIPTS_DIR,
    WBC_ROOT,
):
    if extra_path.is_dir() and str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from g1_head_common import (  # noqa: E402
    PITCH_RANGE_DEG,
    YAW_RANGE_DEG,
    acquire_servo_writer,
    load_raw_head_profile,
)
from g1_stereo_protocol import unpack_packet  # noqa: E402
from deployment.model_server.tools import msgpack_numpy  # noqa: E402
from examples.Real_G1.eval_files.g1_dex3_head_inference import (  # noqa: E402
    ACTION_DIM,
    split_g1_dex3_head_action,
)
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (  # noqa: E402
    build_command_message,
    build_planner_message,
    pack_pose_message,
)
from motionwam_async_scheduler import (  # noqa: E402
    AsyncChunkScheduler,
    AsyncScheduleConfig,
    CONT_JOINT_INDICES,
    ChunkResult,
    PendingChunkRequest,
    apply_feedback_delta_guard,
)

RAW_STATE_DIM = 34
LOCOMOTION_IDLE = 0
LOCOMOTION_SLOW_WALK = 1
LOCOMOTION_IDEL_SQUAT = 4
STREAM_MODE_PLANNER = 2  # refreshes SONIC ZMQManager 300ms watchdog


def wbc36_to_sonic_upper_body17(wbc36: np.ndarray) -> list[float]:
    """Pack waist[3] + arms[14] into SONIC's 17-DOF IsaacLab upper-body order.

    Matches `upper_body_joint_isaaclab_order_in_mujoco_index` in `policy_parameters.hpp`:
      [12(waist_yaw), 13(waist_roll), 14(waist_pitch),
       15(L_sh_p), 22(R_sh_p), 16(L_sh_r), 23(R_sh_r), 17(L_sh_y), 24(R_sh_y),
       18(L_elb),  25(R_elb),  19(L_wr_r), 26(R_wr_r), 20(L_wr_p), 27(R_wr_p),
       21(L_wr_y), 28(R_wr_y)]
    where `wbc36` layout is:
      [0:7]=left_arm, [7:14]=right_arm, [14:21]=left_hand, [21:28]=right_hand,
      [28]=waist_roll, [29]=waist_pitch, [30]=waist_yaw.
    """
    left_arm = wbc36[0:7]
    right_arm = wbc36[7:14]
    waist_roll, waist_pitch, waist_yaw = float(wbc36[28]), float(wbc36[29]), float(wbc36[30])

    ub = [0.0] * 17
    ub[0] = waist_yaw
    ub[1] = waist_roll
    ub[2] = waist_pitch
    for k in range(7):
        ub[3 + 2 * k] = float(left_arm[k])
        ub[3 + 2 * k + 1] = float(right_arm[k])
    return ub


def head_rad_to_raw_ticks(
    head_yaw_rad: float,
    head_pitch_rad: float,
    home_raw: tuple[int, int],
    ticks_per_rev: float,
) -> tuple[float, float]:
    """Clamp head (yaw, pitch) to safe mechanical degrees and convert to ID0/ID1 ticks."""
    yaw_deg = float(np.clip(math.degrees(head_yaw_rad), YAW_RANGE_DEG[0], YAW_RANGE_DEG[1]))
    pitch_deg = float(np.clip(math.degrees(head_pitch_rad), PITCH_RANGE_DEG[0], PITCH_RANGE_DEG[1]))
    yaw_clamped = math.radians(yaw_deg)
    pitch_clamped = math.radians(pitch_deg)

    rad_to_tick = ticks_per_rev / (2.0 * math.pi)
    id0 = float(np.clip(home_raw[0] - yaw_clamped * rad_to_tick, 0.0, 4095.0))
    id1 = float(np.clip(home_raw[1] - pitch_clamped * rad_to_tick, 0.0, 4095.0))
    return id0, id1


def head_raw_ticks_to_rad(
    id0_raw: float,
    id1_raw: float,
    home_raw: tuple[int, int],
    ticks_per_rev: float,
) -> tuple[float, float]:
    tick_to_rad = (2.0 * math.pi) / ticks_per_rev
    return (home_raw[0] - id0_raw) * tick_to_rad, (home_raw[1] - id1_raw) * tick_to_rad


class StereoCameraSubscriber:
    """Subscribes to G1 ZED Mini stereo ZMQ stream (`G1S1` packet) and decodes left RGB."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.setsockopt(zmq.SUBSCRIBE, b"")
        self._sock.setsockopt(zmq.CONFLATE, 1)
        self._sock.setsockopt(zmq.RCVTIMEO, 100)
        self._sock.connect(endpoint)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._rgb224: np.ndarray | None = None
        self._received_mono: float | None = None
        self._seq: int = -1
        self._thread = threading.Thread(target=self._loop, name="zed-sub", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._sock.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break
            try:
                pkt = unpack_packet(raw)
                arr = np.frombuffer(pkt.left_jpeg, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
                now = time.monotonic()
                with self._lock:
                    self._rgb224 = rgb224
                    self._received_mono = now
                    self._seq = pkt.sequence
            except Exception:
                continue

    def latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            if self._rgb224 is None or self._received_mono is None:
                return None, float("inf")
            return self._rgb224.copy(), max(0.0, time.monotonic() - self._received_mono)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._sock.close(linger=0)
        self._ctx.term()


class G1DDSRobotInterface:
    """Subscribes to G1 DDS state topics and optionally publishes raw head servo targets."""

    def __init__(
        self,
        interface: str,
        head_profile: dict[str, Any],
        *,
        enable_head_write: bool = False,
        fallback_height: float = 0.7107,
        allow_missing_odom: bool = False,
    ) -> None:
        from g1_camera_servo_raw import (
            COMMAND_TOPIC as HEAD_CMD_TOPIC,
            STATE_TOPIC as HEAD_STATE_TOPIC,
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
            MotorCmds_,
            MotorStates_,
            command_message,
            publish_release,
        )
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandState_, LowState_

        self._command_message = command_message
        self._publish_release = publish_release
        self.home_raw = tuple(head_profile["home_raw_position"])
        self.park_raw = tuple(head_profile["park_raw_position"])
        self.ticks_per_rev = float(head_profile["ticks_per_revolution"])
        self.fallback_height = float(fallback_height)
        self.allow_missing_odom = bool(allow_missing_odom)

        self._lock = threading.Lock()
        self._body_q: np.ndarray | None = None
        self._body_ts: float | None = None
        self._lh_q: np.ndarray | None = None
        self._lh_ts: float | None = None
        self._rh_q: np.ndarray | None = None
        self._rh_ts: float | None = None
        self._height: float | None = None
        self._odom_ts: float | None = None
        self._head_raw: tuple[float, float] | None = None
        self._head_ts: float | None = None

        self._servo_lock_handle = None
        self._head_pub = None
        if enable_head_write:
            self._servo_lock_handle = acquire_servo_writer()

        ChannelFactoryInitialize(0, interface)

        self._sub_low = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub_low.Init(self._on_lowstate, 10)

        self._sub_lh = ChannelSubscriber("rt/dex3/left/state", HandState_)
        self._sub_lh.Init(self._on_left_hand, 10)

        self._sub_rh = ChannelSubscriber("rt/dex3/right/state", HandState_)
        self._sub_rh.Init(self._on_right_hand, 10)

        self._sub_odom = ChannelSubscriber("rt/odommodestate", SportModeState_)
        self._sub_odom.Init(self._on_odom, 10)

        self._sub_head = ChannelSubscriber(HEAD_STATE_TOPIC, MotorStates_)
        self._sub_head.Init(self._on_head, 10)

        if enable_head_write:
            self._head_pub = ChannelPublisher(HEAD_CMD_TOPIC, MotorCmds_)
            self._head_pub.Init()

    def _on_lowstate(self, msg: Any) -> None:
        if len(msg.motor_state) < 29:
            return
        q = np.array([float(m.q) for m in msg.motor_state[:29]], dtype=np.float32)
        if not np.all(np.isfinite(q)):
            return
        now = time.monotonic()
        with self._lock:
            self._body_q = q
            self._body_ts = now

    def _on_left_hand(self, msg: Any) -> None:
        if len(msg.motor_state) < 7:
            return
        q = np.array([float(m.q) for m in msg.motor_state[:7]], dtype=np.float32)
        if not np.all(np.isfinite(q)):
            return
        now = time.monotonic()
        with self._lock:
            self._lh_q = q
            self._lh_ts = now

    def _on_right_hand(self, msg: Any) -> None:
        if len(msg.motor_state) < 7:
            return
        q = np.array([float(m.q) for m in msg.motor_state[:7]], dtype=np.float32)
        if not np.all(np.isfinite(q)):
            return
        now = time.monotonic()
        with self._lock:
            self._rh_q = q
            self._rh_ts = now

    def _on_odom(self, msg: Any) -> None:
        try:
            if int(msg.error_code) != 0 or len(msg.position) < 3:
                return
            z = float(msg.position[2])
            if not math.isfinite(z):
                return
        except Exception:
            return
        now = time.monotonic()
        with self._lock:
            self._height = z
            self._odom_ts = now

    def _on_head(self, msg: Any) -> None:
        if len(msg.states) < 2:
            return
        id0, id1 = float(msg.states[0].q), float(msg.states[1].q)
        if not (math.isfinite(id0) and math.isfinite(id1)):
            return
        now = time.monotonic()
        with self._lock:
            self._head_raw = (id0, id1)
            self._head_ts = now

    def snapshot_state34(self) -> tuple[np.ndarray | None, dict[str, float]]:
        now = time.monotonic()
        with self._lock:
            ages = {
                "lowstate_ms": (now - self._body_ts) * 1000.0 if self._body_ts else float("inf"),
                "left_hand_ms": (now - self._lh_ts) * 1000.0 if self._lh_ts else float("inf"),
                "right_hand_ms": (now - self._rh_ts) * 1000.0 if self._rh_ts else float("inf"),
                "odom_ms": (now - self._odom_ts) * 1000.0 if self._odom_ts else float("inf"),
                "head_ms": (now - self._head_ts) * 1000.0 if self._head_ts else float("inf"),
            }
            if (
                self._body_q is None
                or self._lh_q is None
                or self._rh_q is None
                or self._head_raw is None
            ):
                return None, ages
            if self._height is None and not self.allow_missing_odom:
                return None, ages

            body_q = self._body_q.copy()
            lh_q = self._lh_q.copy()
            rh_q = self._rh_q.copy()
            height = float(self._height) if self._height is not None else self.fallback_height
            head_yaw, head_pitch = head_raw_ticks_to_rad(
                self._head_raw[0], self._head_raw[1], self.home_raw, self.ticks_per_rev
            )

        state34 = np.concatenate(
            [
                body_q[15:22],  # left_arm (7)
                body_q[22:29],  # right_arm (7)
                lh_q,           # left_hand (7)
                rh_q,           # right_hand (7)
                np.array([body_q[13], body_q[14], body_q[12]], dtype=np.float32),  # waist [r, p, y]
                np.array([height], dtype=np.float32),
                np.array([head_yaw, head_pitch], dtype=np.float32),
            ],
            axis=0,
        ).astype(np.float32)
        return state34, ages

    def send_head_radians(self, head_yaw_rad: float, head_pitch_rad: float) -> tuple[float, float]:
        id0, id1 = head_rad_to_raw_ticks(
            head_yaw_rad, head_pitch_rad, self.home_raw, self.ticks_per_rev
        )
        if self._head_pub is not None:
            self._head_pub.Write(self._command_message(1, id0, id1), 0.005)
        return id0, id1

    def park_and_release_head(self) -> None:
        if self._head_pub is None:
            return
        try:
            for _ in range(25):
                self._head_pub.Write(
                    self._command_message(1, float(self.park_raw[0]), float(self.park_raw[1])),
                    0.01,
                )
                time.sleep(0.02)
            self._publish_release(self._head_pub)
        except Exception as exc:
            print(f"[head] Warning during park/release: {exc}", flush=True)

    def close(self) -> None:
        self.park_and_release_head()
        if self._servo_lock_handle is not None:
            try:
                self._servo_lock_handle.close()
            except Exception:
                pass
            self._servo_lock_handle = None


class ReplaySensorSource:
    """Feeds recorded 30 Hz frames + 34-D states (+ GT 38-D actions) for dry-run bench testing."""

    def __init__(self, episode_dir: Path, *, policy_hz: float = 30.0) -> None:
        self.episode_dir = episode_dir.resolve()
        self.policy_hz = float(policy_hz)
        with np.load(self.episode_dir / "dds_aligned.npz", allow_pickle=False) as d:
            rows = np.flatnonzero(d["valid"])
            obs = d["observation.state"][rows]
            act = d["action"][rows]
            h = d["observation.base_height_odom"][rows][:, None]
            v_odom = d["observation.base_velocity_odom"][rows]
            imu_w = d["observation.imu_angular_velocity"][rows]
            vx = np.clip(v_odom[:, 0:1], -0.6, 0.6)
            vy = np.clip(v_odom[:, 1:2], -0.5, 0.5)
            vyaw = np.clip(imu_w[:, 2:3], -1.2, 1.2)
            zeros = np.zeros((len(rows), 1), dtype=np.float32)

            self.state34 = np.concatenate(
                [
                    obs[:, 15:29],
                    obs[:, 29:43],
                    obs[:, [13, 14, 12]],
                    h,
                    obs[:, 43:45],
                ],
                axis=1,
            ).astype(np.float32)
            self.gt_action38 = np.concatenate(
                [
                    act[:, 15:29],
                    act[:, 29:43],
                    act[:, [13, 14, 12]],
                    h,
                    vx,
                    vy,
                    vyaw,
                    zeros,
                    act[:, 43:45],
                ],
                axis=1,
            ).astype(np.float32)
            self.left_imgs = d["camera_left_image"][rows]
        self._cached_idx: int = -1
        self._cached_rgb224: np.ndarray | None = None

    def obs_at_time(
        self, elapsed_policy_s: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, float]]:
        """Return ``(rgb224, state34, gt_action38, frame_idx, ages)`` aligned to 30 Hz episode time."""
        n = len(self.state34)
        idx = int(round(max(0.0, elapsed_policy_s) * self.policy_hz)) % n
        if idx != self._cached_idx or self._cached_rgb224 is None:
            bgr = cv2.imread(str(self.episode_dir / str(self.left_imgs[idx])), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._cached_rgb224 = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
            self._cached_idx = idx
        ages = {
            "camera_ms": 0.0,
            "lowstate_ms": 0.0,
            "left_hand_ms": 0.0,
            "right_hand_ms": 0.0,
            "odom_ms": 0.0,
            "head_ms": 0.0,
        }
        return (
            self._cached_rgb224.copy(),
            self.state34[idx].copy(),
            self.gt_action38[idx].copy(),
            idx,
            ages,
        )


def state34_to_hold_action38(state34: np.ndarray) -> np.ndarray:
    """Construct a zero-velocity stationary 38-D action matching current measured state34."""
    act = np.zeros((ACTION_DIM,), dtype=np.float32)
    act[0:28] = state34[0:28]      # arms + hands
    act[28:31] = state34[28:31]    # waist [roll, pitch, yaw]
    act[31] = state34[31]          # height
    act[32:36] = 0.0               # vx, vy, vyaw, target_yaw
    act[36:38] = state34[32:34]    # head [yaw, pitch]
    return act


def poll_stdin_key() -> str | None:
    if not sys.stdin.isatty():
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    if ready:
        line = sys.stdin.readline()
        return line.strip().lower() if line != "" else None
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Default safe mode: read sensors & run policy inference, print commands, send NOTHING.",
    )
    mode_grp.add_argument(
        "--live",
        action="store_true",
        help="Enable live ZMQ planner commands (port 5556) and G1 head DDS commands.",
    )
    parser.add_argument("--server-host", default="127.0.0.1", help="MotionWAM ZMQ server host.")
    parser.add_argument("--server-port", type=int, default=5558, help="MotionWAM ZMQ server port.")
    parser.add_argument("--instruction", default="", help="Override prompt (empty uses server cached prompt).")

    parser.add_argument(
        "--camera-endpoint",
        default="tcp://192.168.123.164:5560",
        help="ZED Mini ZMQ endpoint (tcp://192.168.123.164:5560 direct, or tcp://127.0.0.1:5562 relay).",
    )
    parser.add_argument("--interface", default="enp130s0", help="Unitree G1 Ethernet interface.")
    parser.add_argument("--sonic-zmq-port", type=int, default=5556, help="SONIC ZMQ input PUB port.")
    parser.add_argument("--head-profile", type=Path, default=None, help="Path to g1_head_zero.json.")

    parser.add_argument(
        "--ctrl-mode",
        choices=("50hz_interp", "30hz_native"),
        default="50hz_interp",
        help=(
            "Control loop mode: '50hz_interp' (default, 50Hz linear interpolation over 30Hz chunks) "
            "or '30hz_native' (30Hz discrete 1:1 stepping aligned with Long-WAM)."
        ),
    )
    parser.add_argument(
        "--ctrl-hz",
        type=float,
        default=None,
        help="Optional control loop frequency override (default: 50.0 for 50hz_interp, 30.0 for 30hz_native).",
    )
    parser.add_argument(
        "--policy-hz",
        type=float,
        default=30.0,
        help="Native training/dataset frequency of the policy action chunks (default: 30.0).",
    )
    parser.add_argument(
        "--execute-horizon",
        "--execution-horizon",
        dest="execute_horizon",
        type=int,
        default=32,
        help="Nominal handoff step R inside each H=50 chunk (default: 32; satisfies R/2 <= S <= R <= H).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=28,
        help="Async trigger step S inside each chunk (default: 28; overlap O = R - S = 4 = 133.3ms).",
    )
    parser.add_argument(
        "--handoff-blend-steps",
        type=int,
        default=6,
        help="Same-phase cosine blend steps K across Old[R+j] and New[O+j] (default: 6; 0 = pure hard cut).",
    )
    parser.add_argument(
        "--late-grace-steps",
        type=int,
        default=6,
        help="Max extra tail steps played past R if inference is late before IDLE hold (default: 6 = 200ms).",
    )
    parser.add_argument(
        "--camera-latency-comp-ms",
        type=float,
        default=0.0,
        help="Optional observation lead compensation in ms for 50hz_interp mode (default: 0.0).",
    )
    parser.add_argument(
        "--infer-timeout-ms",
        type=int,
        default=5000,
        help="ZMQ REQ receive timeout in ms for background inference worker (default: 5000).",
    )
    parser.add_argument(
        "--blend-seconds",
        type=float,
        default=1.5,
        help="Ramp duration (s) from measured robot pose to policy output on start/resume (default: 1.5).",
    )
    parser.add_argument(
        "--max-arm-delta",
        type=float,
        default=1.2,
        help="Feedback-relative arm safety clamp in rad (0 disables; default: 1.2).",
    )
    parser.add_argument(
        "--max-waist-delta",
        type=float,
        default=1.5,
        help="Feedback-relative waist safety clamp in rad (0 disables; default: 1.5).",
    )
    parser.add_argument(
        "--max-hand-delta",
        type=float,
        default=0.8,
        help="Feedback-relative Dex3 hand safety clamp in rad (0 disables; default: 0.8).",
    )
    parser.add_argument(
        "--max-head-delta",
        type=float,
        default=0.7,
        help="Feedback-relative head safety clamp in rad (0 disables; default: 0.7).",
    )
    parser.add_argument(
        "--enable-locomotion",
        action="store_true",
        help="Allow policy vx/vy/vyaw/height to drive SLOW_WALK / IDEL_SQUAT (default: stationary IDLE).",
    )
    parser.add_argument(
        "--disable-head",
        action="store_true",
        help="Do not write to G1 head raw-position DDS even in --live mode.",
    )
    parser.add_argument(
        "--allow-missing-odom",
        action="store_true",
        help="Fallback to 0.7107m height if rt/odommodestate is absent (useful in dry-run).",
    )
    parser.add_argument(
        "--max-sensor-age-ms",
        type=float,
        default=300.0,
        help="Maximum allowed age (ms) for camera and DDS state before pausing live output.",
    )
    parser.add_argument(
        "--replay-episode",
        type=Path,
        default=None,
        help="Dry-run bench mode: feed frames/states from a recorded episode directory instead of live hardware.",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=0,
        help="Exit automatically after N control ticks (0 = run until Ctrl+C / 'q').",
    )
    args = parser.parse_args()
    if args.live:
        args.dry_run = False
    if args.replay_episode is not None and args.live:
        parser.error("--replay-episode cannot be combined with --live.")
    return args


def main() -> None:
    args = parse_args()
    head_profile = load_raw_head_profile(args.head_profile)
    home_raw = tuple(head_profile["home_raw_position"])
    ticks_per_rev = float(head_profile["ticks_per_revolution"])

    # 1. Connect to MotionWAM ZMQ Policy Server
    zmq_ctx = zmq.Context()
    req_sock = zmq_ctx.socket(zmq.REQ)
    req_sock.setsockopt(zmq.RCVTIMEO, 15000)
    req_sock.connect(f"tcp://{args.server_host}:{args.server_port}")
    req_sock.send(msgpack_numpy.packb({"endpoint": "get_metadata"}))
    meta_resp = msgpack_numpy.unpackb(req_sock.recv())
    if not meta_resp.get("ok", False):
        raise RuntimeError(f"Policy server metadata check failed: {meta_resp}")
    server_meta = meta_resp["data"]
    instruction = args.instruction or server_meta.get("default_instruction", "")
    horizon = int(server_meta["action_horizon"])

    sched_cfg = AsyncScheduleConfig(
        horizon=horizon,
        execute_horizon=int(args.execute_horizon),
        stride=int(args.stride),
        policy_hz=float(args.policy_hz),
        ctrl_mode=str(args.ctrl_mode),
        ctrl_hz=args.ctrl_hz,
        handoff_blend_steps=int(args.handoff_blend_steps),
        late_grace_steps=int(args.late_grace_steps),
        camera_latency_comp_ms=float(args.camera_latency_comp_ms),
    )
    scheduler = AsyncChunkScheduler(sched_cfg)

    print(
        f"[policy] Connected to tcp://{args.server_host}:{args.server_port} "
        f"(horizon={horizon}, dim={server_meta['action_dim']}, "
        f"mode={'LIVE' if args.live else 'DRY-RUN'})",
        flush=True,
    )
    print(f"[schedule] {sched_cfg.describe()}", flush=True)
    if sched_cfg.overlap == 0:
        print(
            "[schedule] WARNING: overlap O=0 (S == R); handoffs will use late-grace tail while waiting.",
            flush=True,
        )

    # 2. Initialize sensors & optional live outputs
    replay_src: ReplaySensorSource | None = None
    cam_sub: StereoCameraSubscriber | None = None
    robot_dds: G1DDSRobotInterface | None = None
    sonic_pub: zmq.Socket | None = None

    if args.replay_episode is not None:
        replay_src = ReplaySensorSource(args.replay_episode, policy_hz=sched_cfg.policy_hz)
        print(f"[sensor] Replay dry-run source: {args.replay_episode}", flush=True)
    else:
        cam_sub = StereoCameraSubscriber(args.camera_endpoint)
        robot_dds = G1DDSRobotInterface(
            args.interface,
            head_profile,
            enable_head_write=(args.live and not args.disable_head),
            allow_missing_odom=(args.allow_missing_odom or args.dry_run),
        )
        print(
            f"[sensor] Subscribed camera={args.camera_endpoint}, DDS interface={args.interface}, "
            f"head_zero={home_raw}",
            flush=True,
        )

    if args.live:
        sonic_pub = zmq_ctx.socket(zmq.PUB)
        sonic_pub.setsockopt(zmq.LINGER, 100)
        sonic_pub.bind(f"tcp://*:{args.sonic_zmq_port}")
        time.sleep(0.3)  # allow SONIC ZMQ subscribers to complete handshake
        print(
            f"[live] Bound SONIC ZMQ PUB tcp://*:{args.sonic_zmq_port} "
            f"(locomotion={'ENABLED' if args.enable_locomotion else 'IDLE-ONLY'}, "
            f"head={'ENABLED' if not args.disable_head else 'DISABLED'})",
            flush=True,
        )
        print(
            "\n====================================================================\n"
            "  LIVE MODE STARTS PAUSED. Verify G1 is standing safely & SONIC shows\n"
            "  'Init Done'. Press [Enter] to start/resume, 'p'+[Enter] to pause,\n"
            "  'q'+[Enter] or Ctrl+C to stop. Press 'O' in SONIC terminal for E-STOP!\n"
            "====================================================================\n",
            flush=True,
        )

    stop_event = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())

    # Background async inference worker so SONIC heartbeat never stalls
    obs_queue: queue.Queue[tuple[PendingChunkRequest, np.ndarray, np.ndarray]] = queue.Queue(maxsize=2)
    result_queue: queue.Queue[ChunkResult] = queue.Queue(maxsize=4)

    def _make_worker_sock() -> zmq.Socket:
        s = zmq_ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.RCVTIMEO, int(args.infer_timeout_ms))
        s.setsockopt(zmq.SNDTIMEO, int(args.infer_timeout_ms))
        s.connect(f"tcp://{args.server_host}:{args.server_port}")
        return s

    def _infer_worker() -> None:
        sock = _make_worker_sock()
        try:
            while not stop_event.is_set():
                try:
                    req, img, st34 = obs_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                t0 = time.perf_counter()
                try:
                    payload = {
                        "endpoint": "predict_action",
                        "data": {"examples": [{"image": img, "state": st34, "lang": instruction}]},
                    }
                    sock.send(msgpack_numpy.packb(payload))
                    resp = msgpack_numpy.unpackb(sock.recv())
                    rtt_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.get("ok", False):
                        chunk = np.asarray(resp["data"]["unnormalized_actions"][0], dtype=np.float32)
                        infer_ms = float(resp["data"].get("inference_ms", rtt_ms))
                        if chunk.ndim == 2 and chunk.shape[1] == ACTION_DIM and np.all(np.isfinite(chunk)):
                            result_queue.put(
                                ChunkResult(
                                    request=req,
                                    actions=chunk,
                                    rtt_ms=rtt_ms,
                                    infer_ms=infer_ms,
                                    ok=True,
                                )
                            )
                        else:
                            result_queue.put(
                                ChunkResult(
                                    request=req,
                                    actions=None,
                                    rtt_ms=rtt_ms,
                                    infer_ms=infer_ms,
                                    ok=False,
                                    error=f"Invalid chunk shape/values: {chunk.shape}",
                                )
                            )
                    else:
                        err = str(resp.get("error", "unknown server error"))
                        print(f"[infer] Server error (req={req.req_id}): {err}", flush=True)
                        result_queue.put(
                            ChunkResult(request=req, actions=None, rtt_ms=rtt_ms, infer_ms=0.0, ok=False, error=err)
                        )
                except zmq.ZMQError as exc:
                    rtt_ms = (time.perf_counter() - t0) * 1000.0
                    if not stop_event.is_set():
                        print(f"[infer] ZMQ error (req={req.req_id}): {exc} -> recreating REQ socket", flush=True)
                    result_queue.put(
                        ChunkResult(request=req, actions=None, rtt_ms=rtt_ms, infer_ms=0.0, ok=False, error=str(exc))
                    )
                    # Reset REQ socket state machine after timeout/error
                    try:
                        sock.close(linger=0)
                    except Exception:
                        pass
                    if not stop_event.is_set():
                        sock = _make_worker_sock()
                except Exception as exc:
                    rtt_ms = (time.perf_counter() - t0) * 1000.0
                    if not stop_event.is_set():
                        print(f"[infer] Request failed (req={req.req_id}): {exc}", flush=True)
                    result_queue.put(
                        ChunkResult(request=req, actions=None, rtt_ms=rtt_ms, infer_ms=0.0, ok=False, error=str(exc))
                    )
        finally:
            try:
                sock.close(linger=0)
            except Exception:
                pass

    worker = threading.Thread(target=_infer_worker, name="vla-req", daemon=True)
    worker.start()

    paused = bool(args.live)  # dry-run runs immediately; live waits for operator Enter
    sonic_started = False
    heading_yaw = 0.0
    blend_start_mono: float | None = None
    blend_origin_act38: np.ndarray | None = None
    last_sent_act38: np.ndarray | None = None
    was_sensors_fresh = True
    delta_clamp_count = 0
    replay_abs_errs: list[np.ndarray] = []

    ctrl_hz = sched_cfg.effective_ctrl_hz
    dt = 1.0 / ctrl_hz
    log_every = max(1, int(round(ctrl_hz / 2.0)))  # ~2 Hz status prints
    tick = 0

    try:
        next_tick = time.monotonic()
        while not stop_event.is_set():
            # Phase-locked loop timestamp prevents OS sleep jitter from causing off-by-one step drift
            tick_mono = next_tick
            cmd_key = poll_stdin_key()
            if cmd_key is not None:
                if cmd_key == "q":
                    print("[operator] 'q' received -> stopping.", flush=True)
                    break
                elif cmd_key == "p":
                    paused = True
                    scheduler.reset()
                    print("[operator] PAUSED (holding current pose; async scheduler reset).", flush=True)
                else:
                    if paused:
                        paused = False
                        scheduler.reset()
                        blend_start_mono = tick_mono
                        blend_origin_act38 = None  # captured from fresh state below
                        print(f"[operator] RESUMED (blending over {args.blend_seconds:.1f}s).", flush=True)

            # 1. Drain completed async inference responses on main thread
            while True:
                try:
                    res = result_queue.get_nowait()
                except queue.Empty:
                    break
                scheduler.on_chunk_received(res)

            # 2. Read latest observation (replay stays time-locked to 30 Hz policy clock)
            gt_act38: np.ndarray | None = None
            replay_frame_idx = -1
            if replay_src is not None:
                elapsed_s = scheduler.elapsed_policy_seconds(tick_mono)
                rgb224, state34, gt_act38, replay_frame_idx, ages = replay_src.obs_at_time(elapsed_s)
            else:
                assert cam_sub is not None and robot_dds is not None
                rgb224, cam_age_s = cam_sub.latest()
                state34, ages = robot_dds.snapshot_state34()
                ages["camera_ms"] = cam_age_s * 1000.0

            max_age = max(ages.values()) if ages else float("inf")
            sensors_fresh = (
                rgb224 is not None
                and state34 is not None
                and max_age <= args.max_sensor_age_ms
            )

            if state34 is not None and last_sent_act38 is None:
                last_sent_act38 = state34_to_hold_action38(state34)

            if not sensors_fresh and was_sensors_fresh and not paused:
                scheduler.reset()
                blend_start_mono = tick_mono
                blend_origin_act38 = None
            was_sensors_fresh = sensors_fresh

            # 3. Trigger next async inference request when active chunk reaches step S (or cold start)
            if not paused and sensors_fresh:
                trig_req = scheduler.poll_trigger(tick_mono)
                if trig_req is not None:
                    try:
                        obs_queue.put_nowait((trig_req, rgb224, state34))
                    except queue.Full:
                        # Worker queue unexpectedly full; clear pending so next tick retries cleanly
                        scheduler.pending = None
                        if scheduler.active is not None:
                            scheduler.active.triggered_next = False

            # 4. Step zero-phase-lag scheduler to get 38-D action target
            sched_status = "paused" if paused else "sensor_stale"
            sched_tau = 0.0
            sched_req_id = -1
            sched_e_ovlp: float | None = None
            allow_active_motion = False

            if not paused and sensors_fresh:
                step_out = scheduler.step(tick_mono)
                sched_status = step_out.status
                sched_tau = step_out.tau
                sched_req_id = step_out.active_req_id
                sched_e_ovlp = step_out.last_e_ovlp_rad

                if step_out.need_reblend_from_state:
                    blend_start_mono = tick_mono
                    blend_origin_act38 = None
                    print(
                        "[scheduler] WARNING: Late handoff exceeded grace window -> "
                        "holding safe IDLE pose & re-requesting fresh chunk.",
                        flush=True,
                    )

                if step_out.action38 is not None:
                    raw_target38 = step_out.action38
                    allow_active_motion = True

                    # Startup/resume smooth pose ramp from measured state34
                    if args.blend_seconds > 0 and blend_start_mono is not None:
                        if blend_origin_act38 is None and state34 is not None:
                            blend_origin_act38 = state34_to_hold_action38(state34)
                        if blend_origin_act38 is not None:
                            alpha = min(1.0, max(0.0, (tick_mono - blend_start_mono) / args.blend_seconds))
                            target38 = (1.0 - alpha) * blend_origin_act38 + alpha * raw_target38
                            target38[32:36] = raw_target38[32:36] * alpha
                            if alpha >= 1.0:
                                blend_start_mono = None
                        else:
                            target38 = raw_target38
                    else:
                        target38 = raw_target38

                    # Optional feedback-relative safety delta guard (only in live/measured-state checks)
                    if state34 is not None and replay_src is None:
                        target38, max_clip, clipped_groups = apply_feedback_delta_guard(
                            target38,
                            state34,
                            max_arm_delta=args.max_arm_delta,
                            max_waist_delta=args.max_waist_delta,
                            max_hand_delta=args.max_hand_delta,
                            max_head_delta=args.max_head_delta,
                        )
                        if clipped_groups:
                            delta_clamp_count += 1
                            if delta_clamp_count == 1 or delta_clamp_count % log_every == 0:
                                print(
                                    f"[safety] Feedback delta guard clamped {clipped_groups} "
                                    f"by max={max_clip:.3f} rad (count={delta_clamp_count})",
                                    flush=True,
                                )

                    if gt_act38 is not None and blend_start_mono is None:
                        replay_abs_errs.append(np.abs(target38 - gt_act38))

                    last_sent_act38 = target38
                else:
                    target38 = last_sent_act38
            else:
                if args.live and not paused and not sensors_fresh and tick % log_every == 0:
                    print(f"[safety] Sensor stale/missing ({ages}); holding last safe pose.", flush=True)
                target38 = last_sent_act38

            # 5. Convert & dispatch (or log in dry-run)
            if target38 is not None:
                wbc36, head2 = split_g1_dex3_head_action(target38)
                ub17 = wbc36_to_sonic_upper_body17(wbc36)
                lh7 = wbc36[14:21].astype(np.float32).tolist()
                rh7 = wbc36[21:28].astype(np.float32).tolist()
                head_yaw, head_pitch = float(head2[0]), float(head2[1])
                id0_tick, id1_tick = head_rad_to_raw_ticks(
                    head_yaw, head_pitch, home_raw, ticks_per_rev
                )

                # Locomotion command
                loco_mode = LOCOMOTION_IDLE
                movement = [0.0, 0.0, 0.0]
                facing = [math.cos(heading_yaw), math.sin(heading_yaw), 0.0]
                speed = -1.0
                height_cmd = -1.0

                if args.enable_locomotion and allow_active_motion:
                    target_h = float(np.clip(wbc36[31], 0.45, 0.78))
                    vx_b, vy_b, vyaw = float(wbc36[32]), float(wbc36[33]), float(wbc36[34])
                    if abs(vyaw) >= 0.05:
                        heading_yaw += vyaw * dt
                    facing = [math.cos(heading_yaw), math.sin(heading_yaw), 0.0]
                    speed_xy = math.hypot(vx_b, vy_b)
                    if speed_xy >= 0.08:
                        loco_mode = LOCOMOTION_SLOW_WALK
                        vx_w = facing[0] * vx_b - facing[1] * vy_b
                        vy_w = facing[1] * vx_b + facing[0] * vy_b
                        movement = [vx_w / speed_xy, vy_w / speed_xy, 0.0]
                        speed = float(np.clip(speed_xy, 0.1, 0.6))
                    elif target_h < 0.63:
                        loco_mode = LOCOMOTION_IDEL_SQUAT
                        height_cmd = target_h

                planner_pkt = build_planner_message(
                    mode=loco_mode,
                    movement=movement,
                    facing=facing,
                    speed=speed,
                    height=height_cmd,
                    upper_body_position=ub17,
                    left_hand_position=lh7,
                    right_hand_position=rh7,
                )
                heartbeat_pkt = pack_pose_message(
                    {
                        "stream_mode": np.array([STREAM_MODE_PLANNER], dtype=np.int32),
                        "source_monotonic_ns": np.array([time.monotonic_ns()], dtype=np.int64),
                    },
                    topic="manager_state",
                )

                if args.live and sonic_pub is not None:
                    if allow_active_motion:
                        sonic_pub.send(heartbeat_pkt)
                        sonic_pub.send(planner_pkt)
                        if not sonic_started:
                            sonic_pub.send(build_command_message(start=True, stop=False, planner=True))
                            sonic_started = True
                            print("[live] Sent start=True, planner=True to SONIC.", flush=True)
                        if robot_dds is not None and not args.disable_head:
                            robot_dds.send_head_radians(head_yaw, head_pitch)
                    elif sonic_started:
                        # Keep SONIC alive in stationary IDLE holding last upper body while paused/waiting/timeout
                        sonic_pub.send(heartbeat_pkt)
                        sonic_pub.send(
                            build_planner_message(
                                mode=LOCOMOTION_IDLE,
                                movement=[0.0, 0.0, 0.0],
                                facing=facing,
                                speed=-1.0,
                                height=-1.0,
                                upper_body_position=ub17,
                                left_hand_position=lh7,
                                right_hand_position=rh7,
                            )
                        )

                if tick % log_every == 0:
                    status_tag = "PAUSED" if paused else ("LIVE" if args.live else "DRY-RUN")
                    ovlp_str = f"{sched_e_ovlp:.3f}" if sched_e_ovlp is not None else "n/a"
                    replay_str = f" ep_f={replay_frame_idx:04d}" if replay_src is not None else ""
                    print(
                        f"[{status_tag} {sched_cfg.ctrl_mode} tick={tick:05d}{replay_str}] "
                        f"st={sched_status} req={sched_req_id} tau={sched_tau:4.1f}/{sched_cfg.execute_horizon} "
                        f"ho={scheduler.metrics.handoffs}(late={scheduler.metrics.late_handoffs}) "
                        f"rtt={scheduler.last_rtt_ms:5.1f}ms E_ovlp={ovlp_str} | "
                        f"waist(y,r,p)=({ub17[0]:+.2f},{ub17[1]:+.2f},{ub17[2]:+.2f}) "
                        f"L_sh_p={ub17[3]:+.2f} R_sh_p={ub17[4]:+.2f} "
                        f"head=({math.degrees(head_yaw):+5.1f}deg,{math.degrees(head_pitch):+5.1f}deg -> "
                        f"ID0={id0_tick:.0f},ID1={id1_tick:.0f}) loco={loco_mode}",
                        flush=True,
                    )
            else:
                if tick % log_every == 0:
                    print(f"[waiting tick={tick:05d}] Waiting for initial sensors ({ages})...", flush=True)

            tick += 1
            if args.max_ticks > 0 and tick >= args.max_ticks:
                print(f"[done] Reached --max-ticks={args.max_ticks}, exiting.", flush=True)
                break

            next_tick += dt
            now_after = time.monotonic()
            sleep_s = next_tick - now_after
            if sleep_s > 0:
                time.sleep(sleep_s)
            elif sleep_s < -dt:
                # Resync phase clock only on genuine >1-tick overrun
                next_tick = now_after
    finally:
        stop_event.set()
        worker.join(timeout=1.5)
        summary = scheduler.metrics.summary()
        summary["schedule"] = sched_cfg.describe()
        summary["delta_clamp_count"] = delta_clamp_count
        if replay_abs_errs:
            err_arr = np.stack(replay_abs_errs, axis=0)
            summary["replay_gt_mae_all38"] = float(np.mean(err_arr))
            summary["replay_gt_mae_cont19"] = float(np.mean(err_arr[:, list(CONT_JOINT_INDICES)]))
        print("\n[scheduler summary]", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        if args.live and sonic_pub is not None and sonic_started:
            try:
                print("[shutdown] Sending graceful stop to SONIC...", flush=True)
                sonic_pub.send(build_command_message(start=False, stop=True, planner=True))
                time.sleep(0.05)
            except Exception:
                pass
        if sonic_pub is not None:
            sonic_pub.close(linger=100)
        if cam_sub is not None:
            cam_sub.close()
        if robot_dds is not None:
            robot_dds.close()
        req_sock.close(linger=0)
        zmq_ctx.term()
        print("[shutdown] Clean exit complete.", flush=True)


if __name__ == "__main__":
    main()
