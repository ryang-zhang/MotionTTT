#!/usr/bin/env python3
"""Offline ZMQ open-loop replay & accuracy check on `task_gray_trimmed_perfect_30hz`.

Connects to `server_policy_g1_dex3_head.py` over ZMQ REQ/REP, feeds real ZED Mini
frames + 34-D states from a recorded episode (`dds_aligned.npz`), measures end-to-end
ZMQ latency, compares predicted 38-D action chunks against ground-truth actions, and
saves a diagnostic trajectory plot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zmq

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from deployment.model_server.tools import msgpack_numpy

for _cand in (_REPO_ROOT / "client", _REPO_ROOT.parent / "scripts"):
    if (_cand / "motionwam_async_scheduler.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
from motionwam_async_scheduler import CONT_JOINT_INDICES, simulate_async_rollout_30hz  # noqa: E402


def build_gt_34_38(episode_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(episode_dir / "dds_aligned.npz", allow_pickle=False) as d:
        valid = d["valid"]
        rows = np.flatnonzero(valid)
        obs = d["observation.state"][rows]  # (N, 45)
        act = d["action"][rows]  # (N, 45)
        h = d["observation.base_height_odom"][rows][:, None]
        v_odom = d["observation.base_velocity_odom"][rows]
        imu_w = d["observation.imu_angular_velocity"][rows]

        vx = np.clip(v_odom[:, 0:1], -0.6, 0.6)
        vy = np.clip(v_odom[:, 1:2], -0.5, 0.5)
        vyaw = np.clip(imu_w[:, 2:3], -1.2, 1.2)
        zeros = np.zeros((len(rows), 1), dtype=np.float32)

        state34 = np.concatenate(
            [
                obs[:, 15:29],        # left_arm(7) + right_arm(7)
                obs[:, 29:43],        # left_hand(7) + right_hand(7)
                obs[:, [13, 14, 12]], # waist [roll, pitch, yaw]
                h,                    # base_height
                obs[:, 43:45],        # head [yaw, pitch]
            ],
            axis=1,
        ).astype(np.float32)

        action38 = np.concatenate(
            [
                act[:, 15:29],        # left_arm(7) + right_arm(7)
                act[:, 29:43],        # left_hand(7) + right_hand(7)
                act[:, [13, 14, 12]], # waist [roll, pitch, yaw]
                h,                    # height
                vx,
                vy,
                vyaw,
                zeros,                # target_yaw (0.0)
                act[:, 43:45],        # head [yaw, pitch]
            ],
            axis=1,
        ).astype(np.float32)

        left_imgs = d["camera_left_image"][rows]
        right_imgs = d["camera_right_image"][rows]
    return state34, action38, left_imgs, right_imgs


def load_rgb_224(episode_dir: Path, rel_path: str) -> np.ndarray:
    bgr = cv2.imread(str(episode_dir / str(rel_path)), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {episode_dir / str(rel_path)}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)


def zmq_call(sock: zmq.Socket, endpoint: str, data: dict | None = None) -> dict:
    req = {"endpoint": endpoint}
    if data is not None:
        req["data"] = data
    sock.send(msgpack_numpy.packb(req))
    resp = msgpack_numpy.unpackb(sock.recv())
    if not resp.get("ok", False):
        raise RuntimeError(f"Server returned error on {endpoint!r}: {resp.get('error')}")
    return resp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5558)
    default_ep = os.environ.get("MOTIONWAM_EVAL_EPISODE", "")
    parser.add_argument(
        "--episode_dir",
        type=Path,
        default=Path(default_ep) if default_ep else None,
        required=(not bool(default_ep)),
        help="Path to recorded 30Hz episode directory containing dds_aligned.npz (or set MOTIONWAM_EVAL_EPISODE).",
    )
    parser.add_argument("--execute_horizon", type=int, default=32, help="Async handoff step R (default: 32).")
    parser.add_argument("--stride", type=int, default=28, help="Frame stride S between chunk queries (default: 28).")
    parser.add_argument(
        "--handoff_blend_steps",
        type=int,
        default=6,
        help="Same-phase cosine blend steps K across handoffs (default: 6; 0 = pure hard cut).",
    )
    parser.add_argument("--max_chunks", type=int, default=30, help="Max chunks to evaluate.")
    parser.add_argument(
        "--save_plot",
        type=Path,
        default=_REPO_ROOT / "outputs" / "offline_eval.png",
    )
    parser.add_argument(
        "--save_json",
        type=Path,
        default=_REPO_ROOT / "outputs" / "offline_eval_summary.json",
    )
    args = parser.parse_args()

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 60000)
    sock.connect(f"tcp://{args.host}:{args.port}")

    meta = zmq_call(sock, "get_metadata")["data"]
    print("[server metadata]", json.dumps(meta, indent=2, ensure_ascii=False))
    horizon = int(meta["action_horizon"])
    instruction = meta.get("default_instruction", "")

    state34, action38, left_imgs, right_imgs = build_gt_34_38(args.episode_dir)
    total_frames = len(state34)
    print(f"[episode] {args.episode_dir.name}: {total_frames} valid 30Hz frames")

    # Quick eye sanity check on 5 evenly-spaced frames: left eye vs right eye MAE
    probe_indices = np.linspace(0, max(0, total_frames - horizon - 1), num=min(5, total_frames // horizon), dtype=int)
    left_maes, right_maes = [], []
    for idx in probe_indices:
        gt_chunk = action38[idx : idx + horizon]
        for eye_imgs, bucket in ((left_imgs, left_maes), (right_imgs, right_maes)):
            img = load_rgb_224(args.episode_dir, eye_imgs[idx])
            resp = zmq_call(
                sock,
                "predict_action",
                {"examples": [{"image": img, "state": state34[idx], "lang": instruction}]},
            )
            pred_chunk = resp["data"]["unnormalized_actions"][0]
            bucket.append(float(np.mean(np.abs(pred_chunk - gt_chunk))))
    print(
        f"[eye check] Left-eye chunk MAE={np.mean(left_maes):.4f} rad vs Right-eye chunk MAE={np.mean(right_maes):.4f} rad"
    )

    # Full strided rollout over the episode using left eye
    eval_starts = list(range(0, total_frames - horizon, args.stride))[: args.max_chunks]
    pred_chunks: list[np.ndarray] = []
    latencies_ms, server_ms = [], []
    step0_errs, full_chunk_errs = [], []

    for idx in eval_starts:
        img = load_rgb_224(args.episode_dir, left_imgs[idx])
        t0 = time.perf_counter()
        resp = zmq_call(
            sock,
            "predict_action",
            {"examples": [{"image": img, "state": state34[idx], "lang": instruction}]},
        )
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(rtt_ms)
        server_ms.append(float(resp["data"].get("inference_ms", rtt_ms)))

        pred_chunk = np.asarray(resp["data"]["unnormalized_actions"][0], dtype=np.float32)  # (50, 38)
        gt_chunk = action38[idx : idx + horizon]
        step0_errs.append(np.abs(pred_chunk[0] - gt_chunk[0]))
        full_chunk_errs.append(np.mean(np.abs(pred_chunk - gt_chunk), axis=0))
        pred_chunks.append(pred_chunk)

    use_async_stitch = (
        len(pred_chunks) >= 2
        and 1 <= args.stride <= args.execute_horizon <= horizon
        and 2 * args.stride >= args.execute_horizon
        and 0 <= args.handoff_blend_steps <= (horizon - args.execute_horizon)
    )
    async_eval_summary: dict | None = None
    handoff_steps: list[int] = []
    if use_async_stitch:
        stitched = simulate_async_rollout_30hz(
            pred_chunks,
            execute_horizon=args.execute_horizon,
            stride=args.stride,
            handoff_blend_steps=args.handoff_blend_steps,
        )
        pred_cat = stitched["trajectory"]
        gt_cat = action38[: len(pred_cat)]
        handoff_steps = stitched["handoff_steps"]
        stitched_hard = (
            stitched
            if args.handoff_blend_steps == 0
            else simulate_async_rollout_30hz(
                pred_chunks,
                execute_horizon=args.execute_horizon,
                stride=args.stride,
                handoff_blend_steps=0,
            )
        )
        async_eval_summary = {
            "horizon": horizon,
            "execute_horizon_R": args.execute_horizon,
            "stride_S": args.stride,
            "overlap_O": args.execute_horizon - args.stride,
            "overlap_deadline_ms": (args.execute_horizon - args.stride) / 30.0 * 1000.0,
            "handoff_blend_steps_K": args.handoff_blend_steps,
            "num_handoffs": stitched["num_handoffs"],
            "e_ovlp_rad_mean": stitched["e_ovlp_rad_mean"],
            "handoff_jerk_mean": stitched["handoff_jerk_mean"],
            "handoff_max_jump_rad_mean": stitched["handoff_max_jump_rad_mean"],
            "handoff_max_jump_rad_p95": stitched["handoff_max_jump_rad_p95"],
            "stitched_gt_mae_all38": float(np.mean(np.abs(pred_cat - gt_cat))),
            "stitched_gt_mae_cont19": float(
                np.mean(np.abs(pred_cat[:, list(CONT_JOINT_INDICES)] - gt_cat[:, list(CONT_JOINT_INDICES)]))
            ),
            "k0_hard_cut_baseline": {
                "handoff_jerk_mean": stitched_hard["handoff_jerk_mean"],
                "handoff_max_jump_rad_mean": stitched_hard["handoff_max_jump_rad_mean"],
                "handoff_max_jump_rad_p95": stitched_hard["handoff_max_jump_rad_p95"],
                "stitched_gt_mae_all38": float(
                    np.mean(np.abs(stitched_hard["trajectory"] - action38[: len(stitched_hard["trajectory"])]))
                ),
            },
        }
    else:
        take = min(args.stride, horizon)
        pred_cat = np.concatenate([c[:take] for c in pred_chunks], axis=0)
        gt_cat = np.concatenate([action38[idx : idx + take] for idx in eval_starts], axis=0)

    step0_mae = np.mean(step0_errs, axis=0)
    chunk_mae = np.mean(full_chunk_errs, axis=0)

    groups = {
        "left_arm[0:7]": slice(0, 7),
        "right_arm[7:14]": slice(7, 14),
        "left_hand[14:21]": slice(14, 21),
        "right_hand[21:28]": slice(21, 28),
        "waist_rpy[28:31]": slice(28, 31),
        "height[31:32]": slice(31, 32),
        "vel_xy_yaw[32:35]": slice(32, 35),
        "head_yaw_pitch[36:38]": slice(36, 38),
    }

    summary = {
        "episode": str(args.episode_dir),
        "num_chunks": len(eval_starts),
        "action_horizon": horizon,
        "execute_horizon": args.execute_horizon,
        "stride": args.stride,
        "handoff_blend_steps": args.handoff_blend_steps,
        "left_eye_probe_mae": float(np.mean(left_maes)),
        "right_eye_probe_mae": float(np.mean(right_maes)),
        "zmq_rtt_ms": {
            "mean": float(np.mean(latencies_ms)),
            "p50": float(np.median(latencies_ms)),
            "p95": float(np.percentile(latencies_ms, 95)),
            "min": float(np.min(latencies_ms)),
            "max": float(np.max(latencies_ms)),
        },
        "server_infer_ms_mean": float(np.mean(server_ms)),
        "overall_step0_mae": float(np.mean(step0_mae)),
        "overall_chunk50_mae": float(np.mean(chunk_mae)),
        "async_schedule_eval": async_eval_summary,
        "group_mae": {
            name: {
                "step0_mae": float(np.mean(step0_mae[sl])),
                "chunk50_mae": float(np.mean(chunk_mae[sl])),
            }
            for name, sl in groups.items()
        },
    }
    print("\n[offline replay summary]")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # Plot representative channels: L/R shoulder_pitch & elbow, L/R hand index, waist pitch/yaw, height, vx, head yaw/pitch
    plot_channels = [
        (0, "L_shoulder_pitch"),
        (3, "L_elbow"),
        (7, "R_shoulder_pitch"),
        (10, "R_elbow"),
        (17, "L_hand_j3"),
        (24, "R_hand_j3"),
        (29, "waist_pitch"),
        (30, "waist_yaw"),
        (31, "base_height"),
        (32, "torso_vx"),
        (36, "head_yaw"),
        (37, "head_pitch"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), sharex=True)
    t_axis = np.arange(len(gt_cat)) / 30.0
    for ax, (ch, title) in zip(axes.flat, plot_channels):
        ax.plot(t_axis, gt_cat[:, ch], label="GT", linewidth=1.4, alpha=0.85)
        ax.plot(t_axis, pred_cat[:, ch], label="Pred", linewidth=1.2, linestyle="--", alpha=0.9)
        for h_step in handoff_steps:
            ax.axvline(h_step / 30.0, color="gray", linestyle=":", linewidth=0.6, alpha=0.4)
        ch_mae = float(np.mean(np.abs(pred_cat[:, ch] - gt_cat[:, ch])))
        ax.set_title(f"[{ch}] {title} (MAE={ch_mae:.3f})")
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("Time (s @ 30Hz)")
    extra_title = (
        f"R={args.execute_horizon}, S={args.stride}, K={args.handoff_blend_steps}, "
        f"E_ovlp={async_eval_summary['e_ovlp_rad_mean']:.4f}, "
        f"Jerk={async_eval_summary['handoff_jerk_mean']:.4f}"
        if async_eval_summary is not None
        else f"stride={args.stride}"
    )
    fig.suptitle(
        f"task_gray_deploy Async Eval ({args.episode_dir.name}, {extra_title}, "
        f"p50={summary['zmq_rtt_ms']['p50']:.1f}ms, chunk50_MAE={summary['overall_chunk50_mae']:.4f})"
    )
    fig.tight_layout()
    args.save_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.save_plot, dpi=140)
    print(f"[saved] plot -> {args.save_plot}")
    print(f"[saved] json -> {args.save_json}")


if __name__ == "__main__":
    main()
