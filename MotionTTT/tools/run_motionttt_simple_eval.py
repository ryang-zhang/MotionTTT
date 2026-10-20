#!/usr/bin/env python3
"""Run paired SIMPLE evaluations; the user starts/stops the complete experiment."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simple_eval_support import (DEFAULT_CHECKPOINT, MODES, ROOT, TASKS, digest,
                                 relocate, stable_seed, task_preflight, validate_stats)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_episodes(path):
    if not path.exists():
        return []
    # The active worker may be appending the final line while we read.
    text = path.read_text()
    return [json.loads(line) for line in text.splitlines(keepends=True) if line.endswith("\n") and line.strip()]


def summarize(output):
    results = [json.loads(p.read_text()) for p in sorted(output.glob("*/jobs/*/*/result.json"))]
    episodes = [e for p in sorted(output.glob("*/jobs/*/*/episodes.jsonl")) for e in read_episodes(p)]
    by_mode = {}
    for mode in MODES:
        rows = [r for r in results if r["mode"] == mode]
        eps = [e for e in episodes if e["mode"] == mode]
        if not rows and not eps:
            continue
        successes = sum(e["success"] for e in eps)
        by_mode[mode] = {"episodes": len(eps), "successes": successes,
            "success_rate": successes / len(eps) if eps else None,
            "expected_prompt_errors": sum(r["status"] == "ERROR" and r.get("expected_error", False) for r in rows),
            "other_job_errors": sum(r["status"] == "ERROR" and not r.get("expected_error", False) for r in rows),
            "completed_jobs": sum(r["status"] == "COMPLETED" for r in rows)}
    paired = {}
    for e in episodes:
        key = (e["task"], e["level"], e["episode"])
        paired.setdefault(key, {})[e["mode"]] = e["success"]
    both = [v for v in paired.values() if all(m in v for m in MODES)]
    comparison = {"paired_episodes": len(both),
        "A_only_success": sum(v[MODES[0]] and not v[MODES[1]] for v in both),
        "B_only_success": sum(v[MODES[1]] and not v[MODES[0]] for v in both),
        "both_success": sum(all(v.values()) for v in both),
        "both_failure": sum(not any(v.values()) for v in both)}
    for mode in MODES:
        comparison[mode + "_paired_success_rate"] = sum(v[mode] for v in both) / len(both) if both else None
    comparison["paired_rate_difference_B_minus_A"] = (
        sum(int(v[MODES[1]]) - int(v[MODES[0]]) for v in both) / len(both) if both else None)
    per_task = []
    for task in sorted({e["task"] for e in episodes}):
        for level in sorted({e["level"] for e in episodes if e["task"] == task}):
            row = {"task": task, "level": level}
            for mode in MODES:
                eps = [e for e in episodes if (e["task"], e["level"], e["mode"]) == (task, level, mode)]
                row[mode] = {"episodes": len(eps), "successes": sum(e["success"] for e in eps)}
            per_task.append(row)
    manifest = json.loads((output / "run_manifest.json").read_text())
    settings = manifest["settings"]
    for mode, row in by_mode.items():
        row["planned_episodes"] = len(manifest["jobs"]) * settings["episodes"]
        row["valid_planned_episodes"] = sum(j["status"] == "READY" for j in manifest["jobs"]) * settings["episodes"]
        row["coverage"] = row["episodes"] / row["valid_planned_episodes"] if row["valid_planned_episodes"] else 0.
    report = {"smoke": settings["smoke"], "modes": by_mode, "comparison": comparison, "per_task_level": per_task}
    write_json(output / "report.json", report)
    (output / "summary.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    return report


def stop_process(process):
    if process is None:
        return
    # Kill the group even when its leader exited: simulator grandchildren may
    # otherwise survive a worker error or Ctrl-C.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def check_port_available(port):
    with socket.socket() as probe:
        # The HTTP server uses SO_REUSEADDR too. Match it here so TIME_WAIT
        # sockets from A do not prevent starting B on the same listening port.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path(os.getenv("CHECKPOINT", str(DEFAULT_CHECKPOINT))))
    p.add_argument("--simple-root", type=Path, default=Path(os.getenv("SIMPLE_ROOT", "/home/ruiyangz/eval/SIMPLE")))
    p.add_argument("--simple-python", default=os.getenv("SIMPLE_PYTHON", "/home/ruiyangz/eval/miniconda3/envs/simple/bin/python"))
    p.add_argument("--modes", nargs="+", choices=MODES, default=os.getenv("MODES", " ".join(MODES)).split())
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=os.getenv("TASKS", "").split() or None)
    p.add_argument("--levels", nargs="+", type=int, choices=(0, 1, 2), default=[int(x) for x in os.getenv("LEVELS", "0 1 2").split()])
    p.add_argument("--episodes", type=int, default=int(os.getenv("EPISODES", "10")))
    p.add_argument("--episode-start", type=int, default=int(os.getenv("EPISODE_START", "0")))
    # Match the original MotionWAM SIMPLE launcher: 32 executed, 10 remaining.
    p.add_argument("--execute-steps", type=int, default=int(os.getenv("EXECUTE_STEPS", "32")),
                   help="boundary: actions committed per chunk; overlap: fixed re-plan interval")
    p.add_argument("--prefetch-start-step", type=int, default=int(os.getenv("PREFETCH_START_STEP", "22")),
                   help="Boundary mode only: start predicting after this many actions")
    p.add_argument("--sync-inference", action="store_true", default=os.getenv("SYNC_INFERENCE") == "1",
                   help="Disable asynchronous prefetch for a synchronous comparison")
    p.add_argument("--async-mode", choices=("boundary", "overlap"), default=os.getenv("ASYNC_MODE", "boundary"),
                   help="boundary: switch only after prefetch; overlap: switch as soon as the anchored prediction returns")
    p.add_argument("--rtc", action="store_true", default=os.getenv("RTC") == "1",
                   help="Condition each chunk on the previous chunk's committed actions")
    p.add_argument("--rtc-commit-steps", type=int,
                   default=int(os.environ["RTC_COMMIT_STEPS"]) if os.getenv("RTC_COMMIT_STEPS") else None,
                   help="RTC hard committed-prefix length")
    p.add_argument("--rtc-soft-commit-steps", type=int,
                   default=int(os.getenv("RTC_SOFT_COMMIT_STEPS", "0")),
                   help="RTC cosine-decayed suffix immediately after the hard prefix")
    p.add_argument("--seed", type=int, default=int(os.getenv("SEED", "42")))
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "22086")))
    p.add_argument("--policy-gpu", default=os.getenv("POLICY_GPU", "0"))
    p.add_argument("--sim-gpu", default=os.getenv("SIM_GPU", "1"))
    p.add_argument("--max-episode-steps", type=int, default=int(os.environ["MAX_EPISODE_STEPS"]) if os.getenv("MAX_EPISODE_STEPS") else None)
    p.add_argument("--output", type=Path, default=Path(os.environ["EVAL_DIR"]) if os.getenv("EVAL_DIR") else None)
    p.add_argument("--dry-run", action="store_true", default=os.getenv("DRY_RUN") == "1")
    p.add_argument("--smoke", action="store_true", default=os.getenv("SMOKE") == "1")
    p.add_argument("--no-save-video", action="store_true", default=os.getenv("SAVE_VIDEO") == "0")
    p.add_argument("--no-inference-optimizations", action="store_true",
                   help="Disable the three inference optimizations for a baseline comparison")
    p.add_argument("--resume", action="store_true", default=os.getenv("RESUME") == "1")
    p.add_argument("--summarize", type=Path)
    return p.parse_args()


def main():
    args = parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize.resolve()), indent=2))
        return 0
    if args.smoke:
        args.tasks = args.tasks or ["G1WholebodyBendPickMP-v0", "G1WholebodyOpenTrashCanTeleop-v0"]
        args.levels, args.episodes = [0], 1
        args.max_episode_steps = args.max_episode_steps or 90
    args.tasks = args.tasks or list(TASKS)
    if args.episodes < 1 or args.episode_start < 0 or not 1 <= args.execute_steps <= 50:
        raise ValueError("Invalid episodes, episode-start or execute-steps")
    remaining = args.execute_steps - args.prefetch_start_step
    if args.rtc_commit_steps is None:
        args.rtc_commit_steps = (
            50 - args.execute_steps - args.rtc_soft_commit_steps
            if args.async_mode == "overlap" else remaining
        )
    if args.async_mode == "overlap":
        if args.sync_inference:
            raise ValueError("Overlap inference requires asynchronous inference")
        if not 1 <= args.execute_steps < 50:
            raise ValueError("Overlap inference requires 1 <= execute-steps < 50")
    elif not args.sync_inference and (not 0 < args.prefetch_start_step < args.execute_steps
                                      or 50 - remaining < args.execute_steps):
        raise ValueError("Async inference requires 0 < prefetch-start-step < execute-steps and "
                         "50 - (execute-steps - prefetch-start-step) >= execute-steps")
    rtc_reference_steps = args.rtc_commit_steps + args.rtc_soft_commit_steps
    if args.rtc and not (0 < args.rtc_commit_steps < 50 and 0 <= args.rtc_soft_commit_steps < 50
                         and args.execute_steps + rtc_reference_steps <= 50):
        raise ValueError("--rtc requires 0 < rtc-commit-steps < 50, "
                         "0 <= rtc-soft-commit-steps < 50, and "
                         "execute-steps + rtc-commit-steps + rtc-soft-commit-steps <= 50")
    if args.rtc and args.sync_inference:
        raise ValueError("RTC requires asynchronous inference; do not combine --rtc with --sync-inference")
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.checkpoint.resolve().parents[1] / "config.yaml")
    validate_stats(json.loads((args.checkpoint.resolve().parents[1] / "dataset_statistics.json").read_text()))
    cache = Path(relocate(str(cfg.framework.cosmos25.prompt_embeds_path)))
    base = Path(relocate(str(cfg.framework.cosmos25.base_model)))
    for path in [args.checkpoint, cache / "manifest.json", base / "model_index.json", Path(args.simple_python)]:
        if not path.exists():
            raise FileNotFoundError(path)
    jobs = []
    for task in args.tasks:
        for level in args.levels:
            data = args.simple_root / "data/evals/simple-eval" / task / f"dr-level-{level}"
            try:
                row = task_preflight(data, task, cache, args.episode_start, args.episodes)
            except Exception as exc:
                row = {"task": task, "status": "ERROR", "error": str(exc)}
            row.update(level=level, data_dir=str(data), expected_error=row.get("error") == "PROMPT_MISMATCH")
            jobs.append(row)
            print(f"[{row['status']}] {task} level={level} {row.get('error') or ''}", flush=True)
    print(f"Per mode: jobs={len(jobs)} ready={sum(j['status']=='READY' for j in jobs)} "
          f"errors={sum(j['status']=='ERROR' for j in jobs)}; modes={args.modes}", flush=True)
    print(f"Action schedule: predict=50 execute={args.execute_steps} "
          + ("synchronous" if args.sync_inference else
             (f"async_mode={args.async_mode} replan_every={args.execute_steps}; switch when ready"
              if args.async_mode == "overlap" else
              f"async prefetch_at={args.prefetch_start_step} skip={remaining}; wait at boundary if late"))
          + f"; rtc={'on' if args.rtc else 'off'}"
          + (f" hard={args.rtc_commit_steps} soft={args.rtc_soft_commit_steps}"
             if args.rtc else ""), flush=True)
    if args.dry_run:
        return int(any(j["status"] == "ERROR" and not j["expected_error"] for j in jobs))
    output = args.output or args.simple_root / "data/evals_motionttt" / ("steps1682_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    output = output.resolve()
    checkpoint_info = {"path": str(args.checkpoint.resolve()), "sha256": digest(args.checkpoint)}
    source_paths = [ROOT / "serve_motionttt_simple.py", ROOT / "simple_eval_support.py", Path(__file__).resolve(),
        ROOT / "DiT4DiT/model/modules/action_model/ActionDiT.py", ROOT / "DiT4DiT/model/framework/DiT4DiT.py",
        ROOT / "DiT4DiT/model/modules/vlm/prompt_cache.py", ROOT / "DiT4DiT/model/framework/base_framework.py",
        ROOT / "DiT4DiT/model/modules/action_model/flow_matching_head/ttt_layer.py",
        ROOT / "DiT4DiT/model/modules/action_model/flow_matching_head/cross_attention_dit.py",
        ROOT / "DiT4DiT/model/modules/action_model/flow_matching_head/action_encoder.py",
        ROOT / "DiT4DiT/model/modules/vlm/Cosmos25.py"]
    source_paths += [args.simple_root / "src/simple" / path for path in
        ("baselines/motionttt_common.py", "baselines/motionttt.py", "baselines/motionttt_decoupled_wbc.py",
         "baselines/psi0.py", "baselines/psi0_decoupled_wbc.py", "cli/eval.py", "cli/eval_decoupled_wbc.py",
         "tasks/g1_wholebody_bend_pick_and_place_teleop.py",
         "tasks/g1_wholebody_pick_and_bend_place_mp.py",
         "tasks/g1_wholebody_xmove_pick_teleop.py")]
    settings = {k: v for k, v in vars(args).items() if k not in {"output", "resume", "dry_run", "summarize"}}
    settings = json.loads(json.dumps(settings, default=str))
    repositories = {}
    for repo in (ROOT, args.simple_root):
        try:
            repositories[str(repo)] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            repositories[str(repo)] = None
    settings.update(checkpoint_info=checkpoint_info, ttt_clock="robot_decision", prompt_source="episode_task",
        repositories=repositories,
        code={str(p): digest(p) for p in source_paths},
        config_sha256=digest(args.checkpoint.resolve().parents[1] / "config.yaml"),
        stats_sha256=digest(args.checkpoint.resolve().parents[1] / "dataset_statistics.json"),
        cache_manifest_sha256=digest(cache / "manifest.json"),
        eval_metadata={str(Path(j["data_dir"]) / "meta/episodes.jsonl"): digest(Path(j["data_dir"]) / "meta/episodes.jsonl")
                       for j in jobs if (Path(j["data_dir"]) / "meta/episodes.jsonl").exists()})
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if not args.resume or old["fingerprint"] != fingerprint:
            raise ValueError("Output already exists: use --resume with identical settings/code, or choose a new directory")
    else:
        write_json(manifest_path, {"fingerprint": fingerprint, "settings": settings, "jobs": jobs})
    print(f"Results/videos/logs: {output}", flush=True)
    server = child = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        for mode in args.modes:
            pending = []
            for job in jobs:
                folder = output / mode / "jobs" / job["task"] / f"dr-level-{job['level']}"
                result_path = folder / "result.json"
                if result_path.exists() and json.loads(result_path.read_text())["status"] == "COMPLETED":
                    continue
                if job["status"] == "ERROR":
                    write_json(result_path, {**job, "mode": mode, "planned_episodes": args.episodes})
                else:
                    pending.append((job, folder))
            summarize(output)
            if not pending:
                continue
            check_port_available(args.port)
            server_env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.policy_gpu, PYTHONUNBUFFERED="1",
                              PYTHONHASHSEED=str(args.seed % (2**32)),
                              PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
            mode_dir = output / mode
            mode_dir.mkdir(parents=True, exist_ok=True)
            with (mode_dir / "server.log").open("a") as log:
                optimization_args = ["--no-inference-optimizations"] if args.no_inference_optimizations else []
                rtc_args = (["--rtc", "--rtc-execute-steps", str(args.execute_steps),
                             "--rtc-commit-steps", str(args.rtc_commit_steps),
                             "--rtc-soft-commit-steps", str(args.rtc_soft_commit_steps)]
                            if args.rtc else [])
                server = subprocess.Popen([sys.executable, str(ROOT / "serve_motionttt_simple.py"),
                    "--checkpoint", str(args.checkpoint.resolve()), "--mode", mode, "--port", str(args.port),
                    "--runtime-config", str(mode_dir / "runtime_config.yaml"),
                    *optimization_args, *rtc_args], cwd=ROOT, env=server_env,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 600
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited: see {mode_dir / 'server.log'}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                        info = json.load(r)
                    if info.get("ttt_update_mode") != mode or info.get("checkpoint") != str(args.checkpoint.resolve()):
                        raise RuntimeError("Unexpected policy server identity")
                    break
                except (OSError, TimeoutError):
                    if time.monotonic() > deadline:
                        raise RuntimeError("Server readiness timed out")
                    time.sleep(1)
            print(f"[{mode}] server ready", flush=True)
            write_json(mode_dir / "server_info.json", info)
            for job, folder in pending:
                if folder.exists() and any(folder.iterdir()):
                    archive = output / mode / "incomplete" / (job["task"] + f".level-{job['level']}." + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(folder), str(archive))
                folder.mkdir(parents=True, exist_ok=True)
                # An interrupted task-level is rerun in full; partial videos
                # and accounting above remain archived outside the report.
                is_mp = job["task"].endswith("MP-v0")
                cli = args.simple_root / "src/simple/cli" / ("eval.py" if is_mp else "eval_decoupled_wbc.py")
                policy = "motionttt" if is_mp else "motionttt_decoupled_wbc"
                command = [args.simple_python, str(cli), "simple/" + job["task"], policy,
                    f"dr-level-{job['level']}", "--host", "127.0.0.1", "--port", str(args.port),
                    "--data-format", "lerobot", "--data-dir", job["data_dir"], "--sim-mode", "mujoco_isaac",
                    "--headless", "--num-episodes", str(args.episodes), "--episode-start", str(args.episode_start),
                    "--num-workers", "1", "--eval-dir", str(folder)]
                if args.no_save_video:
                    command.append("--no-save-video")
                if args.max_episode_steps:
                    command += ["--max-episode-steps", str(args.max_episode_steps)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.sim_gpu, PYTHONUNBUFFERED="1", MUJOCO_GL="egl", DISPLAY="",
                    PYTHONHASHSEED=str(stable_seed(args.seed, job["task"], job["level"])),
                    PYTHONPATH=str(args.simple_root / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                    MOTIONTTT_JOB_SEED=str(stable_seed(args.seed, job["task"], job["level"]) % (2**31)),
                    MOTIONTTT_TASK=job["task"], MOTIONTTT_LEVEL=str(job["level"]), MOTIONTTT_MODE=mode,
                    MOTIONTTT_EXECUTE_STEPS=str(args.execute_steps),
                    MOTIONTTT_ASYNC_INFERENCE="0" if args.sync_inference else "1",
                    MOTIONTTT_ASYNC_MODE=args.async_mode,
                    MOTIONTTT_REPLAN_STRIDE=str(args.execute_steps),
                    MOTIONTTT_RTC_COMMIT_STEPS=str(args.rtc_commit_steps if args.rtc else 0),
                    MOTIONTTT_RTC_SOFT_COMMIT_STEPS=str(args.rtc_soft_commit_steps if args.rtc else 0),
                    MOTIONTTT_PREFETCH_START_STEP=str(args.prefetch_start_step), SIMPLE_SKIP_STABILIZATION="0")
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                    env[key] = os.getenv(key, "4")
                print(f"[RUN {mode}] {job['task']} level={job['level']} log={folder / 'launcher.log'}", flush=True)
                started = time.monotonic()
                with (folder / "launcher.log").open("w") as log:
                    child = subprocess.Popen(command, cwd=args.simple_root, env=env, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                seen = 0
                while child.poll() is None:
                    eps = read_episodes(folder / "episodes.jsonl")
                    if len(eps) > seen:
                        print(f"[{mode}] completed {len(eps)}/{args.episodes} episodes, successes={sum(e['success'] for e in eps)}", flush=True)
                        seen = len(eps)
                    time.sleep(1)
                rc = child.returncode
                stop_process(child)
                child = None
                eps = read_episodes(folder / "episodes.jsonl")
                status = "COMPLETED" if rc == 0 and len(eps) == args.episodes else "ERROR"
                write_json(folder / "result.json", {**job, "mode": mode, "status": status,
                    "exit_code": rc, "planned_episodes": args.episodes, "completed_episodes": len(eps),
                    "successes": sum(e["success"] for e in eps), "seconds": time.monotonic() - started})
                print(f"[{status} {mode}] {job['task']} level={job['level']} successes={sum(e['success'] for e in eps)}/{len(eps)}", flush=True)
                summarize(output)
            stop_process(server)
            server = None
    finally:
        stop_process(child)
        stop_process(server)
        report = summarize(output)
        print(json.dumps(report["modes"], indent=2), flush=True)
        print(f"Comparison: {output / 'report.json'}", flush=True)
    return int(any(v["other_job_errors"] for v in report["modes"].values()))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped; policy/simulator process groups cleaned up.", flush=True)
        raise SystemExit(130)
