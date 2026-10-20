"""Compare a saved HTTP adapter with the current server on fixed SIMPLE inputs.

No simulation is started. Replays validate features, normalized/restored actions
and all TTT fast weights before collecting warmed local HTTP latency samples.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
import importlib.util
import json
import logging
from pathlib import Path
import sys
import threading
import time

import numpy as np
import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve_motionttt_simple import MotionTttPolicy, MotionTttServer
from simple_eval_support import DEFAULT_CHECKPOINT, MODES, decode_numpy, digest, encode_numpy
from tools.benchmark_motionttt_inference import equivalent, observations, stats


@contextmanager
def running_server(policy, reference):
    if reference is None:
        server = MotionTttServer(("127.0.0.1", 0), policy)
    else:
        server = ThreadingHTTPServer(("127.0.0.1", 0), reference.Handler)
        server.policy, server.rollouts = policy, reference.Rollouts(policy.predict)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    client = requests.Session()
    client.trust_env = False
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        yield server, client, base
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        worker.join()


def reset(client, base, sid, seed):
    response = client.post(base + "/reset", json={"session_id": sid, "episode_id": sid, "seed": seed}, timeout=30)
    response.raise_for_status()


def act(client, base, sid, decision, request, *, reconnect=False):
    payload = {**request, "history": {"session_id": sid, "episode_id": sid, "decision_id": decision},
               "condition": {}, "gt_action": [], "dataset_name": "simple", "timestamp": ""}
    headers = {"Connection": "close"} if reconnect else None
    response = client.post(base + "/act", json=encode_numpy(payload), headers=headers, timeout=30)
    response.raise_for_status()
    result = decode_numpy(response.json())
    actions = np.asarray(result["action"], dtype=np.float32)
    if actions.shape != (50, 36) or not np.isfinite(actions).all() or result["ttt_step"] != decision + 1:
        raise AssertionError("Invalid action/TTT clock in HTTP response")
    return actions, result


def replay(policy, reference_module, sequences, baseline):
    with running_server(policy, reference_module) as (server, client, base):
        sequence, decision, sid = -1, 0, None

        def invoke(request, states, seed):
            nonlocal sequence, decision, sid
            if states is None:
                sequence += 1
                decision = 0
                sid = f"replay-{sequence}"
                reset(client, base, sid, 42 + sequence)
            actions, _ = act(client, base, sid, decision, request)
            decision += 1
            return actions, server.rollouts.sessions[sid].states

        return equivalent(policy, sequences, baseline, invoke=invoke)


def measure(policy, reference_module, sequence, warmup, iterations, *, reconnect=False):
    with running_server(policy, reference_module) as (_, client, base):
        totals, internal, overhead = [], [], []
        sid = None
        for i in range(warmup + iterations):
            decision = i % len(sequence)
            if decision == 0:
                sid = f"timing-{i}"
                reset(client, base, sid, 42)
            torch.cuda.synchronize()
            start = time.perf_counter()
            _, result = act(client, base, sid, decision, sequence[decision], reconnect=reconnect)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if i >= warmup:
                totals.append(elapsed)
                internal.append(result["latency_seconds"] * 1000)
                overhead.append(elapsed - internal[-1])
        return {"http_roundtrip": stats(totals, warmup), "server_predict": stats(internal, warmup),
                "paired_non_predict_overhead": stats(overhead, warmup)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-server", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/home/ruiyangz/eval/data/simple-24-v20"))
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        raise ValueError("Invalid timing lengths")
    args.output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("motionttt_http_reference", args.reference_server)
    reference_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference_module
    spec.loader.exec_module(reference_module)
    sequences, sources = observations(args.data, 8)
    policy = MotionTttPolicy(args.checkpoint, MODES[0], "cuda:0", args.output / "runtime_config.yaml")
    report = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest(args.checkpoint),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "float32_matmul_precision": torch.get_float32_matmul_precision(),
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "scope": "Two fixed training episode replays; no simulation or task-success evaluation",
              "sources": sources, "reference_server": str(args.reference_server.resolve()),
              "reference_server_sha256": digest(args.reference_server),
              "source_sha256": {str(path): digest(path) for path in (
                  ROOT / "serve_motionttt_simple.py", ROOT / "simple_eval_support.py", Path(__file__).resolve(),
                  ROOT / "tools/benchmark_motionttt_inference.py")}, "results": {}, "completed": False}

    def save():
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    for mode in MODES:
        policy.mode = mode
        cases = report["results"][mode] = {}
        baseline = None
        for name, module in (("before", reference_module), ("after", None)):
            policy.model.backbone_interface.extractor._projected_prompt_cache.clear()
            records, evidence = replay(policy, module, sequences, baseline)
            if name == "before":
                baseline = records
            row = cases[name] = {"equivalence": evidence}
            save()
            if not evidence["exact_equal"]:
                raise AssertionError(f"HTTP pipeline numerical mismatch: {mode} {evidence['max_abs_error']}")
            print(mode, name, "equivalence passed; timing", flush=True)
            row.update(measure(policy, module, sequences[0], args.warmup, args.iterations))
            if name == "after":
                cases["after_forced_reconnect"] = measure(
                    policy, module, sequences[0], args.warmup, 40, reconnect=True)
            save()
            print(mode, name, json.dumps({key: {k: value[k] for k in ("mean", "p50", "p95")}
                                          for key, value in row.items() if key != "equivalence"}), flush=True)
        del baseline
    report["completed"] = True
    report["policy_info"] = policy.info
    save()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
