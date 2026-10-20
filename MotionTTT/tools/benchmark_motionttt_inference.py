"""Compare inference fast paths on a checkpoint; no simulator or eval is started.

Uses real, paired camera/proprioception frames from two local SIMPLE training
episodes. These fixed-input replays check numerical equivalence and latency,
not task success. CUDA_VISIBLE_DEVICES selects the physical benchmark GPU.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve_motionttt_simple import MotionTttPolicy, MotionTttServer
from simple_eval_support import DEFAULT_CHECKPOINT, MODES, digest, encode_numpy, stable_seed


VARIANTS = {
    "baseline": (False, False, False),
    "early_exit": (True, False, False),
    "early_exit_and_prompt_cache": (True, True, False),
    "all_three": (True, True, True),
}


def observations(data, decisions):
    info = json.loads((data / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (data / "meta/episodes.jsonl").read_text().splitlines()]
    sequences, sources = [], []
    for task in (2, 12):  # BendPickMP and OpenTrashCanTeleop, both valid prompts.
        candidates = [e for e in episodes if e["instruction"]["task_index"] == task]
        episode = next((e for e in candidates if e["length"] >= 1 + 30 * (decisions - 1)),
                       max(candidates, key=lambda e: e["length"]))
        eid = episode["episode_index"]
        formatting = {"episode_chunk": eid // info["chunks_size"], "episode_index": eid}
        parquet = data / info["data_path"].format(**formatting)
        video = data / info["video_path"].format(**formatting)
        states = pq.read_table(parquet, columns=["states"]).column("states").to_pylist()
        indices = (list(range(0, 30 * decisions, 30)) if len(states) >= 1 + 30 * (decisions - 1)
                   else np.linspace(0, len(states) - 1, decisions, dtype=int).tolist())
        cap = cv2.VideoCapture(str(video))
        sequence = []
        try:
            for index in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode {video} frame {index}")
                raw = np.asarray(states[index], dtype=np.float32)[None]
                if raw.shape != (1, 32):
                    raise ValueError(f"Unexpected raw state shape: {raw.shape}")
                sequence.append({"image": {"rgb_head_stereo_left": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)},
                                 "state": {"states": raw}, "instruction": episode["instruction"]["task"]})
        finally:
            cap.release()
        sequences.append(sequence)
        sources.append({"episode": eid, "prompt": episode["instruction"]["task"], "frames": indices,
                        "parquet": str(parquet), "video": str(video)})
    return sequences, sources


def configure(policy, variant):
    early, cache, finite = VARIANTS[variant]
    interface = policy.model.backbone_interface
    extractor = interface.extractor
    interface.compute_future_video_loss = not early
    extractor.early_exit_after_extract = early
    extractor.cache_projected_prompt_embeds = cache
    extractor.transformer.register_to_config(use_crossattn_projection=not cache)
    extractor._projected_prompt_cache.clear()
    policy.inference_optimizations = finite


def difference(left, right):
    left, right = torch.as_tensor(left), torch.as_tensor(right)
    equal = torch.equal(left, right)
    return equal, 0.0 if equal else (left.float() - right.float()).abs().max().item()


def equivalent(policy, sequences, reference=None, *, invoke=None):
    observed, counts, hooks = {}, Counter(), []
    extractor = policy.model.backbone_interface.extractor

    def hidden_hook(module, inputs, output):
        observed["hidden"] = output.hidden_states[-1].detach().cpu().clone()

    def count(name):
        def hook(module, inputs):
            counts[name] += 1
        return hook

    hooks.append(policy.model.backbone_interface.register_forward_hook(hidden_hook))
    hooks.append(extractor.transformer.crossattn_proj.register_forward_pre_hook(count("projection")))
    for index, block in enumerate(extractor.transformer.transformer_blocks):
        hooks.append(block.register_forward_pre_hook(count(f"block_{index}")))
    original = policy.model.predict_action

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        observed["normalized_actions"] = result[0]["normalized_actions"].copy()
        return result

    policy.model.predict_action = capture
    saved, errors = [], {name: 0.0 for name in ("hidden", "normalized_actions", "actions", "fast_weights")}
    exact, clocks, checked_weights = True, [], 0
    try:
        for sequence_index, sequence in enumerate(sequences):
            states = None
            for decision, request in enumerate(sequence):
                actions, states = (invoke or policy.predict)(request, states, stable_seed(42, sequence_index, decision))
                record = {**observed, "actions": actions.copy(),
                          "states": [{key: value.detach().cpu().clone() for key, value in state.fast_weights.items()}
                                     for state in states]}
                clocks.append([s.step for s in states])
                if clocks[-1] != [decision + 1] * 8:
                    raise AssertionError(f"Incorrect TTT clock: {clocks[-1]}")
                if reference is None:
                    saved.append(record)
                    continue
                baseline = reference[sequence_index * len(sequence) + decision]
                for name in ("hidden", "normalized_actions", "actions"):
                    same, error = difference(record[name], baseline[name])
                    exact &= same
                    errors[name] = max(errors[name], error)
                for actual, expected in zip(record["states"], baseline["states"]):
                    if actual.keys() != expected.keys():
                        raise AssertionError("TTT fast-weight keys changed")
                    for key in actual:
                        same, error = difference(actual[key], expected[key])
                        exact &= same
                        errors["fast_weights"] = max(errors["fast_weights"], error)
                        checked_weights += 1
        return saved, {"exact_equal": exact, "max_abs_error": errors, "ttt_clocks": clocks,
                       "checked_fast_weight_tensors": checked_weights,
                       "projection_calls": counts["projection"],
                       "block_calls": [counts[f"block_{i}"] for i in range(len(extractor.transformer.transformer_blocks))]}
    finally:
        policy.model.predict_action = original
        for hook in hooks:
            hook.remove()


def stats(values, warmup):
    return {"unit": "milliseconds", "warmup_requests": warmup, "measured_requests": len(values),
            "mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)), "samples": values}


def benchmark(policy, sequence, warmup, iterations, *, http=False):
    server = worker = client = None
    if http:
        server = MotionTttServer(("127.0.0.1", 0), policy)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        client = requests.Session()
        client.trust_env = False
        url = f"http://127.0.0.1:{server.server_port}"
    memory, samples = None, []
    try:
        for i in range(warmup + iterations):
            decision = i % len(sequence)
            request = sequence[decision]
            if decision == 0:
                memory = None
                if http:
                    sid = f"benchmark-{i}"
                    response = client.post(url + "/reset", json={"session_id": sid, "episode_id": sid, "seed": 42}, timeout=30)
                    response.raise_for_status()
            torch.cuda.synchronize()
            start = time.perf_counter()
            if http:
                # Include client serialization, HTTP transport, fingerprint,
                # policy work, response serialization/transport and decoding.
                payload = {**request, "history": {"session_id": sid, "episode_id": sid, "decision_id": decision}}
                response = client.post(url + "/act", json=encode_numpy(payload), timeout=30)
                response.raise_for_status()
                if response.json()["ttt_step"] != decision + 1:
                    raise AssertionError("HTTP TTT clock mismatch")
            else:
                _, memory = policy.predict(request, memory, stable_seed(42, decision))
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if i >= warmup:
                samples.append(elapsed)
        return stats(samples, warmup)
    finally:
        if client is not None:
            client.close()
        if server is not None:
            server.shutdown()
            server.server_close()
            worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("/home/ruiyangz/eval/data/simple-24-v20"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=40)
    args = parser.parse_args()
    if min(args.decisions, args.iterations) < 1 or args.warmup < 0:
        raise ValueError("Invalid replay/benchmark lengths")
    args.output.mkdir(parents=True, exist_ok=False)
    sequences, sources = observations(args.data, args.decisions)
    report = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest(args.checkpoint),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
              "float32_matmul_precision": torch.get_float32_matmul_precision(),
              "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
              "scope": "Fixed-input replay on two training episodes; not a task-success evaluation",
              "sources": sources, "results": {}, "completed": False}

    def save():
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    policy = MotionTttPolicy(args.checkpoint, MODES[0], "cuda:0", args.output / "runtime_config.yaml")
    report["policy_info"] = policy.info
    report["source_sha256"] = {str(path): digest(path) for path in (
        ROOT / "serve_motionttt_simple.py", Path(__file__).resolve(),
        ROOT / "DiT4DiT/model/modules/vlm/Cosmos25.py")}
    for mode in MODES:
        policy.mode = mode
        reference = None
        report["results"][mode] = {}
        for variant in VARIANTS:
            configure(policy, variant)
            baseline, evidence = equivalent(policy, sequences, reference)
            if reference is None:
                reference = baseline
            row = report["results"][mode][variant] = {"equivalence": evidence}
            save()
            if not evidence["exact_equal"]:
                raise AssertionError(f"Numerical mismatch: {mode} {variant}: {evidence['max_abs_error']}")
            print(mode, variant, "exactly equal; benchmarking", flush=True)
            row["direct_policy"] = benchmark(policy, sequences[0], args.warmup, args.iterations)
            if variant in {"baseline", "all_three"}:
                row["http_roundtrip"] = benchmark(policy, sequences[0], args.warmup, args.iterations, http=True)
            save()
            print(mode, variant, json.dumps({k: {q: v[q] for q in ("p50", "p95")}
                                            for k, v in row.items() if k != "equivalence"}), flush=True)
        del reference
    report["completed"] = True
    report["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    save()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()
