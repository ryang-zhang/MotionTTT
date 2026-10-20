#!/usr/bin/env python3
"""Stateful MotionTTT HTTP adapter for SIMPLE (A/B fast-memory inference)."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import logging
from pathlib import Path
import threading
import time

import numpy as np

from simple_eval_support import (
    DEFAULT_CHECKPOINT, KNOWN_ERRORS, MODES, PATH_ALIASES, decode_numpy,
    encode_numpy, preprocess_state, relocate, restore_actions, stable_seed, validate_stats,
)


@dataclass
class Session:
    episode_id: str
    seed: int
    states: object = None
    normalized_actions: object = None
    anchor: int = 0
    decision: int = 0
    responses: OrderedDict = field(default_factory=OrderedDict)


def request_fingerprint(request):
    """Hash typed request contents without Base64/JSON copies of array data."""
    digest = hashlib.sha256()

    def framed(data):
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    def visit(value):
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            digest.update(b"a")
            visit(np.lib.format.dtype_to_descr(array.dtype))
            visit(array.shape)
            framed(memoryview(array).cast("B") if array.size else b"")
        elif isinstance(value, np.generic):
            visit(value.item())
        elif isinstance(value, dict):
            digest.update(b"d")
            digest.update(len(value).to_bytes(8, "big"))
            for key in sorted(value):
                visit(key)
                visit(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(b"l")
            digest.update(len(value).to_bytes(8, "big"))
            for item in value:
                visit(item)
        else:
            digest.update(b"j")
            framed(json.dumps(value, separators=(",", ":")).encode())

    visit({key: request.get(key) for key in ("image", "state", "instruction", "history")})
    return digest.hexdigest()


class Rollouts:
    """Serial, explicit sessions; responses are encoded before committing memory."""
    def __init__(self, predict, rtc_commit_steps=None, rtc_soft_commit_steps=0):
        self.predict = predict
        self.rtc_commit_steps = rtc_commit_steps
        self.rtc_soft_commit_steps = int(rtc_soft_commit_steps or 0)
        self.sessions = {}
        self.closed = OrderedDict()
        self.lock = threading.Lock()

    def _close(self, sid):
        self.sessions.pop(sid, None)
        self.closed[sid] = True
        while len(self.closed) > 512:
            self.closed.popitem(last=False)

    def handle(self, endpoint, request):
        history = request.get("history", request)
        sid = str(history.get("session_id", ""))
        if not sid:
            raise ValueError("session_id is required")
        with self.lock:
            if endpoint == "/close":
                self._close(sid)
                return b'{"status":"closed"}'
            episode_id = str(history["episode_id"])
            if endpoint == "/reset":
                if sid in self.closed:
                    raise ValueError("Cannot reopen a closed session")
                seed = int(history["seed"])
                if sid in self.sessions:
                    s = self.sessions[sid]
                    if (s.episode_id, s.seed) != (episode_id, seed):
                        raise ValueError("Session reset identity changed")
                else:
                    # SIMPLE uses one worker. Retire abandoned trajectories on
                    # the next reset, so process crashes cannot leak GPU state.
                    for old in list(self.sessions):
                        self._close(old)
                    self.sessions[sid] = Session(episode_id, seed)
                return b'{"status":"ready"}'
            if endpoint != "/act" or sid not in self.sessions:
                raise ValueError("Unknown/closed session; explicitly reset a new episode")
            s = self.sessions[sid]
            if episode_id != s.episode_id:
                raise ValueError("Stale episode request")
            task = history.get("task")
            if task in KNOWN_ERRORS:
                raise ValueError(f"PROMPT_MISMATCH: {task}")
            decision = int(history["decision_id"])
            # A retry must contain the SAME observation and instruction.
            fingerprint = request_fingerprint(request)
            if decision in s.responses:
                old_fingerprint, body = s.responses[decision]
                if fingerprint != old_fingerprint:
                    raise ValueError("decision_id reused with a different observation")
                return body
            if decision != s.decision:
                raise ValueError(f"Out-of-order decision {decision}; expected {s.decision}")
            anchor = int(history.get("step_index", 0))
            rtc_reference = None
            if self.rtc_commit_steps and s.normalized_actions is not None:
                offset = anchor - s.anchor
                horizon = s.normalized_actions.shape[0]
                reference_steps = self.rtc_commit_steps + self.rtc_soft_commit_steps
                if offset < 0 or offset + reference_steps > horizon:
                    raise ValueError(
                        f"RTC reference window [{offset}:{offset + reference_steps}] "
                        f"out of range for previous chunk of length {horizon}"
                    )
                rtc_reference = s.normalized_actions[offset:offset + reference_steps]
            t0 = time.perf_counter()
            actions, states, normalized_actions = self.predict(
                request, s.states, stable_seed(s.seed, decision), rtc_reference)
            if not np.isfinite(actions).all():
                raise ValueError("Non-finite action response")
            steps = [state.step for state in states]
            if not steps or any(step != decision + 1 for step in steps):
                raise ValueError(f"TTT decision clock mismatch: {steps}")
            elapsed = time.perf_counter() - t0
            body = json.dumps(encode_numpy({"action": actions, "err": 0.0,
                "ttt_step": decision + 1, "latency_seconds": elapsed}), allow_nan=False).encode()
            # Errors above leave the committed state and decision unchanged.
            s.states = states
            s.normalized_actions = normalized_actions
            s.anchor = anchor
            s.decision += 1
            s.responses[decision] = (fingerprint, body)
            while len(s.responses) > 8:
                s.responses.popitem(last=False)
            logging.info("session=%s decision=%s ttt_step=%s latency=%.3fs", sid, decision, steps, elapsed)
            return body


def validate_ttt_fast_weights(states, *, coalesce=True):
    """Reject any non-finite memory, with one host read in the optimized path."""
    import torch

    weights = [weight for state in states for weight in state.fast_weights.values()]
    if coalesce:
        # Keep every tensor's check on the GPU until the final scalar read.
        invalid = bool(weights) and not torch.stack([
            torch.isfinite(weight).all() for weight in weights
        ]).all().item()
    else:
        # Reference path for measuring the original adapter without optimizations.
        invalid = any(not torch.isfinite(weight).all().item() for weight in weights)
    if invalid:
        raise ValueError("Non-finite TTT fast weights")


class MotionTttPolicy:
    def __init__(self, checkpoint, mode, device, runtime_config=None, *, inference_optimizations=True,
                 rtc_execute_steps=None, rtc_commit_steps=None, rtc_soft_commit_steps=0):
        import torch
        from omegaconf import OmegaConf
        from DiT4DiT.model.framework import build_framework
        from DiT4DiT.model.framework.share_tools import dict_to_namespace

        checkpoint = Path(checkpoint).resolve()
        run = checkpoint.parents[1]
        cfg = OmegaConf.load(run / "config.yaml")
        for key in ("base_model", "prompt_embeds_path"):
            cfg.framework.cosmos25[key] = relocate(str(cfg.framework.cosmos25[key]))
        cfg.trainer.pretrained_checkpoint = None
        cfg.framework.cosmos25.load_text_encoder = False
        self.inference_optimizations = bool(inference_optimizations)
        if self.inference_optimizations:
            # Eval uses only current-frame features. Preserve the training latent
            # canvas (video_delta_indices / action_video_freq_ratio), feature
            # layer and action solver; skip only unused backbone outputs.
            cfg.framework.cosmos25.compute_future_video_loss = False
            cfg.framework.cosmos25.early_exit_after_extract = True
            cfg.framework.cosmos25.cache_projected_prompt_embeds = True
        stats = json.loads((run / "dataset_statistics.json").read_text())
        self.stats = validate_stats(stats)
        if (cfg.framework.action_model.state_dim, cfg.framework.action_model.action_dim) != (68, 38):
            raise ValueError("This adapter requires the 68-state/38-action SIMPLE checkpoint")
        if runtime_config:
            OmegaConf.save(cfg, runtime_config)
        logging.info("Loading %s, mode=%s, source=%s", checkpoint, mode, __file__)
        self.model = build_framework(dict_to_namespace(OmegaConf.to_container(cfg, resolve=True)))
        weights = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        self.model.load_state_dict(weights, strict=True)
        del weights
        # Project prompts only after loading this checkpoint's joint-trained
        # crossattn_proj. No projected values may survive weight replacement.
        self.model.backbone_interface.extractor._projected_prompt_cache.clear()
        self.model.norm_stats = stats
        self.model.load_cached_prompt_embeds(str(cfg.framework.cosmos25.prompt_embeds_path),
                                           model_path_aliases=PATH_ALIASES)
        self.model.offload_text_encoder()
        # Keep the expert and its inner-loop fast weights in fp32. Cosmos was
        # constructed in bf16; framework inference explicitly bridges dtypes.
        self.model = self.model.to(device).eval()
        self.mode, self.device = mode, torch.device(device)
        self.rtc_execute_steps = rtc_execute_steps
        self.rtc_commit_steps = rtc_commit_steps
        self.rtc_soft_commit_steps = int(rtc_soft_commit_steps or 0)
        self.timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        self.info = {"policy": f"motionttt_{mode}", "timestamp": self.timestamp,
                     "checkpoint": str(checkpoint), "ttt_update_mode": mode,
                     "ttt_clock": "robot_decision", "action_dim": 36, "action_horizon": 50,
                     "persistent_ttt_state": True, "padded_action_mask": True,
                     "inference_optimizations": {
                         "early_exit_after_extract": bool(cfg.framework.cosmos25.early_exit_after_extract),
                         "cache_projected_prompt_embeds": bool(cfg.framework.cosmos25.cache_projected_prompt_embeds),
                         "coalesced_ttt_finite_check": self.inference_optimizations},
                     "rtc": {"enabled": bool(self.rtc_commit_steps),
                             "execute_steps": self.rtc_execute_steps,
                             "hard_commit_steps": self.rtc_commit_steps,
                             "soft_commit_steps": self.rtc_soft_commit_steps,
                             "reference_steps": (
                                 (self.rtc_commit_steps or 0) + self.rtc_soft_commit_steps) or None}}

    def predict(self, request, states, seed, rtc_reference=None):
        import torch
        import torch.nn.functional as F
        image = np.asarray(request["image"]["rgb_head_stereo_left"])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected RGB uint8 camera image [H,W,3]")
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
        tensor = F.interpolate(tensor[None], (224, 224), mode="bilinear", align_corners=False)[0]
        instruction = request["instruction"]
        if not isinstance(instruction, str) or not instruction:
            raise ValueError("A nonempty exact task prompt is required")
        mask = np.ones((50, 38), dtype=bool)
        mask[:, 36:] = False
        example = {"image": [tensor], "lang": instruction,
                   "state": preprocess_state(request["state"]["states"]), "action_mask": mask}
        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        # Identical per-episode/decision seeds in A and B, including retries.
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            rtc_kwargs = {}
            if self.rtc_commit_steps and rtc_reference is not None:
                rtc_kwargs["rtc_committed_actions"] = rtc_reference
                rtc_kwargs["rtc_soft_commit_steps"] = self.rtc_soft_commit_steps
            output, next_states = self.model.predict_action(
                [example], ttt_states=states, return_ttt_states=True,
                ttt_update_mode=self.mode, **rtc_kwargs)
        if len(next_states) != 8:
            raise ValueError("Expected eight TTT layer states")
        validate_ttt_fast_weights(next_states, coalesce=self.inference_optimizations)
        normalized_actions = output["normalized_actions"][0]
        return restore_actions(normalized_actions, self.stats), next_states, normalized_actions


class InferenceWorker:
    """Keep Torch/CUDA inference on one thread across HTTP reconnects."""
    def __init__(self, predict):
        self.predict = predict
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motionttt-inference")

    def __call__(self, *args):
        return self.executor.submit(self.predict, *args).result()

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Responses send headers and body separately. Disable Nagle to avoid
    # delayed-ACK stalls on persistent connections, including small errors.
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):
        logging.info(fmt, *args)

    def send_body(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in {"/health", "/info"}:
            self.send_body(200, json.dumps({"status": "ready", **self.server.policy.info}).encode())
        else:
            self.send_body(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path not in {"/act", "/reset", "/close"}:
            self.close_connection = True  # Unread request body cannot be reused.
            self.send_body(404, b'{"error":"not found"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16 * 1024 * 1024:
                self.close_connection = True
                raise ValueError("Invalid request size")
            request = decode_numpy(json.loads(self.rfile.read(length)))
            body = self.server.rollouts.handle(self.path, request)
            self.send_body(200, body)
        except Exception as exc:
            # A framing/decoding failure may leave unread bytes in the socket.
            self.close_connection = True
            logging.exception("%s failed", self.path)
            self.send_body(400 if isinstance(exc, (ValueError, KeyError)) else 500,
                           json.dumps({"error": str(exc)}).encode())


class MotionTttServer(ThreadingHTTPServer):
    """HTTP connections may vary; one persistent worker owns policy execution."""
    def __init__(self, address, policy):
        super().__init__(address, Handler)
        self.policy = policy
        policy.info["http_optimizations"] = {
            "persistent_connection": True, "persistent_inference_worker": True,
            "tcp_nodelay": True, "fingerprint": "sha256_typed_raw_arrays"}
        self.inference_worker = InferenceWorker(policy.predict)
        self.rollouts = Rollouts(self.inference_worker,
                                 rtc_commit_steps=getattr(policy, "rtc_commit_steps", None),
                                 rtc_soft_commit_steps=getattr(policy, "rtc_soft_commit_steps", 0))

    def server_close(self):
        super().server_close()
        worker = getattr(self, "inference_worker", None)
        if worker is not None:
            worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--mode", choices=MODES, default="per_decision")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22086)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--runtime-config")
    parser.add_argument("--no-inference-optimizations", action="store_true",
                        help="Use the original full-backbone/raw-prompt/per-tensor-check path for comparison")
    parser.add_argument("--rtc", action="store_true",
                        help="Condition each chunk on the previous chunk's committed actions")
    parser.add_argument("--rtc-execute-steps", type=int, default=32)
    parser.add_argument("--rtc-commit-steps", type=int, default=10)
    parser.add_argument("--rtc-soft-commit-steps", type=int, default=0)
    args = parser.parse_args()
    rtc_execute_steps = args.rtc_execute_steps if args.rtc else None
    rtc_commit_steps = args.rtc_commit_steps if args.rtc else None
    rtc_soft_commit_steps = args.rtc_soft_commit_steps if args.rtc else 0
    rtc_reference_steps = (rtc_commit_steps or 0) + (rtc_soft_commit_steps or 0)
    if args.rtc and not (0 < rtc_commit_steps < 50 and 0 <= rtc_soft_commit_steps < 50
                         and 0 < rtc_execute_steps <= 50
                         and rtc_execute_steps + rtc_reference_steps <= 50):
        raise ValueError("--rtc requires 0 < rtc-commit-steps < 50, 0 <= rtc-soft-commit-steps "
                         "and rtc-execute-steps + rtc-commit-steps + rtc-soft-commit-steps <= 50")
    policy = MotionTttPolicy(args.checkpoint, args.mode, args.device, args.runtime_config,
                             inference_optimizations=not args.no_inference_optimizations,
                             rtc_execute_steps=rtc_execute_steps,
                             rtc_commit_steps=rtc_commit_steps,
                             rtc_soft_commit_steps=rtc_soft_commit_steps)
    server = MotionTttServer((args.host, args.port), policy)
    logging.info("READY %s http://%s:%s", args.mode, args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
