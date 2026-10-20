#!/usr/bin/env python3
"""Serve a DiT4DiT G1 Psi-SIMPLE checkpoint through SIMPLE's /act API.

The MotionWAM checkpoint is trained with the ``g1_psi_sim`` interface:
32-dimensional Psi-flat proprioception, per-key sin/cos expansion to 64
dimensions, and a 36-dimensional action chunk.  The training data config
orders the model channels as arm, arm, hand, hand, while SIMPLE's client
protocol orders them as hand, hand, arm, arm.  This adapter makes that
conversion explicit in both directions.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import threading
import time
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from PIL import Image

from DiT4DiT.model.framework.base_framework import baseframework


def decode_numpy(value: Any) -> Any:
    if isinstance(value, dict):
        if "__numpy__" in value:
            raw = base64.b64decode(value["__numpy__"])
            dtype = np.lib.format.descr_to_dtype(value["dtype"])
            array = np.frombuffer(raw, dtype=dtype)
            return array.reshape(value["shape"]) if value["shape"] else array[0]
        return {key: decode_numpy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_numpy(item) for item in value]
    return value


def encode_numpy(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "__numpy__": base64.b64encode(array.tobytes()).decode("ascii"),
            "dtype": np.lib.format.dtype_to_descr(array.dtype),
            "shape": array.shape,
        }
    if isinstance(value, np.generic):
        return encode_numpy(np.asarray(value))
    if isinstance(value, dict):
        return {key: encode_numpy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_numpy(item) for item in value]
    return value


class MotionWamPolicy:
    def __init__(
        self,
        checkpoint: str,
        device: str,
        prompt_cache: str | None,
    ):
        logging.info("Loading checkpoint: %s", checkpoint)
        self.model = baseframework.from_pretrained(checkpoint)
        if prompt_cache:
            logging.info("Loading prompt cache: %s", prompt_cache)
            self.model.load_cached_prompt_embeds(prompt_cache)
            self.model.offload_text_encoder()
        self.model = self.model.to(device).eval()
        self.device = device
        self.unnorm_key = "g1_dex3_wbc_sim"
        if self.unnorm_key not in self.model.norm_stats:
            if len(self.model.norm_stats) != 1:
                raise KeyError(
                    f"Checkpoint stats keys are {list(self.model.norm_stats)}; "
                    "set the adapter's unnorm key explicitly."
                )
            self.unnorm_key = next(iter(self.model.norm_stats))
        self._lock = threading.Lock()
        self.timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        logging.info(
            "Ready: stats=%s action_dim=36 action_horizon=50 device=%s",
            self.unnorm_key,
            device,
        )

    @staticmethod
    def preprocess_state(states: Any) -> np.ndarray:
        raw = np.asarray(states, dtype=np.float32)
        if raw.ndim == 1:
            raw = raw[None, :]
        if raw.shape[-1] == 32:
            # SIMPLE/Psi-flat raw order:
            #   left_hand, right_hand, left_arm, right_arm, rpy, height
            # MotionWAM's PsiRealDataConfig transforms each named key as
            # [sin(key), cos(key)] and concatenates keys in this order:
            #   left_arm, right_arm, left_hand, right_hand, rpy, height.
            blocks = [
                raw[:, 14:21],  # left_arm
                raw[:, 21:28],  # right_arm
                raw[:, 0:7],    # left_hand
                raw[:, 7:14],   # right_hand
                raw[:, 28:31],  # rpy
                raw[:, 31:32],  # height
            ]
            state = np.concatenate(
                [part for block in blocks for part in (np.sin(block), np.cos(block))],
                axis=-1,
            )
        elif raw.shape[-1] == 64:
            # A pre-expanded state is already in MotionWAM's model order.
            state = raw
        else:
            raise ValueError(f"Expected 32 raw or 64 sin/cos state dims, got {raw.shape}")

        if state.shape[-1] < 64:
            state = np.pad(state, ((0, 0), (0, 64 - state.shape[-1])))
        return state.astype(np.float32, copy=False)

    @staticmethod
    def unnormalize_psi_actions(normalized: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
        """Undo Psi-SIMPLE's per-dimension min-max action normalization.

        ``baseframework.unnormalize_actions`` contains a generic gripper
        special case that hard-codes channel 6 to a binary value.  The
        g1_psi_sim action layout has no standalone gripper at that position:
        channel 6 is the seventh left-arm joint in model order.  Applying that
        special case silently destroys one continuous action dimension on every
        prediction.
        """
        values = np.asarray(normalized, dtype=np.float32)
        if values.ndim != 2 or values.shape[-1] != 36:
            raise ValueError(f"Expected normalized actions with shape [T, 36], got {values.shape}")

        clipped = np.clip(values, -1.0, 1.0)
        # Training uses the `min_max` transform, whose inverse is defined by
        # the dataset min/max values.  q01/q99 are percentile statistics and
        # would apply a different scale and offset at deployment time.
        low = np.asarray(stats["min"], dtype=np.float32)
        high = np.asarray(stats["max"], dtype=np.float32)
        mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)), dtype=bool)
        if low.shape != (36,) or high.shape != (36,) or mask.shape != (36,):
            raise ValueError(
                "Psi action statistics must contain min/max/mask vectors with shape [36], "
                f"got {low.shape}, {high.shape}, {mask.shape}"
            )
        return np.where(mask[None, :], 0.5 * (clipped + 1.0) * (high - low) + low, clipped)

    @staticmethod
    def model_to_psi_actions(actions: np.ndarray) -> np.ndarray:
        """Convert model action-key order to SIMPLE's Psi-flat protocol."""
        values = np.asarray(actions, dtype=np.float32)
        if values.ndim != 2 or values.shape[-1] != 36:
            raise ValueError(f"Expected actions with shape [T, 36], got {values.shape}")
        # Model order from PsiRealDataConfig:
        # [left_arm(7), right_arm(7), left_hand(7), right_hand(7),
        #  rpy(3), height(1), vx, vy, vyaw, target_yaw].
        # SIMPLE's Psi0 client expects hands before arms.
        return np.concatenate(
            [values[:, 14:28], values[:, 0:14], values[:, 28:36]], axis=-1
        )

    def predict(self, request: dict[str, Any]) -> np.ndarray:
        images = request.get("image") or {}
        if not isinstance(images, dict) or not images:
            raise ValueError("SIMPLE request has no image dictionary")
        image = images.get("rgb_head_stereo_left")
        if image is None:
            image = next(iter(images.values()))
        image = np.asarray(image, dtype=np.uint8)
        # SIMPLE cameras are 360x640; the MotionWAM checkpoint was trained at
        # 224x224 and the Cosmos backbone validates this shape strictly.
        image = np.asarray(Image.fromarray(image).resize((224, 224), Image.Resampling.BILINEAR))

        state_dict = request.get("state") or {}
        states = state_dict.get("states") if isinstance(state_dict, dict) else state_dict
        if states is None:
            raise ValueError("SIMPLE request has no state['states']")

        example = {
            "image": [image],
            "lang": str(request.get("instruction") or "bend to pick up the object"),
            "state": self.preprocess_state(states),
            # g1_psi_sim maps to this projector id in MotionWAM.
            "embodiment_id": 5,
        }
        with self._lock:
            output = self.model.predict_action([example])
        normalized = np.asarray(output["normalized_actions"][0], dtype=np.float32)
        stats = self.model.norm_stats[self.unnorm_key]["action"]
        model_actions = self.unnormalize_psi_actions(normalized, stats)
        return self.model_to_psi_actions(model_actions)


class Handler(BaseHTTPRequestHandler):
    policy: MotionWamPolicy

    def log_message(self, fmt: str, *args: Any) -> None:
        logging.info("%s - %s", self.address_string(), fmt % args)

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(encode_numpy(payload), separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
            return
        if self.path == "/info":
            self.send_json(
                200,
                {
                    "policy": "motionwam",
                    "timestamp": self.policy.timestamp,
                    "action_dim": 36,
                    "action_horizon": 50,
                },
            )
            return
        self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/act":
            self.send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = decode_numpy(json.loads(self.rfile.read(length)))
            t0 = time.perf_counter()
            actions = self.policy.predict(request)
            latency = time.perf_counter() - t0
            logging.info(
                "inference latency=%.3fs action_shape=%s instruction=%r",
                latency,
                actions.shape,
                request.get("instruction", ""),
            )
            self.send_json(200, {"action": actions, "err": 0.0})
        except Exception as exc:  # keep the client from hanging on model errors
            logging.error("Inference failed: %s\n%s", exc, traceback.format_exc())
            self.send_json(500, {"action": np.zeros((0, 36), dtype=np.float32), "err": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt-cache", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=22085)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    policy = MotionWamPolicy(args.checkpoint, args.device, args.prompt_cache)
    Handler.policy = policy
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    logging.info("MotionWAM SIMPLE adapter listening on http://%s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
