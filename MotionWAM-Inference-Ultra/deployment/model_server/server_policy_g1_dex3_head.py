#!/usr/bin/env python3
"""ZMQ inference server for the 38-D G1 Dex3 + Head continuous-action policy (task_gray_deploy).

Loads a DiT4DiT framework checkpoint trained with `g1_dex3_head_wbc` (34-D raw state ->
68-D sin/cos state, 38-D min/max-normalized continuous actions) and serves action chunks
over a ZMQ REQ/REP msgpack-numpy socket.

Designed for 16 GB+ workstation GPUs (e.g., RTX 5080 16 GB, RTX 5090 32 GB):
  1. Loads checkpoint weights on CPU with mmap=True.
  2. Installs precomputed `prompt_embeds` and offloads `text_encoder` + `tokenizer`
     BEFORE moving the model to CUDA (~16 GB VRAM saved).
  3. Enables zero-compile `FastMotionWAMInferenceEngine` + native `torch.cuda.CUDAGraph`
     by default (< 2 s warmup, <= 7 GiB VRAM, no `torch.compile`).
  4. Runs a startup warmup pass and logs exact GPU name, VRAM usage, and latency.
"""

from __future__ import annotations

import argparse
import logging
import socket
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from deployment.model_server.tools.zmq_policy_server import ZmqPolicyServer
from DiT4DiT.model.framework.base_framework import baseframework
from examples.Real_G1.eval_files.g1_dex3_head_inference import (
    ACTION_DIM,
    HEAD_ACTION_SLICE,
    LEGACY_WBC_ACTION_DIM,
    unnormalize_g1_dex3_head_actions,
)

RAW_STATE_DIM = 34
MODEL_STATE_DIM = 68
DEFAULT_IMAGE_SIZE = (224, 224)
# PsiHead2DDataConfig applies StateActionSinCosTransform per modality key
# BEFORE ConcatTransform concatenates them:
#   left_arm(7), right_arm(7), left_hand(7), right_hand(7), rpy(3), height(1), head(2)
STATE_MODALITY_SLICES: tuple[slice, ...] = (
    slice(0, 7),
    slice(7, 14),
    slice(14, 21),
    slice(21, 28),
    slice(28, 31),
    slice(31, 32),
    slice(32, 34),
)


class G1Dex3HeadPolicyWrapper:
    """Adapts DiT4DiT (34->68 sin/cos state, 38-D min/max action) for live ZMQ inference."""

    def __init__(
        self,
        policy,
        *,
        unnorm_key: str | None = "g1_dex3_head_wbc",
        default_instruction: str = "",
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        embodiment_id: int | None = None,
    ) -> None:
        self.policy = policy
        self.default_instruction = default_instruction
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.embodiment_id = embodiment_id

        norm_stats = getattr(policy, "norm_stats", None)
        if not norm_stats:
            raise ValueError("Checkpoint is missing `norm_stats` (dataset_statistics.json).")
        resolved_key = baseframework._check_unnorm_key(norm_stats, unnorm_key)
        self.unnorm_key = resolved_key
        self.action_stats = norm_stats[resolved_key]["action"]
        self.state_stats = norm_stats[resolved_key].get("state", {})

        lo = np.asarray(self.action_stats["min"], dtype=np.float32)
        hi = np.asarray(self.action_stats["max"], dtype=np.float32)
        if lo.shape != (ACTION_DIM,) or hi.shape != (ACTION_DIM,):
            raise ValueError(
                f"Expected {ACTION_DIM}-D action min/max stats under {resolved_key!r}, "
                f"got min={lo.shape}, max={hi.shape}"
            )
        logging.info(
            "[wrapper] Ready: unnorm_key=%r, raw_state_dim=%d -> model_state_dim=%d, "
            "action_dim=%d (wbc[0:%d] + head[%d:%d])",
            self.unnorm_key,
            RAW_STATE_DIM,
            MODEL_STATE_DIM,
            ACTION_DIM,
            LEGACY_WBC_ACTION_DIM,
            HEAD_ACTION_SLICE.start,
            HEAD_ACTION_SLICE.stop,
        )

    @staticmethod
    def encode_state(raw_or_sincos: np.ndarray) -> np.ndarray:
        """Convert raw (34,) or (1, 34) state into (1, 68) per-modality [sin(m), cos(m)] float32."""
        arr = np.asarray(raw_or_sincos, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] != 1:
            raise ValueError(f"Expected state shape (34,), (1, 34), or (1, 68), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input robot state contains NaN or Inf.")

        if arr.shape[1] == RAW_STATE_DIM:
            parts = []
            for sl in STATE_MODALITY_SLICES:
                seg = arr[:, sl]
                parts.append(np.sin(seg))
                parts.append(np.cos(seg))
            return np.concatenate(parts, axis=-1).astype(np.float32)
        if arr.shape[1] == MODEL_STATE_DIM:
            return arr.astype(np.float32)
        raise ValueError(
            f"Unsupported state dimension {arr.shape[1]}; expected {RAW_STATE_DIM} (raw) or {MODEL_STATE_DIM} (sin/cos)."
        )

    def _prepare_image_array(self, image_in: Any) -> np.ndarray:
        """Return an RGB uint8 (H, W, 3) numpy array, avoiding PIL/copy overhead when already ready."""
        img = image_in[0] if isinstance(image_in, (list, tuple)) and len(image_in) > 0 else image_in
        if isinstance(img, np.ndarray) and img.dtype == np.uint8:
            arr = img
        else:
            arr = np.asarray(img, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB uint8 image (H, W, 3), got shape={arr.shape}, dtype={arr.dtype}")
        target_h, target_w = self.image_size
        if arr.shape[0] != target_h or arr.shape[1] != target_w:
            arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return arr

    def _prepare_image(self, image_in: Any) -> list[np.ndarray]:
        return [self._prepare_image_array(image_in)]

    def _maybe_warn_lang_mismatch(self, lang: str) -> None:
        if (
            self.default_instruction
            and lang != self.default_instruction
            and not getattr(self, "_warned_lang_mismatch", False)
        ):
            extractor = getattr(self.policy.backbone_interface, "extractor", None)
            if getattr(extractor, "_cached_prompt_embeds", None) is not None and not hasattr(
                extractor, "text_encoder"
            ):
                logging.warning(
                    "[wrapper] Text encoder is offloaded; incoming lang=%r will use cached prompt=%r",
                    lang,
                    self.default_instruction,
                )
                self._warned_lang_mismatch = True

    def predict_action(self, **kwargs) -> dict[str, Any]:
        t0 = time.perf_counter()
        examples_in = kwargs.get("examples")
        if not examples_in:
            raise ValueError("Request `data` must contain non-empty `examples` list.")

        fast_engine = getattr(self.policy, "fast_inference_engine", None)
        if fast_engine is not None and fast_engine.is_ready and len(examples_in) == 1:
            ex = examples_in[0]
            if "image" not in ex or "state" not in ex:
                raise KeyError("Each example must provide both 'image' and 'state'.")
            lang = ex.get("lang") or self.default_instruction
            self._maybe_warn_lang_mismatch(str(lang))

            img_u8 = self._prepare_image_array(ex["image"])
            state68 = self.encode_state(ex["state"])
            emb_id = ex.get("embodiment_id", self.embodiment_id)
            if emb_id is not None:
                emb_id = int(emb_id)

            normalized = fast_engine.predict_single(
                img_u8,
                state68,
                embodiment_id=emb_id,
            )
        else:
            prepared_examples: list[dict[str, Any]] = []
            for ex in examples_in:
                if "image" not in ex or "state" not in ex:
                    raise KeyError("Each example must provide both 'image' and 'state'.")
                lang = ex.get("lang") or self.default_instruction
                self._maybe_warn_lang_mismatch(str(lang))

                item: dict[str, Any] = {
                    "image": self._prepare_image(ex["image"]),
                    "state": self.encode_state(ex["state"]),
                    "lang": str(lang),
                }
                emb_id = ex.get("embodiment_id", self.embodiment_id)
                if emb_id is not None:
                    item["embodiment_id"] = int(emb_id)
                prepared_examples.append(item)

            out = self.policy.predict_action(examples=prepared_examples)
            normalized = np.asarray(out["normalized_actions"], dtype=np.float32)  # [B, T, 38]

        unnormalized = unnormalize_g1_dex3_head_actions(normalized, self.action_stats).astype(
            np.float32
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        if not getattr(self, "_logged_first_call", False):
            logging.info(
                "[predict_action] First live call ok: norm=%s unnorm=%s latency=%.1f ms",
                normalized.shape,
                unnormalized.shape,
                infer_ms,
            )
            self._logged_first_call = True

        return {
            "normalized_actions": normalized,
            "unnormalized_actions": unnormalized,
            "inference_ms": float(infer_ms),
        }


def _read_cached_instruction(prompt_embeds_path: str | None) -> str:
    if not prompt_embeds_path:
        return ""
    try:
        payload = torch.load(prompt_embeds_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and isinstance(payload.get("instruction"), str):
            return payload["instruction"]
    except Exception as exc:
        logging.warning("Could not read instruction metadata from %s: %s", prompt_embeds_path, exc)
    return ""


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DiT4DiT 38-D G1 Dex3 + Head ZMQ Policy Server (task_gray_deploy)"
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="task_gray_deploy/model/final_model/pytorch_model.pt",
        help="Path to pytorch_model.pt (with config.yaml & dataset_statistics.json in parent dir).",
    )
    parser.add_argument(
        "--prompt_embeds_path",
        type=str,
        default=None,
        help="Path to precomputed prompt_embeds .pt file (defaults to config.yaml prompt_embeds_path).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="ZMQ bind host (default 127.0.0.1; pass 0.0.0.0 to accept LAN clients).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5558,
        help="ZMQ REP port (default 5558; avoids 5556 SONIC input, 5557 g1_debug, 5560-5562 ZED).",
    )
    parser.add_argument(
        "--unnorm_key",
        type=str,
        default="g1_dex3_head_wbc",
        help="Dataset key in dataset_statistics.json (default: g1_dex3_head_wbc).",
    )
    parser.add_argument(
        "--no_bf16",
        action="store_true",
        help="Keep model weights in default precision instead of converting to bfloat16.",
    )
    parser.add_argument(
        "--fast_inference",
        dest="fast_inference",
        action="store_true",
        default=True,
        help="Enable zero-compile FastMotionWAMInferenceEngine (default: enabled).",
    )
    parser.add_argument(
        "--no_fast_inference",
        "--no-fast-inference",
        dest="fast_inference",
        action="store_false",
        help="Disable FastMotionWAMInferenceEngine and use legacy predict_action (for A/B benchmarking).",
    )
    parser.add_argument(
        "--cuda_graph",
        dest="cuda_graph",
        action="store_true",
        default=True,
        help="Enable native torch.cuda.CUDAGraph capture/replay inside fast inference (default: enabled).",
    )
    parser.add_argument(
        "--no_cuda_graph",
        "--no-cuda-graph",
        dest="cuda_graph",
        action="store_false",
        help="Disable CUDA Graph capture and run fast inference eagerly (for A/B benchmarking).",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile Cosmos blocks and ActionDiT with torch.compile (off by default; ignored when --fast_inference is enabled).",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=2,
        help="Number of startup warmup inference passes (default: 2).",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        force=True,
    )
    args = build_argparser().parse_args()

    ckpt_path = Path(args.ckpt_path).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    t_load = time.perf_counter()
    logging.info("Loading DiT4DiT checkpoint on CPU (mmap): %s", ckpt_path)
    vla = baseframework.from_pretrained(str(ckpt_path))

    cosmos_cfg = getattr(getattr(vla.config, "framework", None), "cosmos25", None)
    cfg_prompt_path = getattr(cosmos_cfg, "prompt_embeds_path", None) if cosmos_cfg else None
    prompt_path = args.prompt_embeds_path or cfg_prompt_path
    default_instruction = ""
    if prompt_path:
        prompt_file = Path(prompt_path).expanduser().resolve()
        if not prompt_file.is_file():
            raise FileNotFoundError(f"Prompt embeddings file not found: {prompt_file}")
        default_instruction = _read_cached_instruction(str(prompt_file))
        logging.info("Loading cached prompt embeddings: %s", prompt_file)
        vla.load_cached_prompt_embeds(str(prompt_file))
        vla.offload_text_encoder()

    if not args.no_bf16:
        logging.info("Casting model weights to torch.bfloat16")
        vla = vla.to(torch.bfloat16)

    if getattr(vla.config.trainer, "enable_tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vla = vla.to("cuda").eval()

    am = vla.action_model
    if not hasattr(am, "action_horizon") or am.action_horizon is None:
        am.action_horizon = int(am.config.future_action_window_size) + 1

    data_cfg = getattr(getattr(vla.config, "datasets", None), "vla_data", None)
    img_sz = getattr(data_cfg, "image_size", DEFAULT_IMAGE_SIZE) if data_cfg else DEFAULT_IMAGE_SIZE

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    fast_prepare_ms = 0.0
    if args.fast_inference:
        if args.compile:
            logging.warning(
                "--compile is ignored when --fast_inference is enabled (zero-compile mode). "
                "Pass --no_fast_inference --compile to benchmark torch.compile."
            )
        logging.info(
            "Enabling zero-compile FastMotionWAMInferenceEngine (cuda_graph=%s, image_size=%s)...",
            args.cuda_graph,
            tuple(img_sz),
        )
        fast_info = vla.enable_fast_inference(
            use_cuda_graph=bool(args.cuda_graph),
            height=int(img_sz[0]),
            width=int(img_sz[1]),
        )
        fast_prepare_ms = float(fast_info.get("prepare_ms", 0.0))
    elif args.compile and hasattr(vla, "compile_submodules"):
        logging.info("Compiling Cosmos & ActionDiT submodules...")
        vla.compile_submodules()

    wrapper = G1Dex3HeadPolicyWrapper(
        vla,
        unnorm_key=args.unnorm_key,
        default_instruction=default_instruction,
        image_size=tuple(img_sz),
    )

    alloc_mib = torch.cuda.memory_allocated() / (1024**2)
    res_mib = torch.cuda.memory_reserved() / (1024**2)
    logging.info(
        "Model ready on %s in %.1f s (fast_prepare=%.1f ms, VRAM alloc=%.0f MiB, reserved=%.0f MiB)",
        gpu_name,
        time.perf_counter() - t_load,
        fast_prepare_ms,
        alloc_mib,
        res_mib,
    )

    # Warmup passes before robot connects
    dummy_img = np.zeros((wrapper.image_size[0], wrapper.image_size[1], 3), dtype=np.uint8)
    dummy_state = np.zeros((RAW_STATE_DIM,), dtype=np.float32)
    t_warmup = time.perf_counter()
    for i in range(max(0, args.warmup_steps)):
        res = wrapper.predict_action(
            examples=[{"image": dummy_img, "state": dummy_state, "lang": default_instruction}]
        )
        torch.cuda.synchronize()
        logging.info(
            "Warmup %d/%d: output_shape=%s latency=%.1f ms (VRAM peak=%.0f MiB)",
            i + 1,
            args.warmup_steps,
            res["unnormalized_actions"].shape,
            res["inference_ms"],
            torch.cuda.max_memory_allocated() / (1024**2),
        )
    warmup_total_ms = (time.perf_counter() - t_warmup) * 1000.0
    wrapper._logged_first_call = False

    engine = getattr(vla, "fast_inference_engine", None)
    fast_active = bool(engine is not None and engine.is_ready)
    cuda_graph_active = bool(fast_active and engine.cuda_graph_active)
    graph_topology = engine.graph_topology if fast_active else "none"
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024**2)

    metadata = {
        "env": "g1_dex3_head_wbc",
        "protocol": "zmq",
        "action_horizon": int(am.action_horizon),
        "action_dim": ACTION_DIM,
        "raw_state_dim": RAW_STATE_DIM,
        "model_state_dim": MODEL_STATE_DIM,
        "image_size": list(wrapper.image_size),
        "unnorm_key": wrapper.unnorm_key,
        "default_instruction": default_instruction,
        "control_fps": 30,
        "fast_inference": fast_active,
        "cuda_graph": cuda_graph_active,
        "cuda_graph_topology": graph_topology,
        "gpu_name": gpu_name,
        "fast_prepare_ms": float(fast_prepare_ms),
        "warmup_ms": float(warmup_total_ms),
        "peak_vram_mib": float(peak_vram_mib),
    }

    hostname = socket.gethostname()
    logging.info(
        "Starting ZMQ Policy Server on tcp://%s:%d (host=%s, gpu=%s, action=[%d, %d], "
        "fast_inference=%s, cuda_graph=%s, topology=%s, fast_prepare=%.1f ms, warmup=%.1f ms, peak_vram=%.0f MiB)",
        args.host,
        args.port,
        hostname,
        gpu_name,
        am.action_horizon,
        ACTION_DIM,
        fast_active,
        cuda_graph_active,
        graph_topology,
        fast_prepare_ms,
        warmup_total_ms,
        peak_vram_mib,
    )
    server = ZmqPolicyServer(
        policy=wrapper,
        host=args.host,
        port=args.port,
        metadata=metadata,
    )
    server.run()


if __name__ == "__main__":
    main()
