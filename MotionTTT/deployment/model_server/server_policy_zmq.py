# ZMQ inference server for the DiT4DiT sec_pretrain continuous-action model.
#
# Loads a DiT4DiT framework checkpoint trained with motion_token_posttrain.sh
# (sec_pretrain stage-2, unifolm_wbt_motion_token data mix) and serves
# continuous actions over a REQ/REP msgpack-numpy socket.
#
# Protocol:
#   request  = {"endpoint": "predict_action",
#               "data": {"session_id": str,   # stable for one robot/client
#                        "episode_id": str,    # change at trajectory boundary
#                        "decision_id": str,   # stable across retries
#                        "examples": [{"image": [np.uint8 HWC or PIL],
#                                      "lang": str,
#                                      "state": np.float32/64 [1, state_dim]}]}}
#   reset    = {"endpoint": "reset",
#               "data": {"session_id": str, "episode_id": str}}
#   response = {"status": "ok",
#               "data": {"normalized_actions":   float32 [1, 50, 66],  # raw diffusion output
#                        "unnormalized_actions": float64 [1, 50, 66],  # cols [0:64] pass-through (motion_token,
#                                                                       #   not normalized during training);
#                                                                       # cols [64:66] de-normalized via q01/q99
#                                                                       #   (left_gripper, right_gripper).
#                       }}

import argparse
import logging
import os
import socket

import numpy as np
import torch

from deployment.model_server.tools.zmq_policy_server import ZmqPolicyServer
from DiT4DiT.model.framework.base_framework import baseframework


class ContinuousActionPolicyWrapper:
    """Adapts the DiT4DiT framework for the sec_pretrain live-inference ZMQ API.

    Responsibilities:
      * apply the same state preprocessing the dataloader applies during training
        (StateActionSinCosTransform then pad to max_state_dim)
      * de-normalize the continuous actions from [-1, 1] back to the original
        value range using q01/q99 stats loaded with the checkpoint
    """

    # action.motion_token occupies the first NUM_MOTION_TOKEN_COLS columns;
    # action.left_gripper and action.right_gripper are the last 2 columns.
    NUM_MOTION_TOKEN_COLS = 64

    def __init__(self, policy, max_state_dim: int = 64, unnorm_key: str | None = None,
                 embodiment_id: int | None = None):
        self.policy = policy
        self.max_state_dim = max_state_dim
        self.embodiment_id = embodiment_id

        # Load gripper q01/q99 for de-normalization.
        # action.motion_token was NOT normalized during training (raw FSQ index [0,31]),
        # so we only de-normalize the last 2 gripper columns.
        self._gripper_lo: np.ndarray | None = None
        self._gripper_hi: np.ndarray | None = None
        norm_stats = getattr(policy, "norm_stats", None)
        if norm_stats:
            key = baseframework._check_unnorm_key(norm_stats, unnorm_key)
            action_stats = norm_stats[key].get("action", {})
            # min_max normalization forward: 2*(x-min)/(max-min)-1
            # so inverse: x = 0.5*(x_norm+1)*(max-min)+min
            lo = np.asarray(action_stats.get("min", []), dtype=np.float32)
            hi = np.asarray(action_stats.get("max", []), dtype=np.float32)
            n = self.NUM_MOTION_TOKEN_COLS
            if lo.shape[0] >= n + 2:
                self._gripper_lo = lo[n : n + 2].copy()
                self._gripper_hi = hi[n : n + 2].copy()
                logging.info(
                    f"[wrapper] gripper unnorm stats (min/max): lo={self._gripper_lo.tolist()}, "
                    f"hi={self._gripper_hi.tolist()} (unnorm_key={key!r})"
                )
            else:
                logging.warning("[wrapper] action stats too short to extract gripper min/max; gripper will remain normalized.")
        else:
            logging.warning("[wrapper] policy.norm_stats missing; gripper will remain normalized.")

    @staticmethod
    def _sincos_pad_state(state: np.ndarray, max_state_dim: int) -> np.ndarray:
        if state.ndim == 1:
            state = state[None, :]
        sin_v = np.sin(state)
        cos_v = np.cos(state)
        out = np.concatenate([sin_v, cos_v], axis=-1)
        if out.shape[-1] < max_state_dim:
            pad = np.zeros((out.shape[0], max_state_dim - out.shape[-1]), dtype=out.dtype)
            out = np.concatenate([out, pad], axis=-1)
        return out

    def predict_action(
        self,
        *,
        ttt_states=None,
        return_ttt_states: bool = False,
        **kwargs,
    ):
        examples = kwargs.get("examples", [])
        for ex in examples:
            if not getattr(self, "_debugged_inputs", False):
                st = ex.get("state")
                img = ex.get("image")
                img0 = img[0] if isinstance(img, (list, tuple)) and len(img) > 0 else img
                logging.info(
                    f"[predict_action] state type={type(st).__name__}, "
                    f"shape={getattr(st, 'shape', None)}, "
                    f"dtype={getattr(st, 'dtype', None)}; "
                    f"image type={type(img).__name__}, "
                    f"img0 type={type(img0).__name__}, "
                    f"img0 shape={getattr(img0, 'shape', None)}, "
                    f"img0 dtype={getattr(img0, 'dtype', None)}; "
                    f"lang={ex.get('lang')!r}"
                )
                self._debugged_inputs = True
            if ex.get("state") is not None:
                raw_state = np.asarray(ex["state"], dtype=np.float32)
                if "raw_state" not in ex:
                    ex["raw_state"] = raw_state.copy()
                ex["state"] = self._sincos_pad_state(raw_state, self.max_state_dim)
            if self.embodiment_id is not None and "embodiment_id" not in ex:
                ex["embodiment_id"] = self.embodiment_id

        policy_result = self.policy.predict_action(
            **kwargs,
            ttt_states=ttt_states,
            return_ttt_states=True,
        )
        if isinstance(policy_result, tuple) and len(policy_result) == 2:
            out, next_ttt_states = policy_result
        else:
            # Keep non-TTT/older framework implementations usable.
            out, next_ttt_states = policy_result, None
        normalized = np.asarray(out["normalized_actions"], dtype=np.float32)  # [B, T, 66]

        # action.motion_token (first 64 cols): NOT normalized during training —
        # pass through as-is (raw diffusion output, approximately [0, 31]).
        # action.left_gripper / action.right_gripper (last 2 cols): were min_max
        # normalized to [-1, 1] during training, so we invert that here.
        unnormalized = normalized.astype(np.float64)
        n = self.NUM_MOTION_TOKEN_COLS
        if self._gripper_lo is not None and self._gripper_hi is not None:
            span = self._gripper_hi - self._gripper_lo
            safe_span = np.where(span > 0, span, 1.0)
            grip_norm = np.clip(normalized[..., n : n + 2], -1.0, 1.0).astype(np.float64)
            grip_unnorm = 0.5 * (grip_norm + 1.0) * safe_span + self._gripper_lo
            grip_unnorm = np.where(span > 0, grip_unnorm, self._gripper_lo.astype(np.float64))
            unnormalized[..., n : n + 2] = grip_unnorm

        if not getattr(self, "_debugged_outputs", False):
            logging.info(
                f"[predict_action] normalized shape={normalized.shape} dtype={normalized.dtype}, "
                f"unnormalized shape={unnormalized.shape} dtype={unnormalized.dtype}"
            )
            self._debugged_outputs = True

        result = {
            "normalized_actions": normalized,
            "unnormalized_actions": unnormalized,
        }
        if return_ttt_states:
            return result, next_ttt_states
        return result


def main(args) -> None:
    logging.info(f"Loading DiT4DiT sec_pretrain model from {args.ckpt_path}")
    vla = baseframework.from_pretrained(args.ckpt_path)

    # Install cached prompt embeddings BEFORE moving to CUDA / casting to bf16,
    # and before offloading the text_encoder. This mirrors the pattern used by
    # starvla_world/eval_policy.py.
    if args.prompt_embeds_path:
        logging.info(f"Loading cached prompt embeddings from {args.prompt_embeds_path}")
        vla.load_cached_prompt_embeds(args.prompt_embeds_path)
        vla.offload_text_encoder()

    if args.use_bf16:
        logging.info("Converting model weights to bfloat16")
        vla = vla.to(torch.bfloat16)

    vla = vla.to("cuda").eval()

    # ActionDiT.predict_action reads self.config.action_horizon, but the saved
    # OmegaConf config only exposes future_action_window_size. Patch the field
    # in (= future_action_window_size + 1) so the very first request doesn't
    # blow up with `Missing key action_horizon`.
    am = vla.action_model
    if not hasattr(am.config, "action_horizon") or am.config.get("action_horizon", None) is None:
        try:
            from omegaconf import open_dict
            with open_dict(am.config):
                am.config.action_horizon = int(am.config.future_action_window_size) + 1
        except Exception:
            am.config.action_horizon = int(am.config.future_action_window_size) + 1
    logging.info(f"Model loaded and ready (action_horizon={am.config.action_horizon})")

    wrapped_policy = ContinuousActionPolicyWrapper(
        vla, unnorm_key=args.unnorm_key, embodiment_id=args.embodiment_id
    )

    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except socket.gaierror:
        local_ip = "unknown"
    logging.info(f"Creating ZMQ server (host: {hostname}, ip: {local_ip})")

    server = ZmqPolicyServer(
        policy=wrapped_policy,
        host="0.0.0.0",
        port=args.port,
        metadata={
            "env": "sec_pretrain",
            "protocol": "zmq",
            "persistent_ttt_state": True,
            "supports_episode_reset": True,
            "action_horizon": 50,
            "action_dim": 66,
            "output": "continuous_actions",
        },
    )
    logging.info(f"ZMQ server running on port {args.port}...")
    server.run()


def build_argparser():
    parser = argparse.ArgumentParser(description="DiT4DiT sec_pretrain ZMQ Inference Server")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to pytorch_model.pt (sibling config.yaml + dataset_statistics.json required).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5558,
        help="ZMQ server port (default 5558; 5556 is the C++ decoder, 5557 is g1_debug).",
    )
    parser.add_argument(
        "--use_bf16",
        action="store_true",
        help="Convert model weights to bfloat16.",
    )
    parser.add_argument(
        "--prompt_embeds_path",
        type=str,
        default=None,
        help="Path to pre-computed prompt embeddings (.pt from precompute_prompt_embeds.py). "
             "When set, the server drops the text_encoder + tokenizer after loading the cache "
             "to free ~16 GB of VRAM.",
    )
    parser.add_argument(
        "--embodiment_id",
        type=int,
        default=None,
        help="Embodiment id to inject into every request when the model was trained "
             "in multi_embodiment mode. Required for multi_embodiment checkpoints; "
             "leave unset for single-embodiment checkpoints.",
    )
    parser.add_argument(
        "--unnorm_key",
        type=str,
        default=None,
        help="Dataset key in dataset_statistics.json used to un-normalize actions. "
             "Auto-selected when only one dataset is present.",
    )
    return parser


def start_debugpy_once():
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 10095))
    print("Waiting for VSCode attach on 0.0.0.0:10095 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = build_argparser()
    args = parser.parse_args()

    if os.getenv("DEBUG", False):
        print("DEBUGPY is enabled")
        start_debugpy_once()

    main(args)
