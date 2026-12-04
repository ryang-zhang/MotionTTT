#!/usr/bin/env python3
"""Independent verification & benchmark suite for MotionWAM zero-compile fast inference.

Verifies:
  1. Static compatibility audit (zero torch.compile on default path, zero custom C++/CUDA ops,
     zero hardcoded GPU names/SM counts, CLI default flags).
  2. Strict checkpoint compatibility (`load_state_dict(strict=True)` and no state_dict key
     pollution after `prepare_fast_inference()`), plus training `forward()` non-regression.
  3. Strict mathematical equivalence under identical injected noise `(vae_eps, noise_latents,
     action_noise)`:
       - Component-level: Cosmos2.5 baseline vs `extractor.forward_fast_inference`
       - Component-level: ActionDiT baseline (`autocast(fp32)`) vs `action_model.predict_action_fast`
       - End-to-end: (a) Legacy baseline vs (b) Fast Eager vs (c) Fast + CUDA Graph
  4. CUDA Graph noise-refresh & input-refresh tests (consecutive unseeded calls produce distinct
     samples; seeded calls are deterministic; different images change outputs).
  5. 20-chunk accuracy check on `task_gray_001` (`stride=28`), comparing `overall_step0_mae`
     and `overall_chunk50_mae` between legacy baseline and fast + CUDA Graph.
  6. Stage-by-stage & end-to-end latency (CUDA events + wall clock) + peak PyTorch & nvidia-smi
     VRAM + cold warmup time (< 3.0 s).
"""

from __future__ import annotations

import argparse
import gc
import inspect
import io
import json
import os
import re
import subprocess
import sys
import time
import tokenize
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from deployment.model_server.server_policy_g1_dex3_head import (  # noqa: E402
    G1Dex3HeadPolicyWrapper,
    RAW_STATE_DIM,
    _read_cached_instruction,
    build_argparser as build_server_argparser,
)
from DiT4DiT.model.framework.base_framework import baseframework  # noqa: E402
from examples.Real_G1.eval_files.eval_task_gray_offline import (  # noqa: E402
    build_gt_34_38,
    load_rgb_224,
)
from examples.Real_G1.eval_files.g1_dex3_head_inference import (  # noqa: E402
    unnormalize_g1_dex3_head_actions,
)


# ---------------------------------------------------------------------------
# Utilities: diff metrics, VRAM telemetry, deterministic RNG injection
# ---------------------------------------------------------------------------


def compute_diff_metrics(ref: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    ref_f64 = np.asarray(ref, dtype=np.float64)
    test_f64 = np.asarray(test, dtype=np.float64)
    finite = bool(np.all(np.isfinite(test_f64)))
    if not finite:
        return {
            "finite": False,
            "max_abs_diff": float("inf"),
            "mean_abs_diff": float("inf"),
            "rmse": float("inf"),
            "cos_sim": float("nan"),
        }
    diff = np.abs(ref_f64 - test_f64)
    a = ref_f64.ravel()
    b = test_f64.ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos_sim = float(np.dot(a, b) / denom) if denom > 0.0 else (1.0 if np.allclose(a, b) else 0.0)
    return {
        "finite": True,
        "max_abs_diff": float(np.max(diff)),
        "mean_abs_diff": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean((ref_f64 - test_f64) ** 2))),
        "cos_sim": cos_sim,
    }


def query_gpu_vram(pid: int | None = None) -> dict[str, Any]:
    """Read both PyTorch CUDA allocator stats and nvidia-smi VRAM (MiB / GiB)."""
    if pid is None:
        pid = os.getpid()
    info: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_allocated_mib": torch.cuda.memory_allocated() / (1024**2),
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "torch_reserved_mib": torch.cuda.memory_reserved() / (1024**2),
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024**2),
        "torch_peak_allocated_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "torch_peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024**3),
        "nvidia_smi_proc_mib": None,
        "nvidia_smi_proc_gib": None,
        "nvidia_smi_total_used_mib": None,
        "nvidia_smi_total_mib": None,
    }
    try:
        out_apps = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        for line in out_apps.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                mib = float(parts[1])
                info["nvidia_smi_proc_mib"] = mib
                info["nvidia_smi_proc_gib"] = mib / 1024.0
                break
    except Exception:
        pass

    try:
        out_gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        first = out_gpu.strip().splitlines()[0]
        used_s, total_s = [p.strip() for p in first.split(",")]
        info["nvidia_smi_total_used_mib"] = float(used_s)
        info["nvidia_smi_total_mib"] = float(total_s)
    except Exception:
        pass
    return info


class InjectRandnByShape:
    """Temporarily intercept `torch.randn` to inject exact pre-generated noise tensors by shape."""

    def __init__(self, tensors_by_shape: dict[tuple[int, ...], torch.Tensor]) -> None:
        self.tensors_by_shape = {tuple(k): v for k, v in tensors_by_shape.items()}
        self.consumed: list[tuple[tuple[int, ...], str]] = []
        self._orig_randn = None

    def __enter__(self) -> "InjectRandnByShape":
        self._orig_randn = torch.randn

        def _patched_randn(*args, **kwargs):
            if args:
                first = args[0]
                if isinstance(first, (tuple, list)):
                    shape = tuple(int(x) for x in first)
                else:
                    shape = tuple(int(x) for x in args)
            elif "size" in kwargs:
                shape = tuple(int(x) for x in kwargs["size"])
            else:
                return self._orig_randn(*args, **kwargs)

            if shape in self.tensors_by_shape:
                src = self.tensors_by_shape[shape]
                dtype = kwargs.get("dtype", src.dtype) or src.dtype
                device = kwargs.get("device", src.device) or src.device
                self.consumed.append((shape, str(dtype)))
                return src.to(device=device, dtype=dtype).clone()
            return self._orig_randn(*args, **kwargs)

        torch.randn = _patched_randn  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._orig_randn is not None:
            torch.randn = self._orig_randn  # type: ignore[assignment]


def make_noise_triple(seed: int, device: torch.device | str = "cuda") -> dict[str, torch.Tensor]:
    """Generate deterministic `(vae_eps, noise_latents, action_noise)` on `bf16` grid.

    Drawing on the `bfloat16` grid ensures that casting to `fp32` is lossless, so both the
    legacy baseline (which draws `vae_eps` and `action_noise` in `bf16` and casts `noise_latents`
    to `bf16`) and the fast path receive bit-exact numerical input values.
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    vae_eps = torch.randn((1, 16, 1, 28, 28), generator=gen, device=device, dtype=torch.bfloat16)
    noise_latents = torch.randn((1, 16, 3, 28, 28), generator=gen, device=device, dtype=torch.bfloat16)
    action_noise = torch.randn((1, 50, 38), generator=gen, device=device, dtype=torch.bfloat16)
    return {
        "vae_eps": vae_eps,
        "noise_latents": noise_latents,
        "action_noise": action_noise,
    }


def _summarize_latencies(ms_list: list[float]) -> dict[str, float]:
    arr = np.asarray(ms_list, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# 1. Static Compatibility Audit
# ---------------------------------------------------------------------------


def _strip_python_comments_and_docstrings(src: str) -> list[tuple[int, str]]:
    """Return `(line_no, code_text)` excluding comments and standalone docstring literals."""
    lines: dict[int, list[str]] = {}
    prev_toktype = tokenize.INDENT
    last_col = 0
    last_lineno = -1
    tokens = tokenize.generate_tokens(io.StringIO(src).readline)
    for toktype, ttext, (slineno, scol), (elineno, ecol), _ in tokens:
        if toktype == tokenize.COMMENT:
            continue
        if toktype == tokenize.STRING:
            if prev_toktype in (tokenize.INDENT, tokenize.NEWLINE) or (slineno > last_lineno and scol == 0):
                # Standalone string / docstring
                prev_toktype = toktype
                last_lineno = elineno
                last_col = ecol
                continue
        if toktype not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER):
            lines.setdefault(slineno, []).append(ttext)
        prev_toktype = toktype
        last_lineno = elineno
        last_col = ecol
    return [(ln, " ".join(toks)) for ln, toks in sorted(lines.items())]


def run_static_audit(repo_root: Path) -> dict[str, Any]:
    """Verify zero torch.compile on default path, zero custom C++/CUDA ops, zero GPU hardcoding."""
    strict_no_compile_files = [
        repo_root / "DiT4DiT/model/modules/vlm/Cosmos25.py",
        repo_root / "DiT4DiT/model/modules/vlm/cosmos_fast_ops.py",
        repo_root / "DiT4DiT/model/modules/action_model/ActionDiT.py",
        repo_root / "DiT4DiT/model/modules/action_model/flow_matching_head/cross_attention_dit.py",
        repo_root / "DiT4DiT/model/framework/fast_inference.py",
    ]
    all_py_files = strict_no_compile_files + [
        repo_root / "DiT4DiT/model/framework/DiT4DiT.py",
        repo_root / "deployment/model_server/server_policy_g1_dex3_head.py",
    ]
    shell_file = repo_root / "server_task_gray_zmq.sh"

    issues: list[str] = []
    checked_files: list[str] = []

    custom_op_pat = re.compile(
        r"\b(cpp_extension|load_inline|triton\.jit|@triton|cupy|tensorrt|onnxruntime)\b"
    )
    gpu_hardcode_pat = re.compile(
        r"\b(5080|5090|sm_120|sm_90|sm_89|RTX\s*\d+|H100|A100|multi_processor_count)\b",
        re.IGNORECASE,
    )
    compile_pat = re.compile(r"\btorch\s*\.\s*compile\b")

    for path in all_py_files:
        if not path.is_file():
            issues.append(f"Missing expected file: {path}")
            continue
        checked_files.append(str(path.relative_to(repo_root)))
        src = path.read_text(encoding="utf-8")
        code_lines = _strip_python_comments_and_docstrings(src)
        for ln, text in code_lines:
            if path in strict_no_compile_files and compile_pat.search(text):
                issues.append(f"{path.name}:{ln} contains torch.compile on fast-path file: {text}")
            if custom_op_pat.search(text):
                issues.append(f"{path.name}:{ln} references custom C++/CUDA/Triton op: {text}")
            if gpu_hardcode_pat.search(text):
                issues.append(f"{path.name}:{ln} hardcodes GPU name/SM count: {text}")

    # Check shell launch script
    if not shell_file.is_file():
        issues.append(f"Missing launch script: {shell_file}")
    else:
        checked_files.append(str(shell_file.relative_to(repo_root)))
        shell_src = shell_file.read_text(encoding="utf-8")
        for idx, raw in enumerate(shell_src.splitlines(), start=1):
            stripped = raw.split("#", 1)[0]
            if "--compile" in stripped:
                issues.append(f"{shell_file.name}:{idx} enables --compile: {stripped.strip()}")
        # Verify bash syntax and default env flags resolve to fast_inference=1, cuda_graph=1
        try:
            subprocess.check_call(["bash", "-n", str(shell_file)], timeout=5)
        except Exception as exc:
            issues.append(f"{shell_file.name} failed bash -n syntax check: {exc}")
        if 'FAST_INFERENCE="${FAST_INFERENCE:-1}"' not in shell_src:
            issues.append(f"{shell_file.name} does not default FAST_INFERENCE=1")
        if 'CUDA_GRAPH="${CUDA_GRAPH:-1}"' not in shell_src:
            issues.append(f"{shell_file.name} does not default CUDA_GRAPH=1")

    # Check server CLI defaults
    srv_args = build_server_argparser().parse_args([])
    cli_defaults = vars(srv_args)
    if bool(cli_defaults.get("compile", False)):
        issues.append("server_policy_g1_dex3_head.py defaults `--compile` to True (must be False)")
    fast_default = bool(
        cli_defaults.get("fast_inference", not cli_defaults.get("no_fast_inference", True))
    )
    graph_default = bool(
        cli_defaults.get("cuda_graph", not cli_defaults.get("no_cuda_graph", True))
    )
    if not fast_default:
        issues.append(f"Server does not default to fast_inference=True: {cli_defaults}")
    if not graph_default:
        issues.append(f"Server does not default to cuda_graph=True: {cli_defaults}")

    return {
        "passed": len(issues) == 0,
        "checked_files": checked_files,
        "server_cli_defaults": {
            "compile": bool(cli_defaults.get("compile", False)),
            "fast_inference_effective": fast_default,
            "cuda_graph_effective": graph_default,
        },
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Engine adapter helpers (resilient to exact engine attribute/method names)
# ---------------------------------------------------------------------------


def _get_fast_engine(vla):
    for attr in ("_fast_engine", "fast_engine", "fast_inference_engine"):
        eng = getattr(vla, attr, None)
        if eng is not None:
            return eng
    raise AttributeError(
        "Could not locate FastMotionWAMInferenceEngine on `vla` after `enable_fast_inference()`."
    )


def _call_engine_predict_single(
    engine,
    image_rgb_u8: np.ndarray,
    state68: np.ndarray,
    *,
    seed: int | None = None,
    noise_latents: torch.Tensor | None = None,
    vae_eps: torch.Tensor | None = None,
    action_noise: torch.Tensor | None = None,
) -> np.ndarray:
    """Invoke `engine.predict_single(...)` adapting parameter names cleanly if needed."""
    sig = inspect.signature(engine.predict_single)
    kwargs: dict[str, Any] = {}
    if seed is not None and "seed" in sig.parameters:
        kwargs["seed"] = seed
    if noise_latents is not None:
        if "noise_latents" in sig.parameters:
            kwargs["noise_latents"] = noise_latents
    if vae_eps is not None:
        if "vae_eps" in sig.parameters:
            kwargs["vae_eps"] = vae_eps
        elif "vae_sample_eps" in sig.parameters:
            kwargs["vae_sample_eps"] = vae_eps
    if action_noise is not None:
        if "action_noise" in sig.parameters:
            kwargs["action_noise"] = action_noise
        elif "action_init_noise" in sig.parameters:
            kwargs["action_init_noise"] = action_noise
        elif "init_noise" in sig.parameters:
            kwargs["init_noise"] = action_noise
    out = engine.predict_single(image_rgb_u8, state68, **kwargs)
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# Main verification pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt_path",
        type=Path,
        default=_REPO_ROOT / "models/final_model/pytorch_model.pt",
    )
    parser.add_argument(
        "--prompt_embeds_path",
        type=Path,
        default=_REPO_ROOT / "models/prompt_embeds.pt",
    )
    default_ep = os.environ.get("MOTIONWAM_EVAL_EPISODE", "")
    parser.add_argument(
        "--episode_dir",
        type=Path,
        default=Path(default_ep) if default_ep else None,
        help="Recorded 30Hz episode directory (required unless --only_static is set, or set MOTIONWAM_EVAL_EPISODE).",
    )
    parser.add_argument("--num_equiv_frames", type=int, default=5)
    parser.add_argument("--stride", type=int, default=28)
    parser.add_argument("--max_chunks", type=int, default=20)
    parser.add_argument("--bench_warmup", type=int, default=10)
    parser.add_argument("--bench_iters", type=int, default=50)
    parser.add_argument("--save_json", type=Path, default=None)
    parser.add_argument("--only_static", action="store_true")
    args = parser.parse_args()

    results: dict[str, Any] = {}
    hard_failures: list[str] = []

    print("=" * 80)
    print("[1/7] STATIC COMPATIBILITY AUDIT")
    print("=" * 80)
    static_res = run_static_audit(_REPO_ROOT)
    results["static_audit"] = static_res
    print(json.dumps(static_res, indent=2))
    if not static_res["passed"]:
        hard_failures.extend(static_res["issues"])
    if args.only_static:
        sys.exit(0 if static_res["passed"] else 1)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for verification.")
    if args.episode_dir is None or not args.episode_dir.is_dir():
        raise FileNotFoundError(
            "Please pass --episode_dir /path/to/episode (or set MOTIONWAM_EVAL_EPISODE) for GPU equivalence tests."
        )

    # Load episode ground truth + real frames
    state34, action38, left_imgs, _ = build_gt_34_38(args.episode_dir)
    total_frames = len(state34)
    horizon = 50
    eval_starts = list(range(0, total_frames - horizon, args.stride))[: args.max_chunks]
    equiv_indices = [
        int(x)
        for x in np.linspace(0, max(0, total_frames - horizon - 1), num=args.num_equiv_frames, dtype=int)
    ]
    equiv_imgs = [load_rgb_224(args.episode_dir, left_imgs[idx]) for idx in equiv_indices]
    equiv_states68 = [G1Dex3HeadPolicyWrapper.encode_state(state34[idx]) for idx in equiv_indices]
    eval_imgs = [load_rgb_224(args.episode_dir, left_imgs[idx]) for idx in eval_starts]
    eval_states34 = [state34[idx] for idx in eval_starts]
    eval_states68 = [G1Dex3HeadPolicyWrapper.encode_state(state34[idx]) for idx in eval_starts]
    eval_gt_chunks = [action38[idx : idx + horizon] for idx in eval_starts]

    print("\n" + "=" * 80)
    print("[2/7] MODEL LOAD (strict=True) & TRAINING FORWARD NON-REGRESSION")
    print("=" * 80)
    t_load0 = time.perf_counter()
    vla = baseframework.from_pretrained(str(args.ckpt_path.resolve()))
    strict_load_s = time.perf_counter() - t_load0

    instruction = _read_cached_instruction(str(args.prompt_embeds_path.resolve()))
    vla.load_cached_prompt_embeds(str(args.prompt_embeds_path.resolve()))
    vla.offload_text_encoder()

    vla = vla.to(torch.bfloat16)
    if getattr(vla.config.trainer, "enable_tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    vla = vla.to("cuda").eval()
    if not hasattr(vla.action_model, "action_horizon") or vla.action_model.action_horizon is None:
        vla.action_model.action_horizon = int(vla.action_model.config.future_action_window_size) + 1

    # Snapshot state_dict keys BEFORE prepare_fast_inference
    pre_vla_sd_keys = set(vla.state_dict().keys())
    pre_transformer_sd_keys = set(vla.backbone_interface.extractor.transformer.state_dict().keys())
    pre_action_sd_keys = set(vla.action_model.state_dict().keys())

    # Check training forward() is not broken (run inside a helper scope so zero autograd tensors linger)
    def _run_training_forward_check() -> tuple[bool, dict[str, Any]]:
        try:
            dummy_action = np.zeros((horizon, 38), dtype=np.float32)
            dummy_mask = np.ones((horizon, 38), dtype=np.float32)
            train_vid_frames = [
                load_rgb_224(args.episode_dir, left_imgs[min(k, total_frames - 1)])
                for k in range(0, 49, 6)
            ]
            with torch.inference_mode():
                fwd_out = vla.forward(
                    examples=[
                        {
                            "image": train_vid_frames,
                            "lang": instruction,
                            "action": dummy_action,
                            "action_mask": dummy_mask,
                            "state": equiv_states68[0],
                        }
                    ]
                )
            action_loss_val = float(fwd_out["action_loss"].detach().float().item())
            future_loss_val = (
                float(fwd_out["future_video_loss"].detach().float().item())
                if fwd_out.get("future_video_loss") is not None
                else None
            )
            del fwd_out
            assert np.isfinite(action_loss_val), f"Non-finite action_loss: {action_loss_val}"
            if future_loss_val is not None:
                assert np.isfinite(future_loss_val), f"Non-finite future_video_loss: {future_loss_val}"

            # 2) ActionDiT training forward + backward with gradients
            vla.action_model.train()
            with torch.autocast("cuda", dtype=torch.float32):
                syn_vl = torch.randn((1, 588, 2048), device="cuda", dtype=torch.bfloat16)
                syn_act = torch.randn((1, horizon, 38), device="cuda", dtype=torch.bfloat16)
                syn_mask = torch.ones((1, horizon, 38), device="cuda", dtype=torch.bfloat16)
                syn_state = torch.randn((1, 1, 68), device="cuda", dtype=torch.bfloat16)
                am_loss = vla.action_model(syn_vl, syn_act, syn_mask, syn_state)
                am_loss.backward()
            grad_ok = any(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in vla.action_model.parameters()
            )
            assert grad_ok, "ActionDiT backward produced no valid finite gradients."
            vla.action_model.zero_grad(set_to_none=True)
            vla.action_model.eval()
            del syn_vl, syn_act, syn_mask, syn_state, am_loss
            return True, {
                "passed": True,
                "vla_forward_action_loss": action_loss_val,
                "vla_forward_future_video_loss": future_loss_val,
                "action_model_backward_ok": grad_ok,
            }
        except Exception as exc:
            vla.action_model.zero_grad(set_to_none=True)
            vla.action_model.eval()
            return False, {"passed": False, "error": repr(exc)}

    train_fwd_ok, train_fwd_info = _run_training_forward_check()
    if not train_fwd_ok:
        hard_failures.append(f"Training forward() regression: {train_fwd_info.get('error')}")
    gc.collect()
    torch.cuda.empty_cache()

    # Also check legacy B=2 batched predict_action works before enabling fast mode
    batch2_ok = True
    try:
        out_b2 = vla.predict_action(
            examples=[
                {"image": [equiv_imgs[0]], "state": equiv_states68[0], "lang": instruction},
                {"image": [equiv_imgs[1]], "state": equiv_states68[1], "lang": instruction},
            ]
        )
        assert out_b2["normalized_actions"].shape == (2, horizon, 38)
    except Exception as exc:
        batch2_ok = False
        hard_failures.append(f"Legacy B=2 predict_action failed: {exc}")

    torch.cuda.empty_cache()
    results["load_and_training_check"] = {
        "strict_load_passed": True,
        "strict_load_seconds": strict_load_s,
        "training_forward": train_fwd_info,
        "legacy_batch2_ok": batch2_ok,
    }
    print(json.dumps(results["load_and_training_check"], indent=2))

    wrapper = G1Dex3HeadPolicyWrapper(
        vla,
        unnorm_key="g1_dex3_head_wbc",
        default_instruction=instruction,
        image_size=(224, 224),
    )

    # Pre-generate deterministic noise triples for equivalence frames and accuracy frames
    equiv_noises = [make_noise_triple(100 + i, device="cuda") for i in range(len(equiv_indices))]
    eval_noises = [make_noise_triple(1000 + i, device="cuda") for i in range(len(eval_starts))]

    print("\n" + "=" * 80)
    print("[3/7] LEGACY BASELINE (a): EQUIVALENCE CAPTURE + 20-CHUNK MAE + LATENCY/VRAM")
    print("=" * 80)
    legacy_vl_embs: list[torch.Tensor] = []
    legacy_norm_actions: list[np.ndarray] = []
    legacy_unnorm_actions: list[np.ndarray] = []

    # Spy on action_model.predict_action to capture exact legacy vl_embs passed to ActionDiT
    orig_am_predict = vla.action_model.predict_action
    captured_vl: list[torch.Tensor] = []

    def _spy_am_predict(vl_embs, state=None, embodiment_id=None):
        captured_vl.append(vl_embs.detach().clone())
        return orig_am_predict(vl_embs, state, embodiment_id=embodiment_id)

    vla.action_model.predict_action = _spy_am_predict  # type: ignore[method-assign]
    try:
        for i in range(len(equiv_indices)):
            captured_vl.clear()
            noises = equiv_noises[i]
            inject_map = {
                (1, 16, 1, 28, 28): noises["vae_eps"],
                (1, 16, 3, 28, 28): noises["noise_latents"],
                (1, horizon, 38): noises["action_noise"],
            }
            with InjectRandnByShape(inject_map) as inj:
                out = vla.predict_action(
                    examples=[
                        {
                            "image": [equiv_imgs[i]],
                            "state": equiv_states68[i],
                            "lang": instruction,
                        }
                    ]
                )
            if len(inj.consumed) != 3:
                raise RuntimeError(
                    f"Expected exactly 3 torch.randn injections in legacy predict_action, got {inj.consumed}"
                )
            assert len(captured_vl) == 1
            legacy_vl_embs.append(captured_vl[0].cpu())
            norm_a = np.asarray(out["normalized_actions"], dtype=np.float32)
            unnorm_a = unnormalize_g1_dex3_head_actions(norm_a, wrapper.action_stats).astype(np.float32)
            legacy_norm_actions.append(norm_a)
            legacy_unnorm_actions.append(unnorm_a)
    finally:
        vla.action_model.predict_action = orig_am_predict  # type: ignore[method-assign]

    # Legacy 20-chunk accuracy (paired noise AND unseeded random)
    legacy_paired_step0, legacy_paired_chunk50 = [], []
    legacy_rand_step0, legacy_rand_chunk50 = [], []
    for i in range(len(eval_starts)):
        noises = eval_noises[i]
        inject_map = {
            (1, 16, 1, 28, 28): noises["vae_eps"],
            (1, 16, 3, 28, 28): noises["noise_latents"],
            (1, horizon, 38): noises["action_noise"],
        }
        with InjectRandnByShape(inject_map):
            out_p = vla.predict_action(
                examples=[{"image": [eval_imgs[i]], "state": eval_states68[i], "lang": instruction}]
            )
        pred_p = unnormalize_g1_dex3_head_actions(out_p["normalized_actions"][0], wrapper.action_stats)
        gt = eval_gt_chunks[i]
        legacy_paired_step0.append(np.abs(pred_p[0] - gt[0]))
        legacy_paired_chunk50.append(np.mean(np.abs(pred_p - gt), axis=0))

        out_r = wrapper.predict_action(
            examples=[{"image": eval_imgs[i], "state": eval_states34[i], "lang": instruction}]
        )
        pred_r = out_r["unnormalized_actions"][0]
        legacy_rand_step0.append(np.abs(pred_r[0] - gt[0]))
        legacy_rand_chunk50.append(np.mean(np.abs(pred_r - gt), axis=0))

    legacy_acc = {
        "paired_overall_step0_mae": float(np.mean(legacy_paired_step0)),
        "paired_overall_chunk50_mae": float(np.mean(legacy_paired_chunk50)),
        "random_overall_step0_mae": float(np.mean(legacy_rand_step0)),
        "random_overall_chunk50_mae": float(np.mean(legacy_rand_chunk50)),
    }

    # Legacy benchmark: stage-by-stage + end-to-end
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    bench_ex_vla = [{"image": [equiv_imgs[0]], "state": equiv_states68[0], "lang": instruction}]
    bench_ex_wrap = [{"image": equiv_imgs[0], "state": state34[equiv_indices[0]], "lang": instruction}]

    for _ in range(args.bench_warmup):
        _ = wrapper.predict_action(examples=bench_ex_wrap)
    torch.cuda.synchronize()

    leg_cpu_prep_ms, leg_backbone_ms, leg_action_ms, leg_e2e_cuda_ms, leg_wrap_wall_ms = [], [], [], [], []
    for _ in range(args.bench_iters):
        ev0, ev1, ev2, ev3 = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        t_prep0 = time.perf_counter()
        backbone_inputs = vla._build_backbone_inputs(bench_ex_vla, for_eval=True)
        leg_cpu_prep_ms.append((time.perf_counter() - t_prep0) * 1000.0)

        with torch.inference_mode():
            ev0.record()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                backbone_out = vla.backbone_interface(
                    **backbone_inputs,
                    output_attentions=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
                last_hidden = backbone_out.hidden_states[-1]
            ev1.record()
            st_t = torch.from_numpy(np.array([equiv_states68[0]])).to(
                last_hidden.device, dtype=last_hidden.dtype
            )
            with torch.autocast("cuda", dtype=torch.float32):
                pred_a = vla.action_model.predict_action(last_hidden, st_t)
            ev2.record()
            _ = pred_a.detach().cpu().numpy()
            ev3.record()
        torch.cuda.synchronize()
        leg_backbone_ms.append(ev0.elapsed_time(ev1))
        leg_action_ms.append(ev1.elapsed_time(ev2))
        leg_e2e_cuda_ms.append(ev0.elapsed_time(ev3))

        tw0 = time.perf_counter()
        _ = wrapper.predict_action(examples=bench_ex_wrap)
        torch.cuda.synchronize()
        leg_wrap_wall_ms.append((time.perf_counter() - tw0) * 1000.0)

    legacy_vram = query_gpu_vram()
    results["legacy_baseline"] = {
        "accuracy_20chunks": legacy_acc,
        "latency": {
            "cpu_prep": _summarize_latencies(leg_cpu_prep_ms),
            "backbone_cuda": _summarize_latencies(leg_backbone_ms),
            "action_dit_cuda": _summarize_latencies(leg_action_ms),
            "e2e_gpu_plus_d2h_cuda": _summarize_latencies(leg_e2e_cuda_ms),
            "e2e_wrapper_wall": _summarize_latencies(leg_wrap_wall_ms),
        },
        "vram": legacy_vram,
    }
    print(json.dumps(results["legacy_baseline"], indent=2))

    # -----------------------------------------------------------------------
    # 4. Enable Fast Inference Eager (b) + Component Equivalence + state_dict audit
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[4/7] FAST PATH EAGER (b): PREPARE, STATE_DICT AUDIT, COMPONENT & E2E EQUIV, BENCH")
    print("=" * 80)
    torch.cuda.synchronize()
    t_prep_eager0 = time.perf_counter()
    prep_eager_info = vla.enable_fast_inference(use_cuda_graph=False)
    torch.cuda.synchronize()
    prep_eager_s = time.perf_counter() - t_prep_eager0

    engine_eager = _get_fast_engine(vla)

    # Verify state_dict keys on full vla, transformer & action_model were NOT polluted
    post_vla_sd_keys = set(vla.state_dict().keys())
    post_transformer_sd_keys = set(vla.backbone_interface.extractor.transformer.state_dict().keys())
    post_action_sd_keys = set(vla.action_model.state_dict().keys())
    sd_pollution = {
        "vla_added": sorted(post_vla_sd_keys - pre_vla_sd_keys),
        "vla_removed": sorted(pre_vla_sd_keys - post_vla_sd_keys),
        "transformer_added": sorted(post_transformer_sd_keys - pre_transformer_sd_keys),
        "transformer_removed": sorted(pre_transformer_sd_keys - post_transformer_sd_keys),
        "action_added": sorted(post_action_sd_keys - pre_action_sd_keys),
        "action_removed": sorted(pre_action_sd_keys - post_action_sd_keys),
    }
    sd_clean = all(len(v) == 0 for v in sd_pollution.values())
    if not sd_clean:
        hard_failures.append(f"state_dict keys mutated by prepare_fast_inference: {sd_pollution}")

    # Component-level equivalence: Cosmos2.5 & ActionDiT independently
    extractor = vla.backbone_interface.extractor
    action_model = vla.action_model
    cosmos_comp_diffs: list[dict[str, Any]] = []
    action_comp_diffs: list[dict[str, Any]] = []
    e2e_leg_vs_eager_norm: list[dict[str, Any]] = []
    e2e_leg_vs_eager_unnorm: list[dict[str, Any]] = []
    eager_norm_actions: list[np.ndarray] = []

    with torch.inference_mode():
        for i in range(len(equiv_indices)):
            noises = equiv_noises[i]
            # 1) Cosmos2.5 isolated check
            vid_u8 = (
                torch.from_numpy(equiv_imgs[i])
                .permute(2, 0, 1)
                .unsqueeze(0)
                .unsqueeze(2)
                .contiguous()
                .to(device="cuda", dtype=torch.uint8)
            )
            fast_vl = extractor.forward_fast_inference(
                vid_u8,
                noises["noise_latents"].float(),
                vae_sample_eps=noises["vae_eps"].float(),
            )
            cosmos_comp_diffs.append(
                compute_diff_metrics(
                    legacy_vl_embs[i].float().numpy(),
                    fast_vl.detach().float().cpu().numpy(),
                )
            )

            # 2) ActionDiT isolated check (given EXACT same legacy_vl_embs)
            leg_vl_gpu = legacy_vl_embs[i].to("cuda")
            st_gpu = torch.from_numpy(equiv_states68[i]).unsqueeze(0).to("cuda", dtype=torch.float32)
            fast_act_iso = action_model.predict_action_fast(
                leg_vl_gpu,
                st_gpu,
                noises["action_noise"].float(),
            )
            action_comp_diffs.append(
                compute_diff_metrics(
                    legacy_norm_actions[i],
                    fast_act_iso.detach().float().cpu().numpy(),
                )
            )

            # 3) End-to-end Fast Eager engine
            eager_norm = _call_engine_predict_single(
                engine_eager,
                equiv_imgs[i],
                equiv_states68[i],
                noise_latents=noises["noise_latents"].float(),
                vae_eps=noises["vae_eps"].float(),
                action_noise=noises["action_noise"].float(),
            )
            eager_norm_actions.append(eager_norm)
            eager_unnorm = unnormalize_g1_dex3_head_actions(
                eager_norm, wrapper.action_stats
            ).astype(np.float32)
            e2e_leg_vs_eager_norm.append(compute_diff_metrics(legacy_norm_actions[i], eager_norm))
            e2e_leg_vs_eager_unnorm.append(compute_diff_metrics(legacy_unnorm_actions[i], eager_unnorm))

    def _agg_diffs(dlist: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "all_finite": all(d["finite"] for d in dlist),
            "worst_max_abs_diff": float(max(d["max_abs_diff"] for d in dlist)),
            "mean_abs_diff": float(np.mean([d["mean_abs_diff"] for d in dlist])),
            "min_cos_sim": float(min(d["cos_sim"] for d in dlist)),
            "per_frame": dlist,
        }

    cosmos_agg = _agg_diffs(cosmos_comp_diffs)
    action_agg = _agg_diffs(action_comp_diffs)
    leg_vs_eager_norm_agg = _agg_diffs(e2e_leg_vs_eager_norm)
    leg_vs_eager_unnorm_agg = _agg_diffs(e2e_leg_vs_eager_unnorm)

    # Verify B=2 batched fallback still works even while fast inference is enabled!
    batch2_under_fast_ok = True
    try:
        out_b2_fast = vla.predict_action(
            examples=[
                {"image": [equiv_imgs[0]], "state": equiv_states68[0], "lang": instruction},
                {"image": [equiv_imgs[1]], "state": equiv_states68[1], "lang": instruction},
            ]
        )
        assert out_b2_fast["normalized_actions"].shape == (2, horizon, 38)
    except Exception as exc:
        batch2_under_fast_ok = False
        hard_failures.append(f"Batched B=2 fallback failed with fast_inference enabled: {exc}")

    # Benchmark Fast Eager (stage-by-stage + engine + wrapper)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(args.bench_warmup):
        _ = wrapper.predict_action(examples=bench_ex_wrap)
    torch.cuda.synchronize()

    vid_u8_bench = (
        torch.from_numpy(equiv_imgs[0])
        .permute(2, 0, 1)
        .unsqueeze(0)
        .unsqueeze(2)
        .contiguous()
        .to(device="cuda", dtype=torch.uint8)
    )
    st_gpu_bench = torch.from_numpy(equiv_states68[0]).unsqueeze(0).to("cuda", dtype=torch.float32)
    nl_bench = equiv_noises[0]["noise_latents"].float()
    ve_bench = equiv_noises[0]["vae_eps"].float()
    an_bench = equiv_noises[0]["action_noise"].float()

    fe_cosmos_ms, fe_action_ms, fe_eng_cuda_ms, fe_eng_wall_ms, fe_wrap_wall_ms = [], [], [], [], []
    with torch.inference_mode():
        for _ in range(args.bench_iters):
            e0, e1, e2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            e0.record()
            vl = extractor.forward_fast_inference(vid_u8_bench, nl_bench, vae_sample_eps=ve_bench)
            e1.record()
            _ = action_model.predict_action_fast(vl, st_gpu_bench, an_bench)
            e2.record()
            torch.cuda.synchronize()
            fe_cosmos_ms.append(e0.elapsed_time(e1))
            fe_action_ms.append(e1.elapsed_time(e2))

            ea, eb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            tw0 = time.perf_counter()
            ea.record()
            _ = engine_eager.predict_single(equiv_imgs[0], equiv_states68[0])
            eb.record()
            torch.cuda.synchronize()
            fe_eng_wall_ms.append((time.perf_counter() - tw0) * 1000.0)
            fe_eng_cuda_ms.append(ea.elapsed_time(eb))

            tw1 = time.perf_counter()
            _ = wrapper.predict_action(examples=bench_ex_wrap)
            torch.cuda.synchronize()
            fe_wrap_wall_ms.append((time.perf_counter() - tw1) * 1000.0)

    eager_vram = query_gpu_vram()
    results["fast_eager"] = {
        "prepare_seconds": prep_eager_s,
        "prepare_info": {k: str(v) if isinstance(v, torch.dtype) else v for k, v in (prep_eager_info or {}).items()}
        if isinstance(prep_eager_info, dict)
        else str(prep_eager_info),
        "state_dict_clean": sd_clean,
        "state_dict_diff": sd_pollution,
        "batch2_fallback_ok": batch2_under_fast_ok,
        "equiv_cosmos_isolated": cosmos_agg,
        "equiv_action_isolated": action_agg,
        "equiv_e2e_legacy_vs_eager_norm": leg_vs_eager_norm_agg,
        "equiv_e2e_legacy_vs_eager_unnorm": leg_vs_eager_unnorm_agg,
        "latency": {
            "cosmos_fast_cuda": _summarize_latencies(fe_cosmos_ms),
            "action_fast_cuda": _summarize_latencies(fe_action_ms),
            "engine_predict_single_cuda": _summarize_latencies(fe_eng_cuda_ms),
            "engine_predict_single_wall": _summarize_latencies(fe_eng_wall_ms),
            "wrapper_wall": _summarize_latencies(fe_wrap_wall_ms),
        },
        "vram": eager_vram,
    }
    print(
        json.dumps(
            {
                k: v
                for k, v in results["fast_eager"].items()
                if not k.startswith("equiv_")
            }
            | {
                k: {kk: vv for kk, vv in results["fast_eager"][k].items() if kk != "per_frame"}
                for k in (
                    "equiv_cosmos_isolated",
                    "equiv_action_isolated",
                    "equiv_e2e_legacy_vs_eager_norm",
                    "equiv_e2e_legacy_vs_eager_unnorm",
                )
            },
            indent=2,
            default=str,
        )
    )

    # -----------------------------------------------------------------------
    # 5. Fast Path + Native CUDA Graph (c): Cold Warmup, Equiv, Stochasticity, Bench
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[5/7] FAST PATH + CUDA GRAPH (c): WARMUP, EQUIV, NOISE REFRESH, ACCURACY, BENCH")
    print("=" * 80)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()

    t_cg0 = time.perf_counter()
    prep_cg_info = vla.enable_fast_inference(use_cuda_graph=True)
    # Include 2 warmup calls like server startup
    for _ in range(2):
        _ = wrapper.predict_action(examples=bench_ex_wrap)
    torch.cuda.synchronize()
    cold_warmup_s = time.perf_counter() - t_cg0

    engine_cg = _get_fast_engine(vla)
    graph_topology = (
        getattr(engine_cg, "graph_mode", None)
        or getattr(engine_cg, "graph_topology", None)
        or getattr(engine_cg, "_graph_mode", None)
        or f"use_cuda_graph={getattr(engine_cg, 'use_cuda_graph', 'unknown')}"
    )

    # Equivalence: (b) Fast Eager vs (c) Fast CUDA Graph, and (a) Legacy vs (c) Fast CUDA Graph
    e2e_eager_vs_cg_norm: list[dict[str, Any]] = []
    e2e_leg_vs_cg_norm: list[dict[str, Any]] = []
    e2e_leg_vs_cg_unnorm: list[dict[str, Any]] = []
    for i in range(len(equiv_indices)):
        noises = equiv_noises[i]
        cg_norm = _call_engine_predict_single(
            engine_cg,
            equiv_imgs[i],
            equiv_states68[i],
            noise_latents=noises["noise_latents"].float(),
            vae_eps=noises["vae_eps"].float(),
            action_noise=noises["action_noise"].float(),
        )
        cg_unnorm = unnormalize_g1_dex3_head_actions(cg_norm, wrapper.action_stats).astype(np.float32)
        e2e_eager_vs_cg_norm.append(compute_diff_metrics(eager_norm_actions[i], cg_norm))
        e2e_leg_vs_cg_norm.append(compute_diff_metrics(legacy_norm_actions[i], cg_norm))
        e2e_leg_vs_cg_unnorm.append(compute_diff_metrics(legacy_unnorm_actions[i], cg_unnorm))

    # Also test full fp32 random noise parity (b) vs (c) AND DiT4DiT.predict_action dispatch
    fp32_gen = torch.Generator(device="cuda").manual_seed(999)
    fp32_nl = torch.randn((1, 16, 3, 28, 28), generator=fp32_gen, device="cuda", dtype=torch.float32)
    fp32_ve = torch.randn((1, 16, 1, 28, 28), generator=fp32_gen, device="cuda", dtype=torch.float32)
    fp32_an = torch.randn((1, horizon, 38), generator=fp32_gen, device="cuda", dtype=torch.float32)
    cg_fp32_out = engine_cg.predict_single(
        equiv_imgs[0],
        equiv_states68[0],
        noise_latents=fp32_nl,
        vae_eps=fp32_ve,
        action_noise=fp32_an,
        use_cuda_graph=True,
    )
    eager_fp32_out = engine_cg.predict_single(
        equiv_imgs[0],
        equiv_states68[0],
        noise_latents=fp32_nl,
        vae_eps=fp32_ve,
        action_noise=fp32_an,
        use_cuda_graph=False,
    )
    vla_dispatch_out = np.asarray(
        vla.predict_action(
            examples=[{"image": [equiv_imgs[0]], "state": equiv_states68[0], "lang": instruction}],
            noise_latents=fp32_nl,
            vae_eps=fp32_ve,
            action_noise=fp32_an,
        )["normalized_actions"],
        dtype=np.float32,
    )
    eager_vs_cg_fp32_diff = compute_diff_metrics(eager_fp32_out, cg_fp32_out)
    vla_dispatch_vs_cg_diff = compute_diff_metrics(cg_fp32_out, vla_dispatch_out)
    if vla_dispatch_vs_cg_diff["max_abs_diff"] >= 1e-6:
        hard_failures.append(
            f"DiT4DiT.predict_action fast dispatch mismatch vs engine: {vla_dispatch_vs_cg_diff}"
        )

    eager_vs_cg_agg = _agg_diffs(e2e_eager_vs_cg_norm)
    leg_vs_cg_norm_agg = _agg_diffs(e2e_leg_vs_cg_norm)
    leg_vs_cg_unnorm_agg = _agg_diffs(e2e_leg_vs_cg_unnorm)

    # Stochasticity / noise-refresh & input-refresh tests under CUDA Graph!
    unseeded_samples = [
        np.asarray(
            wrapper.predict_action(examples=bench_ex_wrap)["normalized_actions"], dtype=np.float32
        )
        for _ in range(5)
    ]
    pair_diffs = [
        float(np.max(np.abs(unseeded_samples[i] - unseeded_samples[j])))
        for i in range(len(unseeded_samples))
        for j in range(i + 1, len(unseeded_samples))
    ]
    min_unseeded_pair_diff = float(min(pair_diffs))

    # Deterministic seed check + different-frame check under CUDA Graph
    seed_a1 = _call_engine_predict_single(engine_cg, equiv_imgs[0], equiv_states68[0], seed=1234)
    seed_a2 = _call_engine_predict_single(engine_cg, equiv_imgs[0], equiv_states68[0], seed=1234)
    seed_b = _call_engine_predict_single(engine_cg, equiv_imgs[0], equiv_states68[0], seed=5678)
    diff_frame_a = _call_engine_predict_single(engine_cg, equiv_imgs[0], equiv_states68[0], seed=1234)
    diff_frame_b = _call_engine_predict_single(engine_cg, equiv_imgs[-1], equiv_states68[-1], seed=1234)

    stochasticity_check = {
        "unseeded_5calls_min_pair_max_abs_diff": min_unseeded_pair_diff,
        "unseeded_5calls_mean_pair_max_abs_diff": float(np.mean(pair_diffs)),
        "noise_refreshed_each_replay": bool(min_unseeded_pair_diff > 1e-4),
        "same_seed_reproducible_max_abs_diff": float(np.max(np.abs(seed_a1 - seed_a2))),
        "diff_seed_max_abs_diff": float(np.max(np.abs(seed_a1 - seed_b))),
        "diff_frame_same_seed_max_abs_diff": float(np.max(np.abs(diff_frame_a - diff_frame_b))),
        "inputs_refreshed_each_replay": bool(float(np.max(np.abs(diff_frame_a - diff_frame_b))) > 1e-3),
    }

    # 20-chunk accuracy on task_gray_001 (paired noise + default random via wrapper)
    cg_paired_step0, cg_paired_chunk50 = [], []
    cg_rand_step0, cg_rand_chunk50 = [], []
    for i in range(len(eval_starts)):
        noises = eval_noises[i]
        pred_p_norm = _call_engine_predict_single(
            engine_cg,
            eval_imgs[i],
            eval_states68[i],
            noise_latents=noises["noise_latents"].float(),
            vae_eps=noises["vae_eps"].float(),
            action_noise=noises["action_noise"].float(),
        )[0]
        pred_p = unnormalize_g1_dex3_head_actions(pred_p_norm, wrapper.action_stats)
        gt = eval_gt_chunks[i]
        cg_paired_step0.append(np.abs(pred_p[0] - gt[0]))
        cg_paired_chunk50.append(np.mean(np.abs(pred_p - gt), axis=0))

        out_r = wrapper.predict_action(
            examples=[{"image": eval_imgs[i], "state": eval_states34[i], "lang": instruction}]
        )
        pred_r = out_r["unnormalized_actions"][0]
        cg_rand_step0.append(np.abs(pred_r[0] - gt[0]))
        cg_rand_chunk50.append(np.mean(np.abs(pred_r - gt), axis=0))

    cg_acc = {
        "paired_overall_step0_mae": float(np.mean(cg_paired_step0)),
        "paired_overall_chunk50_mae": float(np.mean(cg_paired_chunk50)),
        "random_overall_step0_mae": float(np.mean(cg_rand_step0)),
        "random_overall_chunk50_mae": float(np.mean(cg_rand_chunk50)),
        "paired_delta_step0_mae": float(
            np.mean(cg_paired_step0) - legacy_acc["paired_overall_step0_mae"]
        ),
        "paired_delta_chunk50_mae": float(
            np.mean(cg_paired_chunk50) - legacy_acc["paired_overall_chunk50_mae"]
        ),
        "random_delta_chunk50_mae": float(
            np.mean(cg_rand_chunk50) - legacy_acc["random_overall_chunk50_mae"]
        ),
    }

    # Latency + VRAM Benchmark for Fast + CUDA Graph
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(args.bench_warmup):
        _ = wrapper.predict_action(examples=bench_ex_wrap)
    torch.cuda.synchronize()

    cg_eng_cuda_ms, cg_eng_wall_ms, cg_wrap_wall_ms = [], [], []
    for _ in range(args.bench_iters):
        ea, eb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        tw0 = time.perf_counter()
        ea.record()
        _ = engine_cg.predict_single(equiv_imgs[0], equiv_states68[0])
        eb.record()
        torch.cuda.synchronize()
        cg_eng_wall_ms.append((time.perf_counter() - tw0) * 1000.0)
        cg_eng_cuda_ms.append(ea.elapsed_time(eb))

        tw1 = time.perf_counter()
        _ = wrapper.predict_action(examples=bench_ex_wrap)
        torch.cuda.synchronize()
        cg_wrap_wall_ms.append((time.perf_counter() - tw1) * 1000.0)

    cg_vram = query_gpu_vram()
    results["fast_cuda_graph"] = {
        "cold_warmup_seconds": cold_warmup_s,
        "graph_topology": str(graph_topology),
        "prepare_info": {k: str(v) if isinstance(v, torch.dtype) else v for k, v in (prep_cg_info or {}).items()}
        if isinstance(prep_cg_info, dict)
        else str(prep_cg_info),
        "equiv_eager_vs_cudagraph_norm": eager_vs_cg_agg,
        "equiv_eager_vs_cudagraph_fp32_noise": eager_vs_cg_fp32_diff,
        "equiv_legacy_vs_cudagraph_norm": leg_vs_cg_norm_agg,
        "equiv_legacy_vs_cudagraph_unnorm": leg_vs_cg_unnorm_agg,
        "stochasticity_and_refresh": stochasticity_check,
        "accuracy_20chunks": cg_acc,
        "latency": {
            "engine_predict_single_cuda": _summarize_latencies(cg_eng_cuda_ms),
            "engine_predict_single_wall": _summarize_latencies(cg_eng_wall_ms),
            "wrapper_wall": _summarize_latencies(cg_wrap_wall_ms),
        },
        "vram": cg_vram,
    }
    print(
        json.dumps(
            {
                "cold_warmup_seconds": cold_warmup_s,
                "graph_topology": str(graph_topology),
                "equiv_eager_vs_cudagraph_norm": {
                    k: v for k, v in eager_vs_cg_agg.items() if k != "per_frame"
                },
                "equiv_eager_vs_cudagraph_fp32_noise": eager_vs_cg_fp32_diff,
                "equiv_legacy_vs_cudagraph_norm": {
                    k: v for k, v in leg_vs_cg_norm_agg.items() if k != "per_frame"
                },
                "stochasticity_and_refresh": stochasticity_check,
                "accuracy_20chunks": cg_acc,
                "latency": results["fast_cuda_graph"]["latency"],
                "vram": cg_vram,
            },
            indent=2,
            default=str,
        )
    )

    # -----------------------------------------------------------------------
    # 6. Pass/Fail Assertions
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[6/7] ASSERTION SUMMARY")
    print("=" * 80)
    checks = [
        ("static_audit", static_res["passed"], str(static_res["issues"])),
        ("state_dict_clean_post_prepare", sd_clean, str(sd_pollution)),
        ("training_forward_non_regression", train_fwd_ok, str(train_fwd_info)),
        ("legacy_batch2_ok", batch2_ok, "legacy B=2 predict_action"),
        ("fast_batch2_fallback_ok", batch2_under_fast_ok, "B=2 fallback with fast mode enabled"),
        (
            "cosmos_equiv_cos_sim",
            cosmos_agg["all_finite"] and cosmos_agg["min_cos_sim"] > 0.9999,
            f"max_abs={cosmos_agg['worst_max_abs_diff']:.6f}, cos={cosmos_agg['min_cos_sim']:.7f}",
        ),
        (
            "action_equiv_cos_sim",
            action_agg["all_finite"] and action_agg["min_cos_sim"] > 0.99995,
            f"max_abs={action_agg['worst_max_abs_diff']:.6f}, cos={action_agg['min_cos_sim']:.7f}",
        ),
        (
            "e2e_legacy_vs_eager_equiv",
            leg_vs_eager_norm_agg["all_finite"]
            and leg_vs_eager_norm_agg["min_cos_sim"] > 0.9999
            and leg_vs_eager_norm_agg["worst_max_abs_diff"] < 0.05,
            f"max_abs={leg_vs_eager_norm_agg['worst_max_abs_diff']:.6f}, "
            f"mean_abs={leg_vs_eager_norm_agg['mean_abs_diff']:.6f}, "
            f"cos={leg_vs_eager_norm_agg['min_cos_sim']:.7f}",
        ),
        (
            "e2e_eager_vs_cudagraph_strict",
            eager_vs_cg_agg["all_finite"]
            and eager_vs_cg_agg["worst_max_abs_diff"] < 1e-5
            and eager_vs_cg_fp32_diff["max_abs_diff"] < 1e-5,
            f"bf16_grid_max_abs={eager_vs_cg_agg['worst_max_abs_diff']:.3e}, "
            f"fp32_noise_max_abs={eager_vs_cg_fp32_diff['max_abs_diff']:.3e}",
        ),
        (
            "cudagraph_noise_refreshed",
            stochasticity_check["noise_refreshed_each_replay"],
            f"min_pair_diff={min_unseeded_pair_diff:.5f}",
        ),
        (
            "cudagraph_inputs_refreshed",
            stochasticity_check["inputs_refreshed_each_replay"],
            f"diff_frame_max_abs={stochasticity_check['diff_frame_same_seed_max_abs_diff']:.5f}",
        ),
        (
            "cudagraph_seeded_reproducible",
            stochasticity_check["same_seed_reproducible_max_abs_diff"] < 1e-6,
            f"same_seed_diff={stochasticity_check['same_seed_reproducible_max_abs_diff']:.3e}",
        ),
        (
            "accuracy_20chunks_no_degradation",
            abs(cg_acc["paired_delta_chunk50_mae"]) < 0.003
            and cg_acc["paired_overall_chunk50_mae"] < 0.045,
            f"legacy_chunk50={legacy_acc['paired_overall_chunk50_mae']:.5f}, "
            f"cg_chunk50={cg_acc['paired_overall_chunk50_mae']:.5f}, "
            f"delta={cg_acc['paired_delta_chunk50_mae']:+.6f}",
        ),
        (
            "cold_warmup_under_3s",
            cold_warmup_s < 3.0,
            f"cold_warmup={cold_warmup_s:.3f} s",
        ),
        (
            "vram_under_7_5_gib",
            cg_vram["torch_peak_allocated_gib"] <= 7.0
            and (
                cg_vram["nvidia_smi_proc_gib"] is None
                or cg_vram["nvidia_smi_proc_gib"] <= 7.5
            ),
            f"torch_peak_alloc={cg_vram['torch_peak_allocated_gib']:.3f} GiB, "
            f"torch_peak_res={cg_vram['torch_peak_reserved_gib']:.3f} GiB, "
            f"nvidia_smi_proc={cg_vram['nvidia_smi_proc_gib']}",
        ),
    ]

    all_passed = True
    check_records = []
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
            hard_failures.append(f"{name}: {detail}")
        print(f"  [{status}] {name:35s} | {detail}")
        check_records.append({"name": name, "passed": bool(ok), "detail": detail})

    # Compact comparison table
    leg_p50 = results["legacy_baseline"]["latency"]["e2e_wrapper_wall"]["p50_ms"]
    fe_p50 = results["fast_eager"]["latency"]["wrapper_wall"]["p50_ms"]
    cg_p50 = results["fast_cuda_graph"]["latency"]["wrapper_wall"]["p50_ms"]
    print("\n" + "=" * 80)
    print("[7/7] PERFORMANCE COMPARISON SUMMARY")
    print("=" * 80)
    print(f"  GPU:               {cg_vram['device_name']}")
    print(
        f"  Legacy Baseline:   p50={leg_p50:6.2f} ms | "
        f"p95={results['legacy_baseline']['latency']['e2e_wrapper_wall']['p95_ms']:6.2f} ms | "
        f"peak_alloc={legacy_vram['torch_peak_allocated_gib']:.2f} GiB | "
        f"smi={legacy_vram['nvidia_smi_proc_gib']}"
    )
    print(
        f"  Fast Eager:        p50={fe_p50:6.2f} ms | "
        f"p95={results['fast_eager']['latency']['wrapper_wall']['p95_ms']:6.2f} ms | "
        f"speedup={leg_p50 / fe_p50:.2f}x | "
        f"peak_alloc={eager_vram['torch_peak_allocated_gib']:.2f} GiB"
    )
    print(
        f"  Fast + CUDA Graph: p50={cg_p50:6.2f} ms | "
        f"p95={results['fast_cuda_graph']['latency']['wrapper_wall']['p95_ms']:6.2f} ms | "
        f"speedup={leg_p50 / cg_p50:.2f}x | "
        f"peak_alloc={cg_vram['torch_peak_allocated_gib']:.2f} GiB | "
        f"smi={cg_vram['nvidia_smi_proc_gib']} | warmup={cold_warmup_s:.2f}s"
    )
    print(f"  Overall Verdict:   {'ALL CHECKS PASSED' if all_passed else 'FAILED'}")

    results["checks"] = check_records
    results["all_passed"] = all_passed
    results["hard_failures"] = hard_failures

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print(f"  Saved report JSON -> {args.save_json}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
