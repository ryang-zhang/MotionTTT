"""Zero-compile end-to-end fast inference engine for MotionWAM (DiT4DiT).

Combines:
  - Cosmos2.5 + WanVAE fast path (`extractor.prepare_fast_inference` / `forward_fast_inference`)
  - ActionDiT FP32 KV-cached fast path (`action_model.prepare_fast_inference` / `predict_action_fast`)
  - Static pinned CPU staging buffers + uint8 H2D transfer (150 KB/frame, zero CPU float32 image prep)
  - Native `torch.cuda.CUDAGraph` capture & replay (zero `torch.compile`, < 1-2 s warmup)

Designed to run identically on RTX 5080 (16 GB, sm_120) and RTX 5090 (32 GB, sm_120)
with total GPU VRAM well under 7.0 GiB.
"""

from __future__ import annotations

import gc
import logging
import time
from typing import Any, Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


def _infer_engine_defaults(vla) -> dict[str, Any]:
    """Infer height, width, num_frames_out, conditional_frame_timestep from `vla.config`."""
    cfg = getattr(vla, "config", None)
    data_cfg = getattr(getattr(cfg, "datasets", None), "vla_data", None)
    cosmos_cfg = getattr(getattr(cfg, "framework", None), "cosmos25", None)

    image_size = getattr(data_cfg, "image_size", None) if data_cfg is not None else None
    if image_size is not None and len(image_size) >= 2:
        height, width = int(image_size[0]), int(image_size[1])
    else:
        height, width = 224, 224

    num_frames_out = 9
    if data_cfg is not None:
        video_delta = getattr(data_cfg, "video_delta_indices", None)
        if video_delta is not None:
            n_raw = len(video_delta)
            ratio = max(1, int(getattr(data_cfg, "action_video_freq_ratio", 1)))
            num_frames_out = len(range(0, n_raw, ratio))

    conditional_frame_timestep = 1e-4
    if cosmos_cfg is not None:
        cft = getattr(cosmos_cfg, "conditional_frame_timestep", None)
        if cft is not None:
            conditional_frame_timestep = float(cft)

    return {
        "height": height,
        "width": width,
        "num_frames_out": num_frames_out,
        "conditional_frame_timestep": conditional_frame_timestep,
    }


class FastMotionWAMInferenceEngine:
    """Zero-compile, pinned-memory + native CUDA Graph inference engine for B=1 DiT4DiT eval.

    Lifecycle:
        engine = FastMotionWAMInferenceEngine(vla, use_cuda_graph=True)
        info = engine.prepare()
        actions = engine.predict_single(rgb_u8_hwc, state68)  # -> np.ndarray[1, 50, 38] fp32
    """

    def __init__(
        self,
        vla,
        *,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_frames_out: Optional[int] = None,
        conditional_frame_timestep: Optional[float] = None,
        offload_vae_decoder: bool = True,
        use_cuda_graph: bool = True,
        action_dtype: torch.dtype = torch.float32,
        warmup_iters: int = 3,
    ) -> None:
        if getattr(vla, "video_fm_only", False) or getattr(vla, "action_model", None) is None:
            raise RuntimeError("FastMotionWAMInferenceEngine requires a full VLA model with `action_model`.")

        extractor = getattr(getattr(vla, "backbone_interface", None), "extractor", None)
        if extractor is None:
            raise RuntimeError("FastMotionWAMInferenceEngine requires `vla.backbone_interface.extractor`.")

        defaults = _infer_engine_defaults(vla)

        self.vla = vla
        self.cosmos = extractor
        self.action_model = vla.action_model
        self.height = int(defaults["height"] if height is None else height)
        self.width = int(defaults["width"] if width is None else width)
        self.num_frames_out = int(defaults["num_frames_out"] if num_frames_out is None else num_frames_out)
        self.conditional_frame_timestep = float(
            defaults["conditional_frame_timestep"]
            if conditional_frame_timestep is None
            else conditional_frame_timestep
        )
        self.offload_vae_decoder = bool(offload_vae_decoder)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.action_dtype = action_dtype
        self.warmup_iters = max(1, int(warmup_iters))

        self.device: torch.device = torch.device("cuda")
        self.is_ready: bool = False
        self.cuda_graph_active: bool = False
        self.graph_topology: str = "none"

        self.cosmos_info: dict[str, Any] = {}
        self.action_info: dict[str, Any] = {}
        self.prepare_ms: float = 0.0
        self.capture_ms: float = 0.0

        # Shapes populated by prepare()
        self.latent_shape: tuple[int, ...] = ()
        self.vae_eps_shape: tuple[int, ...] = ()
        self.vl_embs_shape: tuple[int, ...] = ()
        self.action_shape: tuple[int, ...] = ()
        self.cosmos_dtype: torch.dtype = torch.bfloat16
        self.vae_eps_dtype: torch.dtype = torch.float32

        self.has_state: bool = getattr(self.action_model, "state_encoder", None) is not None
        action_cfg = getattr(self.action_model, "config", None)
        self.state_dim: int = int(getattr(action_cfg, "state_dim", 0) or 0) if self.has_state else 0
        self.multi_embodiment: bool = bool(getattr(self.action_model, "multi_embodiment", False))

        # Static pinned CPU staging buffers (allocated in prepare())
        self.video_u8_pin: Optional[torch.Tensor] = None
        self._video_u8_pin_np: Optional[np.ndarray] = None
        self.state_pin: Optional[torch.Tensor] = None
        self._state_pin_np: Optional[np.ndarray] = None
        self.out_pin: Optional[torch.Tensor] = None

        # Static GPU I/O buffers (allocated in prepare(), outside inference_mode)
        self.video_u8_gpu: Optional[torch.Tensor] = None
        self.state_gpu: Optional[torch.Tensor] = None
        self.noise_latents_gpu: Optional[torch.Tensor] = None
        self.vae_eps_gpu: Optional[torch.Tensor] = None
        self.action_noise_gpu: Optional[torch.Tensor] = None
        self.embodiment_id_gpu: Optional[torch.Tensor] = None
        self.out_gpu: Optional[torch.Tensor] = None
        self._vl_embs_gpu: Optional[torch.Tensor] = None
        self._cond_latents_gpu: Optional[torch.Tensor] = None

        # Captured CUDA Graph handles
        self._full_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cosmos_graph: Optional[torch.cuda.CUDAGraph] = None
        self._action_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cosmos_action_graph: Optional[torch.cuda.CUDAGraph] = None

    def release(self) -> None:
        """Release captured CUDA Graphs and static GPU/pinned staging buffers."""
        self._full_graph = None
        self._cosmos_graph = None
        self._action_graph = None
        self._cosmos_action_graph = None
        self.video_u8_pin = None
        self._video_u8_pin_np = None
        self.state_pin = None
        self._state_pin_np = None
        self.out_pin = None
        self.video_u8_gpu = None
        self.state_gpu = None
        self.noise_latents_gpu = None
        self.vae_eps_gpu = None
        self.action_noise_gpu = None
        self.embodiment_id_gpu = None
        self.out_gpu = None
        self._vl_embs_gpu = None
        self._cond_latents_gpu = None
        self.is_ready = False
        self.cuda_graph_active = False
        self.graph_topology = "none"

    def _resolve_cuda_device(self) -> torch.device:
        for obj in (self.cosmos, self.action_model, self.vla):
            dev = getattr(obj, "device", None)
            if isinstance(dev, torch.device) and dev.type == "cuda":
                return dev
        try:
            dev = next(self.action_model.parameters()).device
            if dev.type == "cuda":
                return dev
        except StopIteration:
            pass
        raise RuntimeError(
            "FastMotionWAMInferenceEngine requires the model to be moved to CUDA before prepare()."
        )

    def prepare(self) -> dict[str, Any]:
        """Prepare backbone & action fast caches, allocate static buffers, and capture CUDA Graph."""
        t_start = time.perf_counter()
        self.release()

        if not torch.cuda.is_available():
            raise RuntimeError("FastMotionWAMInferenceEngine requires a CUDA-capable GPU.")

        self.device = self._resolve_cuda_device()
        self.vla.eval()

        # 1. Prepare Cosmos2.5 + WanVAE fast path (prompt KV cache, static AdaLN, fused QKV, VAE decoder offload)
        if not hasattr(self.cosmos, "prepare_fast_inference") or not hasattr(self.cosmos, "forward_fast_inference"):
            raise RuntimeError(
                "Cosmos extractor does not implement `prepare_fast_inference` / `forward_fast_inference`."
            )
        self.cosmos_info = dict(
            self.cosmos.prepare_fast_inference(
                height=self.height,
                width=self.width,
                num_frames_out=self.num_frames_out,
                conditional_frame_timestep=self.conditional_frame_timestep,
                offload_vae_decoder=self.offload_vae_decoder,
            )
        )

        # 2. Prepare ActionDiT fast path (permanent FP32 cast, static 4-step tables, fused self-attn QKV)
        if not hasattr(self.action_model, "prepare_fast_inference") or not hasattr(
            self.action_model, "predict_action_fast"
        ):
            raise RuntimeError(
                "Action model does not implement `prepare_fast_inference` / `predict_action_fast`."
            )
        self.action_info = dict(self.action_model.prepare_fast_inference(dtype=self.action_dtype))

        # Reclaim memory freed by VAE decoder offload / temporary prompt transfer before static alloc & graph capture
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Record shapes and dtypes
        self.latent_shape = tuple(int(x) for x in self.cosmos_info["latent_shape"])
        self.vae_eps_shape = tuple(int(x) for x in self.cosmos_info["vae_eps_shape"])
        self.vl_embs_shape = tuple(int(x) for x in self.cosmos_info["vl_embs_shape"])
        self.cosmos_dtype = self.cosmos_info.get("dtype", torch.bfloat16)

        vae_obj = getattr(self.cosmos, "vae", None)
        default_vae_dtype = getattr(vae_obj, "dtype", torch.float32) if vae_obj is not None else torch.float32
        self.vae_eps_dtype = self.cosmos_info.get("vae_dtype", default_vae_dtype)

        action_horizon = int(self.action_info["action_horizon"])
        action_dim = int(self.action_info["action_dim"])
        self.action_dtype = self.action_info.get("dtype", self.action_dtype)
        self.action_shape = (1, action_horizon, action_dim)

        # 4. Allocate static pinned CPU staging buffers and static GPU I/O buffers.
        #    Allocated OUTSIDE torch.inference_mode() so in-place .copy_()/.normal_() work in any mode.
        with torch.no_grad():
            self.video_u8_pin = torch.empty(
                (1, 3, 1, self.height, self.width), dtype=torch.uint8, pin_memory=True
            )
            self._video_u8_pin_np = self.video_u8_pin.numpy()[0, :, 0, :, :]  # view (3, H, W) uint8
            self.video_u8_gpu = torch.zeros(
                (1, 3, 1, self.height, self.width), dtype=torch.uint8, device=self.device
            )

            if self.has_state and self.state_dim > 0:
                self.state_pin = torch.empty(
                    (1, 1, self.state_dim), dtype=torch.float32, pin_memory=True
                )
                self._state_pin_np = self.state_pin.numpy()  # view (1, 1, state_dim)
                self.state_gpu = torch.zeros(
                    (1, 1, self.state_dim), dtype=self.action_dtype, device=self.device
                )
            else:
                self.state_pin = None
                self._state_pin_np = None
                self.state_gpu = None

            self.noise_latents_gpu = torch.randn(
                self.latent_shape, dtype=self.cosmos_dtype, device=self.device
            )
            self.vae_eps_gpu = torch.randn(
                self.vae_eps_shape, dtype=self.vae_eps_dtype, device=self.device
            )
            self.action_noise_gpu = torch.randn(
                self.action_shape, dtype=self.action_dtype, device=self.device
            )

            if self.multi_embodiment:
                self.embodiment_id_gpu = torch.zeros((1,), dtype=torch.long, device=self.device)
            else:
                self.embodiment_id_gpu = None

            self.out_gpu = torch.empty(self.action_shape, dtype=self.action_dtype, device=self.device)
            self.out_pin = torch.empty(self.action_shape, dtype=torch.float32, pin_memory=True)

        # 5. Warmup & optionally capture native CUDA Graph
        t_cap = time.perf_counter()
        if self.use_cuda_graph:
            self._warmup_and_capture_cuda_graph()
        else:
            self.cuda_graph_active = False
            self.graph_topology = "eager"
        self.capture_ms = (time.perf_counter() - t_cap) * 1000.0
        self.prepare_ms = (time.perf_counter() - t_start) * 1000.0
        self.is_ready = True

        alloc_mib = torch.cuda.memory_allocated(self.device) / (1024**2)
        reserved_mib = torch.cuda.memory_reserved(self.device) / (1024**2)
        peak_mib = torch.cuda.max_memory_allocated(self.device) / (1024**2)

        logger.info(
            "[FastMotionWAMInferenceEngine] Prepared in %.1f ms (capture=%.1f ms, topology=%s, "
            "cuda_graph=%s, input=(1,3,1,%d,%d) uint8, output=%s %s, VRAM alloc=%.0f MiB / peak=%.0f MiB)",
            self.prepare_ms,
            self.capture_ms,
            self.graph_topology,
            self.cuda_graph_active,
            self.height,
            self.width,
            self.action_shape,
            self.action_dtype,
            alloc_mib,
            peak_mib,
        )

        return {
            "ready": self.is_ready,
            "cuda_graph_requested": self.use_cuda_graph,
            "cuda_graph_active": self.cuda_graph_active,
            "graph_topology": self.graph_topology,
            "prepare_ms": float(self.prepare_ms),
            "capture_ms": float(self.capture_ms),
            "height": self.height,
            "width": self.width,
            "num_frames_out": self.num_frames_out,
            "latent_shape": self.latent_shape,
            "vae_eps_shape": self.vae_eps_shape,
            "vl_embs_shape": self.vl_embs_shape,
            "action_shape": self.action_shape,
            "cosmos_dtype": self.cosmos_dtype,
            "action_dtype": self.action_dtype,
            "vram_allocated_mib": float(alloc_mib),
            "vram_reserved_mib": float(reserved_mib),
            "vram_peak_mib": float(peak_mib),
            "cosmos_info": self.cosmos_info,
            "action_info": self.action_info,
        }

    def _eager_step_into_out(self) -> None:
        vl_embs = self.cosmos.forward_fast_inference(
            self.video_u8_gpu,
            self.noise_latents_gpu,
            self.vae_eps_gpu,
        )
        pred = self.action_model.predict_action_fast(
            vl_embs,
            self.state_gpu,
            self.action_noise_gpu,
            embodiment_id=self.embodiment_id_gpu,
        )
        self.out_gpu.copy_(pred)

    def _has_cosmos_split_vae(self) -> bool:
        return hasattr(self.cosmos, "encode_cond_fast_inference") and hasattr(
            self.cosmos, "forward_transformer_fast_inference"
        )

    def _warmup_and_capture_cuda_graph(self) -> None:
        """Warm up on a side stream (3 iters), then capture single full CUDA Graph with graceful fallbacks."""
        device = self.device
        torch.cuda.synchronize(device)

        capture_stream = torch.cuda.Stream(device=device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))

        # Standard PyTorch best practice: 3 warmup passes on the side stream so cuDNN
        # algorithm selection, workspaces, and allocator pools stabilize prior to capture.
        with torch.cuda.stream(capture_stream):
            with torch.inference_mode():
                for _ in range(self.warmup_iters):
                    self._eager_step_into_out()
        torch.cuda.current_stream(device).wait_stream(capture_stream)
        torch.cuda.synchronize(device)

        # Topology 1 (Preferred): Single end-to-end CUDA Graph [VAE + Cosmos + ActionDiT]
        prev_stream = torch.cuda.current_stream(device)
        try:
            g_full = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_full, stream=capture_stream):
                with torch.inference_mode():
                    self._eager_step_into_out()
            torch.cuda.synchronize(device)
            self._full_graph = g_full
            self.cuda_graph_active = True
            self.graph_topology = "single_full"
            logger.info(
                "[FastMotionWAMInferenceEngine] CUDA Graph captured (topology=single_full: [VAE + Cosmos + ActionDiT])."
            )
            return
        except Exception as exc:
            torch.cuda.set_stream(prev_stream)
            logger.warning(
                "[FastMotionWAMInferenceEngine] Full [VAE + Cosmos + ActionDiT] CUDA Graph capture failed "
                "(%s: %s); attempting split fallback topology.",
                type(exc).__name__,
                exc,
            )
            self._full_graph = None
            torch.cuda.synchronize(device)

        # Topology 2: If Cosmos exposes explicit VAE/Transformer split, run VAE eagerly + capture [Cosmos + ActionDiT]
        if self._has_cosmos_split_vae():
            try:
                with torch.no_grad():
                    sample_cond = self.cosmos.encode_cond_fast_inference(
                        self.video_u8_gpu, self.vae_eps_gpu
                    )
                    self._cond_latents_gpu = sample_cond.detach().clone()

                with torch.cuda.stream(capture_stream):
                    with torch.inference_mode():
                        for _ in range(self.warmup_iters):
                            vl = self.cosmos.forward_transformer_fast_inference(
                                self._cond_latents_gpu, self.noise_latents_gpu
                            )
                            pred = self.action_model.predict_action_fast(
                                vl,
                                self.state_gpu,
                                self.action_noise_gpu,
                                embodiment_id=self.embodiment_id_gpu,
                            )
                            self.out_gpu.copy_(pred)
                torch.cuda.current_stream(device).wait_stream(capture_stream)
                torch.cuda.synchronize(device)

                g_ca = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_ca, stream=capture_stream):
                    with torch.inference_mode():
                        vl = self.cosmos.forward_transformer_fast_inference(
                            self._cond_latents_gpu, self.noise_latents_gpu
                        )
                        pred = self.action_model.predict_action_fast(
                            vl,
                            self.state_gpu,
                            self.action_noise_gpu,
                            embodiment_id=self.embodiment_id_gpu,
                        )
                        self.out_gpu.copy_(pred)
                torch.cuda.synchronize(device)
                self._cosmos_action_graph = g_ca
                self.cuda_graph_active = True
                self.graph_topology = "split_vae_eager_cosmos_action_graph"
                logger.info(
                    "[FastMotionWAMInferenceEngine] CUDA Graph captured "
                    "(topology=split_vae_eager_cosmos_action_graph: eager VAE + [Cosmos + ActionDiT] graph)."
                )
                return
            except Exception as exc:
                torch.cuda.set_stream(prev_stream)
                logger.warning(
                    "[FastMotionWAMInferenceEngine] Split [VAE eager + Cosmos/Action graph] capture failed (%s: %s).",
                    type(exc).__name__,
                    exc,
                )
                self._cosmos_action_graph = None
                self._cond_latents_gpu = None
                torch.cuda.synchronize(device)

        # Topology 3: Two separate graphs ([VAE+Cosmos] + [ActionDiT]) or ActionDiT-only graph
        with torch.no_grad():
            self._vl_embs_gpu = torch.empty(
                self.vl_embs_shape, dtype=self.cosmos_dtype, device=device
            )

        g_cosmos: Optional[torch.cuda.CUDAGraph] = None
        try:
            with torch.cuda.stream(capture_stream):
                with torch.inference_mode():
                    vl = self.cosmos.forward_fast_inference(
                        self.video_u8_gpu, self.noise_latents_gpu, self.vae_eps_gpu
                    )
                    self._vl_embs_gpu.copy_(vl)
            torch.cuda.current_stream(device).wait_stream(capture_stream)
            torch.cuda.synchronize(device)

            g_c = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_c, stream=capture_stream):
                with torch.inference_mode():
                    vl = self.cosmos.forward_fast_inference(
                        self.video_u8_gpu, self.noise_latents_gpu, self.vae_eps_gpu
                    )
                    self._vl_embs_gpu.copy_(vl)
            torch.cuda.synchronize(device)
            g_cosmos = g_c
        except Exception as exc:
            torch.cuda.set_stream(prev_stream)
            logger.warning(
                "[FastMotionWAMInferenceEngine] Cosmos subgraph capture failed (%s: %s); "
                "will run Cosmos eagerly and capture ActionDiT graph.",
                type(exc).__name__,
                exc,
            )
            g_cosmos = None
            torch.cuda.synchronize(device)

        try:
            with torch.cuda.stream(capture_stream):
                with torch.inference_mode():
                    if g_cosmos is None:
                        vl = self.cosmos.forward_fast_inference(
                            self.video_u8_gpu, self.noise_latents_gpu, self.vae_eps_gpu
                        )
                        self._vl_embs_gpu.copy_(vl)
                    for _ in range(self.warmup_iters):
                        pred = self.action_model.predict_action_fast(
                            self._vl_embs_gpu,
                            self.state_gpu,
                            self.action_noise_gpu,
                            embodiment_id=self.embodiment_id_gpu,
                        )
                        self.out_gpu.copy_(pred)
            torch.cuda.current_stream(device).wait_stream(capture_stream)
            torch.cuda.synchronize(device)

            g_a = torch.cuda.CUDAGraph()
            pool = g_cosmos.pool() if g_cosmos is not None else None
            with torch.cuda.graph(g_a, pool=pool, stream=capture_stream):
                with torch.inference_mode():
                    pred = self.action_model.predict_action_fast(
                        self._vl_embs_gpu,
                        self.state_gpu,
                        self.action_noise_gpu,
                        embodiment_id=self.embodiment_id_gpu,
                    )
                    self.out_gpu.copy_(pred)
            torch.cuda.synchronize(device)

            self._cosmos_graph = g_cosmos
            self._action_graph = g_a
            self.cuda_graph_active = True
            if g_cosmos is not None:
                self.graph_topology = "two_graphs"
                logger.info(
                    "[FastMotionWAMInferenceEngine] CUDA Graph captured (topology=two_graphs: [VAE+Cosmos] + [ActionDiT])."
                )
            else:
                self.graph_topology = "cosmos_eager_action_graph"
                logger.info(
                    "[FastMotionWAMInferenceEngine] CUDA Graph captured "
                    "(topology=cosmos_eager_action_graph: eager [VAE+Cosmos] + [ActionDiT] graph)."
                )
            return
        except Exception as exc:
            torch.cuda.set_stream(prev_stream)
            logger.warning(
                "[FastMotionWAMInferenceEngine] ActionDiT graph capture failed (%s: %s); "
                "falling back to eager fast inference.",
                type(exc).__name__,
                exc,
            )
            self._cosmos_graph = None
            self._action_graph = None
            self._vl_embs_gpu = None
            self.cuda_graph_active = False
            self.graph_topology = "eager"
            torch.cuda.synchronize(device)

    def _stage_image_u8(self, image_rgb_u8: Any) -> None:
        """Stage (H, W, 3) uint8 RGB image directly into pinned (1, 3, 1, H, W) buffer and H2D copy."""
        if isinstance(image_rgb_u8, np.ndarray):
            arr = image_rgb_u8
            if arr.dtype != np.uint8:
                raise ValueError(
                    f"predict_single expects uint8 RGB image (H, W, 3), got dtype={arr.dtype}"
                )
        else:
            # PIL.Image.Image or array-like fallback
            arr = np.asarray(image_rgb_u8, dtype=np.uint8)

        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"predict_single expects RGB uint8 image with shape (H, W, 3), got shape={arr.shape}"
            )
        if arr.shape[0] != self.height or arr.shape[1] != self.width:
            arr = cv2.resize(arr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        # Direct HWC -> CHW copy into pinned host staging buffer (works even for read-only msgpack arrays)
        np.copyto(self._video_u8_pin_np, arr.transpose(2, 0, 1))
        self.video_u8_gpu.copy_(self.video_u8_pin, non_blocking=True)

    def _stage_state(self, state68: Optional[Any]) -> None:
        """Stage (68,), (1, 68), or (1, 1, 68) state into pinned buffer and H2D copy."""
        if not self.has_state or self.state_gpu is None:
            return
        if state68 is None:
            raise ValueError("Model expects robot state, but `state68` is None.")

        if isinstance(state68, torch.Tensor):
            st = state68.detach()
            if st.ndim == 1:
                st = st.view(1, 1, -1)
            elif st.ndim == 2:
                st = st.view(st.shape[0], 1, st.shape[1])
            if tuple(st.shape) != (1, 1, self.state_dim):
                raise ValueError(
                    f"Expected state shape ({self.state_dim},), (1, {self.state_dim}), or (1, 1, {self.state_dim}), "
                    f"got {tuple(state68.shape)}"
                )
            non_blocking = st.is_cuda or st.is_pinned()
            self.state_gpu.copy_(st, non_blocking=non_blocking)
            return

        arr = np.asarray(state68, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, 1, -1)
        elif arr.ndim == 2:
            arr = arr.reshape(arr.shape[0], 1, arr.shape[1])
        if arr.shape != (1, 1, self.state_dim):
            raise ValueError(
                f"Expected state shape ({self.state_dim},), (1, {self.state_dim}), or (1, 1, {self.state_dim}), "
                f"got {np.asarray(state68).shape}"
            )
        np.copyto(self._state_pin_np, arr)
        self.state_gpu.copy_(self.state_pin, non_blocking=True)

    def _stage_noise(
        self,
        *,
        seed: Optional[int] = None,
        noise_latents: Optional[torch.Tensor] = None,
        vae_eps: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
    ) -> None:
        """Refresh static GPU noise buffers in-place (or copy caller-supplied tensors for equivalence tests)."""
        gen: Optional[torch.Generator] = None
        if seed is not None and (noise_latents is None or vae_eps is None or action_noise is None):
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        if vae_eps is not None:
            if tuple(vae_eps.shape) != self.vae_eps_shape:
                raise ValueError(
                    f"vae_eps shape {tuple(vae_eps.shape)} != expected {self.vae_eps_shape}"
                )
            self.vae_eps_gpu.copy_(vae_eps, non_blocking=(vae_eps.is_cuda or vae_eps.is_pinned()))
        else:
            self.vae_eps_gpu.normal_(generator=gen)

        if noise_latents is not None:
            if tuple(noise_latents.shape) != self.latent_shape:
                raise ValueError(
                    f"noise_latents shape {tuple(noise_latents.shape)} != expected {self.latent_shape}"
                )
            self.noise_latents_gpu.copy_(
                noise_latents, non_blocking=(noise_latents.is_cuda or noise_latents.is_pinned())
            )
        else:
            self.noise_latents_gpu.normal_(generator=gen)

        if action_noise is not None:
            if tuple(action_noise.shape) != self.action_shape:
                raise ValueError(
                    f"action_noise shape {tuple(action_noise.shape)} != expected {self.action_shape}"
                )
            self.action_noise_gpu.copy_(
                action_noise, non_blocking=(action_noise.is_cuda or action_noise.is_pinned())
            )
        else:
            self.action_noise_gpu.normal_(generator=gen)

    def _replay_captured_graph(self) -> None:
        topo = self.graph_topology
        if topo == "single_full":
            self._full_graph.replay()
        elif topo == "split_vae_eager_cosmos_action_graph":
            cond = self.cosmos.encode_cond_fast_inference(self.video_u8_gpu, self.vae_eps_gpu)
            self._cond_latents_gpu.copy_(cond)
            self._cosmos_action_graph.replay()
        elif topo == "two_graphs":
            self._cosmos_graph.replay()
            self._action_graph.replay()
        elif topo == "cosmos_eager_action_graph":
            vl_embs = self.cosmos.forward_fast_inference(
                self.video_u8_gpu, self.noise_latents_gpu, self.vae_eps_gpu
            )
            self._vl_embs_gpu.copy_(vl_embs)
            self._action_graph.replay()
        else:
            self._eager_step_into_out()

    def predict_single(
        self,
        image_rgb_u8: np.ndarray,
        state68: Optional[np.ndarray],
        *,
        seed: Optional[int] = None,
        noise_latents: Optional[torch.Tensor] = None,
        vae_eps: Optional[torch.Tensor] = None,
        action_noise: Optional[torch.Tensor] = None,
        embodiment_id: Optional[int] = None,
        use_cuda_graph: Optional[bool] = None,
    ) -> np.ndarray:
        """Run single-item (B=1) fast inference and return normalized actions `[1, horizon, action_dim]` fp32.

        Args:
            image_rgb_u8: RGB uint8 image of shape `(H, W, 3)` (zero CPU float32 normalization).
            state68: Robot state array of shape `(68,)`, `(1, 68)`, or `(1, 1, 68)` float32 (or `None` if stateless).
            seed: Optional RNG seed for deterministic noise sampling across calls.
            noise_latents: Optional explicit Cosmos latent noise tensor `(1, 16, 3, 28, 28)` for equivalence tests.
            vae_eps: Optional explicit WanVAE posterior epsilon `(1, 16, 1, 28, 28)` for equivalence tests.
            action_noise: Optional explicit ActionDiT initial noise `(1, 50, 38)` for equivalence tests.
            embodiment_id: Optional integer embodiment index when `multi_embodiment=True`.
            use_cuda_graph: Override whether to replay the captured CUDA Graph (`None` = use engine default).

        Returns:
            Independent `np.ndarray` of shape `(1, action_horizon, action_dim)` with dtype `float32`.
        """
        if not self.is_ready:
            raise RuntimeError("FastMotionWAMInferenceEngine.prepare() must be called before predict_single().")

        run_graph = self.cuda_graph_active if use_cuda_graph is None else bool(use_cuda_graph)
        if run_graph and not self.cuda_graph_active:
            raise RuntimeError(
                f"CUDA Graph replay requested, but no CUDA Graph is active (topology={self.graph_topology!r})."
            )

        with torch.inference_mode():
            # 1. Stage inputs into pinned host memory and enqueue async H2D transfers
            self._stage_image_u8(image_rgb_u8)
            self._stage_state(state68)

            if self.multi_embodiment:
                if embodiment_id is None:
                    raise ValueError("Model is in multi_embodiment mode; `embodiment_id` must be provided.")
                self.embodiment_id_gpu.fill_(int(embodiment_id))

            # 2. Refresh random noise tensors in-place BEFORE graph replay (or copy explicit test tensors)
            self._stage_noise(
                seed=seed,
                noise_latents=noise_latents,
                vae_eps=vae_eps,
                action_noise=action_noise,
            )

            # 3. Execute captured CUDA Graph or eager fast path into `self.out_gpu`
            if run_graph:
                self._replay_captured_graph()
            else:
                self._eager_step_into_out()

            # 4. Synchronous D2H transfer of 7.6 KB action chunk into pinned host buffer
            self.out_pin.copy_(self.out_gpu, non_blocking=False)

        # Return an owned copy so callers storing chunk histories never alias `self.out_pin`
        return self.out_pin.numpy().copy()
