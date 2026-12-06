# MotionTTT-ODE Stage-4 Compute Optimization & Benchmark Report

- **Role**: Stage-4 Compute Optimizer (`optimizer`)
- **Hardware**: `gpu4` — `4x NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition` (`95.0 GiB` VRAM, `sm_120`, TF32 enabled)
- **Runtime**: `gpu4:/mnt/nvme2/ruiyangz/Yuming/.venv` (`PyTorch 2.7.0+cu128`, `CUDA 12.8`, `Triton 3.3.0`)
- **Codebase**: `gpu4:/mnt/nvme2/ruiyangz/Yuming/MotionTTT/MotionWAM` (strictly isolated; `0` files modified under `/mnt/nvme2/ruiyangz/motionwam/`, `gpu3` untouched)
- **Test Verification**:
  - `pytest -v tests/test_motionttt_ode.py` -> **47 passed, 0 failed** (`70.84s`; 41 existing + 6 new Stage-4 equivalence, cache-invalidation, and strict compiled no-fallback tests)
  - `pytest -q tests/ --ignore=tests/test_motionttt_ode.py` -> **250 passed, 0 new regressions** (same 4 pre-existing upstream YAML/path assertions documented in `eval_report.md`)

---

## 1. Executive Summary (Before vs After on Blackwell `sm_120`)

Baseline CUDA-event + `torch.profiler` profiling revealed that **both inference and training were overwhelmingly CPU / launch / sync-bound** on Blackwell 96 GB:
- **Inference (`B=1, H=50, L_vl=256`, `stride=5` FP32)**: `35.61 ms` CPU time vs only **`6.01 ms` actual GPU kernel time** (`83%` CPU launch & Python dispatch overhead across `2,673` tiny kernel launches), plus **`+22.0 ms`** of per-NFE `bf16 -> fp32` weight recasting under `bf16` parameter storage (`stride=1 RK2`).
- **Training (`B=4, K=16, H=50, grad_ckpt=True`, `bf16` autocast)**: `2,549 ms` CPU time vs only **`403.5 ms` actual GPU kernel time** (`84%` CPU overhead across `114,071` kernel launches!), dominated by `CheckpointFunction` + `CheckpointFunctionBackward` (`784 ms` self CPU from `torch.func.functional_call`), `8*(K-1)` CUDA-to-host syncs from `bool((state.step >= 0).all())` in `TTTLayer._validate_state`, and an obsolete `torch.is_inference_mode_enabled()` call in `TTTLayer.forward` that forced 8 Dynamo graph breaks and hit `recompile_limit=8` on `BasicTransformerBlock`.

### Headline End-to-End Speedups (`16-layer ActionDiT (DiT-B) + 8x TTTLayer (qk_norm+out_norm)`)

| Workload (`gpu4` RTX PRO 6000 Blackwell `sm_120`) | Baseline | **Stage-4 Optimized** | **Speedup** | Equivalence / Safety |
| :--- | :---: | :---: | :---: | :--- |
| **Infer `B=1` `FP32` `ODE stride=5 RK2` (new YAML default)** | `28.33 ms` | **`4.58 ms`** (`0.092 ms/act`) | **`6.19×`↑** (`12.18×` vs FM) | `max_diff = 2.9e-5` |
| **Infer `B=1` `BF16` `ODE stride=5 RK2` (`--use_bf16` / DS)** | `33.54 ms` | **`4.11 ms`** (`0.082 ms/act`) | **`8.16×`↑** (`13.95×` vs FM) | `max_diff = 1.5e-3` |
| **Infer `B=1` `FP32` `ODE stride=1 RK2` (100 NFEs)** | `72.68 ms` | **`9.32 ms`** (`0.186 ms/act`) | **`7.80×`↑** (`5.98×` vs FM) | `max_diff = 2.9e-5` |
| **Infer `B=1` `BF16` `ODE stride=1 RK2` (100 NFEs)** | `94.72 ms` | **`8.12 ms`** (`0.162 ms/act`) | **`11.66×`↑** (`7.06×` vs FM) | `max_diff = 1.5e-3` |
| **Infer `B=1` `BF16` Eager-Only (zero compile) `stride=1 RK2`** | `94.72 ms` | **`61.81 ms`** (`-32.9 ms`) | **`1.53×`↑** | **`0.00e+00` bit-exact** |
| **Infer `B=1` Streaming TTFA (1st action, RK2)** | `15.77 ms` | **`3.75 ms`** (`3.30 ms` bf16) | **`4.21×`↑** (`17.4×` vs FM) | `max_diff <= 1.5e-3` |
| **Infer `B=1` Streaming Steady-State RK2 Step** | `1.20 ms` (`1.58` bf16) | **`0.292 ms`** (`0.420` bf16) | **`4.11×`↑** | `max_diff <= 1.5e-3` |
| **Train `B=4, K=16, gc=True, drop=0.2` (Stage-2 shape)** | `1455.6 ms` (`8.57 GiB`) | **`484.3 ms`** (`8.14 GiB`) | **`3.01×`↑** (`-0.43 GiB`) | `1/1` ZeRO-2 hooks, `max_gdiff < 2e-3` |
| **Train `B=8, K=16, gc=True, drop=0.2`** | `1468.4 ms` (`15.28 GiB`) | **`490.1 ms`** (`12.91 GiB`) | **`3.00×`↑** (`-2.37 GiB`) | `1/1` ZeRO-2 hooks |
| **Train `B=8, K=64, gc=True, drop=0.2` (Stage-1B YAML)** | `5784.7 ms` (`42.74 GiB`) | **`1740.3 ms`** (`40.72 GiB`) | **`3.32×`↑** (`-2.02 GiB`) | `1/1` ZeRO-2 hooks |
| **Train `B=8, K=64, gc=True, bf16-DS` (Stage-1B DS bf16)** | `5784.7 ms` (fp32 eager) | **`1519.0 ms`** (`21.65 GiB`) | **`3.81×`↑** (`2.0×`↓ VRAM) | `337.1 dec/s`, `21.65 / 95 GiB` |
| **Train Max Batch Scaling `B=32, K=16, gc=True`** | — | **`1035.9 ms`** (`43.60 GiB`) | **`494.3 dec/s`** | `<46%` of 95 GiB VRAM |

---

## 2. Root-Cause Profiling Breakdown (Baseline)

### 2.1 Inference `torch.profiler` (`B=1, H=50, L_vl=256`, `stride=5`, FP32)
- **Self CPU time**: `35.614 ms` vs **Self CUDA time**: `6.009 ms` (`5.93×` CPU/GPU ratio).
- Top CPU consumers: `cudaLaunchKernel` (`9.55 ms`, `2,511` calls), `aten::addmm` dispatch (`4.32 ms`, `324` calls), `aten::empty` (`2.82 ms`, `1,442` calls), `aten::add`/`mul` (`4.52 ms`, `1,016` calls), `aten::pow` (`72` calls from repeated RoPE `theta ** exponents`).
- Under `bf16` weights (`--use_bf16` / DeepSpeed `bf16`), `_fp32_linear`/`_fp32_layer_norm` re-cast all 18 weight/bias tensors of `FiLMVectorField` on **every NFE**, adding `+0.20 ms/NFE` (`+22.0 ms` on `stride=1 RK2`: `94.72 ms` vs `72.68 ms`).
- Passing `sequence_valid_mask` in inference converted `TTTState.step` to a CUDA tensor and triggered `bool((state.step >= 0).all())` host syncs across all 8 `TTTLayer`s (`+3.5 ms` penalty: `31.87 ms` vs `28.33 ms`).

### 2.2 Training `torch.profiler` (`B=4, K=16, H=50, L_vl=256`, `grad_ckpt=True`, `bf16` autocast)
- **Self CPU time**: `2.549 s` vs **Self CUDA time**: `403.46 ms` (`6.32×` CPU/GPU ratio; `114,071` kernel launches).
- `B=2`, `B=4`, and `B=8` all took identical wall time (`1447 / 1455 / 1452 ms`) — proving Blackwell GPU compute was almost completely starved by Python/checkpoint/sync overhead.
- Top CPU consumers: `CheckpointFunctionBackward` (`562.7 ms`, `22.1%`), `cudaLaunchKernel` (`340.1 ms`, `13.3%`), `CheckpointFunction` (`221.1 ms`, `8.7%`), `aten::_to_copy` / `aten::copy_` (`292.7 ms` CPU total / `89.8 ms` = `22.3%` of ALL CUDA time across `39,967` calls).
- `torch._dynamo.explain` on `DiT` single-step exposed **11 graph breaks** caused by a single line (`ttt_layer.py:519`: `if torch.is_inference_mode_enabled():`), which fragmented `BasicTransformerBlock.forward` and triggered `recompile_limit=8` (`KeyError on self._modules['ttt']`). Guarding it with `if not torch.compiler.is_compiling():` dropped graph breaks from **`11 -> 0` (`graph_count=1, graph_break_count=0`)**.

---

## 3. Summary of Production Code Changes

All changes remain strictly isolated under `gpu4:/mnt/nvme2/ruiyangz/Yuming/MotionTTT/MotionWAM/` with 100% backward compatibility for `FlowmatchingActionHead`, `DeepSpeed ZeRO-2`, `gradient_checkpointing`, `TBPTT`, `multi_embodiment`, and CPU execution:

1. **`DiT4DiT/model/modules/action_model/ode_head/vector_field.py`**:
   - Added `_FiLMBlockFP32Weights` and `_FiLMFP32Weights` FP32 weight-view caches attached to `PrecomputedFieldContext.fp32_weights` (default `None` for API backward compatibility).
   - For `bf16`/`fp16` parameters in `eval()` + `no_grad()`, caches FP32 weight views once across decisions, verified by `(data_ptr, _version, dtype, device)` signature and invalidated immediately on `.train(True)`, `_apply()`, and `_load_from_state_dict()`.
   - During training (`bf16` DeepSpeed), casts weights once per `precompute_context` (preserving full autograd graph & single ZeRO-2 hook fire) instead of 21× per chunk.
   - Hoisted `torch.autocast(enabled=False)` checks via `torch.is_autocast_enabled(device.type)` and replaced `torch.zeros_like(...)` with scalar `0.0` in `torch.where` (preserving exact NaN-immunity).

2. **`DiT4DiT/model/modules/action_model/ode_head/ode_solver.py`**:
   - Added bounded `_HERMITE_BASIS_CACHE` keyed by `(num_steps, device)` storing `(h00, h10, h01, h11, dh00_unit, dh10, dh01_unit, dh11)`, eliminating per-interval `torch.arange` and polynomial allocations.
   - Hoisted `autocast(enabled=False)` in `advance_ode_step` (zero redundant context-manager entries inside `integrate_ode_chunk`).
   - Added pure-tensor `build_compiled_ode_chunk_fn` and `build_compiled_ode_step_fn` (`torch.compile(mode="reduce-overhead", fullgraph=True)`): captures the entire unrolled ODE integration (21–100 NFEs) or streaming step in a single CUDA Graph, taking `fp32_weights` and `dt_fine` as dynamic tensor inputs so weight updates or `deploy_hz` changes never become stale. Supports `euler`/`rk2`/`rk4`, `multi_embodiment`, `use_chunk_phase`, and `return_velocities`.

3. **`DiT4DiT/model/modules/action_model/flow_matching_head/ttt_layer.py`**:
   - Guarded `torch.is_inference_mode_enabled()`, `_validate_state`, `_start/finish_memory_probe`, and `_capture_diagnostics` with `torch.compiler.is_compiling()` — unlocking **`graph_count=1, graph_break_count=0`** across the entire 16-layer `ActionDiT + 8×TTTLayer` while preserving every eager safety/diagnostics contract (including `test_ttt_rejects_inference_mode_instead_of_silently_skipping_update` and `spy_rope` in `test_ttt_qk_out_norm.py`).
   - Cached per-device FP32 RoPE `inv_freq` outside registered buffers (`_rope_inv_freq_cache`, immune to `layer.to(dtype=bfloat16)` precision loss), supported 0-D integer tensor `step` (preventing step-value Dynamo recompilations), and added internal `_skip_step_sync` to avoid `8*(K-1)` eager CUDA-to-host syncs in `forward_sequence`.

4. **`DiT4DiT/model/modules/action_model/flow_matching_head/cross_attention_dit.py`**:
   - Added opt-in `compile_dit_step: bool = False` (default `False` for 100% backward compatibility) and `forward_compiled_infer(...)`.
   - Training (`compile_dit_step=True` on CUDA): wraps `checkpoint(_train_step_core, ..., use_reentrant=False, preserve_rng_state=True)` **inside** `torch.compile(..., mode="default", fullgraph=True)` and materializes contiguous initial `fast_weights` at `k=0` so `k=0` and `k=1..K-1` share identical batch strides (`1` compilation instead of `2`, cutting compile time `2.67×`). Verified `1/1` `register_hook` and `register_post_accumulate_grad_hook` per trainable parameter (100% DeepSpeed ZeRO-2 safe) and full `TBPTT` + `dropout=0.2` compatibility.
   - Inference (`forward_compiled_infer`): compiles single-step `ActionDiT + 8×TTTLayer` with `mode="reduce-overhead", fullgraph=True`, passing `step` as a GPU tensor (zero recompiles across rollout steps `0..N`), calling `torch.compiler.cudagraph_mark_step_begin()`, and `.clone()`-ing outputs out of static CUDAGraph buffers to guarantee zero aliasing across chained rollouts.

5. **`DiT4DiT/model/modules/action_model/ode_head/ode_action_head.py`**:
   - Added `ode_cfg` flags (explicitly read for `AccessTrackedConfig` persistence): `compile_ode_solver: bool = False`, `compile_dit_infer: bool = False`, `compile_mode: str = "reduce-overhead"` with automatic graceful fallback on CPU, `diversity_vel_fn != None`, or compile errors.
   - Wired compiled chunk integration into `predict_action`, compiled streaming steps into `step_action`, and `forward_compiled_infer` into `encode_decision`.
   - Removed the GPU-to-CPU `.item()` sync at `init_start_sub_prob` (`_compute_ode_training_losses`).

6. **Deployment YAMLs (`dit4dit_g1_dex3_head_wbc_ttt_ode_{k64_qknorm,full}_gpu4.yaml`)**:
   - Set `infer_stride: 5` (matching training Hermite grid, `6.0e-5` mean L2 dev vs 100 Hz RK2; documented `infer_stride: 1` as optional high-res mode).
   - Enabled `compile_dit_step: true` (under `diffusion_model_cfg`), `compile_ode_solver: true`, and `compile_dit_infer: true` (under `ode_cfg`).

7. **Tests (`tests/test_motionttt_ode.py`)**:
   - Added 6 targeted Stage-4 tests: `bf16` eval FP32 weight cache reuse + invalidation on in-place mutation / `load_state_dict` / `.train()`, Hermite basis cache + CPU compile fallback, CUDA-Graphed compiled inference parity (`fp32` & `bf16`, `use_chunk_phase=True`, chained 3-step rollout, streaming `step_action`, weight-mutation freshness, strict no-fallback assertion), compiled training gradient parity & `1/1` ZeRO-2 hook check (`grad_ckpt=False/True`, strict no-fallback assertion), and updated YAML + `AccessTrackedConfig` checks.

---

## 4. Detailed Before-vs-After Benchmark Tables (`gpu4` Blackwell `sm_120`)

### 4.1 Full-Scale Inference Latency (`B=1, H=50, L_vl=256`, 40 timed CUDA runs)

#### FP32 Model Weights (`FM 4-step baseline = 55.77 ms`)

| Mode (`B=1, H=50, FP32`) | Baseline Eager | Stage-4 Eager-Opt | Compiled ODE Only | **Compiled Full (ODE + DiT)** | Speedup vs Baseline | Speedup vs FM | Max Diff vs Eager |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`encode_decision` (1-pass DiT+8×TTT)** | `14.46 ms` | `13.90 ms` | `13.71 ms` | **`3.26 ms`** | **`4.44×`** | `17.1×` | — |
| **`ODE stride=5 Hermite RK2` (21 NFEs)** | `28.33 ms` | `24.40 ms` | `15.18 ms` | **`4.58 ms`** (`0.092 ms/act`) | **`6.19×`** | **`12.18×`** | `2.9e-5` (`5.2e-8` ODE-only) |
| **`ODE stride=2 Hermite RK2` (51 NFEs)** | `47.31 ms` | `39.38 ms` | `17.01 ms` | **`6.39 ms`** (`0.128 ms/act`) | **`7.40×`** | **`8.73×`** | `2.9e-5` |
| **`ODE stride=1 Euler` (50 NFEs)** | `44.24 ms` | `38.03 ms` | `16.91 ms` | **`6.36 ms`** (`0.127 ms/act`) | **`6.96×`** | **`8.77×`** | `2.9e-5` |
| **`ODE stride=1 RK2` (100 NFEs)** | `72.68 ms` | `61.22 ms` | `19.88 ms` | **`9.32 ms`** (`0.186 ms/act`) | **`7.80×`** | **`5.98×`** | `2.9e-5` (`3.0e-8` ODE-only) |
| **Streaming TTFA (1st action, RK2)** | `15.77 ms` | `14.76 ms` | `14.12 ms` | **`3.75 ms`** | **`4.21×`** | **`14.87×`** | `2.9e-5` |
| **Streaming Steady-State RK2 Step** | `1.196 ms` | `0.984 ms` | `0.291 ms` | **`0.292 ms`** | **`4.10×`** | — | `3.0e-8` |

#### BF16 Model Weights (`--use_bf16` / DeepSpeed `bf16`; `FM 4-step bf16 baseline = 57.35 ms`)

| Mode (`B=1, H=50, BF16`) | Baseline Eager | Stage-4 Eager-Opt | Compiled ODE Only | **Compiled Full (ODE + DiT)** | Speedup vs Baseline | Speedup vs FM | Max Diff vs Eager |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`encode_decision` (1-pass DiT+8×TTT)** | `15.20 ms` | `14.67 ms` | `14.81 ms` | **`2.99 ms`** | **`5.08×`** | `19.2×` | — |
| **`ODE stride=5 Hermite RK2` (21 NFEs)** | `33.54 ms` | `25.15 ms` | `16.18 ms` | **`4.11 ms`** (`0.082 ms/act`) | **`8.16×`** | **`13.95×`** | `1.5e-3` (`4.5e-8` ODE-only) |
| **`ODE stride=2 Hermite RK2` (51 NFEs)** | `59.0 ms`* | `41.19 ms` | `17.30 ms` | **`5.14 ms`** (`0.103 ms/act`) | **`11.5×`** | **`11.16×`** | `1.5e-3` |
| **`ODE stride=1 Euler` (50 NFEs)** | `56.29 ms` | `38.57 ms` | `17.48 ms` | **`5.08 ms`** (`0.102 ms/act`) | **`11.08×`** | **`11.29×`** | `1.5e-3` |
| **`ODE stride=1 RK2` (100 NFEs)** | `94.72 ms` | `61.81 ms` | `20.23 ms` | **`8.12 ms`** (`0.162 ms/act`) | **`11.66×`** | **`7.06×`** | `1.5e-3` (`3.0e-8` ODE-only) |
| **Streaming TTFA (1st action, RK2)** | `16.8 ms` | `15.71 ms` | `15.24 ms` | **`3.30 ms`** | **`5.09×`** | **`17.38×`** | `1.5e-3` |
| **Streaming Steady-State RK2 Step** | `1.583 ms` | `0.977 ms` | `0.419 ms` | **`0.420 ms`** | **`3.77×`** | — | `3.0e-8` |

> **Note on Eager `bf16` Cache Win**: Even with `torch.compile` completely disabled, caching FP32 weight views in `PrecomputedFieldContext` + hoisting `autocast` eliminates `100%` of the `+22.0 ms` `bf16 -> fp32` weight-recast penalty (`94.72 -> 61.81 ms`, matching FP32 eager `61.22 ms` within `0.6 ms` with `0.00e+00` bit-exact diff).

### 4.2 Full-Scale Training Throughput & Peak VRAM (`16-layer DiT-B + 8×TTT`, `H=50, L_vl=256`, `dropout=0.2`, `bf16` autocast)

| Configuration (`B, K`, `grad_ckpt`, `compile`, `weights`) | Forward (ms) | Bwd + Opt (ms) | **Total Step (ms)** | **Throughput (dec/s)** | **Peak VRAM (GiB)** | Speedup vs Eager |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B=2, K=16, gc=True, eager` (baseline) | `419.4` | `1015.1` | `1434.4` | `22.3` | `6.01` | `1.00×` |
| **`B=2, K=16, gc=True, compiled`** | **`138.8`** | **`317.3`** | **`456.1`** | **`70.2`** | **`5.83`** (`-0.18`) | **`3.14×`** |
| `B=4, K=16, gc=True, eager` (Stage-2 baseline) | `430.5` | `1025.1` | `1455.6` | `44.0` | `8.57` | `1.00×` |
| **`B=4, K=16, gc=True, compiled`** | **`150.5`** | **`333.8`** | **`484.3`** | **`132.1`** | **`8.14`** (`-0.43`) | **`3.01×`** |
| **`B=4, K=16, gc=False, compiled`** | **`150.8`** | **`214.1`** | **`364.9`** | **`175.4`** | `15.90` | **`3.99×`** |
| `B=8, K=16, gc=True, eager` | `432.8` | `1035.7` | `1468.4` | `87.2` | `15.28` | `1.00×` |
| **`B=8, K=16, gc=True, compiled`** | **`155.9`** | **`334.3`** | **`490.1`** | **`261.2`** | **`12.91`** (`-2.37`) | **`3.00×`** |
| **`B=8, K=16, gc=False, compiled`** | **`155.7`** | **`233.5`** | **`389.2`** | **`328.9`** | `24.75` | **`3.77×`** |
| `B=8, K=64, gc=True, eager` (Stage-1B baseline) | `1693.0` | `4091.7` | `5784.7` | `88.5` | `42.74` | `1.00×` |
| **`B=8, K=64, gc=True, compiled`** | **`516.6`** | **`1223.7`** | **`1740.3`** | **`294.2`** | **`40.72`** (`-2.02`) | **`3.32×`** |
| **`B=8, K=64, gc=True, compiled (bf16-DS sim)`** | **`432.0`** | **`1087.0`** | **`1519.0`** | **`337.1`** | **`21.65`** (`-21.1`) | **`3.81×`** |
| **`B=16, K=16, gc=True, compiled`** (scaling) | `146.8` | `476.1` | `622.9` | **`411.0`** | `24.24` | `4.71×` vs B=8 eager |
| **`B=32, K=16, gc=True, compiled`** (scaling) | `259.9` | `776.0` | `1035.9` | **`494.3`** | `43.60` | `5.67×` vs B=8 eager |

### 4.3 Production Batch-Size & Memory Headroom Recommendation (`gpu4` 4×96 GB Blackwell)
- **Stage-1B (`K=64`, frozen Cosmos-2B, `per_device_batch_size=8`, `grad_accum=2`, DeepSpeed ZeRO-2 `bf16`)**:
  - Action head + TTT peak VRAM drops to **`21.65 GiB`** (leaving `>70 GiB` for Cosmos-2B cached features), and action-head step time drops **`3.81×`** (`5,785 -> 1,519 ms`).
- **Stage-2 (`K=16`, full Cosmos-2B + ActionDiT + ODE, `per_device_batch_size=4`, `grad_accum=4`)**:
  - Action head + TTT takes only **`8.14 GiB`** (with `gc=True` at `484 ms`, **`3.01×`** faster) or `15.90 GiB` (with `gc=False` at `365 ms`, **`3.99×`** faster). With ODE's `2.4–4.1×` lower VRAM than `FM (rep=4)`, `per_device_batch_size` can safely scale up to `8–16` (`261–411 dec/s`) on 96 GB Blackwell if desired to halve `gradient_accumulation_steps`.

---

## 5. Verification & Reproducibility

- **ODE Test Suite**: `CUDA_VISIBLE_DEVICES=2 pytest -v tests/test_motionttt_ode.py` -> **47 passed, 0 failed** (`70.84s`, strict `assert not _compile_warned` proving zero silent eager fallback).
- **Existing Regression Suite**: `CUDA_VISIBLE_DEVICES=2 pytest -q tests/ --ignore=tests/test_motionttt_ode.py` -> **250 passed, 0 new regressions** (same 4 pre-existing upstream YAML/path checks).
- **Reproducible Benchmark Scripts (in `gpu4:/mnt/nvme2/ruiyangz/Yuming/.tmp/`)**:
  - `profile_baseline.py` / `profile_deep.py` (baseline CUDA-event & `torch.profiler`)
  - `bench_stage4_final.py` (full-scale inference suite)
  - `bench_stage4_train.py` (full-scale training suite -> `stage4_train_results.json`)
- **Hard Isolation Verified**: `find /mnt/nvme2/ruiyangz/motionwam -mmin -60 -type f | wc -l` -> **`0`**; `gpu3` untouched.
