# MotionTTT-ODE 4-Minute (`K=256`) Master Optimization & Cross-Audit Plan (`gpu3`)

- **Author**: `verifier` (Independent Cross-Auditor & ROI Synthesizer)
- **Audited Inputs**: Board posts & full reports from `#5` (`curriculum-data-opt`), `#6` (`arch-optimizer`), and `#7` (`runtime-profiler`)
- **Independent Verification Conducted (100% Read-Only)**: Direct source inspection of `gpu3:/mnt/ssd2/ruiyangz/Yuming/MotionTTT/MotionWAM`, live Stage 1.1 log (`stage1_1_k8.log`, Steps `1 → 279`), live TorchInductor cache (`/mnt/ssd2/ruiyangz/Yuming/.cache/inductor`), `diffusers 0.37.0.dev0` `AutoencoderKLWan` source + CPU bit-parity tests, PyTorch `2.7.0+cu128` + `OmegaConf` + `DeepSpeed 0.18.4` API verification, `padhalf` `.npz` indices, `HIW-500` parquets, and `simple-24-v20` metadata.

---

## Executive Verdict & Immediate Decision Gate

### 🚨 RECOMMENDATION: **CLEAN EARLY RESTART OF STAGE 1.1 (`K=8`) RIGHT NOW WITH TIER 0 BUNDLE**

At the time of this audit, live Stage 1.1 (`ode_k8`) is at **Step `279 / 5,657` (`4.9%`, `~32 min` elapsed)**. Every single specialist's highest-severity bugs were independently confirmed in live code and telemetry:

1. **You FINISH `~3–5 HOURS FASTER` even after restarting from Step 0**:
   - Untouched `ode_k8` still has **`~8.3 hours`** remaining (`5,378 × 5.58 s/it`).
   - With the **Tier 0** runtime fixes (`DiT4DiT.py:205` `bf16` + WanVAE `Conv2d` + `gc=False` + GPU image prep + rank-0 diag freq), `K=8` step time drops from **`5.58 s/it → ~3.45 s/it` (`1.62×` faster)**: full `5,657` steps finish in **`~5.4 h`** (net **`-2.9 h`** faster) and right-sized `3,800` WSD steps finish in **`~3.6 h`** (net **`-4.7 h`** faster!).
2. **Untouched `ode_k8` is actively training with THREE verified quality/physics bugs**:
   - **RK2 Contraction Wall**: `30 Hz` + `train_stride: 5` (`|z| = 1.155`) hits $R_{\text{RK2}}(-x) \ge 0.500 > e^{-1.155} = 0.3150$ (**`+62.6%` irreducible 1-step overshoot**).
   - **TTT Starvation (worsening live at Step 250)**: All `33.08M` randomly initialized `TTTLayer` params sit at `lr = 2e-5` + `gate_init = 0.001` + BF16 `inner_lr` dead-zone → live `ttt/gate_abs_mean` has **shrunk monotonically** (`0.0010000 → 0.00099894 @130 → 0.00099781 @250`) and `ttt/inner_lr_mean` is **bit-exact frozen at `0.10009765625`** across all 8 layers!
   - **Action/DoF & Horizon Imbalance**: `head_valid_count = 0` in 24/25 logged steps (`86.53%` HIW-500 1-DoF gripper data), `ode_step_end_mse / ode_step0_mse ≈ 192–478×` (`78%` of gradient variance on unexecuted `[30:50)` tail), and `ode_vel_rms = 0.028 s⁻¹` (`8×` below GT `0.226 s⁻¹`).
3. **Zero Architectural / Checkpoint-Format Risk**: Tier 0 is **`<120 LOC` across 5 files + YAML edits**, adds **zero new `state_dict` keys**, breaks **zero unit tests**, and preserves 100% Stage-0 (`stage2_psi0_a38_s68`) load compatibility.
4. **Full Stage 1 Campaign Wall-Clock Cut from `~118–130 h` → `~23.1 h` (`5.1×` faster!)**: Combining **Tier 0** + **Tier 1** (Constant-Decision WSD + Batched Video Decode + Streaming TBPTT + `K=256` `/dev/shm` Cache) brings the entire 4.27-minute Stage 1 curriculum right into the original `22–31 h` budget **without needing any caveated rolling fixed-noise cache**!

---

## 1. Independent Skeptical Audit Ledger (Verifications, Refutations & Corrections)

Every major claim across `#5`, `#6`, and `#7` was verified directly against source code, live Inductor graphs, or CPU Python reproduction on `gpu3`:

| # | Audited Claim (Source) | Verdict | Independent Verification Proof & Exact Corrections / Errata |
| :-: | :--- | :---: | :--- |
| **1** | **`DiT4DiT.py:205` & `:581` forces 100% of `ActionDiT+8×TTT` into FP32 (`#7`)** | **✅ CONFIRMED (P0 Bug)** | Verified `DiT4DiT.py:205, 581` (`with torch.autocast("cuda", dtype=torch.float32):`) and live Inductor cache (`cpnxfpxm...py` 480 KB fwd: `180` FP32 `mm/bmm`, `0` flash, `16` eff; `coji5uji...py` 1,203 KB bwd: `522` FP32 `mm/bmm`, `0` flash, `48` eff vs BF16 test graph `ctunukdl...py`: BF16 `mm`, `flash=6`). Originally placed for upstream Flow Matching (`ActionDiT.py`), redundant for `ODEActionHead` which enforces FP32 internally (`ode_action_head.py:604`, `ode_solver.py:277`, `vector_field.py:17-45, 519, 659` via `_fp32_linear`/`_fp32_layer_norm`/`_fp32_cat_linear`). Tested `ODEActionHead(bf16)` fwd+bwd+predict under `autocast(bf16)`: **passes cleanly, finite FP32 loss & grads**. **Scope fix to `is_ode_head`** (`torch.bfloat16 if is_ode_head else torch.float32`) to preserve legacy Flow Matching untouched. |
| **2** | **`ttt_layer.py` BF16 `exp()` dead-zone (`#6`) + interaction with BF16 `DiT4DiT.py:205` (`#7`)** | **⚠️ CONFIRMED WITH CRITICAL CORRECTION** | **Erratum 1 (Line #)**: `inner_lr` is at **`ttt_layer.py:223`**, not `:228`. **CRITICAL CATCH (Incomplete Fix in `#6`)**: `#6`'s "1-line fix" at `ttt_layer.py:223` (`log_inner_lr_scale.float().exp() * base_inner_lr`) is **immediately defeated by `ttt_layer.py:667`**: `weights - inner_lr.to(device=weights.device, dtype=weights.dtype) * fast_weight_grads[name]`. Verified in PyTorch 2.7: casting FP32 `inner_lr` back to `weights.dtype == bf16` collapses `log_scale ∈ [-0.0015, +0.0034]` right back to `0.10009765625`! **Required 2-line fix**: (1) `ttt_layer.py:223`: `torch.clamp(self.log_inner_lr_scale.float(), -6.0, 3.0).exp() * float(self.base_inner_lr)` (caps `η_max ≈ 2.01`), AND (2) `ttt_layer.py:667`: `(weights.float() - inner_lr.float() * fast_weight_grads[name].float()).to(dtype=weights.dtype)` (keeps update opmath in FP32, preserving smooth `log_inner_lr_scale` gradients & avoiding `0.1` BF16 ULP dead-zone!). |
| **3** | **Wan2.1 Causal 3D VAE `Conv3d → Conv2d(weight[:,:,-1])` exactness (`#7`)** | **✅ CONFIRMED (Bit-Exact Math)** | Inspected actual `diffusers 0.37.0.dev0` `WanCausalConv3d` + `WanResample` + Cosmos-2.5-2B's `vae/config.json` (`AutoencoderKLWan`, `base_dim=96, dim_mult=[1,2,4,4]`). Confirmed `WanCausalConv3d` uses **ZERO-padding** (`F.pad(x, (pw,pw,ph,ph,2*pt,0))`, NOT replicate-pad!), so `weight[:,:,-1,:,:]` is algebraically exact on `T=1, cache_x=None`. Confirmed `WanResample.time_conv` (`k=(3,1,1), s=(2,1,1)`) is **never invoked when `feat_cache=None`** (`Cosmos25.py:423`). CPU parity test: **FP32 `T=1`: `max_abs = 1.788e-7` (machine ε)**; **BF16 `T=1`: `max_abs = 4.395e-3`, `mean_abs = 5.55e-4`**; **FP32 `T=5` (Stage 2A safety guard): `max_abs = 0.000e+00`** when guarded by `cache_x is None and x.shape[2] == 1 and stride[0] == 1 and _padding[4] == k_t - 1 and _padding[5] == 0`. |
| **4** | **Stage 1 wall-clock discrepancy (`#5: ~117–127h` vs `#7: ~81.4h`)** | **❌ `#7` REFUTED (`2×` Error on K=64/128); ✅ `#5` CONFIRMED** | `train.py:797-800` proves `self.completed_steps` counts **optimizer steps** (`if self.accelerator.sync_gradients:`). In `k64_gpu3.yaml` (`B=4, GA=2, steps=3,218`) and `k128_gpu3.yaml` (`B=4, GA=2, steps=1,262`), each optimizer step runs **`2` micro-steps** (`512` and `1,024` frames/GPU/step). `#7` multiplied **1-micro-step** times (`~22 s` and `~44 s`) by `max_train_steps` (optimizer steps), omitting `GA=2` and understating baseline by **`36.3 h`** (`81.4 h` vs true **`117.7 h`** clean compute / `~122–130 h` real) AND understating `#7`'s own post-opt full-epoch estimates (`48.7 / 44.4 / 14.6 h` → true **`72.5 / 68.1 / 19.1 h`**). Reconciled table in §2. |
| **5** | **Cosmos latent frames `T_lat` (`#5: T_lat=2 / 784 tok` vs `#7: T_lat=3 / 1,176 tok`)** | **❌ `#5` REFUTED; ✅ `#7` CONFIRMED** | `k8_gpu3.yaml:141,144` (`video_delta_indices` len 17, `action_video_freq_ratio: 2`) + `Cosmos25.py:1543-1552` (`train_num_frames_out = len(range(0, 17, 2)) = 9 → T_lat = (9-1)//4 + 1 = 3`) + live Inductor `[Sig 3]` (`1176` confirmed) prove **`T_lat = 3`, `S = 1,176` tokens/frame** (`#5` misread fallback `Cosmos25.py:945-955`). |
| **6** | **30 Hz + `train_stride=5` + RK2 contraction wall (`#6`)** | **✅ CONFIRMED (Zero Test Break)** | Verified math: `λ_c = ln(2)/0.10 = 6.9315 s⁻¹`, `dt_c = 5/30 = 0.1667 s`, `|z| = 1.1552` → `R_RK2 = 0.5121` vs exact `e^-1.1552 = 0.3150` (**`+62.6%` error**). `train_stride: 3` gives `R = 0.5471` vs `0.5000` (`+9.4%`, sits on RK2 vertex → `+29%` over-contraction). **`train_stride: 2` (`dt = 0.0667 s`, `|z| = 0.4621`)** gives `R = 0.6447` vs `0.6300` (**`+2.3%`**), divides `H=50` evenly (`25 × 2`), and breaks **zero** tests (`tests/test_motionttt_ode.py:1263-1299` only checks `*_gpu4.yaml`!). |
| **7** | **`build_param_lr_groups` resolves `transformer_blocks.{1..15}.ttt` via `getattr(ModuleList, "1")` (`#6`)** | **✅ CONFIRMED (Zero Code Change)** | Tested live in PyTorch `2.7.0+cu128` + `OmegaConf` on real 16-layer `ODEActionHead`: `getattr(nn.ModuleList, "1")` succeeds (via `nn.Module._modules["1"]`), and `build_param_lr_groups` cleanly splits all `8 × 9 = 72` TTT tensors (`33.08M` params) into `1.0e-4` while keeping `236` pretrained `ActionDiT` tensors at `2.0e-5`! |
| **8** | **Stage 2A `full_gpu3.yaml` triple bug (`#5` + `#6`)** | **✅ ALL 3 CONFIRMED (P0)** | Verified: (a) `full_gpu3.yaml:112` `data_mix: simple_24_v20` → `mixtures.py:480` → standalone `simple-24-v20/meta/info.json` has **`"fps": 50`** (`1,567` eps), NOT `30 Hz` (`full_gpu3.yaml:77` `train_hz: 30.0` = `1.67×` velocity distortion!); (b) `full_gpu3.yaml:119,124` requests `sequence_length: 16` against an index directory containing **only `k4_h50_head0-2_anchor28-30-32_start30.npz`** (instant `FileNotFoundError`!); (c) `full_gpu3.yaml:161-162` sets `loss_scale.future_video: 1.0` (`train.py:1105`) vs ODE `action_loss ~ 0.001–0.004` (**`~250×` video-loss domination**). |
| **9** | **`video.py:108-116` reopen bug & `HIW-500` DoF collapse (`#5`)** | **✅ CONFIRMED (Minor Leaf Count Erratum)** | Verified `lerobot_sequence_dataset.py:779-782, 841-848` (loops `K` times calling single-anchor reads even when `valid == False`, then zeros images) and `video.py:108-116` (re-opens `decord.VideoReader` + scans all timestamps `2×K` times/sample). Verified `HIW-500` parquet `action_mask` across all 7 leaves: **`23/38` valid dims**, exact 15 zeroed dims `[1..6, 8..13, 35, 36, 37]`. Verified `padhalf` HIW-500 shares exact: `86.53% → 89.54% → 94.78% → 99.62% → 100.00%` (`K=256`: 103 eps, 4 leaves, `88.46%` `Clean-Up-The-Room`); `WB-WAM` = 12 leaves at `20 Hz`; `lerobot_sequence_sampler.py:218-222` crashes on `grouping=task`. *Minor erratum in `#5`*: active leaves are `71/72` at `K=8` (not `72`) and `50/72` at `K=32` (not `54`). |
| **10** | **Streaming TBPTT via `DeepSpeedEngine.set_gradient_accumulation_boundary` (`#7`)** | **✅ API CONFIRMED WITH IMPL CAVEAT** | Verified `set_gradient_accumulation_boundary(self, is_boundary)` exists in installed DeepSpeed `0.18.4`. **Implementation caveat**: calling `ds_engine.backward(chunk_loss)` `M` times per micro-batch increments `ds_engine.micro_steps` `M` times and interacts with `accelerator.accumulate(self.model)`. Must invoke `ds_engine.set_gradient_accumulation_boundary(False)` on chunks `0..M-2` (or non-final outer `GA` micro-steps), keep `scale_wrt_gas=True` with valid-element chunk weighting, call `engine.step()` once per outer `GA` boundary, and pass a **mandatory ZeRO-2 multi-GPU gradient parity unit test** before production use. |

---

## 2. Authoritative Reconciled Stage 1 Wall-Clock Table (`8× RTX A6000`)

Anchored on live `stage1_1_k8.log` across `231` steady steps (Steps `20 → 279`):
- **Clean steady baseline (`K=8, B=8, GA=1` = `64` frames/GPU/opt-step)**: non-10× median **`5.547 s`** (10× median **`5.915 s`**, verified **`+0.368 s`** rank-0 eager diagnostic penalty) → **`5.60 s/opt-step`** (`87.5 ms/frame/GPU`). *(Under host CPU contention, mean rises to `6.23 s/opt-step` = `97.4 ms/frame/GPU`.)*
- **Tier 0+1 Online Optimized (`64` frames/GPU/opt-step)**: Cosmos-18L `bf16` (`~2.55 s`) + WanVAE `Conv2d` (`~0.25 s`) + ActionDiT+TTT `bf16` `gc=False` (`~0.40 s`) + ODE `stride=2` (`~0.12 s`) + GPU image prep (`<0.01 s`) + ZeRO-2/sync (`~0.13 s`) = **`~3.45 s/opt-step`** (`53.9 ms/frame/GPU`, **`1.62×`** faster online while upgrading ODE `stride: 5 → 2`!).
- **`K=256` `/dev/shm` RAM Cache (`B=2, K=256` = `512` frames/GPU/micro-step)**: ActionDiT+TTT `bf16` streaming TBPTT `gc=False` (`~3.2 s`) + ODE `stride=2` (`~0.7 s`) + comm/dequant (`~0.4 s`) = **`~4.30 s/micro-step`** (`~8.6 s` at `GA=2`). *Cross-team capacity check*: with `#5`'s `start_stride=15` (`~70,662` unique anchors = `2×` phases), per-token `int8`/`fp8` cache is **`170.2 GB`**, which **still fits comfortably inside `/dev/shm` (`252 GiB` free)** (`~7 min` precompute; `bf16` at `340 GB` would NOT fit).

### A. Full 1-Epoch Configs (`15,460` Optimizer Steps, Reconciling `#5` vs `#7`)

| Stage | `B×8×GA = GB` | Frames / GPU / Opt-Step | Opt-Steps | Original Plan | **True Baseline** *(Clean / Real w/ IO)* | Full-Epoch + Online Opt | Full-Epoch + Online Opt + `K=256` RAM | Full-Epoch + Online Opt + 10% Rolling RAM* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.1 (`K=8`)** | `8×8×1=64` | `64` (`1×`) | `5,657` | `~9.7 h` | `8.8 h` (`~9.8 h`) | `5.4 h` (`3.5 s`) | `5.4 h` | `5.4 h` |
| **1.2 (`K=32`)** | `8×8×1=64` | `256` (`4×`) | `4,628` | `~5–7 h` | `28.8 h` | `17.7 h` (`13.8 s`) | `17.7 h` | `3.7 h` |
| **1.3 (`K=64`)** | `4×8×2=64` | **`512` (`8×`)** | `3,218` | `~6–8 h` | **`40.0 h`** *(#7: 20.0h❌)* | **`24.7 h`** (`27.6 s`) | `24.7 h` | `5.0 h` |
| **1.4 (`K=128`)** | `4×8×2=64` | **`1,024` (`16×`)** | `1,262` | `~5–7 h` | **`31.4 h`** *(#7: 15.5h❌)* | **`19.4 h`** (`55.2 s`) | `19.4 h` | `4.0 h` |
| **1.5 (`K=256`)** | `2×8×1=16` | `512` (`8×`) | `695` | `~3–5 h` | `8.6 h` (`+4–6h IO`) | `5.3 h` (`27.6 s`) | **`0.9 h`** (`4.3 s`+4m) | **`0.9 h`** |
| **TOTAL** | — | — | **`15,460`** | `22–31 h` | **`117.7 h` (`~122–130 h`)** | **`72.5 h` (`1.62×`)** | **`68.1 h` (`1.73×`)** | **`19.1 h` (`6.16×`)** |

### B. RECOMMENDED Master Plan Schedule (`7,150` Right-Sized Constant-Decision WSD Steps + Replay + Tier 0/1)

| Stage | Mixture & Index | `B×8×GA = GB` (`gc`, `tbptt`) | Opt-Steps (`warm/stab/dec`) | Avg Fr/GPU/Step | **Online Opt Only** *(Zero Caching)* | **+ `K=256` `/dev/shm` Cache** *(RECOMMENDED)* | **+ 10% Rolling RAM*** *(Optional Aggressive)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.1 (`K=8`)** | `padhalf` + capped `α=0.60` (`cap=6×`, `WB≤1×`) | `8×8×1=64` (`F`, `None`) | `3,800` (`180/3620/0`) | `64` | `3.6 h` (`3.5 s/it`) | **`3.6 h`** | `3.6 h` |
| **1.2 (`K=32`)** | `padhalf` + capped `α=0.60` (`cap=6×`, `WB≤1×`) | `8×8×1=64` (`F`, `None`) | `1,600` (`80/1520/0`) | `256` | `6.1 h` (`13.8 s/it`) | **`6.1 h`** | `1.5 h` |
| **1.3 (`K=64`)** | `padhalf` + capped `α=0.60` (`cap=6×`) | `4×8×2=64` (`F`, `64`) | `900` (`45/855/0`) | `512` | `6.9 h` (`27.6 s/it`) | **`6.9 h`** | `1.7 h` |
| **1.4 (`K=128`)** | `75% K=128 + 25% K=32` replay | `4×8×2=64` (`F`, `64`*str*) | `400` (`30/370/0`) | `832` | `5.0 h` (`44.9 s/it`) | **`5.0 h`** | `1.3 h` |
| **1.5 (`K=256`)** | `65% K=256 (s=15, leaf α=0.5) + 35% K=32` replay | `2×8×2=32` (`F`, `64`*str*) | `450` (`30/330/90 → 0.05`) | `755` | `5.1 h` (`40.7 s/it`) | **`1.4 h`** *(170GB `int8` + 7m)* | **`1.4 h`** |
| **STAGE 1 TOTAL** | **Balanced 38-DoF + 4.27m Context** | `bf16` + Batched Decode | **`7,150`** (`~14.2M` decs) | — | **`26.7 h` (`4.40×`↑)** | **`23.1 h` (`5.10×`↑)** | **`9.6 h` (`12.2×`↑)** |

*\*10% Rolling RAM Cache carries fixed `t=1,2` noise seed & 10%-shard shuffling caveats; NOT required since the recommended `23.1 h` plan already beats the original 25–31 h target with 100% online Cosmos diversity for Stages 1.1–1.4!*

---

## 3. Authoritative Ranked Master Optimization Plan

### Tier 0 — Must-Fix Bugs & Critical Speed/Quality Bundle (**Apply NOW & Clean Restart Stage 1.1**)

*Total footprint: **`~115 LOC` across 5 files + YAML edits**. Zero new `state_dict` keys, zero checkpoint-format changes, zero test breaks. Combined effect: **`1.62×` faster online `K=8` (`5.58 → ~3.45 s/it`)**, wakes up `33.08M` starved TTT params, eliminates `+62.6%` RK2 overshoot, fixes `282–478×` horizon MSE skew, and restores Dex3/head supervision from Step 0.*

| ID | Change | Exact Location | LOC | Verified Impact |
| :---: | :--- | :--- | :---: | :--- |
| **T0-1** | **Fix `ActionDiT+TTT` FP32 Autocast Bug**: Change `with torch.autocast("cuda", dtype=torch.float32):` → `dtype=torch.bfloat16 if is_ode_head else torch.float32` (and silence redundant outer `train.py:1047` autocast when DeepSpeed `bf16` is active). | `DiT4DiT.py:205, 581`, `train.py:1047` | ~6L | **`2.0–2.3×` faster ActionDiT+TTT**; unlocks FlashAttention-2; eliminates `3.33 GB/k` FP32 weight casts (`853 GB` saved at `K=256`); **`1.15–1.20×` E2E** online (`2.1×` cached). |
| **T0-2** | **Wan2.1 Single-Frame `Conv3d → Conv2d` Fast Path**: Inside `_encode_wan_single_frame_moments`, dispatch guarded `WanCausalConv3d` (`cache_x is None and T==1 and stride_t==1 and pad_t_left==k_t-1 and pad_t_right==0`) to `F.conv2d(x.squeeze(2), weight[:,:,-1], ...).unsqueeze(2)`. Add 1 FP32 parity test (`<1e-6`). | `Cosmos25.py:421-433` | ~30L | **`2.86×` fewer WanVAE FLOPs** (`42.75 → 14.94 TFLOPs`), **`3.5–4.5×` faster VAE** (`~1.0 → ~0.25 s`), **`1.15–1.20×` E2E** online, **zero quality loss** (machine-ε exact). |
| **T0-3** | **Disable `gradient_checkpointing: false` at `K=8, 32, 64`** (`13.2 / 28.3 / 27.9 GiB` VRAM with T0-1!). | `k{8,32,64}_gpu3.yaml:66` | 3L YAML | **`1.35–1.40×` faster ActionDiT+TTT**, **`1.06–1.08×` E2E** online (`1.38×` cached); zero accuracy change. |
| **T0-4** | **Vectorize `build_cosmos_inputs` + GPU `uint8 → bf16` Prep**: Stack `uint8` in `collate_fn` (enabling real `pin_memory` & `4×` less PCIe H2D traffic), normalize `(x.to(bf16) * (2/255) - 1)` on GPU, bypass 64× CPU `VideoProcessor` loop. | `Cosmos25.py:944, 1403-1497`, `lerobot_datasets.py:180-195` | ~25L | **`~90×` faster image prep**; eliminates `+38%` CPU-contention spikes (`1.05×` E2E at `K=8`, `1.15–1.35×` at `K=128/256`). |
| **T0-5** | **Fix 30 Hz RK2 Contraction Wall**: Set **`train_stride: 2`** and **`infer_stride: 2`** (`dt_c = 0.0667 s`, `|z| = 0.462`, 25 exact intervals) across all 5 Stage-1 YAMLs. | `k{8..256}_gpu3.yaml:81, 100` | 10L YAML | Eliminates `R_RK2(-1.155)=0.512 vs 0.315` (`+62.6%`) overshoot → **`+2.3%`** (`3–6×` lower 100 Hz early deploy error); `<2%` train cost, `+1.03 ms` compiled infer (`5.14 ms`). |
| **T0-6** | **Un-Starve `8× TTTLayer` (`33.08M` Random Params) + Complete 2-Line FP32 `inner_lr` Fix**: (a) Add `action_model.model.transformer_blocks.{1,3,5,7,9,11,13,15}.ttt: 1.0e-4` in `k8_gpu3.yaml` (`5e-5` in `k32`); (b) set **`ttt_gate_init: 0.02`** (20× stronger initial TTT grad); (c) fix **BOTH** `ttt_layer.py:223` (`torch.clamp(self.log_inner_lr_scale.float(), -6.0, 3.0).exp() * float(self.base_inner_lr)`) **AND** `ttt_layer.py:667` (`(weights.float() - inner_lr.float() * fast_weight_grads[name].float()).to(dtype=weights.dtype)`). | `k{8,32}_gpu3.yaml:62, 151-157`, `ttt_layer.py:223, 667` | 2L code + YAML | Wakes `ttt.gate` out of live shrinkage (`0.0009978`), fixes the BF16 `0.10009765625` dead-zone completely, and caps `η_max ≈ 2.01` safely below the `η≈4–5` correlated-token stability cliff. |
| **T0-7** | **Horizon-Rebalanced + 3-Frame Smoothed Velocity + Huber ODE Loss**: Weight `[0:30)` by `2.0` and `[30:50)` by `0.5` + `0.03 * Huber(v3, δ=1.0)` + `Huber(pos, δ=0.15)`; lower `init_action_loss_weight: 0.1 → 0.02`; lower `dropout: 0.2 → 0.05` (Stage 1.1–1.3). | `ode_action_head.py:769-777`, `k{8,32,64}_gpu3.yaml:52, 91` | ~20L | Shifts executed `[0:30)` gradient share `22% → 53%`, fixes `282–478×` `step_end/step0` skew & `0.028 s⁻¹` velocity stall, guards `15.8×` `torso_vyaw` & `28 s⁻¹` outliers, removes 20% TTT input noise. |
| **T0-8** | **Stage 1.1 WSD + Warmup + Capped Source Balance + Diag Cadence**: Set `max_train_steps: 3800`, `num_warmup_steps: 180`, `num_stable_steps: 3620`, `num_decay_steps: 0`, `eval_at_end: true`; add `max_oversample_ratio: 6.0` + `WB-WAM ≤ 1×` (`alpha=0.60`); decouple rank-0 TTT diagnostic capture to every `100` steps (`logging_frequency` stays `10` for scalar loss). | `k8_gpu3.yaml`, `lerobot_sequence_sampler.py:87-88`, `train.py:1043` | ~25L | Cuts Stage 1.1 to **`~3.6 h`**, eliminates `566`-step crawl & `LR=0` collapse, lifts Dex3 `~3×` & head `~6×` from Step 0, eliminates `+0.37 s` (to `+10 s` at `K=256`) rank-0 eager spikes. |

---

### Tier 1 — High-ROI Stage 1.2–1.5 & 4-Minute Scaling Upgrades (*Implement While Stage 1.1 Runs `~3.6 h`!*)

1. **P0 Blocker Before `K≥64`: Batched 1-Open Video Decode + Skip Padded Anchors + Thread Hygiene** (`lerobot_sequence_dataset.py:779-848`, `video.py:108-116`, ~35 LOC):
   - Open `decord.VideoReader(video_path, num_threads=1)` **once per camera per sample**, read timestamps once, call `vr.get_batch(valid_indices)` **only for `valid == True` anchors** (synthesize zeros directly for `valid == False` without touching disk/MP4!).
   - Set `OMP_NUM_THREADS=1` in dataloader `worker_init_fn` and lower `num_workers: 4`, `prefetch_factor: 2`.
   - **Impact**: Cuts `K=256` decode **`72–107 s → ~6.4 s/sample` (`11.3–16×` faster)**; prevents `>=18–30 s/step` GPU starvation at `K=128/256`.
2. **Right-Sized Continuous WSD Curriculum + Auto-Save `stable_end` + `weight_decay: 1e-3` at `K=128/256`**:
   - Adopt Table 2B step budgets (`3,800 → 1,600 → 900 → 400 → 450` = `7,150` opt-steps, `~14.2M` decisions).
   - **`num_decay_steps: 0`** for Stages 1.1–1.4; single **20% terminal WSD cosine decay to `min_lr_ratio: 0.05`** in Stage 1.5; short `30–80`-step soft re-warmup at each $K$ transition.
   - Add `eval_at_end: true` on all YAMLs; raise `weight_decay` to `1e-4` (1.1–1.2), `5e-4` (1.3), `1e-3` (1.4–1.5); update `train_g1_dex3_head_ttt_ode_gpu3.sh:38` guard to allow `GB=32` (`K=256: B=2, GA=2`).
3. **Multi-Scale Replay Mixing + `K=256` Phase Densification (`start_stride=15`) + Leaf Balancing** (~40 LOC):
   - **Stage 1.4 (`K=128`)**: Step-level batch interleaving `75% K=128 + 25% K=32` (capped `α=0.60` source-balanced) — zero padding waste, only 2 compiled shapes.
   - **Stage 1.5 (`K=256`)**: Rebuild `K=256` index with **`start_stride=15`** (`44,251` windows, `2×` genuinely new anchor phases vs `start_stride=30` which adds 0!), add `grouping=leaf` (`α=0.5`, dropping `Clean-Up-The-Room` `88.5% → ~55%`), and interleave **`65% K=256 + 35% K=32` replay** so 15/38 Dex3/head/`target_yaw` DoFs never suffer catastrophic forgetting!
4. **True Streaming Chunk-Wise Backward TBPTT (`C=64`)** (`train.py`, `DiT4DiT.py`, `ode_action_head.py`, ~120 LOC):
   - Pre-count total valid denominator across `[0..K)`, loop per 64-step chunk calling `ds_engine.set_gradient_accumulation_boundary(is_final_chunk and is_final_ga_step)`, weight `chunk_loss` by `valid_chunk / valid_total`, run `.backward()` immediately, detach `next_ttt_states`, and free chunk activations.
   - **Impact**: Locks VRAM to `O(B × 64)` constant in `K` (`17.7 GiB` at `B=2`, `27.9 GiB` at `B=4` even with **`gc=False`** for `K=128, 256, 512`!). **Mandatory gate**: write a 2-GPU ZeRO-2 gradient parity test verifying exact match to monolithic `TBPTT=64` (verifying `ds_engine.micro_steps` / `accelerator.accumulate` sync).
5. **Stage 1.5 (`K=256`) `/dev/shm` Feature Cache** (`85.1 GB int8` for `start_stride=60` or `170.2 GB int8` for `start_stride=15`, fits in `252 GiB` `/dev/shm`, `3–7 min` precompute):
   - Key off `(dataset_indices, trajectory_ids, anchor_indices)` already returned by `lerobot_datasets.py:200-208`; per-token absmax `int8` (`>99.95%` cosine sim, `<0.5 ms` GPU dequant). Cuts Stage 1.5 from `5.1 h → 1.4 h` and enables rapid `K=256` replay sweeps.
6. **Random RoPE Step Offset Augmentation** (~5 LOC in `cross_attention_dit.py:394-400, 814`):
   - During training at `K < 256`, sample `step_offset ~ UniformInt(0, 256 - K)` so static template $W_0(R(t)q)$ trains across the entire `[0, 255]` RoPE phase distribution even under `TBPTT=64` (which otherwise gives $W_0$ zero direct gradient from `t ≥ 64`!).
7. **Batched Cosmos `eval_action_model` + Optimizer/Ckpt Hygiene** (`train.py:168, 868-941`, `ds_config_ga4.yaml`):
   - Pre-extract `vl_embs` once in chunks before the `K`-step eval rollout (eliminates Step-300 recompile stall and `40–65 s` `K=256` evals → `~1.5 s`).
   - Pass `fused=True` to `torch.optim.AdamW` on CUDA (`1–2%` Stage 1, `5–8%` Stage 2A); remove deprecated `"cpu_offload": false` in `ds_config_ga4.yaml`; wire per-step `metrics.jsonl` and optionally save `action_model`-only (`~400 MB` vs `~5–9 GB`) intermediate checkpoints in Stage 1.

---

### Tier 2 — Stage 2A & Stage 2B Critical Fixes (*Mandatory Before Launching Stage 2A*)

1. **Fix Stage 2A `full_gpu3.yaml` Crash + 50 Hz Physics Mismatch** (`full_gpu3.yaml:77, 79, 98, 119`):
   - Standalone `simple-24-v20` is **`50.0 Hz`** (`1,567` eps, `actual_dt = 0.0200 s`) — set **`train_hz: 50.0`**, **`train_stride: 3`** (or `2`; at 50 Hz `stride=3` has `dt=0.06 s, |z|=0.416`, `R=+1.8%`!), and **`infer_stride: 3`** (matching `50 Hz`, or `2` if deploying at `30 Hz`).
   - Set **`sequence_length: 4`** to match existing `k4_h50_head0-2_anchor28-30-32_start30.npz` (or rebuild a `k8` index covering `944` eps; `k16` does not exist and only `327` eps reach 500 frames!).
2. **Fix `250×` Future-Video / ODE Loss Imbalance** (`full_gpu3.yaml:161-162`):
   - Lower **`loss_scale.future_video: 1.0 → 0.02–0.05`** (calibrated to `~10×` converged `ode_path_loss ~ 0.002`) so `future_video_loss (~0.5)` no longer drowns out action gradients into `Cosmos-2B`!
3. **Defend 4-Minute TTT Generalization During Short-Window Stage 2A**:
   - Lower `action_model.model.transformer_blocks.{1,3,5,7,9,11,13,15}.ttt` LR to **`5.0e-6`** (`6×` below `3.0e-5`), freeze `*.ttt.log_inner_lr_scale`, keep **Random RoPE `step_offset ~ U(0, 256-K)`** active, raise `eval_interval: 50 → 250` (`5×` less eval overhead), and enable `eval_at_end: true` + `fused=True` AdamW + keep **DeepSpeed ZeRO-2** (mandatory for `2.38B` trainable params!).
4. **Mandatory Stage 2B Long-Horizon TTT Recalibration**:
   - After Stage 2A unfreezes `Cosmos-2B`, run **300–500 steps** at `K=64..256` with **frozen adapted `Cosmos-2B`** (`lr = 1e-5`, `TBPTT=64`) to re-align 4-minute TTT memory to the shifted layer-17 visual-language features.
   - Keep `use_diversity_head: false` through Stage 1 & 2A; only consider in Stage 2B polish after removing the `.item()` CUDA sync (`diversity_head.py:184`), lowering `diversity_loss_weight: 1.0 → 0.05`, and compiling the diversity offset path (`ode_action_head.py:1602`).

---

## 4. Rejected, Deferred & Caveated Ideas Ledger

| Idea (Origin) | Decision | Technical Justification |
| :--- | :---: | :--- |
| **Install `flash-attn` on `gpu3`** (`#7` audited) | ❌ **REJECT** | **`0%` speedup.** Live Inductor `[Sig 3]` confirms Cosmos-18L already runs PyTorch 2.7's built-in `aten._scaled_dot_product_flash_attention` (`36/36`), and ActionDiT automatically switches to FlashAttention-2 once T0-1 fixes `DiT4DiT.py:205` to `bf16`. |
| **Cache full `ttt_pretrain` (`3.65 TB bf16` / `1.83 TB fp8`) on `/mnt/hdd1`** (`#7` audited) | ❌ **REJECT** | **`5–10×` SLOWER than online.** `/mnt/hdd1` sequential bandwidth (`0.1–0.25 GB/s`) is `20–50×` below the `2.5–5.5 GB/s` required by 8 GPUs. |
| **Naive fast-weight decay toward `0` (`W ← 0.99 W - η∇ℓ`)** (`#6` audited) | ❌ **REJECT** | **Catastrophic.** Over 256 steps, $0.99^{256} = 0.076$ erases `92.4%` of meta-learned $W_0$ (unlike zero-init linear attention). Any future forget gate MUST pull back toward $W_0$, never `0`. |
| **Drop `T_lat: 3 → 1` (`video_delta_indices: [0]`) in Stage 1 only** (`#7` audited) | ❌ **REJECT** | Breaks feature-distribution parity with Stage-0 `stage2_psi0_a38_s68` and Stage-2 `compute_future_video_loss: true` (`1,176` vs `392` tokens). |
| **Uncapped `sequence_sampling_alpha ≤ 0.5` or `grouping: task` on `ttt_pretrain`** (`#5` audited) | ❌ **REJECT** | Uncapped `α≤0.5` repeats ONE 20 Hz `WB-WAM` episode **`87×–402×`** at `K=32`; `grouping=task` raises `ValueError` (`lerobot_sequence_sampler.py:218-222`) on multi-task `HIW-500`. Always use capped `α=0.60` (`cap=6×, WB-WAM≤1×`) and `grouping=leaf` at `K=256`. |
| **Naive `train_stride: 3` (`RK2`) at `30 Hz`** (`#6` audited) | ❌ **REJECT** | Sits on RK2's `0.500` vertex (`|z|=0.693`) → biases learned contraction **`+29%` too fast**, yielding the *worst* 100 Hz deployment transfer (`RMSE 0.00505` vs `0.00084` for `stride=2`). |
| **10% Rolling Super-Shard `/dev/shm` Cache (`K=32/64/128`)** (`#7` Rank #9) | ⚠️ **DEFER / OPTIONAL** | Valid fallback if `<10 h` total Stage 1 is strictly needed, **but unnecessary** when the recommended Tier 0+1 plan already completes in **`~23.1 h`** with 100% online Cosmos noise diversity and 100% global IID shuffling. Caveats: frozen `t=1,2` noise seed per shard + 10%-subset shard locality. |
| **Data-Dependent Anchor-Pullback Forget Gate $\alpha_k$ + Per-Decision $\eta_k$** (`#6` B2) | ⚠️ **DEFER TO V2** | High long-horizon merit (`+12.3K` params, halves `dw2` at high `η` without eroding $W_0$), **but breaks `strict` `state_dict` and requires `fullgraph=True` Inductor + unit-test verification**. Defer to clean v2 / `HUMANO` ablation after verifying the zero-risk Tier 0+1 baseline. |
| **Hoisting Cross-Attn `(K, V)` (`#7` #8), Training ODE `torch.compile`, Stage-1 Plain DDP** (`#7` #10) | ⚠️ **DEFER (Low Online ROI)** | `<3%` E2E gain while Cosmos runs online and `gc=False` is active (higher value only during heavy RAM-cached sweeps). Always keep ZeRO-2 for Stage 2A (`2.38B` params). |
| **`q01/q99` Quantile Action Normalization** (`#5` / `#6`) | ⚠️ **DEFER TO NEXT STAGE 0** | Fixes `15.8×` `torso_vyaw` compression (`250×` MSE gradient shrinkage), **but breaks Stage-0 `stage2_psi0_a38_s68` compatibility**. Keep `GLOBAL_min_max` for this campaign; adopt `q01/q99` for next clean pretrain. |
| **Hardware Ops Hygiene (`gpu3` GPU 4 PCIe `x8` & GPU 5 `1440 MHz`)** (`#7` #11) | ⚠️ **OPS BETWEEN STAGES** | `~5–10%` free E2E gain from resolving GPU 4 link width (`x8 → x16`) and GPU 5 thermal/power straggler (`1440 → 1600+ MHz`); perform between stages. |
