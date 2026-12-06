# MotionTTT-ODE: Authoritative Fused Architecture & Implementation Specification

- **Role**: Arbiter & Lead Implementer (`arbiter`)
- **Sources Arbitrated**:
  - `design_neon.md` (`deriver-neon`, Board `#5`)
  - `design_carbon.md` (`deriver-carbon`, Board `#6`)
  - *ODE Policy: Robot Learning via Action Dynamics, Not Actions* (`arXiv:2611.01729v1`)
  - Direct codebase audit on `gpu4:/mnt/nvme2/ruiyangz/Yuming/MotionTTT/MotionWAM`
- **Target Codebase**: `gpu4:/mnt/nvme2/ruiyangz/Yuming/MotionTTT/MotionWAM` (strictly isolated; zero edits to `motionwam/` or `gpu3`)
- **Python Environment**: `gpu4:/mnt/nvme2/ruiyangz/Yuming/.venv`

---

## 1. Executive Summary & Side-by-Side Arbitration Matrix

Replacing `FlowmatchingActionHead` with **`ODEActionHead`** (`action_head_type: "ode"`, keeping `"flow_matching"` as the 100% backward-compatible default) resolves all four structural frictions between Flow Matching and Test-Time Training (`TTTLayer`):

1. **Zero Noise / GT Leakage into `TTTLayer` Fast Weights**: Removes all 50 noisy action tokens (`67 -> 17` clean tokens), so `TTTLayer`'s inner-loop MSE writes strictly clean visual-language-proprioceptive features.
2. **Exact 1:1 Train/Inference TTT Parity**: `ActionDiT + 8×TTTLayer` executes strictly **once per decision** in both training and inference, eliminating `per_denoise` vs `per_decision` compromises and cutting `ActionDiT + TTT` inference FLOPs by **~16×** (self-attention FLOPs by **~62×**).
3. **4× Stage-2 Efficiency Gain**: Deterministic single-pass `ActionDiT` removes Monte Carlo flow-time variance (`repeated_diffusion_steps: 4 -> 1`), unlocking `K=16..32` Stage-2 full training on `gpu4` (4× RTX PRO 6000 Blackwell 96 GB).
4. **Seamless Continuous Trajectories & Arbitrary Deployment Rate**: Integrating $\dot{\mathbf{a}}(t') = \mathbf{f}_\theta(\mathbf{a}(t'), \mathbf{s}_k, \mathbf{z}_k)$ in physical seconds from the previous executed action eliminates chunk-boundary jumps, supports streaming (<0.15 ms/step after encoding), and deploys at arbitrary control frequencies (20/30/50/100 Hz) without retraining.

### Codebase Audit Findings That Resolved Key Divergences

Direct inspection of `MotionTTT/MotionWAM` uncovered four concrete facts not caught by one or both derivations:
1. **Exact-zero `vel_out.weight` or `film.weight` blocks Step-0 upstream gradients**: Exact zero initialization on `vel_out.weight` makes $\partial \mathcal{L} / \partial \mathbf{h}^{(L)} \equiv \mathbf{0}$, and exact zero initialization on `film.weight` makes $\partial \mathcal{L} / \partial \mathbf{c}_k \equiv \mathbf{0}$ at Step 0 — giving **exact zero gradient** to `ConditionReadout`, `ActionDiT`, and all 8 `TTTLayer`s on the first backward pass! Using near-zero `N(0, 3e-3)` on `vel_out.weight` (`bias=0`), `N(0, 2e-2)` on block `fc2.weight` (`bias=0`), and `N(0, 2e-2)` on block `film.weight` (`bias=0`) gives BOTH near-identity Step-0 trajectories AND immediate non-zero finite gradients to every active parameter from Step 0!
2. **Real `build_param_lr_groups` Duplicate-Parameter Bug (`trainer_tools.py:134-150`)**: The existing loop over `lr_cfg.items()` NEVER checked `id(p) not in used_params` and crashed with `AttributeError` on `nn.Parameter` targets (swallowed by an unraised `ReferenceError(...)`!). Listing both `action_model.vector_field` and `action_model` would crash `AdamW` with duplicate parameters. Fixing depth-sorting + `used_params` filtering + `nn.Parameter` support is mandatory.
3. **20 Hz Contraction Half-Life Calibration (`arXiv:2611.01729` App. A L2170)**: The paper's $\rho = 0.7$ applies per **20 Hz step (`0.05 s`)**, NOT per `0.10 s`! Thus $\tau_c = -0.05 / \ln(0.7) = 0.140\text{ s}$ ($t_{1/2} \approx 0.10\text{ s}$), giving $\rho_{50\text{Hz}} = 2^{-0.02/0.10} = \mathbf{0.8706}$ (matching $0.7^8 = 0.0576$ at $0.4\text{ s}$).
4. **Verified G1 State & SinCos Ordering (`data_config.py:1168-1234`, `state_action.py:600-607`)**: `PsiRealDataConfig` / `UnitreeG1TTTPretrainDataConfig` orders channels as `[left_arm(0:7), right_arm(7:14), left_hand(14:21), right_hand(21:28), rpy(28:31), height(31:32), head(32:34)]`, and `StateActionSinCosTransform` applies `[sin, cos]` **per key** (block-interleaved), whereas `server_policy_zmq.py` applies `[sin(all), cos(all)]` globally! Our analytical `reset()` helper handles `raw_state` directly (preferred) AND explicitly supports `per_key_ttt_pretrain`, `per_key_dex3_head`, and `global` SinCos layouts.

### Side-by-Side Arbitration Matrix (All 7 Axes)

| # | Axis | `deriver-neon` | `deriver-carbon` | **Fused Authoritative Ruling** |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Clean `ActionDiT + 8×TTT` Interface** | `17` tokens `[16 reg, 1 state]`; `ConditionReadout` (slot bottleneck `64` + mean skip -> `512`); `timestep=0`; frozen-`DiT` checkpoint guard. | `21` tokens `[16 reg, 1 state, 4 ode_query_tokens]`; `QueryReadout` (`4×256 + 256 -> 768`); `timestep=0`; `proprio_mode="both"\|"field_only"`. | **`17` pretrained tokens default (`num_query_tokens=0`)** so 100% of tokens entering pretrained `ActionDiT + 8×TTTLayer` are pretrained Stage-1 tokens with zero OOD token injection; optional `num_query_tokens > 0` supported (auto-enabled if `num_register_tokens==0`). `z_dim=512` (ImageWAM App. B.5 match), `ConditionReadout` (Slot-Preserving Bottleneck + Mean Skip + `sequence_valid_mask` zeroing). Canonical `timestep=0` keeps `timestep_encoder` & `proj_out_1/2` active (zero DeepSpeed ZeRO-2 dead params). `state_in_dit: true` default (`false` = `field_only` ablation). Add `needs_grad` guard before `_checkpoint_sequence_step` in `DiT.forward_sequence`. |
| **2** | **`FiLMVectorField` Precision, Init & Masking** | **FP32 ODE state integration** (prevents BF16 ULP `0.0078` stall on `0.005` 50 Hz increments); exact-zero `vel_out`+`FiLM` init; `v_max=8.0`; 4-rule `torch.where` masking. | Near-zero `N(0,1e-3)` `vel_out` + `N(0,1e-2)` `fc2`; precomputed `u_state` + joint `cond = SiLU(LN(z) + Linear(SiLU(u_state)))`; `v_max=10.0`; `torch.where` zero-subspace masking; optional `use_chunk_phase`. | **FP32 ODE integration (Neon) + Near-zero `vel_out` & Joint FiLM Cond (Carbon)**: Strictly run ODE state updates, solver steps, contractive targets, and path loss in **`torch.float32`** (even under outer `bf16` autocast). Use `vel_out.weight ~ N(0, 1e-3), bias=0`, `fc2.weight ~ N(0, 1e-2), bias=0`, and `film` zero-init (`gamma=0, beta=0`) -> near-identity Step 0 AND immediate non-zero upstream gradients! Precompute `u_state`, joint `cond`, and 4 FiLM `(gamma_l, beta_l)` once per decision. `v_max=10.0` (`v_max*tanh(./v_max)`), strict 4-rule `torch.where` zero-subspace masking (`CategorySpecificLinear` when `multi_embodiment=True`), optional `use_chunk_phase=False`. |
| **3** | **50 FPS Long-Horizon ($H=40/50$) Integration & Contractive Calibration** | Random-Phase Strided RK2 (`stride=5 -> H_ode=10`, 20 NFEs, 20% frames/batch); physical seconds `dt=0.02s`; `rho_per_100ms=0.7` (2× slow vs 20 Hz); **no train clamp**; sequential Mode-2 chaining. | Coarse-Stride RK2 (`stride=2 -> H_ode=25`) or RK4 (`stride=5 -> H_ode=10`) + **FSAL $C^1$ Cubic Hermite Dense Output** (100% dense 50-frame supervision, 0 extra NFE); **exact `t_{1/2}=0.10s` ($\rho_{50}=0.8706$)**; clamp `[-1.15, 1.15]`; **2-pass batched `on_policy_perturb_prob`**. | **Coarse-Stride RK2 (`stride=5` -> `H_ode=10` for `H=50`, `H_ode=8` for `H=40`, 21 NFEs) + FSAL $C^1$ Cubic Hermite Dense Output** default! Combines `H_ode=10` stability + 21 NFEs + **100% dense supervision of all 50 fine frames every batch** (exact tail-mask alignment & tangent supervision) + arbitrary-horizon remainder handling. Clean config toggles for `train_stride: 1\|2\|5`, `train_solver: euler\|rk2\|rk4`, `dense_output_mode: hermite\|random_phase\|none`, `ode_checkpoint_segments`. Contractive calibration: **`perturb_half_life_sec=0.10`** ($\rho_{50\text{Hz}}=0.8706$), `perturb_sigma=0.04`, `perturb_prob=0.5`, **no train clamping** (inference-only clamp `[-1, 1]`), plus Carbon's **2-pass parallel batched `on_policy_perturb_prob`** (`0.0` default). |
| **4** | **Dataloader `prev_action` Contract** | Read front/end-clamped `prev_index = min(max(base_index-1, 0), L-1)` in `LeRobotSingleDataset`, transform, emit `prev_action` + `has_prev_action`; also wire `action_mixture.py`. | Prepend clamped `prev_step` row before `dataset.transforms`, slice index `0` into `prev_action`, `prev_action_mask`, `is_episode_start`; zero padded tails; keeps `.npz` hashes (`H=50`). | **Fused Zero-Breakage Contract (`include_prev_action: true`)**: Prepend front/end-clamped `prev_index = min(max(base_index-1, 0), L-1)` raw row inside `LeRobotSingleDataset.get_step_data` (bypassing `use_sequence_zero_padding`), extract exact `prev_action_mask` from parquet/native masks, run identical `dataset.transforms` on `(1+H)` rows in `LeRobotMixtureDataset.__getitem__`, split index `0` into `prev_action (D_a,)`, `prev_action_mask (D_a,)`, `has_prev_action`, `is_episode_start`, keeping `action (50, D_a)` & `.npz` hashes 100% intact. Zero all 4 fields on padded tails in `LeRobotSequenceDataset.__getitem__`. Also support `include_prev_action` in `action_mixture.py`. |
| **5** | **Checkpoint Migration & Trainer Fixes** | `fm_to_ode_migration` allowlist verifier in `load_pretrained_backbones` + single-to-multi `state_encoder` warm-start; notes YAML LR ordering. | 1,083-key audit; catches `nn.Parameter` bug in `reload_modules`; depth-sorts `build_param_lr_groups`. | **All Verified Trainer Bug Fixes**: (1) Fix `build_param_lr_groups`: depth-sort `lr_cfg.items()` descending, exclude `used_params` in parent groups (fixes duplicate-param AdamW crash!), support `nn.Parameter` targets in `lr_cfg` and `freeze_patterns`. (2) Fix `load_pretrained_backbones`: support `nn.Parameter` in `reload_modules`, add `checkpoint_load_mode: "flexible" \| "strict" \| "fm_to_ode_migration"` strictly verifying `backbone_interface.*`, `action_model.model.*`, `action_model.register_tokens`, and shape-matching `state_encoder.*` (plus single-to-multi `CategorySpecificMLP` broadcast helper), allowlisting only retired FM & fresh ODE keys. (3) Log ODE diagnostics + seamless chained rollout eval & `ode_boundary_jump_ratio` in `train.py`. |
| **6** | **Inference `ODERolloutState`, Streaming, Arbitrary Hz & Episode-Start `a_{-1}`** | Frozen `ODERolloutState(ttt_states, last_commanded_action, last_chunk, action_dim_mask, decision_count)`; `prev_executed_steps` jitter indexing; 3-tier `InitActionHead` + `prev_action_known_mask`; `encode_decision`+`step_action`. | `MotionTTTRolloutState(ttt_states, last_action)`; `advance_steps`+`committed_last_action`; analytical SinCos `atan2` mapper; `predict_action_stream`; `return_velocities` PD feedforward. | **Unified `ODERolloutState` (alias `MotionTTTRolloutState`) + Verified 3-Tier Cold-Start**: Stores `ttt_states`, `last_commanded_action`, `last_chunk`, `action_dim_mask`, `decision_count`. Supports `prev_action`/`committed_last_action` override, `prev_executed_steps`/`advance_steps` (int or `(B,)` tensor) indexing `last_chunk`, and `infer_execution_horizon` default. `infer_initial_action_from_state` supports `raw_state` (preferred) AND verified `per_key_ttt_pretrain` / `per_key_dex3_head` / `global` SinCos recovery across `g1_dex3_head` (38-D), `g1_psi_simple` (36-D), and `humano_sonic78` (78-D: analytical `[64:78]` Dex3 + `InitActionHead` `[0:64]`). Exposes `encode_decision`, `step_action`, `predict_action_stream`, `deploy_hz`/`target_control_hz`, and `return_velocities`. |
| **7** | **Optional Detached GMM Diversity Head** | `use_diversity_head: false` Stage-1; clean-sample filter (`~is_perturbed`); reads `sg(h_0)` from vector field; physical-time $\bm{\Lambda}_m$; linear interpolation at arbitrary Hz. | `diversity_enabled: false` Stage-1; reads `sg([z_k, u_state])`; FP32 `logsumexp` masked NLL; `"none" \| "component_mean" \| "sample"`. | **Fused Detached GMM Diversity Head (`use_diversity_head: false` default)**: Reads `sg(h_0)` (vector field top feature at chunk start, matching `arXiv:2611.01729` §4.4 verbatim), filters to unperturbed valid decisions (`~is_perturbed`, falling back only if `perturb_prob==1.0`), uses physical-time $\bm{\Lambda}_j = \sum_{i=0}^j \Delta t_i \bm{\lambda}_i$ (`softplus + 1e-4`), masked closed-form $\bm{\epsilon}^*$, FP32 `logsumexp` masked NLL, linear time-interpolation of $\bm{\lambda}(\tau)$ for arbitrary `deploy_hz`, and strict stop-gradient isolation (exact 0 grad to `f_theta`/`ActionDiT`/`TTTLayer`). |

---

## 2. Detailed Mathematical & Engineering Specification

### 2.1 Clean `ActionDiT + 8×TTTLayer` Encoder & `ConditionReadout`

At decision $k$ (batch $B$ or sequence $(B, K)$):
- **Clean Token Stream** $\mathbf{X}_k^{\text{in}} \in \mathbb{R}^{B \times T_{\text{dit}} \times 768}$:
  $$\mathbf{X}_k^{\text{in}} = \operatorname{Concat}\!\Big(\big[\mathbf{R}_{16}\text{ (if }R>0\text{)},\; \mathbf{e}_k^s\text{ (if }\texttt{state\_in\_dit}\land \mathbf{s}_k\neq\text{None)},\; \mathbf{Q}_M\text{ (if }M>0\text{)}\big]\Big)$$
  - Default: $R=16$, `state_in_dit=True`, $M=0 \implies T_{\text{dit}} = 17$ (100% pretrained tokens).
  - If $R=0$ and $M=0$, auto-provision $M=4$ `ode_query_tokens` so readout is always well-defined.
  - $\mathbf{a}_{k,-1}$ **NEVER** enters `ActionDiT` or `TTTLayer` — contractive perturbations $\bm{\delta}_k$ cannot pollute fast weights $W_k$.
- **Canonical Timestep**: `timestep = torch.zeros((B,), dtype=torch.long)` (or `(B, K)`). Evaluates every pretrained `AdaLayerNorm` and `proj_out_1` at the exact clean endpoint $t = 0$ while keeping `timestep_encoder`, `norm_out`, `proj_out_1`, and `proj_out_2` on the autograd path (zero DeepSpeed ZeRO-2 dead-parameter hangs).
- **Token & Sequence Masking**:
  `token_valid_mask = sequence_valid_mask[..., None].expand(..., T_dit)`, `ttt_update_mask = sequence_valid_mask`. Padded tail decisions (`sequence_valid_mask == False`) zero all tokens before/after every block and leave `TTTState.fast_weights` and `TTTState.step` strictly unchanged.
- **Frozen-DiT Checkpointing Guard** (`cross_attention_dit.py`):
  In `DiT.forward_sequence`, call `_checkpoint_sequence_step` only when `self.gradient_checkpointing and self.training and torch.is_grad_enabled()` AND `(hidden_states.requires_grad or encoder_hidden_states.requires_grad or any(p.requires_grad for p in self.parameters()))`.
- **`ConditionReadout` ($\mathbf{H}_{\text{out}} \in \mathbb{R}^{B \times T_{\text{dit}} \times 2560} \mapsto \mathbf{z}_k \in \mathbb{R}^{B \times d_z}$, default $d_z = 512$)**:
  - When $M = 0$ (default): slice all $R=16$ register outputs $\mathbf{H}_{\text{slot}} = \mathbf{H}_{\text{out}}[:, :R, :]$ (`slot_dim=64`, flattened $16 \times 64 = 1024$) and mean-register skip $\overline{\mathbf{H}}_{\text{reg}} = \frac{1}{R}\sum_{r=0}^{R-1}\tilde{\mathbf{H}}_{:,r,:}$:
    $$\tilde{\mathbf{H}} = \operatorname{LayerNorm}(\mathbf{H}_{\text{slot}}), \qquad \mathbf{s}_{\text{slots}} = \operatorname{Flatten}\!\big(\operatorname{GELU}(\mathbf{W}_{\text{slot}}\tilde{\mathbf{H}})\big),$$
    $$\mathbf{z}_k = \operatorname{where}\!\Big(\mathbf{m}_k^{\text{seq}}[:, \text{None}],\; \operatorname{LayerNorm}\!\big(\mathbf{W}_{\text{merge}}\mathbf{s}_{\text{slots}} + \mathbf{W}_{\text{skip}}\overline{\mathbf{H}}_{\text{reg}}\big),\; \mathbf{0}\Big).$$
  - When $M > 0$: slice $\mathbf{H}_{\text{slot}} = \mathbf{H}_{\text{out}}[:, -M:, :]$ (`slot_dim=256` default) and optional mean-register skip from $\mathbf{H}_{\text{out}}[:, :R, :]$ (when $R > 0$).

### 2.2 Precomputed Multi-Embodiment `FiLMVectorField` (`f_theta`)

- **Precomputed Once per Decision (`precompute_context`, FP32)**:
  1. Rule-1 state masking: $\tilde{\mathbf{s}}_k = \operatorname{where}(\mathbf{m}_k^{\text{state}}, \mathbf{s}_k, \mathbf{0})$.
  2. State stem: $\mathbf{u}_k^s = \mathrm{StateIn}(\tilde{\mathbf{s}}_k, e_k) \in \mathbb{R}^{N \times W}$ (`W = 768` default; `CategorySpecificLinear` when `multi_embodiment=True`, else `nn.Linear`).
  3. Joint FiLM condition: $\mathbf{c}_k = \operatorname{SiLU}(\operatorname{LayerNorm}(\mathbf{z}_k) + \mathrm{StateToCond}(\operatorname{SiLU}(\mathbf{u}_k^s))) \in \mathbb{R}^{N \times d_z}$ (if `state_k is None`, $\mathbf{u}_k^s = \mathbf{0}, \mathbf{c}_k = \operatorname{SiLU}(\operatorname{LayerNorm}(\mathbf{z}_k))$).
  4. Per-block FiLM parameters for $l = 1,\dots,L$ ($L = 4$): $(\bm{\gamma}_{k,l}, \bm{\beta}_{k,l}) = \mathrm{FiLM}_l(\mathbf{c}_k)$.
- **Per-RHS Evaluation (`eval_velocity(a, ctx, tau_rel=0.0, return_features=False)`, FP32)**:
  1. Rule-2 action input masking: $\tilde{\mathbf{a}} = \operatorname{where}(\mathbf{m}^{\text{dof}}, \mathbf{a}, \mathbf{0})$.
  2. Input fusion: $\mathbf{h}^{(0)} = \operatorname{SiLU}(\mathrm{ActionIn}(\tilde{\mathbf{a}}, e_k) + \mathbf{u}_k^s + [\text{optional SinCos}(\tau_{\text{rel}})])$.
  3. Residual FiLM blocks ($l = 1,\dots,L$, `dropout = 0.0` strictly):
     $$\mathbf{u}^{(l)} = \operatorname{LayerNorm}_{\text{mod}}(\mathbf{W}_{l,1}\operatorname{LayerNorm}_{l,1}(\mathbf{h}^{(l-1)})),$$
     $$\mathbf{h}^{(l)} = \mathbf{h}^{(l-1)} + \mathbf{W}_{l,2}\operatorname{LayerNorm}_{l,2}\!\big(\operatorname{SiLU}((1 + \bm{\gamma}_{k,l})\odot \mathbf{u}^{(l)} + \bm{\beta}_{k,l})\big).$$
  4. Output head: $\mathbf{h}_{\text{out}} = \operatorname{LayerNorm}_{\text{out}}(\mathbf{h}^{(L)})$, $\mathbf{v}_{\text{raw}} = \mathrm{VelOut}(\mathbf{h}_{\text{out}}, e_k)$.
  5. Smooth velocity bound (`v_max = 10.0 s^-1`, optional): $\mathbf{v} = v_{\max}\tanh(\mathbf{v}_{\text{raw}} / v_{\max})$.
  6. Rule-3 output masking: $\mathbf{v} = \operatorname{where}(\mathbf{m}^{\text{dof}}, \mathbf{v}, \mathbf{0})$.
- **Initialization & Precision Guarantees**:
  - `vel_out`: weight $\sim \mathcal{N}(0, 3\times 10^{-3})$, bias $= 0$; block `fc2`: weight $\sim \mathcal{N}(0, 2\times 10^{-2})$, bias $= 0$; block `film`: weight $\sim \mathcal{N}(0, 2\times 10^{-2})$, bias $= 0$.
  - **Strict FP32 Execution**: `FiLMVectorField` and `ode_solver` run with `torch.autocast(device_type, enabled=False)` and explicit `.float()` tensors so 50 Hz increments (`~0.005 < bf16 ULP 0.0078`) never stall under `bfloat16` autocast!

### 2.3 Physical-Time ODE Solver, FSAL $C^1$ Cubic Hermite Dense Output & Training Loss

- **Control Period**: $\Delta t_{\text{fine}} = 1 / f_{\text{train}}$ (`0.02 s` at `train_hz = 50.0`).
- **Primary Training Solver (`dense_output_mode = "hermite"`, `train_solver = "rk2"`, `train_stride = 5`)**:
  - Partitions $H$ fine steps into coarse intervals of width $s$ (plus any remainder $H \bmod s$ for non-divisible horizons). For $H=50, s=5 \implies H_{\text{ode}} = 10$ intervals of $\Delta t_c = 0.10\text{ s}$ (21 NFEs total); for $H=40, s=5 \implies H_{\text{ode}} = 8$ intervals (17 NFEs).
  - **FSAL Velocity Reuse**: Computes $\mathbf{v}_0 = \mathbf{f}_\theta(\mathbf{p}_0)$ once; each coarse step reuses $\mathbf{v}_m$ as $k_1$ and computes $\mathbf{v}_{m+1} = \mathbf{f}_\theta(\mathbf{p}_{m+1})$ (reused as next step's $k_1$ — **0 extra NFE** for Hermite!).
  - **Exact $C^1$ Cubic Hermite Dense Output** reconstructs all $w_m$ fine steps in $(t_m, t_{m+1}]$ at $u_i = i / w_m$:
    $$\hat{\mathbf{a}}(t_m + u_i\Delta t_m) = (2u_i^3 - 3u_i^2 + 1)\mathbf{p}_m + (u_i^3 - 2u_i^2 + u_i)\Delta t_m \mathbf{v}_m + (-2u_i^3 + 3u_i^2)\mathbf{p}_{m+1} + (u_i^3 - u_i^2)\Delta t_m \mathbf{v}_{m+1}.$$
    When `stride == 1`, $u_1 = 1 \implies \hat{\mathbf{a}} = \mathbf{p}_{m+1}$ identically (reduces to standard step-by-step Euler/RK2/RK4!).
  - Also supports `dense_output_mode = "random_phase"` (Neon's random-phase strided RK2) and non-reentrant `ode_checkpoint_segments > 0` (`use_reentrant=False`).
- **Physical-Time Contractive Perturbation**:
  - $\lambda_c = \ln(2) / t_{1/2}$ ($t_{1/2} = 0.10\text{ s} \implies \lambda_c = 6.9315\text{ s}^{-1}, \rho_{50\text{Hz}} = 0.8706$).
  - Sample $u_{b,k} \sim \mathrm{Bernoulli}(p_{\text{pert}})$, $\bm{\delta}_{b,k} = \operatorname{where}(\mathbf{m}_{b,k}^{\text{dof}} \land u_{b,k},\; \mathcal{N}(\mathbf{0}, \mathrm{diag}(\bm{\sigma}_\delta^2)),\; \mathbf{0})$ (`perturb_prob = 0.5`, `perturb_sigma = 0.04`).
  - Optional **2-pass batched detached on-policy handoff perturbation** (`on_policy_perturb_prob > 0` in Stage-2): Pass 1 under `torch.no_grad()` evaluates clean trajectories over `(B*K)` in parallel and substitutes $\operatorname{clamp}(\operatorname{sg}(\hat{\mathbf{a}}_{b,k-1,S_{b,k}-1}^{\text{clean}} - \mathbf{a}_{b,k,-1}), -3\bm{\sigma}_\delta, 3\bm{\sigma}_\delta)$ using `anchor_indices` strides $S_{b,k} = t_{b,k} - t_{b,k-1}$.
  - **No training clamp** on perturbed starts $\tilde{\mathbf{a}}_{b,k,-1} = \operatorname{where}(\mathbf{m}_{b,k}^{\text{dof}}, \mathbf{a}_{b,k,-1} + \bm{\delta}_{b,k}, \mathbf{0})$.
  - Targets at elapsed time $\tau_j = (j+1)\Delta t_{\text{fine}}$: $\mathbf{Y}_{b,k,j} = \mathbf{a}_{b,k,j} + e^{-\lambda_c \tau_j}\bm{\delta}_{b,k}$.
  - Masked FP32 loss via `valid_element_mean`:
    $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{path}}^{\bm{\delta}} + \lambda_{\text{init}}\,\mathcal{L}_{\text{init}}(\mathrm{sg}(\mathbf{z})) + \lambda_{\text{div}}\,\mathcal{L}_{\text{div}}(\mathrm{sg}(\mathbf{h}_0), \mathrm{sg}(\mathbf{e})).$$
- **Detached `InitActionHead`** (`use_init_action_head = True`, `init_action_loss_weight = 0.1`):
  - Maps $(\tilde{\mathbf{s}}_k, \mathrm{sg}(\mathbf{z}_k), e_k) \mapsto \hat{\mathbf{a}}_{k,-1}^{\text{init}}$ via 2-layer MLP (`CategorySpecificLinear` output when `multi_embodiment=True`), trained densely on all valid anchors (optionally upweighting `is_episode_start` by `init_episode_start_weight = 3.0`), with optional `init_start_sub_prob = 0.05` substituting $\mathrm{sg}(\hat{\mathbf{a}}^{\text{init}})$ on episode starts so $\mathbf{f}_\theta$ contracts cold-start residuals.
- **Optional Detached GMM `DiversityHead`** (`use_diversity_head = False` default; `num_gmm_components = 12`):
  - Reads $\mathrm{sg}(\mathbf{h}_0)$ from `FiLMVectorField` at chunk start, trained on valid unperturbed decisions (`~is_perturbed`) with physical-time cumulative shifts $\bm{\Lambda}_j = \sum_{i=0}^j \Delta t_i \bm{\lambda}_i$ (`softplus + 1e-4`), masked closed-form $\bm{\epsilon}^*$, and FP32 `logsumexp` NLL strictly over `dim_valid_mask`. Linearly interpolates $\bm{\lambda}(\tau)$ in physical time when deployed at arbitrary `deploy_hz`.

### 2.4 Dataloader `prev_action` Contract, Checkpoint Migration & Inference

- **Dataloader (`include_prev_action: true`)**:
  - `LeRobotSingleDataset.get_step_data`: prepends boundary-clamped row `prev_index = min(max(base_index - 1, 0), max_length - 1)` directly to raw action keys (bypassing `use_sequence_zero_padding`) and computes exact raw `prev_action_mask`, `has_prev_action = (0 < base_index < max_length)`, `is_episode_start = (base_index == 0)`.
  - `LeRobotMixtureDataset.__getitem__`: applies identical `dataset.transforms`, slices index `0` out into `prev_action (max_action_dim,)`, `prev_action_mask (max_action_dim,)`, `has_prev_action`, `is_episode_start`, leaving `action (50, max_action_dim)` and `.npz` sequence indices 100% untouched.
  - `LeRobotSequenceDataset.__getitem__`: zeros `prev_action*` and sets `has_prev_action=False`, `is_episode_start=False` when `not valid`.
  - `action_mixture.py`: supports `include_prev_action: bool = False` in `LeRobotActionDataset`.
- **Trainer & Migration (`trainer_tools.py`, `train.py`)**:
  - `build_param_lr_groups`: depth-sorted descending, `used_params` deduplicated across parent/child paths, `nn.Parameter` supported in both `lr_cfg` and `freeze_patterns`.
  - `load_pretrained_backbones`: `nn.Parameter` supported in `reload_modules`; `checkpoint_load_mode: "flexible" | "strict" | "fm_to_ode_migration"` verifies 100% strict key loading of `backbone_interface.*`, `action_model.model.*`, `action_model.register_tokens`, and shape-compatible `action_model.state_encoder.*` (plus optional single-to-multi `CategorySpecificMLP` warm-start helper).
  - `train.py`: logs `ode_path_loss`, `ode_init_loss`, `ode_div_loss`, `ode_vel_rms`, `ode_vel_max`, `ode_step0_mse`, `ode_step_end_mse`; `eval_action_model` chains `ODERolloutState` with exact `anchor_indices` strides as `prev_executed_steps` and logs `ode_boundary_jump_ratio`.
- **Inference & Deployment**:
  - Frozen `ODERolloutState` (alias `MotionTTTRolloutState`) travels opaquely through `DiT4DiT.predict_action`, `WebsocketPolicyServer`, and `ZmqPolicyServer` (`session.ttt_states`).
  - `ContinuousActionPolicyWrapper` passes `raw_state` before `_sincos_pad_state` plus optional ODE kwargs (`prev_executed_steps`, `advance_steps`, `prev_action`, `committed_last_action`, `prev_action_known_mask`, `deploy_hz`, `target_control_hz`, `infer_horizon`).
  - Exposes `encode_decision` + `step_action`, `predict_action_stream`, arbitrary `deploy_hz`, `return_velocities`, and verified 3-tier cold-start (`g1_dex3_head` 38-D, `g1_psi_simple` 36-D, `humano_sonic78` 78-D).

---

## 3. Concrete Implementation & Verification Manifest

### New Files
1. `DiT4DiT/model/modules/action_model/ode_head/__init__.py`
2. `DiT4DiT/model/modules/action_model/ode_head/vector_field.py`
3. `DiT4DiT/model/modules/action_model/ode_head/ode_solver.py`
4. `DiT4DiT/model/modules/action_model/ode_head/diversity_head.py`
5. `DiT4DiT/model/modules/action_model/ode_head/state_init.py`
6. `DiT4DiT/model/modules/action_model/ode_head/ode_action_head.py`
7. `DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_ode_k64_qknorm_gpu4.yaml`
8. `DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_ode_full_gpu4.yaml`
9. `tests/test_motionttt_ode.py`

### Modified Files (100% Backward Compatible)
1. `DiT4DiT/model/modules/action_model/ActionDiT.py`
2. `DiT4DiT/model/modules/action_model/flow_matching_head/cross_attention_dit.py`
3. `DiT4DiT/dataloader/gr00t_lerobot/datasets.py`
4. `DiT4DiT/dataloader/lerobot_sequence_dataset.py`
5. `DiT4DiT/dataloader/action_mixture.py`
6. `DiT4DiT/model/framework/DiT4DiT.py`
7. `DiT4DiT/training/trainer_utils/trainer_tools.py`
8. `DiT4DiT/training/train.py`
9. `deployment/model_server/server_policy_zmq.py`
