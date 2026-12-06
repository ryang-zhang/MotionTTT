# MotionTTT-ODE 4 分钟长上下文从头训练规划与结果记录（`gpu3` 8× RTX A6000，Tier 0/1 升级版）

- **制定 / 升级时间**：2026-12-06（已合入 side-question 交叉审计总方案 `optimization_master_plan.md` 全部 Tier 0 优化与 TensorBoard 双写）
- **主训节点**：`gpu3`（`8× NVIDIA RTX A6000 48 GB`, Driver `580.196.07`, CUDA `13.0`）
- **隔离工作区**：`gpu3:/mnt/ssd2/ruiyangz/Yuming`（软链 `/home/ruiyangz/Yuming`，`/mnt/ssd2` 可用 `417 GB`）
- **专属环境**：`gpu3:/mnt/ssd2/ruiyangz/Yuming/.venv`（独立 `uv` Python 3.10 + `PyTorch 2.7.0+cu128` + `torchcodec 0.4.0+cu128` + `DeepSpeed 0.18.4` + `tensorboard 2.20.0`，绝不修改 `/home/ruiyangz/motionwam/` 与 `/home/ruiyangz/miniconda3/`）
- **实时可视化**：**TensorBoard + W&B 双写**（`tb_yuming` 常驻 `gpu3:127.0.0.1:6006`，每 10 步实时 flush 到 `<output_dir>/tb_logs`）

---

## 一、设计目标与已落地的 Tier 0 核心修复（零新增 `state_dict` 键）

1. **跳过 Stage 0，Stage 1 起原生联合预训练 `TTT + ODE`**：
   - 起点复用 Stage 0 `stage2_psi0_a38_s68/final_model/pytorch_model.pt`（加载 `1,728` 个共享键：Cosmos-2B `1,492` + ActionDiT `232` + `state_encoder 4`）。
   - 全程输入 `ActionDiT + 8×TTT` 严格为 **17 个纯净 token**（`16 reg + 1 state`），冻结 Cosmos-2B（L17 提前退出，仅跑前 18/28 层），解冻全部 `action_model`（`197.88M` 参数）。
2. **4 分钟物理上下文换算与 RK2 步长修正（T0-5）**：
   - `ttt_pretrain` 绝大多数子集为 **`30 Hz`**，在 `anchor_stride = 30` 下 **1 决策步 = `1.0 s`**，**`K = 256` 严格覆盖 `256 s ≈ 4.27 min`**。
   - 已将 `train_hz: 30.0` 且 **`train_stride: 2` / `infer_stride: 2`**（$\Delta t_c = 0.0667\text{ s}$，将原 `stride=5` 的 `+62.6%` RK2 收缩过冲压至 `+2.3%`，100 Hz 部署误差降 `3–6×`）。
3. **运行效率 Tier 0 打包提速（实测在线提速 `~1.62×`，单步 `5.6–6.2 s → ~3.45 s`）**：
   - **T0-1**：`DiT4DiT.py:205, 581` 对 `is_ode_head` 开启原生 `bf16` autocast（解锁 FlashAttention-2 与 BF16 Tensor Core；ODE 积分与损失内部仍全 FP32）；静默 DeepSpeed 冗余外部 autocast 警告。
   - **T0-2**：`Cosmos25.py` Wan2.1 单帧 `WanCausalConv3d → F.conv2d` 数学等价快路径（实测严格 IEEE-FP32 `T=1 max_abs = 5.15e-5`，`T=5` 回退 `0.000e+00`，WanVAE FLOPs 降 `2.86×`）。
   - **T0-3**：`K=8 / 32 / 64` 关闭 `gradient_checkpointing: false`（`bf16` 下显存稳压 `13–28 GiB`）。
   - **T0-4**：`Cosmos25.py` 向量化 `uint8` 传输 + GPU `uint8 → bf16 [-1, 1]` 归一化（实测 `max_abs = 1.19e-7`，PCIe 带宽减 `4×`）。
   - **T0-8**：Rank-0 TTT 诊断降频至每 `100` 步（`ttt_diagnostics_frequency: 100`），标量损失保持每 `10` 步写 TensorBoard + W&B。
4. **训练质量与防过拟合 Tier 0 打包修复**：
   - **T0-6（唤醒 33.08M TTT 参数）**：修复 `ttt_layer.py:223, 667` 双行 FP32 `inner_lr` 与快权重更新（彻底根治 BF16 `0.10009765625` 死区），`ttt_gate_init: 0.02`（20× 初始梯度），并将 8 个 `TTTLayer` 独立拆入 `1.0e-4` 学习率组（已验 13 组差分 LR）。
   - **T0-7（执行窗聚焦 + 抗离群速度监督）**：`[0:30)` 权重 `2.0`、`[30:50)` 权重 `0.5` + `Huber(pos, δ=0.15)` + `0.03 × Huber(v3, δ=1.0)` + `init_action_loss_weight: 0.02` + `dropout: 0.05`（Stage 1.1–1.3）。
   - **T0-8（封顶源均衡采样）**：`sequence_sampling_alpha: 0.60` + `max_oversample_ratio: 6.0` + `WB-WAM-Self-Collected: 1.0`（防止 20 Hz 数据过采样，同时将 Dex3 与头部监督提升 `2.3–4.5×`）。
   - **Step 300 Eval 修复**：修复 `train.py:990` `eval_anchor_indices` CUDA Tensor 直接转 NumPy 报错，并已同步至 `gpu4`。

---

## 二、渐进式 4 分钟全流程训练课程表（`gpu3` 8× RTX A6000，Tier 0 + Tier 1 升级版）

> **核心变更**：改用恒定决策预算的连续 **WSD 课程**（`7,150` 步，`~14.2M` 决策；Stage 1.1–1.4 末段 `decay=0`，仅在 Stage 1.5 做最终 20% Cosine 衰减至 `0.05×`），全 Stage 1 实测级总耗时从原未优化的 `~118–130 h` 压缩至 **`~26.7 h`（纯在线） / `~23.1 h`（`K=256` `/dev/shm` 缓存）**！

| 阶段 | $K$（物理时长） | 采样与混合策略 | `gpu3` 8 卡配置 (`B×8×GA=GB`, `gc`, `tbptt`) | 步数 (`warm / stab / dec`) | 学习率 (`ODE` / `TTT` / `Reg` / `DiT`) | 预估单卡显存 | 预估耗时（8×A6000） | 配置文件（`DiT4DiT/config/real_robot/`） |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1.1** | **`K = 8`** (`8 s`) | `padhalf` + 封顶 `α=0.60` (`cap=6×, WB≤1×`) | `8×8×1=64` (`gc=F`, `None`) | **`3,800`** (`180 / 3620 / 0`) | `1e-4 / 1e-4 / 5e-5 / 2e-5` | **`15.3 GiB`**（实测） | **`~4.8 h`**（实测 `~4.6 s/it`） | `dit4dit_g1_dex3_head_wbc_ttt_ode_k8_gpu3.yaml` |
| **Stage 1.2** | **`K = 32`** (`32 s`) | `padhalf` + 封顶 `α=0.60` (`cap=6×, WB≤1×`) | `8×8×1=64` (`gc=F`, `None`) | **`1,600`** (`80 / 1520 / 0`) | `5e-5 / 5e-5 / 3e-5 / 2e-5` | `~24–28 GiB` | **`~6.1 h`** (`~13.8 s/it`) | `dit4dit_g1_dex3_head_wbc_ttt_ode_k32_gpu3.yaml` |
| **Stage 1.3** | **`K = 64`** (`1.07 m`) | `padhalf` + 封顶 `α=0.60` (`cap=6×`) | `4×8×2=64` (`gc=F`, `64`) | **`900`** (`45 / 855 / 0`) | `2e-5` 统一 (`wd=5e-4`) | `~26–30 GiB` | **`~6.9 h`** (`~27.6 s/it`) | `dit4dit_g1_dex3_head_wbc_ttt_ode_k64_gpu3.yaml` |
| **Stage 1.4** | **`K = 128`** (`2.13 m`) | Tier 1: `75% K=128 + 25% K=32` 回放 | `4×8×2=64` (`gc=T`→Tier1流式`F`, `64`) | **`400`** (`30 / 370 / 0`) | `2e-5` 统一 (`wd=1e-3`) | `~28–34 GiB` | **`~5.0 h`** (`~44.9 s/it`) | `dit4dit_g1_dex3_head_wbc_ttt_ode_k128_gpu3.yaml` |
| **Stage 1.5** | **`K = 256`** (`4.27 m`) | Tier 1: `65% K=256(s=15) + 35% K=32` 回放 | `2×8×2=32` (`gc=T`→Tier1流式`F`, `64`) | **`450`** (`30 / 330 / 90→0.05`) | `1.5e-5` 统一 (`wd=1e-3`) | `~26–38 GiB` | **`~5.1 h`**（`/dev/shm` **`~1.4 h`**） | `dit4dit_g1_dex3_head_wbc_ttt_ode_k256_gpu3.yaml` |
| **Stage 1 合计** | **`8 s → 4.27 min`** | 均衡 38-DoF + 4.27m 长上下文 | 全程 `bf16` ZeRO-2 + TB/W&B | **`7,150 steps`** | 连续 WSD | `<38 GiB` | **`~26.7 h`（或 `~23.1 h`）** | 相比未优化基线 `117.7 h` 提速 **`4.4–5.1×`** |
| **Stage 2A** | **`K = 4`** (`50 Hz`, `simple-24-v20`) | 全量联合微调（解冻 Cosmos-2B） | `4×8×2=64` (`gc=T`, `stride=3`) | `5,242` (`524` warmup, cosine) | `Cosmos 1e-5 / TTT 5e-6 / DiT+ODE 3e-5` | `~34–40 GiB` | `~10–16 h` | `dit4dit_g1_dex3_head_wbc_ttt_ode_full_gpu3.yaml`（已修 50Hz/`K=4`/`fv=0.03`） |
| **Stage 2B** | **`K = 64~256`**（长程回炉） | 冻结适配后 Cosmos-2B，重对齐 4 分钟 TTT | `tbptt=64` | `300~500` | `1e-5` | `~25–34 GiB` | `~1–3 h` | 下游长程任务必做 |

> **Stage 1.1 运行期间（3.6 小时内）并行补齐的 Tier 1 工程项**：
> 1. `video.py` / `lerobot_sequence_dataset.py` 单次打开批量视频解码 + 跳过 padding anchor（`K=256` 解码提速 `11–16×`，`K≥64` 前必做）；
> 2. 流式分块 TBPTT（`C=64` 每块就地 `.backward()` + ZeRO-2 双卡梯度等价单测，锁定 `K=128/256/512` 显存恒定 `<28 GiB`）；
> 3. `K=128/256` 多尺度回放混合、`K=256` `start_stride=15` 索引扩增与可选 `/dev/shm` `int8` 缓存；
> 4. Random RoPE `step_offset ~ U(0, 256-K)` 增强 + 批量 `eval_action_model` 视觉特征预提取。

---

## 三、已完成基线与前置验证成果（归档）

| 验证项 | 验证环境 | 结果摘要 | 状态 |
| :--- | :--- | :--- | :---: |
| **ODE 架构融合与 Stage 1–4 优化** | `gpu4` & `gpu3` `Yuming/.venv` | **46/46 ODE 单测通过（A6000 `sm_86`）**，推理 `4.11 ms`（`13.95×` vs FM），训练 `3.01–3.81×` 编译提速 | ✅ DONE |
| **Tier 0 数值等价与回归验证** | `gpu3` RTX A6000 `Yuming/.venv` | WanVAE `Conv2d` (`T=1: 5.15e-5`, `T=5: 0.0`)、GPU `uint8→[-1,1]` (`1.19e-7`)、TTT BF16 `inner_lr` 梯度非零、封顶 `α=0.60` 采样 (`WB-WAM=1.00×`)、13 组差分 LR (`8×TTT=33.08M @ 1e-4`)、TensorBoard `SummaryWriter`、46/46 ODE + 22/22 Sampler 逻辑测试全通过 | ✅ DONE |
| **HUMANO 本地评测基准** | `m10` `/mnt/nvme2/ruiyangz/Benchmark4TTT/HUMANO` | 100 任务 × 8 套件 + Isaac Sim 4.5 + GEAR-SONIC + Colab 镜像全部闭环通过 | ✅ DONE |

---

## 四、训练进度与完成结果记录表（Live Results Tracker）

| 阶段 | 状态 | 启动时间 | 完成时间 | `run_id` | 步数（当前/总计） | `ode_path_loss` | `ode_init_loss` | `step0 / end MSE` | `ode_vel_rms` | `boundary_jump` | 峰值显存/卡 | 单步耗时 | 最终 Checkpoint 路径 | 备注 |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Stage 1.1 (`K=8`, 基线首跑归档)** | 🛑 已中止（发现 TTT 饥饿 + Step 300 Bug） | `2026-12-06 11:09` | `11:48` | `motionttt_ode_stage1_k8_padhalf_qknorm_ditb_gpu3_20261206_110924` | `300 / 5657` | `0.00408–0.00849` | `0.0224–0.0259` | `6.92e-5 / 0.0171` | `0.0265–0.0423` | — | `13.17 GiB` | `~5.6–6.2 s/it` | 废弃（被 Tier 0 取代） | 验证了基线收敛与 5 项 Tier 0 问题（FP32 ActionDiT / TTT 饥饿 / stride=5 / Step 300 Eval Bug），已全修 |
| **Stage 1.1 (`K=8`, Tier 0 + TB)** | 🚀 运行中 (`tmux: ode_k8` + `tb_yuming:6006`) | `2026-12-06 13:07` | 预计 `~18:00` | `motionttt_ode_stage1_k8_tier0_qknorm_ditb_gpu3_20261206_130748` | `23 / 3800`（实时） | `0.00408`（Step 20） | `0.2963`（Step 20） | `6.55e-5 / 0.0175` | `0.0413`（max `0.161`） | 待首轮 Eval（Step 300） | **`15.30 GiB`** | **`~4.6 s/it`** | `/mnt/ssd2/ruiyangz/Yuming/checkpoints/motionttt_ode_stage1_k8_tier0_qknorm_ditb_gpu3_20261206_130748` | TensorBoard 31 项指标实时落盘（`4.2 KB`）；`head_valid_count=800` 首现；`grad_norm=0.220`、8 层 TTT `1e-4` 组生效；CPU RSS 降至 `5.43 GB` |
| **Stage 1.2 (`K=32`, Tier 0/1)** | ⬜ 待启动 | — | — | `motionttt_ode_stage1_k32_padhalf_qknorm_ditb_gpu3_*` | `0 / 1600` | — | — | — | — | — | — | — | 待生成 | 承接 Stage 1.1 `final_model` |
| **Stage 1.3 (`K=64`, Tier 0/1)** | ⬜ 待启动 | — | — | `motionttt_ode_stage1_k64_padhalf_qknorm_ditb_gpu3_*` | `0 / 900` | — | — | — | — | — | — | — | 待生成 | 承接 Stage 1.2 `final_model` |
| **Stage 1.4 (`K=128`, Tier 0/1)** | ⬜ 待启动 | — | — | `motionttt_ode_stage1_k128_tbptt64_padhalf_qknorm_ditb_gpu3_*` | `0 / 400` | — | — | — | — | — | — | — | 待生成 | 75% K=128 + 25% K=32 回放 + 流式 TBPTT |
| **Stage 1.5 (`K=256`, 4.27m)** | ⬜ 待启动 | — | — | `motionttt_ode_stage1_k256_tbptt64_padhalf_qknorm_ditb_gpu3_*` | `0 / 450` | — | — | — | — | — | — | — | 待生成 | 65% K=256(s=15) + 35% K=32 回放，终端衰减至 `0.05×` |
| **Stage 2A (`simple-24-v20`)** | ⬜ 待启动 | — | — | `motionttt_ode_stage2_simple24_full_k4_gpu3_*` | `0 / 5242` | — | — | — | — | — | — | — | 待生成 | `50 Hz`, `stride=3`, `K=4`, `future_video=0.03`, `TTT LR=5e-6` |
| **Stage 2A (`HUMANO`)** | ⬜ 待启动 | — | — | `motionttt_ode_stage2_humano_*` | — | — | — | — | — | — | — | — | 待生成 | 训完同步至 `m10` 本地闭环评测 |

---

## 五、TensorBoard 实时看图与 `gpu3` 常用运维命令

### 1. 本机打开 TensorBoard（`tb_yuming` 已常驻 `gpu3:6006`）

在本机 macOS 终端执行端口转发：
```bash
ssh -N -L 6006:127.0.0.1:6006 gpu3
```
随后在浏览器打开：**`http://127.0.0.1:6006`**，即可实时查看所有 `ode_path_loss`、`ode_init_loss`、`ode_vel_rms`、`ode_step0_mse`、`ode_step_end_mse`、`ode_boundary_jump_ratio`、`ttt/gate_abs_mean`、`ttt/inner_lr_mean`、`learning_rate/*` 与 `mse_score` 曲线。

### 2. 训练日志与 8 卡监控

```bash
# 查看实时训练输出与 tmux 会话
ssh gpu3 'tmux ls'
ssh gpu3 'tmux capture-pane -pt ode_k8 -S -40'
ssh gpu3 'tail -n 30 /mnt/ssd2/ruiyangz/Yuming/logs/stage1_1_k8.log'

# 查看 8 卡实时利用率与显存
ssh gpu3 'nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv'

# 隔离核查（学长目录修改数必须为 0）
ssh gpu3 'find /home/ruiyangz/motionwam -mmin -60 -type f | wc -l'
```
