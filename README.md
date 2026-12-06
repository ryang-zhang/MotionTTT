# MotionWAM / MotionTTT


## 目录

| 路径 | 内容 | 来源 |
| --- | --- | --- |
| [MotionWAM/](MotionWAM/) | 模型、数据加载、训练、机器人推理、测试及工具 | 原 `MotionWAM/MotionWAM/` |
| [MotionTTT/](MotionTTT/) | TTT 模型、序列采样、训练、推理服务、测试及工具 | 原 `MotionTTT/MotionWAM/` |
| [MotionWAM-Inference-Ultra/](MotionWAM-Inference-Ultra/)| 推理优化、Only Encoder 0、其余推理优化、推理服务、测试及工具 | 严格数学等价 |


安装依赖、训练和部署方法参阅各自 README 与 docs；子目录 README 保留了上游项目说明。


---

## `TTT-ODE` 分支说明（MotionTTT + ODE Policy）

本分支在 `MotionTTT/` 中集成了 **ODE Policy (`arXiv:2611.01729`)** 与全链路计算/训练优化（完全向后兼容原有 `action_head_type: flow_matching`）：

- **连续动力学动作头 (`MotionTTT/DiT4DiT/model/modules/action_model/ode_head/`)**：
  - 将 `ActionDiT + 8×TTTLayer (QK-Norm + Out-Norm)` 输入压缩至 17 个纯净 token（`16 register + 1 state`），消除 50 个加噪动作 token 对 TTT 快权重的污染；
  - `FiLMVectorField` + FP32 物理时间 RK2/Hermite 积分 + 收缩扰动 + 解耦 `InitActionHead` + 可选 GMM `DiversityHead`，支持流式推理与任意 `deploy_hz` 频率部署。
- **Stage-4 编译优化 & Tier-0 训练提速/质量修复**：
  - 消除 `TTTLayer` Dynamo 图中断实现 `fullgraph=True`（推理加速 `8.16–13.95×`，训练 ActionDiT+TTT 加速 `3.01–3.81×`）；
  - `DiT4DiT` ODE 分支 `bf16` autocast、WanVAE 单帧 `Conv3d → Conv2d` 数学等价快路径、GPU `uint8 → bf16` 预处理；
  - 双行 FP32 `inner_lr` 与快权重更新修复 BF16 死区、`30 Hz` `stride=2` 消除 RK2 收缩过冲、执行窗加权 Huber + 3 帧速度损失、封顶 `α=0.60` 源均衡采样、`TensorBoard + W&B` 双写。
- **4 分钟（`K=256 @ 30 Hz`）渐进训练配置与文档**：
  - 8 卡课程配置：`MotionTTT/DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_ode_{k8,k32,k64,k128,k256,full}_gpu3.yaml`
  - 隔离启动脚本：`MotionTTT/train_g1_dex3_head_ttt_ode_gpu3.sh`
  - 设计/评测/优化/训练规划文档：`MotionTTT/docs/ode/`
  - 单元测试：`MotionTTT/tests/test_motionttt_ode.py`
