# MotionWAM Real-Time Inference & Async G1 Deployment

面向 **Unitree G1（双臂 + Dex3 灵巧手 + 2-DOF 头部舵机 + SONIC 全身控制）** 的 38 维 **MotionWAM (`DiT4DiT` = `Cosmos-Predict2.5-2B` + `ActionDiT`)** 纯代码推理部署包。

核心特性：
- **零编译、严格数学等价推理加速（RTX 5080 / 5090 通用）**：全程**不依赖 `torch.compile`** 与任何自定义 C++/CUDA 扩展，换机冷启动仅 **`~0.85 s`**，显存仅 **`5.26 GiB`**（远低于 16 GB 5080 上限）。
- **零相位滞后异步调度器（默认 `H=50, R=32, S=28, O=4, K=6`）**：参考 Long-WAM `Schedule(H, R, S)` 消除换块相位滞后，支持 **`50hz_interp`（50 Hz 线性插值）** 与 **`30hz_native`（30 Hz 原生直发）** 一键切换，带 `K=6` 同相位余弦融合与非阻塞宽限期（保护 SONIC 300 ms 看门狗）。

---

## 实测性能与等价性（本地 RTX 5080 16 GB，`task_gray_001`）

| 版本 | 单次推理延迟（P50 / P95） | ZMQ RTT（P50 / P95） | 显存（`nvidia-smi`） | `task_gray_001` 20 块 `chunk50 MAE` |
| :--- | :---: | :---: | :---: | :---: |
| 原始 9 帧补零像素基线 | `120.85 ms` / `121.80 ms` | — | ~`5.8 GiB` | `0.035317 rad` |
| 单帧因果 VAE 基线（`--no_fast_inference`） | `80.7 ~ 84.8 ms` / `90.8 ms` | `79.7 ~ 89.4 ms` / `92.2 ms` | `5.12 ~ 5.70 GiB` | `0.035060 rad` |
| **当前默认（7 项等价加速 + 原生单图 CUDA Graph）** | **`30.31 ms` / `30.75 ms`** | **`30.90 ms` / `31.54 ms`** | **`5.26 GiB`** | **`0.035040 rad`**（`-0.000015`） |

- **逐层严格等价（同随机噪声）**：
  - 9 帧补零 VAE vs 单帧因果 VAE + 18 层 Cosmos：`vl_embs` **`max_abs_diff = 0.00000000`**（逐位一致）；
  - Fast Eager vs 原生单图 `CUDA Graph`：**`max_abs_diff = 0.000e+00`**；
  - 端到端 38 维反归一化动作均值差仅 **`0.00032 rad`（`0.018°`）**（纯来自 `ActionDiT` 的 TF32 累加顺序）。

### 包含的 7 项严格等价推理优化
1. **`ActionDiT` 权重常驻 FP32**：消除推理时 `autocast(float32)` 每步将 152M `bf16` 参数动态转 `fp32` 的 `+19.7 ms` 损耗。
2. **静态 Prompt 18 层文本 KV 显存预缓存**：消除每帧 `10.0 ms` 的 102.8 MB CPU→GPU 拷贝、`crossattn_proj` 与 18 层文本 K/V 投影。
3. **`ActionDiT` 跨 4 步去噪 `vl_embs` Cross-Attention K/V 复用**：4 步 Euler 循环外只算 1 次（省 75% Cross-Attn 投影）。
4. **静态 AdaLN / 固定时间步 / 位置编码 / Mask 预计算**：Cosmos 54 组 AdaLN 与 ActionDiT 4 步时间步调制表启动算一次常驻显存。
5. **Self-Attention QKV 权重合并（加载后动态构建）+ 零 `autocast(cache_enabled=False)` 推理快路径**（不改写磁盘 checkpoint，`load_state_dict(strict=True)` 100% 兼容）。
6. **Pinned Memory `uint8` 图像直传（150 KB）+ 原生零编译单图 `torch.cuda.CUDAGraph` 捕获**（`[VAE + Cosmos + ActionDiT]` 单图 replay，每次调用前真随机刷新噪声）。
7. **卸载不用的 `vae.decoder`（省 `139.8 MiB` 显存）+ `cudnn.benchmark = True` + 因果 3D VAE 单帧 `T=1` 扁平化编码**。

---

## 目录结构

```text
.
├── DiT4DiT/                                  # 模型框架与零编译快路径
│   └── model/
│       ├── framework/
│       │   ├── base_framework.py
│       │   ├── DiT4DiT.py                    # enable_fast_inference() 入口
│       │   └── fast_inference.py             # Pinned uint8 + 原生 CUDA Graph 引擎
│       └── modules/
│           ├── vlm/{Cosmos25.py,cosmos_fast_ops.py,prompt_cache.py}
│           └── action_model/{ActionDiT.py,flow_matching_head/cross_attention_dit.py}
├── deployment/model_server/
│   ├── server_policy_g1_dex3_head.py         # 38-D ZMQ REP 推理服务端（默认 port 5558）
│   └── tools/{msgpack_numpy.py,zmq_policy_server.py}
├── client/
│   ├── motionwam_async_scheduler.py          # 零相位滞后异步调度器（H=50, R=32, S=28, O=4, K=6）
│   ├── run_motionwam_g1_client.py            # G1 ZMQ + DDS 异步控制客户端（50Hz/30Hz 双模式）
│   ├── run_motionwam_g1_client.sh            # 客户端启动封装
│   └── start_motionwam_g1_controller.sh      # 独立 SONIC C++ 控制器启动脚本
├── examples/Real_G1/eval_files/
│   ├── g1_dex3_head_inference.py             # 34-D state / 38-D action 协议与反归一化
│   ├── eval_task_gray_offline.py             # 离线 ZMQ 回放 + R/S/K 异步连续性评估
│   └── verify_fast_inference_equiv.py        # 静态审计 + 等价性 + 延迟 + 显存一键校验
├── server_task_gray_zmq.sh                   # 服务端启动脚本
├── setup_model_paths.py                      # 新机器一键改写 model/config.yaml 路径
├── precompute_prompt_embeds.py               # 新任务指令离线预计算 prompt_embeds.pt
└── requirements.txt
```

---
