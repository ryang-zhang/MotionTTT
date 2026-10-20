# MotionTTT SIMPLE 双版本评测

独立入口：`/home/ruiyangz/eval/run_motionttt_eval_A.sh` 和 `/home/ruiyangz/eval/run_motionttt_eval_B.sh`。

默认 checkpoint：

```text
/mnt/ssd2/ruiyangz/motionwam/MotionTTT/MotionWAM/ckpts_simple_24_v20_full/motionttt_simple_24_v20_joint_full_k4_20261018_113430/checkpoints/steps_3190_pytorch_model.pt
```

## 手动启动

GPU 0 推理、GPU 1 仿真（两脚本的默认选择）：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval_A.sh
bash /home/ruiyangz/eval/run_motionttt_eval_B.sh
```

GPU 1 推理、GPU 2 仿真（两个脚本都支持）：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval_A.sh --policy-gpu 1 --sim-gpu 2
bash /home/ruiyangz/eval/run_motionttt_eval_B.sh --policy-gpu 1 --sim-gpu 2
```

A 固定运行 `per_decision`，默认端口 22086；B 固定运行 `per_denoise`，默认端口 22087。各自自动创建带时间戳的独立输出目录 `data/evals_motionttt/steps1682_A_*`、`steps1682_B_*`，也可通过 `--output` 指定目录。GPU 参数、端口和其他评测参数都可继续传入；同版本多个实例可用 `--port` 指定不同端口。

原联合入口也可按顺序运行两个版本并自动汇总配对结果：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval.sh \
  --output /home/ruiyangz/eval/SIMPLE/data/evals_motionttt/steps1682_ab
```

任务全集为 16 个任务。四个已知 prompt 差异（BendPickAndPlace、OpenFaucet、PickAndBendPlace、XMovePick）已逐个核对；前三个原先固定拦截的任务已放行，XMovePick 确认沿用正确的 episode-task 输入。选择全部 3 个 level、每级 10 episodes 时，每个版本计划运行 48 个配置、480 条轨迹；两个版本合计 960 条。实际 level 和条数以环境文件或命令行参数为准，真实缓存缺失或其他运行错误仍单独记录。

BendPickAndPlaceTeleop 已解除拦截，策略逐字使用训练/episode 指令 `bend to grasp the cracker box and drop it in the basket.`，继续使用离线文本缓存。保存的旧环境 language 仅作为差异证据保留，成功判定仍为放入篮子。先手动运行 A 版、level 0 的一个完整 episode：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval_A.sh \
  --tasks G1WholebodyBendPickAndPlaceTeleop-v0 --levels 0 --episodes 1
```

命令使用 A 版环境文件中的 checkpoint 和动作调度，默认保存视频并创建独立输出目录。添加 `--dry-run` 可只检查配置，不启动模型或仿真。

2026-10-20 初始朝向修正：BendPickAndPlace 的旧出生朝向为 yaw=-90°，eval 参考首帧及首次实际 rollout 都朝向沙发；训练轨迹 `simple-24-v20/episode_000096` 的首帧正对桌子。此任务改为 yaw=0°（机器人前方 +X 朝向桌子），出生位置与物体位置沿用 metadata。当前 SpatialDR 使用任务的 `robot_orientation_region` 设置朝向，因此只修正该任务的配置，不改写数据文件。reset 日志输出实际出生位姿；任务源码纳入运行指纹。此前错误朝向的结果与修正后的结果应使用独立输出目录。

OpenFaucetTeleop 已解除拦截，逐字使用训练/episode 指令 `turn the faucet` 和已有离线缓存。旧环境 language `move forward to the faucet and open it` 保留为差异证据。训练轨迹 `simple-24-v20/episode_000977` 和 eval level 0 episode 0 的参考首帧均正对水龙头，保存的机器人和水龙头出生位姿相同，因此沿用现有初始位姿和水龙头打开判定。先手动运行 A 版、level 0 的一个完整 episode：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval_A.sh \
  --tasks G1WholebodyOpenFaucetTeleop-v0 --levels 0 --episodes 1
```

PickAndBendPlaceMP 已解除拦截，逐字使用训练/episode 指令 `pick up the cracker box, turn 180, and drop it in the cushion.` 和已有缓存。训练视频 `simple-24-v20/episode_001368` 约 19.4 秒，右手抓盒后转身、经过门口、走到宠物垫并将盒子移到垫子上方；目标是场景中的 cushion。旧环境 language 仍描述 table1/table2，保留为差异证据。训练与 eval 参考首帧均朝向桌上盒子，保持现有出生位姿及 MP 控制链。按用户要求，成功判定已恢复旧版：盒子接触 world 且没有手部接触即 reward=1，不再检查垫子水平范围；尚未确认这就是数据采集时的精确版本。只运行启动/CPU 检查，实际 rollout 由用户手动验证：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval_A.sh \
  --tasks G1WholebodyPickAndBendPlaceMP-v0 --levels 0 --episodes 1
```

XMovePickTeleop 沿用训练/episode 原文 `move forward to pick up the cracker box` 和已有离线缓存；旧环境 language `bend to pick up the {}` 保留为差异证据。该任务本来没有固定拦截，动作逻辑或出生朝向沿用现有设置。训练视频 `simple-24-v20/episode_002190` 约 4.52 秒，机器人朝向茶几、靠近后右手抓盒；eval 参考首帧也朝向茶几，两者保存的出生位置均为 `[-0.8, 0, 0]`、朝向为 identity。成功判定按用户要求改为默认严格 `reward > 0.48`；reward 仍为目标抬升高度除以 0.1 米，因此对应抬升超过约 4.8 厘米，恰好 0.48 不算成功。任务源码已纳入运行指纹，复跑使用新输出目录。手动验证一个完整 episode：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval_A.sh \
  --tasks G1WholebodyXMovePickTeleop-v0 --levels 0 --episodes 1
```

默认保存视频。命令行仍保留 boundary 预取作为兼容默认：预测窗口 50、每组执行 32 步、组内执行完 22 步后异步预测。当前 A/B 环境文件使用 overlap 调度，即固定每 30 步重新预测，同时保留整个 50 步预测队列供执行。全量评测使用各任务本身的 episode 时长限制，仿真动作时序仍为 50 Hz。

### Boundary 预取（兼容模式）

从第 0 步计数，第一次同步预测并执行其前 32 步；在第 22 步的观测上异步请求下一组 50 步，到第 32 步切换时丢弃新预测的前 10 步，从索引 10 起执行 32 步，即 `actions[10:42]`。随后在第 54、86…步启动预测，第 64、96…步切换。首个预测间隔为 22 步，此后为 32 步；TTT 时间 RoPE 仍按策略决策计数，每次完成预测只推进一步。

### Overlap 异步重规划（A/B 当前配置）

`ASYNC_MODE=overlap EXECUTE_STEPS=30 RTC_COMMIT_STEPS=3 RTC_SOFT_COMMIT_STEPS=7` 的时序如下：

```text
第 0 步  : 同步预测 50 步，立即开始执行 actions[0:50]
第 30 步 : 用第 30 步画面异步预测下一组 50 步，同时继续执行旧队列
第 31 步 : 实测约 0.23 秒的推理延迟下预测完成，切换并丢弃 actions[0:1]
           该步执行新 chunk 的 actions[1]，即全局第 31 步
           actions[1:3] 保持旧计划，actions[3:10] 在生成时余弦衰减到新预测
第 60 步 : 再次用第 60 步画面启动异步预测
```

这里 `EXECUTE_STEPS` 在 overlap 模式下表示固定重规划间隔（30），而不是每个 chunk 的截断长度；活动队列可以执行完整 50 步。RTC 在第 30 步取旧 chunk 的 `actions[30:40]` 作为 10 步参考窗口：前 3 步（索引 0–2）是硬 committed prefix，后 7 步（索引 3–9）使用余弦权重，从完全采用旧计划逐渐释放到新预测。若第 31 步切换，前 1 步已经被执行并裁掉，剩余索引 1–2 保持旧计划，索引 3–9 逐步过渡，第 40 步开始完全采用新 chunk 的生成结果。

Soft RTC 仍发生在去噪过程中，而不是在最终执行动作上做事后插值。客户端切换时只清除旧队列，并按实际完成时刻裁掉已执行的新 chunk 前缀。若预测在第 `s` 步完成，切换后剩余硬约束为 `max(0, RTC_COMMIT_STEPS - (s - 30))`，剩余软约束为 `max(0, RTC_COMMIT_STEPS + RTC_SOFT_COMMIT_STEPS - max(s - 30, RTC_COMMIT_STEPS))`。

预测完成得越晚，丢弃的新 chunk 前缀越长；若它跨过旧 chunk 的第 50 步，预测已经过期，评测会明确报错而不会回放陈旧动作。以当前约 0.3 秒的 P99 推理延迟，正常情况下会在远早于队列耗尽时完成。

原 MotionWAM 入口是 `/home/ruiyangz/eval/run_motionwam_eval_rh32_tmux.sh`，使用 `PSI0_ACTION_HORIZON=32 PSI0_PREFETCH_REMAINING=10`，MP/Teleop 分别调用 `Psi0Agent`、`Psi0DecoupledWbcAgent`。MotionTTT 直接继承这两个控制器，复用其入队、关节映射、导航命令和 WBC 调用；控制器本身不做额外动作插值。MotionTTT overlap 的平滑来自服务端 RTC committed prefix，客户端只负责按实际完成时刻裁掉已执行的前缀。预取包装另外保留 TTT session 清理、严格错误检查及对齐统计。

若请求到边界还没完成，则阻塞等待，等待期间不调用 `env.step`，不会额外重复旧动作。异步请求失败直接报错，不悄悄另发一次新观测预测。episode 结束或 reset 前会等待未完成请求并丢弃其结果，然后关闭旧 session、重置新 episode 的 TTT 状态。

`--execute-steps` 在 boundary 模式默认 32，`--prefetch-start-step` 默认 22。异步参数必须确保跳过重叠部分后仍有完整执行窗口（默认 50−10=40 ≥ 32）；例如 50/40/28 会被拒绝。A/B 对照应使用同样的窗口与调度设置。需要同步对照可追加 `--sync-inference`；恢复旧的同步 50/30 则使用 `--sync-inference --execute-steps 30`。overlap 模式使用 `--async-mode overlap --execute-steps 30`，此时 `--prefetch-start-step` 不再参与调度。命令行和 `EXECUTE_STEPS`、`PREFETCH_START_STEP`、`ASYNC_MODE` 环境变量均优先于默认值。

`--rtc-commit-steps` 表示硬约束步数，`--rtc-soft-commit-steps` 表示其后的余弦衰减步数；两者之和是服务端从旧 chunk 截取的参考窗口。约束是 `0 < rtc-commit-steps < 50`、`0 <= rtc-soft-commit-steps < 50` 且 `execute-steps + rtc-commit-steps + rtc-soft-commit-steps <= 50`。overlap 当前使用 `3 + 7 = 10`；训练配置的 20 步相邻窗口重叠是参考窗口上限，而当前实测推理通常只跨 1 个控制步，因此缩短 RTC 窗口以便更早采用新预测。命令行和 `RTC_COMMIT_STEPS`、`RTC_SOFT_COMMIT_STEPS` 环境变量均优先于默认值。

两个入口默认开启三项推理优化：

1. Cosmos 在 `extract_layer=17`（第 18 层）捕获特征后退出，跳过剩余 10 层和未使用的最终输出。
2. 使用当前 checkpoint 的 `crossattn_proj` 权重，将每个精确 prompt 的投影结果缓存在 GPU；加载权重后清空投影缓存，再按需生成。
3. 对全部 TTT fast weights 的有限值检查在 GPU 上合并，仅最后一次读取结果，保留 NaN/Inf 错误检查。

这些设置只应用于评测运行时，训练配置和 checkpoint 不变。为开启特征提前退出，运行时 `compute_future_video_loss=false`；仍保留训练的 `video_delta_indices` 和 `action_video_freq_ratio`，保证输出 latent 画布仍为 9 帧。4 次动作去噪、A/B 记忆更新方式和 fp32 expert/fast weights 不变。

`runtime_config.yaml` 记录实际 Cosmos 设置，`server_info.json` 的 `inference_optimizations` 记录三项开关。需要关闭这三项模型优化的基线时，在任一入口追加 `--no-inference-optimizations`，并使用新的输出目录；该开关同时进入运行清单和续跑指纹。它不关闭下面的 HTTP 服务优化。

HTTP 服务默认使用持久连接，并设置 TCP_NODELAY，避免小响应的延迟 ACK 等待。所有连接上的策略调用都交给同一个持久推理线程，因此断线重连或重试也能复用该线程的 Torch/CUDA 运行环境。每个 episode 的 TTT 状态仍由原来的 session 管理，原有决策顺序、相同请求重试和失败不提交规则继续生效。

请求指纹仍使用 SHA256 校验图像、state、instruction 和 history；数组按 dtype、shape 和连续原始字节计算，字典键顺序归一化，避免为计算指纹再次将整张图像转成 Base64/JSON。客户端请求和动作响应的格式不变。`server_info.json` 中的 `http_optimizations` 记录这些设置。

只检查任务和 prompt，不加载模型：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval.sh --dry-run
```

短程检查：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval.sh --smoke \
  --output /home/ruiyangz/eval/SIMPLE/data/evals_motionttt/my_smoke
```

`--smoke` 默认只跑正常的 BendPickMP、OpenTrashCanTeleop，level 0，每个版本各 1 episode，episode 上限 90 步。50 FPS 视频含初始帧时约 91 帧、1.82 秒。这种截断测试仅验证接入流程，不能用于评估任务成功率。

可选参数示例：

```bash
# 只运行 B；使用单独的输出目录。
bash /home/ruiyangz/eval/run_motionttt_eval.sh --modes per_denoise \
  --output /home/ruiyangz/eval/SIMPLE/data/evals_motionttt/steps1682_B

# 调整 GPU、端口、任务、level 或条数。
bash /home/ruiyangz/eval/run_motionttt_eval.sh --policy-gpu 2 --sim-gpu 3 --port 22087 \
  --tasks G1WholebodyBendPickMP-v0 --levels 0 --episodes 2 \
  --output /home/ruiyangz/eval/SIMPLE/data/evals_motionttt/subset_ab
```

独立脚本各自汇总对应版本的成功率；联合入口在一个输出目录内运行两版时，会生成完整的配对比较。

## 两个版本的定义

| 模式 | 同一决策的四次去噪 | 决策结束后保留的记忆 |
| --- | --- | --- |
| A：`per_decision` | 都从相同的历史记忆 W 出发 | 最后一次候选，包含一次更新 |
| B：`per_denoise` | 每次接着上一次的候选 fast weights 更新 | 四次连续更新后的结果 |

两版的时间 RoPE 都按机器人决策计数：四次去噪使用相同时间位置，决策完成只推进一步。B 连续传递的是 fast weights。每个 episode 独立重置 8 个 TTT layer 的记忆；训练 K=4 不会触发推理时每四次决策重置。

两版使用相同 checkpoint、task-level/episode 初始化、随机种子、去噪次数和动作执行窗口。每条轨迹和每次决策的策略随机种子均明确生成；重试同一决策返回缓存结果，不重复更新记忆。

## 输出、日志和视频

指定的输出目录下：

```text
steps1682_ab/
  run_manifest.json             # checkpoint SHA256、配置/统计/cache/code 指纹与设置
  report.json                   # 成功率、实际覆盖率、逐任务/level 结果和配对比较
  summary.jsonl                 # 各 task-level 配置的完成/错误状态
  per_decision/
    runtime_config.yaml         # 运行时路径映射后的配置
    server_info.json
    server.log
    jobs/<task>/dr-level-<n>/
      result.json               # 配置状态、进程退出码、完成条数
      episodes.jsonl            # 各 episode 的成功、步数、prompt、TTT 计数
      launcher.log
      eval_latest.log
      motionttt/.../*.mp4       # MP 视频（中间还包含 task/level/episode 目录）
      motionttt_decoupled_wbc/.../*.mp4  # Teleop 视频
  per_denoise/
    ...
```

跟踪当前模式服务日志，例如：

```bash
tail -f /home/ruiyangz/eval/SIMPLE/data/evals_motionttt/steps1682_ab/per_decision/server.log
```

仿真细节见当前 `jobs/<task>/dr-level-<n>/eval_latest.log`，启动器会打印当前任务和日志位置。只重新汇总已有结果：

```bash
bash /home/ruiyangz/eval/run_motionttt_eval.sh --summarize \
  /home/ruiyangz/eval/SIMPLE/data/evals_motionttt/steps1682_ab
```

`report.json` 分别给出 A/B 的成功率和有效轨迹覆盖率，并按相同 task、level、episode 配对，统计 A 单独成功、B 单独成功、共同成功、共同失败及配对成功率差。基础设施/模型错误与 preflight 错误单列。检查错误不进入有效 rollout 成功率分母；全量计划与实际覆盖率同时保留。四个已知文本差异已核对，当前没有按任务名固定拦截的 prompt 错误。

`episodes.jsonl` 额外记录 `inference_schedule`（包括实际 `rtc_commit_steps`、`rtc_soft_commit_steps` 和参考窗口长度）、各组的 `chunks`（观测步数、切换步数、跳过行数、切换后剩余 hard/soft 步数、TTT 步数），以及 `prefetch` 的触发/消费/丢弃事件和边界等待耗时。`decisions` 包含 episode 提前结束时已经发出但未消费的推测请求，`consumed_decisions` 只统计已开始执行的动作组；未消费结果在关闭旧 session 前丢弃。

## 停止与续跑

前台按 Ctrl-C，启动器会停止当前仿真和 policy server 的进程组并退出。

使用同一配置、同一代码、同一输出目录，增加 `--resume`：

```bash
# 独立 A 的续跑；替换为该次运行实际打印的目录，GPU 等参数保持相同。
bash /home/ruiyangz/eval/run_motionttt_eval_A.sh \
  --output /home/ruiyangz/eval/SIMPLE/data/evals_motionttt/steps1682_A_实际时间戳 --resume

# 联合入口的续跑。
bash /home/ruiyangz/eval/run_motionttt_eval.sh \
  --output /home/ruiyangz/eval/SIMPLE/data/evals_motionttt/steps1682_ab --resume
```

续跑按 task-level 配置跳过已完整完成的任务。中断的配置整组重跑，其旧视频、日志和不完整统计移到该模式的 `incomplete/`，避免重复计数。修改模式、checkpoint、seed、条数、执行窗口或源码后需使用新的输出目录。

## 数据与加载规则

- 使用该次训练的 `config.yaml` 和 `dataset_statistics.json`，归一化 key 为 `g1_dex3_wbc`。
- 原始 state 32 维，按训练的分组顺序做 sin/cos 后得到 64 维，再补 4 个零到 68 维。
- 模型预测 38 维 action；缺少的头部两维在初始噪声及每次去噪更新后均屏蔽为零。有效前 36 维按训练 min/max 反归一化，并还原 SIMPLE 通道顺序。
- Cosmos 使用 bf16，action expert/TTT fast weights 保持 fp32。推理使用 no_grad，内部 TTT 梯度正常计算。
- 显式将 `/home/ruiyangz/motionwam` 映射到当前 `/mnt/ssd2/ruiyangz/motionwam`。原始训练配置、缓存 manifest 和 shard 均保留；缓存通过路径别名继续校验模型身份。
- BendPickAndPlaceTeleop、OpenFaucetTeleop、PickAndBendPlaceMP 使用已核对的 episode-task 指令，保留环境旧文本作为证据，已解除按任务名固定拦截；真实缓存缺失仍报 `PROMPT_CACHE_MISS`。其余任务保持已有的 episode-task 提示词来源，逐字使用缓存。
- XMovePick 已核对训练视频、初始位姿、缓存和拾取目标，继续逐字使用 `move forward to pick up the cracker box`；旧环境模板保留在 manifest 的 preflight 证据中。

## 验证说明

接入阶段的新增测试和相关 MotionTTT/文本缓存测试：53 passed、1 skipped。跳过项依赖失效旧路径下的本地预训练数据。原有 `test_training_config_is_dit_b_with_eight_ttt_layers` 期望预训练 YAML 的 K=4，当前该 YAML 为 K=16，因此该配置快照测试单独记录失败，未改动训练配置来迎合它；本次评测读取的实际 checkpoint 配置为 K=4。

SIMPLE 成功判定与视频相关回归：10 项通过。短程冒烟的实际结果见独立 smoke 输出目录；它与用户的全量运行目录分开。

优化前短程记录：`/home/ruiyangz/eval/SIMPLE/data/evals_motionttt/smoke_ab_verified_20261019`。使用 `--smoke --max-episode-steps 61`，A/B 的 MP、Teleop 共 4 条轨迹均正常完成，各执行 3 次策略决策，TTT 时间计数均为 3。12 段视频全部可解码，各 62 帧、1.24 秒。该目录保存的是修改前三项优化时的源码指纹，详见 `validation.json`；自动切换模式和已完成任务的续跑跳过行为在该版本通过验证。

三项优化的当前权重回放和耗时测试使用 `tools/benchmark_motionttt_inference.py`：

```bash
CUDA_VISIBLE_DEVICES=0 /home/ruiyangz/miniconda3/envs/ttt/bin/python \
  tools/benchmark_motionttt_inference.py --output /path/to/new_benchmark_directory
```

脚本在一张 GPU 上加载当前 checkpoint，对 BendPickMP、OpenTrashCanTeleop 的真实训练视频和配对原始 state 回放。每个 prompt 连续 8 次决策，分别测试 A/B 的基线、仅提前退出、再加投影缓存和全部三项；比较特征、归一化动作、还原动作及所有 fast weights，要求逐元素完全一致，并检查 TTT 时钟。计时阶段移除观测 hook，预热 10 次后采样 40 次；另测基线和三项全部开启时的本机 HTTP 往返，包含请求编码、缓存指纹、推理和响应解码。该脚本不启动仿真，不评估任务成功率。

2026-10-19 完成前三项模型优化时，`steps_1682` 的结果保存在 `/home/ruiyangz/eval/SIMPLE/data/evals_motionttt/inference_optimizations_20261019/results.json`（GPU 0，NVIDIA L40，PyTorch 2.7.0+cu128，未开启 TF32；此时尚未应用 HTTP 服务优化）：

| 测量（毫秒） | A 优化前 | A 三项开启 | B 优化前 | B 三项开启 |
| --- | ---: | ---: | ---: | ---: |
| 策略推理 P50 | 207.56 | 177.80 | 205.75 | 179.33 |
| 策略推理 P95 | 222.00 | 184.82 | 227.07 | 187.66 |
| 本机 HTTP 往返 P50 | 252.72 | 218.46 | 243.02 | 220.95 |
| 本机 HTTP 往返 P95 | 266.19 | 237.25 | 264.77 | 237.80 |

两个模式的三个优化组合均与各自基线逐元素完全一致，两个 prompt 各连续回放 8 次决策，比较特征、归一化/还原动作和每个组合的 512 个 TTT fast-weight 张量。每个 prompt 的时钟从 1 推进至 8；剩余 10 个骨干层的调用次数为零；两种 prompt 的投影总调用次数从 16 次降为 2 次。当前 checkpoint、原始训练配置和统计文件 SHA256 与优化前记录一致。

本轮相关测试为 66 passed、1 deselected（上面已记录的预训练配置快照测试）。A/B 两种 GPU 分配的 dry-run 均通过，每版仍为 39 个正常配置和 9 个已知 prompt 错误配置。性能数字来自预热后固定输入的短程回放，本机 HTTP 的 P95 仍超过 200 ms，不能据此保证实时 50 Hz 下 10 步的异步等待预算。

HTTP 服务优化的独立对照使用 `tools/benchmark_motionttt_http.py`，输入同一 checkpoint、两个真实视频及配对 state，分别回放优化前后服务的 A/B 模式。测试保存特征、归一化/还原动作和全部 fast weights 的逐元素对照；预热后采样 HTTP 往返、服务内策略调用和逐请求扣除策略调用后的开销，并额外测试每次请求强制重连的情况。参考服务快照位于 `/home/ruiyangz/eval/SIMPLE/data/evals_motionttt/http_optimization_20261019/serve_before.py`，仅供复现实验，不被评测入口调用。

HTTP 优化后的验证结果保存在 `/home/ruiyangz/eval/SIMPLE/data/evals_motionttt/http_optimization_20261019/verified/results.json`。两版各测试两个 prompt，每个 prompt 连续 8 次决策；特征、归一化/还原动作及每版 512 个 fast-weight 张量均与优化前服务逐元素完全一致。以下为 GPU 0 L40 上预热 10 次后采样 80 次的本机 HTTP 往返，单位毫秒：

| 版本 | P50 优化前 | P50 优化后 | P95 优化前 | P95 优化后 | 推理外平均开销，前→后 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 217.42 | 186.73 | 241.06 | 199.84 | 12.07 → 7.86 |
| B | 226.65 | 187.14 | 242.02 | 217.26 | 11.87 → 7.76 |

每次请求强制关闭连接的额外 40 次采样中，A/B 的完整请求 P50 为 190.27/190.70 ms，说明固定推理线程在重连后仍保留收益；P95 为 196.18/208.56 ms。中位延迟已经低于 200 ms，但长尾仍可能超过 200 ms，不能保证实时 50 Hz 下只有 10 步的等待预算。以上只验证固定输入的输出与耗时，没有运行闭环成功率评测。

本轮相关回归测试 68 passed、1 deselected（上述已知预训练配置快照测试）。新增检查覆盖原始字节指纹的身份保持、HTTP 连接复用、TCP_NODELAY、断线后的同一推理线程、重复请求不重复更新、推理异常不提交和服务关闭时线程退出。A/B 两种 GPU 分配的 dry-run 仍为每版 39 个正常配置和 9 个已知 prompt 错误配置。

50/40/30 异步队列的 CPU 回归检查：

```bash
/home/ruiyangz/eval/miniconda3/envs/simple/bin/python \
  /home/ruiyangz/eval/SIMPLE/scripts/test_motionttt_async.py
```

5 项测试、9 个场景通过，实际调用 MP 和 Teleop 的队列与通道映射，替换下游 WBC 实现以避免加载仿真。覆盖 0/30/70 预测、0/40/80 切换时动作逐步对齐，慢请求边界等待，episode 提前结束时丢弃未消费请求并清空旧 TTT session，预取错误不另发新观测预测，以及显式同步对照。图像缓冲区在提交后被复用时，服务端仍接收提交时的快照。

每条轨迹的 `steps` 是实际执行总步数；`chunks`/`prefetch.events` 中的 `executed_steps` 是该次切换入队的执行窗口大小，轨迹在窗口中途结束时，以 `steps` 为准。

异步实际短程验证保存在 `/home/ruiyangz/eval/SIMPLE/data/evals_motionttt/async_50_40_30_smoke_20261019`。A/B 的 MP、Teleop 共 4 条轨迹各执行 81 步，观测预测点均为 0/30/70、切换点为 0/40/80、跳过行数为 0/10/10，TTT 计数为 1/2/3。8 次预取全部在边界前完成，12 段视频均可完整解码，各 82 帧、1.64 秒、50 FPS。当时运行的源码指纹及 checkpoint/原始配置/统计文件校验通过，详见该目录的 `validation.json`；这只是截断的接入测试，不用于判断成功率，测试进程已退出。

恢复 MotionWAM 默认 50/32/22 后，上述 CPU 队列检查为 6 项测试通过。新增对照在 MP/Teleop 两个控制器上各运行 97 步，输入相同、各通道不同的独立预测窗口，逐步比较原 `Psi0Agent`/`Psi0DecoupledWbcAgent` 与 MotionTTT 的最终命令、WBC 上层目标和预测输入 state，均逐元素一致。预测点为 0/22/54/86，切换点为 0/32/64/96，TTT 历史保持连续。A/B 启动脚本 dry-run 均确认默认 50/32/22，39 个正常配置、9 个预期 prompt 错误；显式 50/30/20 仍可使用。本轮未运行实际 GPU 闭环视频，不能据此确认卡顿已解决。
