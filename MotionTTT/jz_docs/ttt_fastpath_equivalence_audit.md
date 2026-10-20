# 当前 TTT 训练优化等价性核验

结论：在当前只训练 TTT 和 register tokens、Cosmos/VAE 冻结的配置下，提前退出、跳过未来帧解码、紧凑/预建序列索引保持相应输入和监督语义。关闭未来视频 loss 不移除可训练参数的梯度项，但会改变全局随机数推进，因此不能承诺与开启视频 loss 时同 seed 的训练轨迹或最终权重逐位相同。

## 测试设置

- 使用运行 `motionttt_stage1_ditb_20261009_191406` 的 `steps_5000_pytorch_model.pt`。
- 使用真实完整 Cosmos 28 层、VAE 和 Action DiT/TTT 权重；未加载文本编码器，使用训练已有的离线文本缓存。
- GPU 7 的隔离进程，显存上限为整卡的 35%；测试最大 allocated 10.171 GiB、reserved 12.299 GiB，完成后已释放。
- GPU 样本：`OpenTeleVision/00-can-sorting`，episode 0，anchors `[0,30,60,90]`，B=1、K=4、224×448。
- 保持模型 train 模式；Cosmos/VAE 可训练参数数为 0，Action DiT 可训练参数数为 33,091,592。
- 逐位梯度比较使用确定性 CUDA 算法、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，并分别控制 backbone 与 Action DiT 的随机数状态。包含重复 baseline，73 个有梯度的可训练参数张量均参与比较。
- 验证脚本：`tools/audit_ttt_fastpaths.py`；完整数据见 `ttt_fastpath_equivalence_results.json`。

## 1. extract_layer=17 提前退出

17 是零基索引，即第 18 个 Transformer block。

完整前向执行 28 个 block；提前退出执行前 18 个。提取的特征形状均为 `[4,1176,2048]`，逐元素完全一致，最大绝对误差为 0。前向后的 CPU/CUDA RNG 状态也一致。

在相同 action 噪声、t 和 dropout RNG 下，action loss 一致，全部 73 个参数梯度完全一致，最大绝对误差为 0。

这里保持的是相同的第 17 层特征。若改提取层索引、解冻 backbone 或需要完整视频输出，不能直接套用结论。

## 2. compute_future_video_loss=false

重新打开未来视频 flow-matching loss 并执行完整 backbone 后：

- action 使用的 Cosmos 特征与关闭辅助 loss 时完全一致。
- `future_video_loss=0.4781950116157532`，`requires_grad=False`。
- 控制 Action DiT 随机数相同时，action loss 均为 `0.16500000655651093`。
- 测试中按权重 1 相加后，total loss 从 `0.16500000655651093` 变为 `0.6431950330734253`，全部可训练参数梯度仍逐位一致。

这证明该辅助 loss 在当前冻结策略下只是相对于可训练参数的常数项，而非实际正则化梯度。

但是视频辅助分支会额外采样 t 和噪声。自然衔接其 RNG 状态时，action loss 变为 `0.1778571456670761`，相对基准梯度的最大绝对差为 `0.107666015625`。这个对照说明关闭辅助分支改变后续抽样，而不是证明单次 loss 更优或更差。

因此，关闭该分支保持 action 学习目标及随机采样分布，不能声称固定 seed 后每一步更新不变。此结论仅适用于当前冻结配置，不适用于需要训练 Cosmos 的联合训练。

## 3. load_future_video_frames=false

八个数据来源各抽取一个实际 episode，比较解码未来帧后的 9 帧输入与只解码当前帧的 1 帧输入：

- 当前帧像素完全一致。
- action、action_mask、state、state_mask、语言均一致。
- GPU 上完整 K=4 对照得到的 Cosmos 特征和可训练参数梯度完全一致。

模型仍从完整 `video_delta_indices` 与频率比推导 `num_frames_out=9`，并保留未来 latent 噪声槽；减少解码帧数没有缩短 Cosmos 的 latent 画布。这项优化的前提是未来视频监督已关闭，未来图像未被作为额外条件使用。

## 4. 紧凑与预建索引

对全部 67 个数据集，重新现场生成序列 spans，并与磁盘缓存比较。以下七个 K 的 spans、累计窗口数、逐数据集窗口数全部一致：

| K | 窗口数 |
|---|---:|
| 4 | 697646 |
| 8 | 659775 |
| 16 | 587649 |
| 32 | 451799 |
| 64 | 248540 |
| 128 | 71386 |
| 256 | 8905 |

额外核查全部 9,655 个 episode、22,129,841 个机器人步的 parquet 行数及 task-index 列：没有长度不匹配、空首帧语言或无效逐帧任务引用。紧凑索引直接采用元数据中的完整帧范围，当前 `delete_pause_frame=false`，该检查覆盖了旧索引构建的语言有效性过滤条件。该检查不等价于逐页校验全部 action 和视频文件是否损坏。

缓存本身不改变同一配置下的窗口顺序和采样分布。改变 K、stride、是否只允许完整窗口或 source balancing 是另外的训练设计，不能归为无损索引缓存优化。

## 验证边界及回归测试

- GPU 证据来自一个训练中间检查点、一个 B=1/K=4 的真实序列，并非完整 8 卡训练重跑或最终机器人成功率实验。
- 逐位一致性结论建立在明确控制 RNG 和确定性算法的对照上，不意味着默认 CUDA 并行核或不同随机轨迹下最终权重逐位相同。
- GPU 与原训练共享算力，本次时间数据不用于估计独占设备下的提速倍数。
- 六个相关现有测试文件共 111 项通过、2 项失败。失败均为配置测试仍硬编码 `max_train_steps=22000`，而当前 YAML 为 `11000`：`test_training_config_is_dit_b_with_eight_ttt_layers` 和 `test_active_ttt_config_disables_source_balancing`。本次未改动这些测试或生产训练配置。

复现 GPU/索引/帧加载对照（在仓库根目录，替换最后的输出目录）：

```bash
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NO_ALBUMENTATIONS_UPDATE=1 \
/home/ruiyangz/miniconda3/envs/ttt/bin/python -u tools/audit_ttt_fastpaths.py \
  --checkpoint ckpts_g1_dex3_head_ttt/motionttt_stage1_ditb_20261009_191406/checkpoints/steps_5000_pytorch_model.pt \
  --data-root /home/ruiyangz/motionwam/data \
  --base-model /home/ruiyangz/motionwam/trained_models/Cosmos-Predict2.5-2B \
  --prompt-cache /home/ruiyangz/motionwam/trained_models/prompt_cache/cosmos25_ttt_pretrain_seq512_bf16 \
  --output /tmp/motionttt_fastpaths_audit_new
```
