# 已验证的 Cosmos 训练优化

`train_g1.sh` 默认启用以下三项优化，保持现有 batch、梯度累积、学习率、
视频监督目标和动作模型设置：

1. 按完整指令文本缓存冻结文本编码器的输出，训练模型不加载文本编码器和 tokenizer。
2. 已 detach 的特征提取前向使用 `torch.no_grad()`。
3. 特征提取在 `extract_layer=17` 的输出处结束，即执行前 18 个 block。
   独立的视频 flow-matching 监督前向仍执行全部 28 个 block 并保留梯度。

直接调用 Python 训练入口时，需显式设置：

```yaml
framework:
  cosmos25:
    prompt_embedding_cache_path: /absolute/path/to/prompt_cache.pt
    feature_forward_no_grad: true
    feature_early_exit: true
trainer:
  freeze_modules: backbone_interface.extractor.vae
```

生成视频或请求可微分的特征前向时，不启用提前结束。当前骨干跳过的 block 没有
dropout；换用含随机操作的骨干时需要重新验证随机数序列等价性。

## 缓存和 checkpoint

`tools/build_cosmos_prompt_cache.py` 从指定 checkpoint 的冻结文本编码器生成缓存。
参数和 RoPE 浮点 buffer 都转为 BF16，以匹配 DeepSpeed 的转换。
缓存逐字匹配指令，支持混合任务和重复指令；缺失指令会报错。
新增任务或修改指令文本时需要重新生成相应缓存。

本次 16 条 SIMPLE 指令缓存位于：

```text
ckpts/text_cache/simple_a5_16_steps6000.pt
```

训练目录初始化时，会把缓存复制为该 run 的 `prompt_cache.pt`，配置保存相对路径。
新 checkpoint 包含 32 字节的缓存 SHA-256，不重复保存文本编码器或整个缓存。
保存、移动或部署模型时，应一起携带：

```text
<run>/config.yaml
<run>/dataset_statistics.json
<run>/prompt_cache.pt
<run>/checkpoints/steps_<N>_pytorch_model.pt
```

旧完整 checkpoint 只有在其路径、大小和修改时间匹配缓存来源时，才允许略去冻结
文本编码器的权重。新缓存化 checkpoint 必须匹配缓存指纹。模型其余参数继续使用
原来的加载规则；部署入口仍执行 strict 加载。旧部署代码需要更新后再读取缓存化权重。

要关闭优化，可为启动脚本设置：

```bash
CACHE_TEXT_FEATURES=0 FEATURE_FORWARD_NO_GRAD=false FEATURE_EARLY_EXIT=false bash train_g1.sh
```

## 验证和状态

CPU 检查：

```bash
CUDA_VISIBLE_DEVICES='' /home/ruiyangz/miniconda3/envs/ttt/bin/python tests/test_cosmos_optimizations.py
```

`tools/validate_cosmos_optimizations.py` 使用四卡 ZeRO-2、真实数据和固定 batch，
执行一次预热以及默认两次计时更新，保存并 strict 加载独立验证权重，随后退出。
必须提供独立的输出目录；它不会恢复正式训练。

本次合入前的数值/性能对照与四卡合入验证结果，见：

```text
/mnt/ssd2/ruiyangz/motionwam/optimization_lab/cosmos_20261017/REPORT.md
/mnt/ssd2/ruiyangz/motionwam/optimization_lab/cosmos_20261017/artifacts/production_integration/
```

本次仅合入和验证。正式训练保持停止，原训练 checkpoint 不被修改。
