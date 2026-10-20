# SPDX-FileCopyrightText: Copyright (c) 2026 Phil Wang
# SPDX-License-Identifier: MIT
# Adapted from https://github.com/lucidrains/robo_ttt
# Source commit: bfb3a3f1fe3c05519ccebfd675c1d37b1cde5dab
# 上面四行依次记录版权归属、MIT 许可证、改编来源以及对应的上游提交版本。

# 本模块把单个环境时间步的可微快权重写入、读取和显式状态提交封装为最小 TTT 层。
"""A minimal, explicit-state Test-Time Training layer.

This module isolates the fast-weight memory operation from the community
``lucidrains/robo_ttt`` implementation. One call processes exactly one
environment timestep and commits exactly one fast-weight update:

    tokens, previous state -> update fast weights -> output tokens, next state

Policy hooks, diffusion sampling, sequence loss construction, TBPTT, Muon,
forget gates, and rollout state ownership deliberately remain outside this
layer.
"""

# 延迟解析类型注解，既允许方法引用尚未完成定义的类型，也减少运行时类型求值带来的耦合。
from __future__ import annotations

# 使用标准库数据类承载显式的逐时间步状态。
from dataclasses import dataclass
import logging

# PyTorch 提供张量运算、参数管理以及神经网络模块基础设施。
import torch
# 函数式接口在内循环中计算均方误差，且不额外创建损失模块对象。
import torch.nn.functional as F
# 为常用的张量类型和神经网络命名空间提供简写。
from torch import Tensor, nn
# 这些函数变换分别负责无状态模块调用、自动求导和沿批维向量化。
from torch.func import functional_call, grad, vmap


logger = logging.getLogger(__name__)


# 快权重以“参数名到张量”的映射表示；每个张量还会额外带一个批次维。
FastWeights = dict[str, Tensor]


# frozen=True 只阻止数据类字段被重新绑定，并不让字段中的 Tensor 变成深度不可变对象。
@dataclass(frozen=True)
# 该状态记录一次环境时间步提交后，每个样本各自拥有的完整快模型参数。
class TTTState:
    """Per-example fast weights after a committed environment timestep.

    Every value in ``fast_weights`` has shape ``(batch, *parameter_shape)``.
    The tensors contain the complete fast-model parameters ``W_t``, not deltas
    relative to a live ``W_0``.
    """

    # 保存形状为 (batch, *parameter_shape) 的逐样本快权重。
    fast_weights: FastWeights
    # 记录已经提交的环境时间步数，同时作为下一次时间 RoPE 的位置索引。
    step: int

    # 构造与当前数值相同、但与此前自动求导图断开的新状态。
    def detach(self) -> "TTTState":
        """Detach the recurrent state while preserving its numerical value."""

        # 返回新数据类实例，避免重新绑定 frozen 状态本身的字段。
        return TTTState(
            # 对每个快权重仅做 detach；该操作通常共享底层存储，不执行数值拷贝。
            fast_weights={name: value.detach() for name, value in self.fast_weights.items()},
            # 截断梯度不改变已经提交的时间步计数。
            step=self.step,
        )


# 该模块实现单步、显式状态的快权重记忆更新；这里的 Q/K/V 投影不执行注意力计算。
class TTTLayer(nn.Module):
    """A single-step TTT fast-weight memory layer.

    Args:
        dim: Input and output token width.
        memory_hidden_dim: Hidden width of the two-layer fast MLP. Defaults to
            ``2 * dim``.
        base_inner_lr: Constant base for the learned positive inner learning
            rate. The effective learning rate starts exactly at this value.
        gate_init: Initial value of the per-channel tanh residual gate.
        rope_theta: Temporal RoPE base. Set to ``None`` to disable RoPE.

    Input:
        ``tokens`` with shape ``(batch, num_tokens, dim)`` and an optional
        ``TTTState`` from the preceding environment timestep.

    Output:
        Residual output tokens with the same shape and the newly committed
        ``TTTState``.

    Notes:
        A call is a state-changing memory event. A diffusion/flow sampler must
        not call this layer repeatedly with persistent state for its internal
        denoising iterations. Keep such temporary queries outside this API and
        commit state once per environment timestep.

        ``TTTState.detach()`` is intended for rollout inference or an external
        TBPTT boundary. Do not detach it when outer-task gradients must
        meta-learn through the inner update.
    """

    # Emit one allocator snapshot per process, rather than one snapshot for
    # every TTT block and every training step.
    _memory_summary_emitted = False

    # 配置慢参数、快模型模板、可学习内学习率缩放以及可选的时间 RoPE。
    def __init__(
        # self 指向当前 TTTLayer 实例。
        self,
        # dim 是输入与输出 token 的最后一维宽度。
        dim: int,
        # 未显式提供隐藏宽度时，后续会采用 2 * dim。
        memory_hidden_dim: int | None = None,
        # 星号之后的参数只能通过关键字传入，避免位置参数含义混淆。
        *,
        # 正数基准学习率会与可学习的指数缩放相乘。
        base_inner_lr: float = 0.1,
        # 该原始参数稍后经过 tanh 后才成为实际残差门值。
        gate_init: float = 1e-3,
        # 传入 None 会禁用时间 RoPE；否则该值作为频率基数。
        rope_theta: float | None = 10_000.0,
        # Optional one-shot CUDA allocator diagnostics around the TTT update.
        memory_summary: bool = False,
        memory_summary_rank: int | None = 0,
        memory_summary_label: str | None = None,
    # 初始化方法只建立参数和缓冲区，不创建任何跨时间步的隐式状态。
    ) -> None:
        # 先初始化 nn.Module 内部的参数、缓冲区与子模块注册机制。
        super().__init__()

        # token 宽度必须严格为正，才能构造线性层。
        if dim <= 0:
            # 立即报告非法宽度，并在消息中包含收到的值。
            raise ValueError(f"dim must be positive, got {dim}")
        # 仅当用户给出隐藏宽度时检查其正值约束。
        if memory_hidden_dim is not None and memory_hidden_dim <= 0:
            # 零或负隐藏宽度无法定义快 MLP。
            raise ValueError(f"memory_hidden_dim must be positive, got {memory_hidden_dim}")
        # 指数缩放始终为正，因此其基准学习率也必须为正。
        if base_inner_lr <= 0.0:
            # 拒绝会破坏“正内学习率”约定的配置。
            raise ValueError(f"base_inner_lr must be positive, got {base_inner_lr}")
        # 启用 RoPE 时要求频率基数为正。
        if rope_theta is not None and rope_theta <= 0.0:
            # None 是唯一用于关闭 RoPE 的非正数替代形式。
            raise ValueError(f"rope_theta must be positive or None, got {rope_theta}")
        # 成对旋转需要把通道分成偶、奇两列，因此启用 RoPE 时 dim 必须为偶数。
        if rope_theta is not None and dim % 2 != 0:
            # 用明确异常阻止后续偶奇切片出现不等长张量。
            raise ValueError(f"dim must be even when RoPE is enabled, got {dim}")

        # 保存 token 宽度，供输入校验和 RoPE 指数归一化使用。
        self.dim = dim
        self.memory_summary = bool(memory_summary)
        self.memory_summary_rank = memory_summary_rank
        self.memory_summary_label = memory_summary_label or "ttt_layer"
        # 转成 Python float，使固定基准值不被注册为张量或参数。
        self.base_inner_lr = float(base_inner_lr)

        # 缺省隐藏宽度取输入宽度的两倍，否则沿用用户提供的值。
        hidden_dim = memory_hidden_dim if memory_hidden_dim is not None else 2 * dim

        # 先归一化 token，再一次性生成承担检索、写入输入和写入目标角色的三组特征。
        self.to_qkv = nn.Sequential(
            # RMSNorm 在每个 token 的特征维上做均方根归一化。
            nn.RMSNorm(dim),
            # 线性投影输出 3 * dim，forward 中会等分成 query、key 和 value。
            nn.Linear(dim, 3 * dim),
        )
        # 该两层 MLP 是快权重记忆模型的模板，其参数会被逐样本状态化。
        self.fast_model = nn.Sequential(
            # 第一层把 token 特征提升或映射到隐藏宽度。
            nn.Linear(dim, hidden_dim),
            # GELU 为快模型提供非线性表达能力。
            nn.GELU(),
            # 第二层映射回原始 token 宽度，以便预测 value 并形成残差。
            nn.Linear(hidden_dim, dim),
        )

        # eta = base_inner_lr * exp(log_inner_lr_scale), initialized at base_inner_lr.
        # 标量对数缩放初始化为零，因此 exp(0)=1，初始有效学习率恰为基准值。
        self.log_inner_lr_scale = nn.Parameter(torch.zeros(()))
        # 保存逐通道的原始门参数；forward 中实际使用的是 tanh(self.gate)。
        self.gate = nn.Parameter(torch.full((dim,), float(gate_init)))

        # None 保持关闭标志，否则将 RoPE 基数规范为 Python float。
        self.rope_theta = float(rope_theta) if rope_theta is not None else None
        # 为每个偶数通道对保存整数索引；关闭 RoPE 时不需要该索引张量。
        rope_indices = None if rope_theta is None else torch.arange(0, dim, 2, dtype=torch.int64)
        # 非持久缓冲区会随模块迁移设备，但不会写入 state_dict。
        self.register_buffer("rope_indices", rope_indices, persistent=False)

    # 将内学习率暴露为只读计算属性，而不是另存一个可能失去同步的张量。
    @property
    # 每次访问都从当前可学习缩放参数计算有效学习率。
    def inner_lr(self) -> Tensor:
        """Current positive inner-loop learning rate."""

        # 指数保证缩放因子恒正，再乘固定正基准得到正的标量张量。
        return self.log_inner_lr_scale.exp() * self.base_inner_lr

    # 从慢模型模板参数构造一个批次的初始逐样本快权重视图。
    def _initial_fast_weights(self, batch_size: int) -> FastWeights:
        # 字典键保持与 fast_model.named_parameters() 完全一致，便于 functional_call 使用。
        return {
            # unsqueeze 增加批维，expand 仅创建广播视图而不复制参数数据。
            name: parameter.unsqueeze(0).expand(batch_size, *parameter.shape)
            # 遍历快模型的全部具名可训练参数，名称同时作为函数式调用的参数路径。
            for name, parameter in self.fast_model.named_parameters()
        }

    def _start_memory_probe(self):
        """Reset allocator peaks and capture the TTT entry point once."""

        if not self.memory_summary or not torch.cuda.is_available():
            return None
        if TTTLayer._memory_summary_emitted:
            return None

        rank = 0
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        if self.memory_summary_rank is not None and rank != int(self.memory_summary_rank):
            return None

        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        return {
            "rank": rank,
            "device": device,
            "before_allocated": torch.cuda.memory_allocated(device),
            "before_reserved": torch.cuda.memory_reserved(device),
        }

    def _finish_memory_probe(self, probe, *, after_vmap_allocated: int | None = None) -> None:
        """Log allocator state after the first complete TTT update."""

        if probe is None:
            return

        device = probe["device"]
        torch.cuda.synchronize(device)
        after_allocated = torch.cuda.memory_allocated(device)
        after_reserved = torch.cuda.memory_reserved(device)
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        summary = torch.cuda.memory_summary(device=device, abbreviated=False)
        logger.warning(
            "[TTT CUDA MEMORY] label=%s rank=%s device=%s "
            "before_allocated=%.2f GiB before_reserved=%.2f GiB "
            "after_vmap_allocated=%s after_allocated=%.2f GiB "
            "after_reserved=%.2f GiB peak_allocated=%.2f GiB peak_reserved=%.2f GiB\n%s",
            self.memory_summary_label,
            probe["rank"],
            device,
            probe["before_allocated"] / 2**30,
            probe["before_reserved"] / 2**30,
            (
                f"{after_vmap_allocated / 2**30:.2f} GiB"
                if after_vmap_allocated is not None
                else "n/a"
            ),
            after_allocated / 2**30,
            after_reserved / 2**30,
            peak_allocated / 2**30,
            peak_reserved / 2**30,
            summary,
        )
        TTTLayer._memory_summary_emitted = True

    # 在复用外部状态前，完整检查时间步、参数集合、形状、设备和数据类型。
    def _validate_state(self, state: TTTState, batch_size: int) -> None:
        # 状态步数按当前实现需满足 isinstance(step, int) 且非负。
        if not isinstance(state.step, int) or state.step < 0:
            # repr 能在错误消息中保留异常值的类型线索。
            raise ValueError(f"state.step must be a non-negative int, got {state.step!r}")

        # 以当前快模型为权威来源，建立参数名到模板参数的映射。
        base_parameters = dict(self.fast_model.named_parameters())
        # 提取传入状态所包含的全部参数名。
        state_names = set(state.fast_weights)
        # 提取当前快模型期望的全部参数名。
        parameter_names = set(base_parameters)

        # 状态参数集合必须与快模型参数集合精确相等。
        if state_names != parameter_names:
            # 列出模型需要但状态缺失的键，并排序以稳定错误输出。
            missing = sorted(parameter_names - state_names)
            # 列出状态额外携带的未知键，并排序以稳定错误输出。
            unexpected = sorted(state_names - parameter_names)
            # 将缺失键和意外键一并报告，便于定位模型结构不匹配。
            raise ValueError(
                # 第一段解释错误的总体原因。
                "state.fast_weights keys do not match the fast model; "
                # 第二段插入具体的键差异。
                f"missing={missing}, unexpected={unexpected}"
            )

        # 逐一用模板参数检查状态中同名的批次化快权重。
        for name, parameter in base_parameters.items():
            # 通过已验证存在的名称取出对应状态张量。
            value = state.fast_weights[name]
            # 每个状态张量都应在模板参数原形状前增加 batch_size 这一维。
            expected_shape = (batch_size, *parameter.shape)
            # 精确比较 torch.Size 与期望元组所表达的各维大小。
            if value.shape != expected_shape:
                # 报告参数名、实际形状和期望形状。
                raise ValueError(
                    # 第一段包含出错状态项及其实际形状。
                    f"state.fast_weights[{name!r}] has shape {tuple(value.shape)}, "
                    # 第二段给出所需形状。
                    f"expected {expected_shape}"
                )
            # 状态和当前模型必须位于同一设备，避免隐式跨设备运算。
            if value.device != parameter.device:
                # 要求调用方显式重置或迁移状态，防止隐藏的数据搬运。
                raise ValueError(
                    # 第一段报告状态张量设备。
                    f"state.fast_weights[{name!r}] is on {value.device}, "
                    # 第二段报告模型设备并提示显式处理状态。
                    f"but the fast model is on {parameter.device}; reset or move the state explicitly"
                )
            # 状态数据类型也必须与模板参数一致，避免不受控的精度转换。
            if value.dtype != parameter.dtype:
                # 要求调用方明确决定是重置还是转换已有状态。
                raise ValueError(
                    # 第一段报告状态张量的数据类型。
                    f"state.fast_weights[{name!r}] has dtype {value.dtype}, "
                    # 第二段报告模型类型并提示显式处理状态。
                    f"but the fast model uses {parameter.dtype}; reset or convert the state explicitly"
                )

    # 该辅助函数不依赖模块状态，因此声明为静态方法。
    @staticmethod
    # 把最后一维的每对 (偶通道, 奇通道) 旋转为 (-奇通道, 偶通道)。
    def _rotate_pairs(tensor: Tensor) -> Tensor:
        # 取每对通道中的第一个分量，保留所有前导维。
        even = tensor[..., 0::2]
        # 取每对通道中的第二个分量；启用 RoPE 时 dim 已保证为偶数。
        odd = tensor[..., 1::2]
        # 先在末尾组成旋转后的二元组，再压平回原来的特征宽度。
        return torch.stack((-odd, even), dim=-1).flatten(-2)

    # 按已提交环境步数为输入特征施加时间维旋转位置编码。
    def _apply_temporal_rope(self, tensor: Tensor, step: int) -> Tensor:
        # 任一 RoPE 配置为空都表示禁用，直接原样返回输入张量。
        if self.rope_indices is None or self.rope_theta is None:
            # 此分支不复制数据，也不改变张量的形状、设备或类型。
            return tensor

        # Derive frequencies from integer indices so layer.to(dtype=...) cannot
        # silently reduce the temporal phase precision for long rollouts.
        # 在计算相位前显式使用 float32，避免模块降精度时让长轨迹的位置相位过早损失精度。
        exponents = self.rope_indices.to(device=tensor.device, dtype=torch.float32) / self.dim
        # 按 theta^(-2i/dim) 的等价形式得到每个通道对的逆频率。
        inv_freq = 1.0 / (self.rope_theta**exponents)
        # 当前时间位置乘逆频率，得到每个通道对的旋转角。
        angles = inv_freq * step
        # 每个通道对共用一个余弦值，并转换到输入张量的设备与数据类型。
        cos = angles.cos().repeat_interleave(2).to(device=tensor.device, dtype=tensor.dtype)
        # 每个通道对同样共用一个正弦值，并转换到输入张量的设备与数据类型。
        sin = angles.sin().repeat_interleave(2).to(device=tensor.device, dtype=tensor.dtype)
        # 利用前导维广播实现逐通道对旋转，输出形状与输入完全一致。
        return tensor * cos + self._rotate_pairs(tensor) * sin

    # 处理恰好一个环境时间步：先写入一次快权重，再用更新后的快模型读取并提交新状态。
    def forward(
        # self 指向当前层实例。
        self,
        # 输入 token 的约定形状为 (batch, num_tokens, dim)。
        tokens: Tensor,
        # state=None 表示从当前慢参数模板开始，否则接续显式传入的已提交状态。
        state: TTTState | None = None,
    # 返回残差输出以及本次更新后新提交的 TTTState。
    ) -> tuple[Tensor, TTTState]:
        """Update fast weights from ``tokens`` and apply the updated memory."""

        # torch.inference_mode disables the autograd dispatch used by
        # torch.func.grad below and can otherwise make the update silently zero.
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "TTTLayer requires torch.func.grad for its fast-weight update; "
                "use torch.no_grad(), not torch.inference_mode(), during prediction."
            )

        # 首先验证输入恰有批次、token 和特征三个维度。
        if tokens.ndim != 3:
            # 形状错误时给出统一约定及实际形状。
            raise ValueError(
                # 第一段说明所需的三个轴。
                "tokens must have shape (batch, num_tokens, dim), "
                # 第二段插入调用方实际传入的形状。
                f"got {tuple(tokens.shape)}"
            )
        # 最后一维必须与构造层时声明的 token 宽度一致。
        if tokens.shape[-1] != self.dim:
            # 同时报告实际宽度和期望宽度。
            raise ValueError(f"tokens have width {tokens.shape[-1]}, expected {self.dim}")
        # 至少需要一个 token 才能形成有定义的均值损失。
        if tokens.shape[1] == 0:
            # 空 token 轴无法执行有效的单步写入。
            raise ValueError("tokens must contain at least one token")

        # 从输入第一维取得本次调用的批量大小。
        batch_size = tokens.shape[0]
        # 空批次不产生可提交的逐样本快权重状态。
        if batch_size == 0:
            # 在进入 vmap 前以清晰错误拒绝空批次。
            raise ValueError("tokens must contain at least one batch element")

        # 未提供状态时，以当前 fast_model 慢参数作为每个样本的初始快权重。
        if state is None:
            # expand 创建不复制底层数据的批次视图；后续非原地更新会生成新的逐样本张量。
            fast_weights = self._initial_fast_weights(batch_size)
            # 新轨迹的首个环境位置从零开始。
            step = 0
        # 已有状态时，验证并原样接续其中的快权重与步数。
        else:
            # 在访问字段前先保证对象类型确实是 TTTState。
            if not isinstance(state, TTTState):
                # 报告实际类型名，便于发现调用接口错误。
                raise TypeError(f"state must be a TTTState or None, got {type(state).__name__}")
            # 检查状态能否与当前批次和快模型安全配合。
            self._validate_state(state, batch_size)
            # 复用完整的当前快参数 W_t，而不是把它解释为相对 W_0 的增量。
            fast_weights = state.fast_weights
            # 接续此前已经提交的环境时间步索引。
            step = state.step

        # 一次投影后沿特征维等分三份；这些特征承担读输入、写输入和写目标角色，不执行注意力。
        query, key, value = self.to_qkv(tokens).chunk(3, dim=-1)
        # 为更新后快模型的读取输入编码当前环境位置。
        query = self._apply_temporal_rope(query, step)
        # 为本次内循环拟合所用的写入输入编码同一环境位置。
        key = self._apply_temporal_rope(key, step)

        # 定义单个样本的快模型读取，以便后续由 vmap 批量化。
        def retrieve_one(weights: FastWeights, inputs: Tensor) -> Tensor:
            # 用传入快权重函数式调用 fast_model，不修改模块自身注册的慢参数。
            return functional_call(self.fast_model, weights, (inputs,), strict=True)

        # 定义单个样本的自监督内循环目标：让快模型从 key 回归对应 value。
        def inner_loss_one(weights: FastWeights, keys: Tensor, values: Tensor) -> Tensor:
            # 使用该样本当前的快权重产生对所有 token value 的预测。
            prediction = retrieve_one(weights, keys)
            # 对该样本的 token 轴与特征轴全部取均值，得到标量损失。
            return F.mse_loss(prediction, values, reduction="mean")

        # Each batch element owns a separate fast model. torch.func.grad keeps
        # the update differentiable so an outer task loss can meta-learn W0,
        # Q/K/V, the gate, and the learning-rate scale.
        # grad 对每个样本的快权重字典求导，vmap 再沿权重、key、value 的首维并行处理批次。
        memory_probe = self._start_memory_probe()
        try:
            fast_weight_grads = vmap(grad(inner_loss_one), in_dims=(0, 0, 0))(
                # 第一个批维输入是当前逐样本快权重。
                fast_weights,
                # 第二个批维输入是各样本的写入 key。
                key,
                # 第三个批维输入是各样本对应的回归目标 value。
                value,
            )
        except torch.cuda.OutOfMemoryError:
            # Preserve the diagnostic if TTT itself is the allocation that
            # fails.  The original OOM is re-raised unchanged.
            if memory_probe is not None:
                try:
                    self._finish_memory_probe(memory_probe)
                except Exception:
                    pass
            raise
        after_vmap_allocated = None
        if memory_probe is not None:
            torch.cuda.synchronize(memory_probe["device"])
            after_vmap_allocated = torch.cuda.memory_allocated(memory_probe["device"])

        # 读取当前可学习的正内学习率标量。
        inner_lr = self.inner_lr
        # 对字典中的每一组逐样本参数执行一次可微、非原地的梯度下降。
        next_fast_weights = {
            # 将学习率适配到参数设备与类型，再按 W_{t+1}=W_t-eta*grad 更新。
            name: weights - inner_lr.to(device=weights.device, dtype=weights.dtype) * fast_weight_grads[name]
            # 保持参数名及遍历结构与传入快权重一致。
            for name, weights in fast_weights.items()
        }

        # Update first, then apply the updated memory to the query.
        # 沿批维用各样本刚更新的快模型处理自己的 query，得到记忆读取结果。
        memory_output = vmap(retrieve_one, in_dims=(0, 0))(next_fast_weights, query)
        # 实际残差门是原始逐通道参数的 tanh，并被适配到记忆输出的设备和类型。
        gate = self.gate.tanh().to(device=memory_output.device, dtype=memory_output.dtype)
        # 逐通道门通过广播作用于 batch 和 token 两个轴，再与原输入形成残差。
        output = tokens + gate * memory_output

        self._finish_memory_probe(
            memory_probe,
            after_vmap_allocated=after_vmap_allocated,
        )

        # 返回输出及全新状态；step 加一表示本环境时间步的唯一一次更新已经提交。
        return output, TTTState(fast_weights=next_fast_weights, step=step + 1)
