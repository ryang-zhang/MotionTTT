# SPDX-FileCopyrightText: Copyright (c) 2026 Phil Wang
# SPDX-License-Identifier: MIT
# Adapted from https://github.com/lucidrains/robo_ttt
# Source commit: bfb3a3f1fe3c05519ccebfd675c1d37b1cde5dab
# 上面四行依次记录版权归属、MIT 许可证、改编来源以及对应的上游提交版本。

# 本模块把单个环境时间步的可微快权重写入、读取和显式状态提交封装为最小 TTT 层。
"""A minimal, explicit-state Test-Time Training layer.

This module isolates the fast-weight memory operation from the community
``lucidrains/robo_ttt`` implementation. One call performs one fast-weight
update and returns a candidate state at the next environment timestep:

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
import math

# PyTorch 提供张量运算、参数管理以及神经网络模块基础设施。
import torch
# 函数式接口在内循环中计算均方误差，且不额外创建损失模块对象。
import torch.nn.functional as F
# 为常用的张量类型和神经网络命名空间提供简写。
from torch import Tensor, nn

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


logger = logging.getLogger(__name__)


# 快权重以“参数名到张量”的映射表示；每个张量还会额外带一个批次维。
FastWeights = dict[str, Tensor]


# frozen=True 只阻止数据类字段被重新绑定，并不让字段中的 Tensor 变成深度不可变对象。
@dataclass(frozen=True)
# 该状态记录一次环境时间步提交后，每个样本各自拥有的完整快模型参数。
class TTTState:
    """Per-example fast weights for a candidate or committed environment state.

    Every value in ``fast_weights`` has shape ``(batch, *parameter_shape)``.
    The tensors contain the complete fast-model parameters ``W_t``, not deltas
    relative to a live ``W_0``.
    """

    # 保存形状为 (batch, *parameter_shape) 的逐样本快权重。
    fast_weights: FastWeights
    # 记录已经提交的环境时间步数，同时作为下一次时间 RoPE 的位置索引。
    step: int | Tensor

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
        Residual output tokens with the same shape and the candidate
        ``TTTState``.

    Notes:
        A call returns updated fast weights and advances the candidate step.
        The diffusion/flow sampler owns state propagation: per_denoise carries
        these weights while restoring the decision's step before the next
        evaluation; per_decision reuses the original history. Both commit the
        final candidate once per environment timestep.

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
        # 是否对 Q/K 施加无参数 fp32 RMSNorm（将 ||q|| 与 ||k|| 锁定在同一 RMS=1 球面）。
        qk_norm: bool = False,
        # 是否对读取输出施加输入尺度对齐的无参数 fp32 RMSNorm（使 tanh(gate) 直接对应相对注入比例）。
        out_norm: bool = False,
        # 无参数 RMSNorm 的数值稳定偏置项。
        norm_eps: float = 1e-6,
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
        if norm_eps <= 0.0:
            raise ValueError(f"norm_eps must be positive, got {norm_eps}")

        # 保存 token 宽度，供输入校验和 RoPE 指数归一化使用。
        self.dim = dim
        self.qk_norm = bool(qk_norm)
        self.out_norm = bool(out_norm)
        self.norm_eps = float(norm_eps)
        self.memory_summary = bool(memory_summary)
        self.memory_summary_rank = memory_summary_rank
        self.memory_summary_label = memory_summary_label or "ttt_layer"
        # Opt-in lightweight runtime diagnostics (armed by trainer only on rank-0 log steps).
        self._capture_diagnostics: bool = False
        self._last_diagnostics: dict[str, float] | None = None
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
        # Non-buffer per-device FP32 RoPE inv_freq cache (immune to layer.to(dtype=bf16)).
        self._rope_inv_freq_cache: dict[torch.device, Tensor] = {}

    # 将内学习率暴露为只读计算属性，而不是另存一个可能失去同步的张量。
    @property
    # 每次访问都从当前可学习缩放参数计算有效学习率。
    def inner_lr(self) -> Tensor:
        """Current positive inner-loop learning rate."""

        # FP32 clamped exp prevents BF16 ULP dead-zone around 0.1 and caps eta <= ~2.01.
        return torch.clamp(self.log_inner_lr_scale.float(), -6.0, 3.0).exp() * float(self.base_inner_lr)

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
    def _validate_state(
        self,
        state: TTTState,
        batch_size: int,
        *,
        check_step_nonneg: bool = True,
    ) -> None:
        # 状态步数需满足非负 int、0-D 整数张量或形状 (batch_size,) 的逐样本整数张量。
        if isinstance(state.step, int):
            valid_step = state.step >= 0
        elif (
            torch.is_tensor(state.step)
            and state.step.dtype in (torch.int32, torch.int64)
            and (state.step.ndim == 0 or state.step.shape == (batch_size,))
        ):
            valid_step = True if not check_step_nonneg else bool((state.step >= 0).all())
        else:
            valid_step = False
        if not valid_step:
            # repr 能在错误消息中保留异常值的类型线索。
            raise ValueError(f"state.step must be a non-negative int or per-example integer tensor, got {state.step!r}")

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

    # 无参数 RMSNorm：在 float32 下计算均方根，保证 bf16 训练与二阶求导稳定。
    @staticmethod
    def _rms_normalize_fp32(tensor: Tensor, eps: float = 1e-6) -> Tensor:
        x = tensor.float()
        inv_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        return (x * inv_rms).to(device=tensor.device, dtype=tensor.dtype)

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

    def _get_rope_inv_freq(self, device: torch.device) -> Tensor:
        # Derive frequencies in FP32 from integer indices so layer.to(dtype=bf16)
        # never degrades temporal phase precision. Cache per-device outside buffers.
        if torch.compiler.is_compiling():
            exponents = self.rope_indices.to(device=device, dtype=torch.float32) / self.dim
            return 1.0 / (self.rope_theta**exponents)
        cached = self._rope_inv_freq_cache.get(device)
        if cached is not None:
            return cached
        exponents = self.rope_indices.to(device=device, dtype=torch.float32) / self.dim
        inv_freq = 1.0 / (self.rope_theta**exponents)
        self._rope_inv_freq_cache[device] = inv_freq
        return inv_freq

    # 按已提交环境步数为输入特征施加时间维旋转位置编码。
    def _apply_temporal_rope(self, tensor: Tensor, step: int | Tensor) -> Tensor:
        # 任一 RoPE 配置为空都表示禁用，直接原样返回输入张量。
        if self.rope_indices is None or self.rope_theta is None:
            # 此分支不复制数据，也不改变张量的形状、设备或类型。
            return tensor

        inv_freq = self._get_rope_inv_freq(tensor.device)
        # 当前时间位置乘逆频率，得到每个通道对的旋转角。
        if torch.is_tensor(step):
            step_f = step.to(device=tensor.device, dtype=torch.float32)
            angles = inv_freq * step_f if step_f.ndim == 0 else step_f[:, None, None] * inv_freq
        else:
            angles = inv_freq * step
        # 每个通道对共用一个余弦值，并转换到输入张量的设备与数据类型。
        cos = angles.cos().repeat_interleave(2, dim=-1).to(device=tensor.device, dtype=tensor.dtype)
        # 每个通道对同样共用一个正弦值，并转换到输入张量的设备与数据类型。
        sin = angles.sin().repeat_interleave(2, dim=-1).to(device=tensor.device, dtype=tensor.dtype)
        # 利用前导维广播实现逐通道对旋转，输出形状与输入完全一致。
        return tensor * cos + self._rotate_pairs(tensor) * sin

    @staticmethod
    def _resolve_fast_mlp_compute_dtype(tensor: Tensor) -> torch.dtype:
        device_type = tensor.device.type
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
        return tensor.dtype

    @classmethod
    def _fast_mlp_forward_batched(cls, weights: FastWeights, inputs: Tensor) -> Tensor:
        """Batched 2-layer fast MLP forward: Linear -> GELU -> Linear."""
        compute_dtype = cls._resolve_fast_mlp_compute_dtype(inputs)
        x = inputs.to(dtype=compute_dtype)
        w1 = weights["0.weight"].to(dtype=compute_dtype)
        b1 = weights["0.bias"].to(dtype=compute_dtype)
        w2 = weights["2.weight"].to(dtype=compute_dtype)
        b2 = weights["2.bias"].to(dtype=compute_dtype)
        z1 = torch.bmm(x, w1.transpose(1, 2)) + b1.unsqueeze(1)
        h1 = F.gelu(z1)
        return torch.bmm(h1, w2.transpose(1, 2)) + b2.unsqueeze(1)

    @classmethod
    def _fast_mlp_inner_loss_batched(
        cls,
        weights: FastWeights,
        keys: Tensor,
        values: Tensor,
        valid: Tensor | None,
    ) -> Tensor:
        """Per-example MSE inner loss matching `inner_loss_one`."""
        prediction = cls._fast_mlp_forward_batched(weights, keys)
        target = values.to(dtype=prediction.dtype)
        sq_err = (prediction - target).square()
        if valid is None:
            return sq_err.mean(dim=(1, 2))
        masked_err = torch.where(valid.unsqueeze(-1), sq_err, torch.zeros_like(sq_err))
        denom = (valid.sum(dim=1) * prediction.shape[-1]).clamp_min(1).to(dtype=prediction.dtype)
        return masked_err.sum(dim=(1, 2)) / denom

    @classmethod
    def _fast_mlp_inner_grads_batched(
        cls,
        weights: FastWeights,
        keys: Tensor,
        values: Tensor,
        valid: Tensor | None,
    ) -> FastWeights:
        """Exact analytic inner-loop gradients for the 2-layer GELU MLP + MSE loss.

        Mathematically identical to ``vmap(grad(inner_loss_one))`` while avoiding
        functorch dispatch overhead and remaining compatible with ``torch.compile``
        and standard second-order autograd for outer meta-learning.
        """
        compute_dtype = cls._resolve_fast_mlp_compute_dtype(keys)
        k = keys.to(dtype=compute_dtype)
        v = values.to(dtype=compute_dtype)
        w1 = weights["0.weight"].to(dtype=compute_dtype)
        b1 = weights["0.bias"].to(dtype=compute_dtype)
        w2 = weights["2.weight"].to(dtype=compute_dtype)
        b2 = weights["2.bias"].to(dtype=compute_dtype)

        # Forward pass of the 2-layer fast MLP
        z1 = torch.bmm(k, w1.transpose(1, 2)) + b1.unsqueeze(1)
        h1 = F.gelu(z1)
        pred = torch.bmm(h1, w2.transpose(1, 2)) + b2.unsqueeze(1)

        # Analytic dL / d(pred)
        diff = pred - v
        if valid is None:
            scale = 2.0 / float(pred.shape[1] * pred.shape[2])
            grad_pred = diff * scale
        else:
            denom = (valid.sum(dim=1) * pred.shape[2]).clamp_min(1).to(dtype=compute_dtype)
            scale = 2.0 / denom[:, None, None]
            grad_pred = torch.where(
                valid.unsqueeze(-1),
                diff * scale,
                torch.zeros_like(diff),
            )

        # Layer 2 backward
        grad_w2 = torch.bmm(grad_pred.transpose(1, 2), h1)
        grad_b2 = grad_pred.sum(dim=1)
        grad_h1 = torch.bmm(grad_pred, w2)

        # Exact GELU'(z1) = Phi(z1) + z1 * phi(z1), computed in fp32 opmath for bf16 parity
        z1_f = z1.float()
        cdf = 0.5 * (1.0 + torch.erf(z1_f * _INV_SQRT2))
        pdf = _INV_SQRT2PI * torch.exp(-0.5 * z1_f * z1_f)
        gelu_grad = (cdf + z1_f * pdf).to(dtype=compute_dtype)
        grad_z1 = grad_h1 * gelu_grad

        # Layer 1 backward
        grad_w1 = torch.bmm(grad_z1.transpose(1, 2), k)
        grad_b1 = grad_z1.sum(dim=1)

        return {
            "0.weight": grad_w1.to(dtype=weights["0.weight"].dtype),
            "0.bias": grad_b1.to(dtype=weights["0.bias"].dtype),
            "2.weight": grad_w2.to(dtype=weights["2.weight"].dtype),
            "2.bias": grad_b2.to(dtype=weights["2.bias"].dtype),
        }

    # 处理恰好一个环境时间步：先写入一次快权重，再用更新后的快模型读取并提交新状态。
    def forward(
        # self 指向当前层实例。
        self,
        # 输入 token 的约定形状为 (batch, num_tokens, dim)。
        tokens: Tensor,
        # state=None 表示从当前慢参数模板开始，否则接续显式传入的已提交状态。
        state: TTTState | None = None,
        token_valid_mask: Tensor | None = None,
        update_mask: Tensor | None = None,
        _skip_step_sync: bool = False,
    # 返回残差输出以及本次更新后新提交的 TTTState。
    ) -> tuple[Tensor, TTTState]:
        """Update fast weights from ``tokens`` and apply the updated memory."""

        # Guard inference_mode check outside torch.compile tracing to prevent
        # per-layer Dynamo graph breaks while preserving the eager safety contract.
        compiling = torch.compiler.is_compiling()
        if not compiling and torch.is_inference_mode_enabled():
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
            # 检查状态能否与当前批次和快模型安全配合（编译构图时跳过主机同步检查）。
            if not compiling:
                self._validate_state(state, batch_size, check_step_nonneg=not _skip_step_sync)
            # 复用完整的当前快参数 W_t，而不是把它解释为相对 W_0 的增量。
            fast_weights = state.fast_weights
            # 接续此前已经提交的环境时间步索引。
            step = state.step

        if token_valid_mask is not None:
            if token_valid_mask.shape != tokens.shape[:2]:
                raise ValueError("token_valid_mask must have shape (batch, num_tokens)")
            token_valid_mask = token_valid_mask.to(device=tokens.device, dtype=torch.bool)
            tokens = torch.where(token_valid_mask[..., None], tokens, 0.0)
        if update_mask is not None:
            if update_mask.shape != (batch_size,):
                raise ValueError("update_mask must have shape (batch,)")
            update_mask = update_mask.to(device=tokens.device, dtype=torch.bool)
            if token_valid_mask is None:
                token_valid_mask = update_mask[:, None].expand(tokens.shape[:2])
            else:
                token_valid_mask = token_valid_mask & update_mask[:, None]
        if token_valid_mask is not None:
            tokens = torch.where(token_valid_mask[..., None], tokens, 0.0)

        # 一次投影后沿特征维等分三份；这些特征承担读输入、写输入和写目标角色，不执行注意力。
        query, key, value = self.to_qkv(tokens).chunk(3, dim=-1)
        if self.qk_norm:
            query = self._rms_normalize_fp32(query, eps=self.norm_eps)
            key = self._rms_normalize_fp32(key, eps=self.norm_eps)
            if token_valid_mask is not None:
                query = torch.where(token_valid_mask[..., None], query, 0.0)
                key = torch.where(token_valid_mask[..., None], key, 0.0)
        # 为更新后快模型的读取输入编码当前环境位置。
        query = self._apply_temporal_rope(query, step)
        # 为本次内循环拟合所用的写入输入编码同一环境位置。
        key = self._apply_temporal_rope(key, step)

        # Each batch element owns a separate fast model. The analytic batched
        # inner-loop gradient stays fully differentiable through standard
        # autograd so an outer task loss can meta-learn W0, Q/K/V, the gate,
        # and the learning-rate scale without vmap/torch.func.grad overhead.
        if compiling:
            memory_probe = None
            after_vmap_allocated = None
            fast_weight_grads = self._fast_mlp_inner_grads_batched(
                fast_weights,
                key,
                value,
                token_valid_mask,
            )
        else:
            memory_probe = self._start_memory_probe()
            try:
                fast_weight_grads = self._fast_mlp_inner_grads_batched(
                    fast_weights,
                    key,
                    value,
                    token_valid_mask,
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
            # Keep fast-weight SGD opmath in FP32 so BF16 weight storage never quantizes inner_lr.
            name: (
                weights.float()
                - inner_lr.to(device=weights.device, dtype=torch.float32) * fast_weight_grads[name].float()
            ).to(dtype=weights.dtype)
            # 保持参数名及遍历结构与传入快权重一致。
            for name, weights in fast_weights.items()
        }

        if update_mask is not None:
            next_fast_weights = {
                name: torch.where(update_mask.reshape(batch_size, *([1] * (weights.ndim - 1))),
                                  next_fast_weights[name], weights)
                for name, weights in fast_weights.items()
            }

        # Update first, then apply the updated memory to the query.
        # 沿批维用各样本刚更新的快模型处理自己的 query，得到记忆读取结果。
        memory_output = self._fast_mlp_forward_batched(next_fast_weights, query)
        if self.out_norm:
            # 归一化读出并按输入 token 自身的 RMS（detach）对齐尺度，
            # 使 tanh(gate) 直接对应相对残差流的注入比例且不诱发 W/v 膨胀。
            token_rms = (
                tokens.detach()
                .float()
                .square()
                .mean(dim=-1, keepdim=True)
                .sqrt()
                .to(device=memory_output.device, dtype=memory_output.dtype)
            )
            memory_output = (
                self._rms_normalize_fp32(memory_output, eps=self.norm_eps)
                * token_rms
            )
        # 实际残差门是原始逐通道参数的 tanh，并被适配到记忆输出的设备和类型。
        gate = self.gate.tanh().to(device=memory_output.device, dtype=memory_output.dtype)
        # 逐通道门通过广播作用于 batch 和 token 两个轴，再与原输入形成残差。
        output = tokens + gate * memory_output

        if not compiling:
            self._finish_memory_probe(
                memory_probe,
                after_vmap_allocated=after_vmap_allocated,
            )

        if not compiling and self._capture_diagnostics:
            with torch.no_grad():
                valid_mask = (
                    token_valid_mask
                    if token_valid_mask is not None
                    else torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
                )
                diag = (
                    {}
                    if state is None or self._last_diagnostics is None
                    else dict(self._last_diagnostics)
                )
                if state is None:
                    l_before = self._fast_mlp_inner_loss_batched(
                        {k: v.detach() for k, v in fast_weights.items()},
                        key.detach(),
                        value.detach(),
                        token_valid_mask,
                    ).float().mean().item()
                    l_after = self._fast_mlp_inner_loss_batched(
                        {k: v.detach() for k, v in next_fast_weights.items()},
                        key.detach(),
                        value.detach(),
                        token_valid_mask,
                    ).float().mean().item()
                    denom = valid_mask.float().sum().clamp_min(1.0)
                    q_n = (query.detach().float().norm(dim=-1) * valid_mask.float()).sum() / denom
                    k_n = (key.detach().float().norm(dim=-1) * valid_mask.float()).sum() / denom
                    diag["t0_inner_loss_before"] = l_before
                    diag["t0_inner_loss_after"] = l_after
                    diag["t0_overshoot"] = float(l_after > l_before)
                    diag["t0_q_norm"] = q_n.item()
                    diag["t0_k_norm"] = k_n.item()
                    diag["t0_q_over_k"] = (q_n / k_n.clamp_min(1e-8)).item()
                w0_0 = self.fast_model[0].weight.detach().float()
                w_cur_0 = next_fast_weights["0.weight"].detach().float()
                d_w1 = (
                    (w_cur_0 - w0_0.unsqueeze(0)).flatten(1).norm(dim=1)
                    / w0_0.norm().clamp_min(1e-8)
                ).mean().item()
                w0_2 = self.fast_model[2].weight.detach().float()
                w_cur_2 = next_fast_weights["2.weight"].detach().float()
                d_w2 = (
                    (w_cur_2 - w0_2.unsqueeze(0)).flatten(1).norm(dim=1)
                    / w0_2.norm().clamp_min(1e-8)
                ).mean().item()
                diag["drift_w1"] = d_w1
                diag["drift_w2"] = d_w2
                self._last_diagnostics = diag

        # 返回输出及全新状态；step 加一表示本环境时间步的唯一一次更新已经提交。
        if update_mask is None:
            next_step = step + 1
        else:
            if torch.is_tensor(step):
                steps = step.to(device=tokens.device, dtype=torch.long)
                if steps.ndim == 0:
                    steps = steps.expand(batch_size)
            else:
                steps = torch.full((batch_size,), step, dtype=torch.long, device=tokens.device)
            next_step = steps + update_mask.long()
        return output, TTTState(fast_weights=next_fast_weights, step=next_step)
