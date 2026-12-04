# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.activations import GELU
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import (
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    Timesteps,
)
from torch import nn


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps):
        dtype = next(self.parameters()).dtype
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        timesteps_emb = self.timestep_embedder(timesteps_proj)  # (N, D)
        return timesteps_emb


class AdaLayerNorm(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        chunk_dim: int = 0,
    ):
        super().__init__()
        self.chunk_dim = chunk_dim
        output_dim = embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        temb = self.linear(self.silu(temb))
        scale, shift = temb.chunk(2, dim=1)
        x = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",  # 'layer_norm', 'ada_norm', 'ada_norm_zero', 'ada_norm_single', 'ada_norm_continuous', 'layer_norm_i2vgen'
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        attention_type: str = "default",
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.activation_fn = activation_fn
        self.attention_bias = attention_bias
        self.norm_elementwise_affine = norm_elementwise_affine
        self.positional_embeddings = positional_embeddings
        self.num_positional_embeddings = num_positional_embeddings
        self.norm_type = norm_type

        if positional_embeddings and (num_positional_embeddings is None):
            raise ValueError(
                "If `positional_embedding` type is defined, `num_positition_embeddings` must also be defined."
            )

        if positional_embeddings == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEmbedding(
                dim, max_seq_length=num_positional_embeddings
            )
        else:
            self.pos_embed = None

        # Define 3 blocks. Each block has its own normalization layer.
        # 1. Self-Attn
        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            out_bias=attention_out_bias,
        )

        # 3. Feed-forward
        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
        if final_dropout:
            self.final_dropout = nn.Dropout(dropout)
        else:
            self.final_dropout = None

    def _shared_kv_cross_attention(
        self,
        norm_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact cross-attention sharing K/V across repeated diffusion steps.

        Expects ``norm_hidden_states`` of shape ``(R * B, S_q, C)`` ordered as
        ``(R, B, S_q, C)`` (from ``.repeat(R, 1, 1)``) and un-repeated
        ``encoder_hidden_states`` of shape ``(B, S_kv, D_enc)``. Projects K/V
        once on ``B`` and folds ``Q`` into ``(B, H, R * S_q, D)`` inside SDPA,
        keeping AdaLN, self-attention, and post-SDPA dropout at ``(R * B, S_q, C)``.
        """
        attn = self.attn1
        residual = norm_hidden_states
        rb, seq_q, _ = norm_hidden_states.shape
        bsz, seq_kv, _ = encoder_hidden_states.shape
        rep = rb // bsz
        heads = attn.heads

        query = attn.to_q(norm_hidden_states)
        enc = attn.norm_encoder_hidden_states(encoder_hidden_states) if attn.norm_cross else encoder_hidden_states
        key = attn.to_k(enc)
        value = attn.to_v(enc)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // heads

        query = (
            query.view(rep, bsz, seq_q, heads, head_dim)
            .permute(1, 3, 0, 2, 4)
            .reshape(bsz, heads, rep * seq_q, head_dim)
        )
        key = key.view(bsz, seq_kv, heads, head_dim).transpose(1, 2)
        value = value.view(bsz, seq_kv, heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        attn_mask = None
        if encoder_attention_mask is not None:
            attn_mask = attn.prepare_attention_mask(encoder_attention_mask, seq_kv, bsz)
            attn_mask = attn_mask.view(bsz, heads, -1, attn_mask.shape[-1])

        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        out = (
            out.view(bsz, heads, rep, seq_q, head_dim)
            .permute(2, 0, 3, 1, 4)
            .reshape(rb, seq_q, heads * head_dim)
            .to(query.dtype)
        )
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if attn.residual_connection:
            out = out + residual
        out = out / attn.rescale_output_factor
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:

        # 0. Self-Attention / Cross-Attention
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        if (
            encoder_hidden_states is not None
            and norm_hidden_states.shape[0] != encoder_hidden_states.shape[0]
        ):
            attn_output = self._shared_kv_cross_attention(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
            )
        else:
            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
            )
        if self.final_dropout:
            attn_output = self.final_dropout(attn_output)

        hidden_states = attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        # 4. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)

        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states

    def prepare_fast_inference(
        self,
        *,
        is_self_attn: bool,
        tembs: Optional[torch.Tensor] = None,
    ) -> int:
        """Build post-load non-persistent fast inference caches for this block.

        Precomputes static per-step AdaLayerNorm ``(1 + scale, shift)`` tensors
        and (for self-attention blocks) fused QKV weights without touching any
        registered parameters or ``state_dict()`` entries.

        Returns:
            Number of bytes allocated for cached tensors on this block.
        """
        attn = self.attn1
        if attn.spatial_norm is not None:
            raise NotImplementedError(
                "BasicTransformerBlock fast inference does not support spatial_norm."
            )

        self._fast_is_self_attn = bool(is_self_attn)
        self._fast_heads = int(attn.heads)
        self._fast_inner_dim = int(attn.to_q.out_features)
        self._fast_head_dim = self._fast_inner_dim // self._fast_heads
        self._fast_attn_scale = float(self._fast_head_dim) ** -0.5
        self._fast_has_group_norm = attn.group_norm is not None
        self._fast_has_norm_q = attn.norm_q is not None
        self._fast_has_norm_k = attn.norm_k is not None
        self._fast_norm_cross = bool(attn.norm_cross)
        self._fast_residual_connection = bool(attn.residual_connection)
        self._fast_rescale_output_factor = float(attn.rescale_output_factor)
        self._fast_ff_is_gelu = (
            len(self.ff.net) >= 3
            and isinstance(self.ff.net[0], GELU)
            and isinstance(self.ff.net[2], nn.Linear)
            and all(isinstance(m, nn.Dropout) for m in self.ff.net[1::2])
        )

        cache_bytes = 0

        # Static per-step AdaLayerNorm (1 + scale, shift).
        # Note: AdaLayerNorm.forward uses (scale, shift) chunk order.
        if self.norm_type == "ada_norm" and tembs is not None:
            ada_out = self.norm1.linear(self.norm1.silu(tembs))  # (num_steps, 2 * dim)
            scale, shift = ada_out.chunk(2, dim=1)
            one_plus_scale = (1.0 + scale).unsqueeze(1).unsqueeze(1)  # (num_steps, 1, 1, dim)
            shift_bcast = shift.unsqueeze(1).unsqueeze(1)
            scale_tuple = tuple(one_plus_scale[s].contiguous() for s in range(tembs.shape[0]))
            shift_tuple = tuple(shift_bcast[s].contiguous() for s in range(tembs.shape[0]))
            self._fast_ada_scale_plus_1 = scale_tuple
            self._fast_ada_shift = shift_tuple
            for t in scale_tuple:
                cache_bytes += t.numel() * t.element_size()
            for t in shift_tuple:
                cache_bytes += t.numel() * t.element_size()
        else:
            self._fast_ada_scale_plus_1 = None
            self._fast_ada_shift = None

        # Post-load fused Self-Attention QKV (single GEMM instead of 3).
        if (
            self._fast_is_self_attn
            and attn.to_q.in_features == attn.to_k.in_features == attn.to_v.in_features
            and attn.to_q.out_features == attn.to_k.out_features == attn.to_v.out_features == self._fast_inner_dim
        ):
            w_q = attn.to_q.weight.detach()
            w_k = attn.to_k.weight.detach()
            w_v = attn.to_v.weight.detach()
            qkv_w = torch.cat((w_q, w_k, w_v), dim=0).contiguous()
            self._fast_qkv_weight = qkv_w
            cache_bytes += qkv_w.numel() * qkv_w.element_size()

            b_q, b_k, b_v = attn.to_q.bias, attn.to_k.bias, attn.to_v.bias
            if b_q is None and b_k is None and b_v is None:
                self._fast_qkv_bias = None
            else:
                qkv_b = torch.cat(
                    (
                        b_q.detach() if b_q is not None else torch.zeros(w_q.shape[0], device=w_q.device, dtype=w_q.dtype),
                        b_k.detach() if b_k is not None else torch.zeros(w_k.shape[0], device=w_k.device, dtype=w_k.dtype),
                        b_v.detach() if b_v is not None else torch.zeros(w_v.shape[0], device=w_v.device, dtype=w_v.dtype),
                    ),
                    dim=0,
                ).contiguous()
                self._fast_qkv_bias = qkv_b
                cache_bytes += qkv_b.numel() * qkv_b.element_size()
        else:
            self._fast_qkv_weight = None
            self._fast_qkv_bias = None

        return cache_bytes

    def precompute_cross_attn_kv(
        self,
        encoder_hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute cross-attention (K, V) once per inference call for reuse across Euler steps.

        In FP32, PyTorch's ``scaled_dot_product_attention`` falls back to scalar
        SIMT sm80 FMHA (~65 us/call on 51x588). Pre-transposing and pre-scaling K
        once outside the Euler loop allows cuBLAS ``bmm`` (~15 us/call, 4x faster,
        zero extra persistent VRAM) while remaining mathematically identical.
        """
        attn = self.attn1
        enc = (
            attn.norm_encoder_hidden_states(encoder_hidden_states)
            if self._fast_norm_cross
            else encoder_hidden_states
        )
        bsz, seq_kv, _ = enc.shape
        heads = self._fast_heads
        head_dim = self._fast_head_dim

        k_proj = attn.to_k(enc)
        v_proj = attn.to_v(enc)

        if enc.dtype == torch.float32:
            if self._fast_has_norm_k:
                key = attn.norm_k(k_proj.view(bsz, seq_kv, heads, head_dim).transpose(1, 2))
                k_t_view = key.transpose(-2, -1)
            else:
                k_t_view = k_proj.view(bsz, seq_kv, heads, head_dim).permute(0, 2, 3, 1)
            k_t_scaled = torch.empty(
                (bsz, heads, head_dim, seq_kv), device=k_proj.device, dtype=k_proj.dtype
            )
            torch.mul(k_t_view, self._fast_attn_scale, out=k_t_scaled)
            k_t_3d = k_t_scaled.view(bsz * heads, head_dim, seq_kv)
            v_3d = v_proj.view(bsz, seq_kv, heads, head_dim).transpose(1, 2).contiguous().view(
                bsz * heads, seq_kv, head_dim
            )
            return k_t_3d, v_3d

        key = k_proj.view(bsz, seq_kv, heads, head_dim).transpose(1, 2)
        value = v_proj.view(bsz, seq_kv, heads, head_dim).transpose(1, 2)
        if self._fast_has_norm_k:
            key = attn.norm_k(key)
        return key.contiguous(), value.contiguous()

    def forward_fast(
        self,
        hidden_states: torch.Tensor,
        step_idx: int,
        cached_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe fast block forward using static AdaLN, cached cross-KV, and fused self-QKV."""
        # 1. Pre-attention norm (static AdaLayerNorm modulation when norm_type == "ada_norm")
        if self._fast_ada_scale_plus_1 is not None:
            norm_hidden_states = torch.addcmul(
                self._fast_ada_shift[step_idx],
                self.norm1.norm(hidden_states),
                self._fast_ada_scale_plus_1[step_idx],
            )
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        # 2. Self-Attention (fused QKV) or Cross-Attention (precomputed K/V)
        attn = self.attn1
        residual = norm_hidden_states
        if self._fast_has_group_norm:
            norm_hidden_states = attn.group_norm(norm_hidden_states.transpose(1, 2)).transpose(1, 2)

        bsz, seq_q, _ = norm_hidden_states.shape
        heads = self._fast_heads
        head_dim = self._fast_head_dim

        if cached_kv is not None:
            q_proj = attn.to_q(norm_hidden_states)
            if cached_kv[0].ndim == 3:
                # FP32 pre-scaled cuBLAS bmm cross-attention path
                k_t_3d, v_3d = cached_kv
                if bsz == 1:
                    q_3d = q_proj.view(seq_q, heads, head_dim).transpose(0, 1)
                else:
                    q_3d = (
                        q_proj.view(bsz, seq_q, heads, head_dim)
                        .transpose(1, 2)
                        .reshape(bsz * heads, seq_q, head_dim)
                    )
                if self._fast_has_norm_q:
                    q_3d = attn.norm_q(q_3d)
                probs = F.softmax(torch.bmm(q_3d, k_t_3d), dim=-1)
                attn_output = torch.bmm(probs, v_3d)
                if bsz == 1:
                    attn_output = attn_output.transpose(0, 1).reshape(1, seq_q, self._fast_inner_dim)
                else:
                    attn_output = (
                        attn_output.view(bsz, heads, seq_q, head_dim)
                        .transpose(1, 2)
                        .reshape(bsz, seq_q, self._fast_inner_dim)
                    )
            else:
                query = q_proj.view(bsz, seq_q, heads, head_dim).transpose(1, 2)
                if self._fast_has_norm_q:
                    query = attn.norm_q(query)
                key, value = cached_kv
                attn_output = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
                )
                attn_output = attn_output.transpose(1, 2).reshape(bsz, seq_q, self._fast_inner_dim)
        else:
            if self._fast_qkv_weight is not None:
                qkv = F.linear(norm_hidden_states, self._fast_qkv_weight, self._fast_qkv_bias)
                qkv = qkv.view(bsz, seq_q, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
                query, key, value = qkv.unbind(0)
            else:
                query = attn.to_q(norm_hidden_states).view(bsz, seq_q, heads, head_dim).transpose(1, 2)
                key = attn.to_k(norm_hidden_states).view(bsz, seq_q, heads, head_dim).transpose(1, 2)
                value = attn.to_v(norm_hidden_states).view(bsz, seq_q, heads, head_dim).transpose(1, 2)
            if self._fast_has_norm_q:
                query = attn.norm_q(query)
            if self._fast_has_norm_k:
                key = attn.norm_k(key)
            attn_output = F.scaled_dot_product_attention(
                query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False
            )
            attn_output = attn_output.transpose(1, 2).reshape(bsz, seq_q, self._fast_inner_dim)

        attn_output = attn.to_out[0](attn_output)
        if self.training:
            attn_output = attn.to_out[1](attn_output)
        if self._fast_residual_connection:
            attn_output = attn_output + residual
        if self._fast_rescale_output_factor != 1.0:
            attn_output = attn_output / self._fast_rescale_output_factor
        if self.training and self.final_dropout is not None:
            attn_output = self.final_dropout(attn_output)

        hidden_states = attn_output + hidden_states

        # 3. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        if self._fast_ff_is_gelu and not self.training:
            ff_gelu = self.ff.net[0]
            ff_output = self.ff.net[2](
                F.gelu(ff_gelu.proj(norm_hidden_states), approximate=ff_gelu.approximate)
            )
        else:
            ff_output = self.ff(norm_hidden_states)

        hidden_states = ff_output + hidden_states
        return hidden_states


class DiT(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    # register_to_config 的作用是创建类的时候会自动把传入的参数注册到 config 中，这样后续调用的时候可以通过 self.config.xxx 调用 还不是 self.xxx
    @register_to_config # 去看一下这个的作用 --> 将传入的参数注册到配置中 TODO 改为我们的单例模式, 写一个 能够merge 的 @merge_pram_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
        cross_attention_dim: Optional[int] = None,
        **kwargs
    ):
        super().__init__()
        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = False

        # Timestep encoder
        #  self.config.compute_dtype 可能不存在，要提前处理
        compute_dtype = getattr(self.config, 'compute_dtype', torch.float32)
        self.timestep_encoder = TimestepEncoder(
            embedding_dim=self.inner_dim, compute_dtype=compute_dtype
        )

        all_blocks = []
        for idx in range(self.config.num_layers):

            use_self_attn = idx % 2 == 1 and interleave_self_attention
            curr_cross_attention_dim = cross_attention_dim if not use_self_attn else None

            all_blocks += [
                BasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    dropout=self.config.dropout,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    norm_type=norm_type,
                    norm_elementwise_affine=self.config.norm_elementwise_affine,
                    norm_eps=self.config.norm_eps,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    final_dropout=final_dropout,
                    cross_attention_dim=curr_cross_attention_dim,
                )
            ]
        self.transformer_blocks = nn.ModuleList(all_blocks)

        # Output blocks
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, self.config.output_dim)
        print(
            "Total number of DiT parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        encoder_hidden_states: torch.Tensor,  # Shape: (B, S, D)
        timestep: Optional[torch.LongTensor] = None,
        return_all_hidden_states: bool = False,
        encoder_attention_mask=None
    ):
        # Encode timesteps
        temb = self.timestep_encoder(timestep)

        # Process through transformer blocks - single pass through the blocks
        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()

        all_hidden_states = [hidden_states]

        # Process through transformer blocks
        for idx, block in enumerate(self.transformer_blocks):
            if idx % 2 == 1 and self.config.interleave_self_attention:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=None,
                    encoder_attention_mask=None,
                    temb=temb,
                )
            else:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    temb=temb,
                )
            all_hidden_states.append(hidden_states)

        # Output processing
        conditioning = temb
        shift, scale = self.proj_out_1(F.silu(conditioning)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        if return_all_hidden_states:
            return self.proj_out_2(hidden_states), all_hidden_states
        else:
            return self.proj_out_2(hidden_states)

    @torch.no_grad()
    def prepare_fast_inference(
        self,
        timesteps_discretized: Sequence[int],
    ) -> dict:
        """Precompute static per-step timestep/AdaLN tables and fused self-attn QKV."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        num_steps = len(timesteps_discretized)

        t_tensor = torch.tensor(list(timesteps_discretized), dtype=torch.long, device=device)
        tembs = self.timestep_encoder(t_tensor).to(dtype=dtype)  # (num_steps, inner_dim)

        interleave = bool(self.config.interleave_self_attention)
        is_self_flags: List[bool] = []
        num_self_blocks = 0
        num_cross_blocks = 0
        cache_bytes = 0

        for idx, block in enumerate(self.transformer_blocks):
            is_self = (idx % 2 == 1) and interleave
            is_self_flags.append(is_self)
            if is_self:
                num_self_blocks += 1
            else:
                num_cross_blocks += 1
            cache_bytes += block.prepare_fast_inference(is_self_attn=is_self, tembs=tembs)

        # Output modulation: DiT.forward uses (shift, scale) chunk order.
        out_cond = self.proj_out_1(F.silu(tembs))  # (num_steps, 2 * inner_dim)
        out_shift, out_scale = out_cond.chunk(2, dim=1)
        out_scale_plus_1 = (1.0 + out_scale).unsqueeze(1).unsqueeze(1)
        out_shift_bcast = out_shift.unsqueeze(1).unsqueeze(1)
        self._fast_out_scale_plus_1 = tuple(out_scale_plus_1[s].contiguous() for s in range(num_steps))
        self._fast_out_shift = tuple(out_shift_bcast[s].contiguous() for s in range(num_steps))
        for t in self._fast_out_scale_plus_1:
            cache_bytes += t.numel() * t.element_size()
        for t in self._fast_out_shift:
            cache_bytes += t.numel() * t.element_size()

        self._fast_is_self_flags = tuple(is_self_flags)
        self._fast_num_steps = num_steps
        self._fast_prepared = True

        return {
            "num_cross_attn_blocks": num_cross_blocks,
            "num_self_attn_blocks": num_self_blocks,
            "cache_bytes": cache_bytes,
        }

    def precompute_cross_attn_kv(
        self,
        encoder_hidden_states: torch.Tensor,
    ) -> List[Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Compute cross-attention (K, V) once per call for all cross-attention blocks."""
        enc = encoder_hidden_states.contiguous()
        cached_kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        for is_self, block in zip(self._fast_is_self_flags, self.transformer_blocks):
            if is_self:
                cached_kv.append(None)
            else:
                cached_kv.append(block.precompute_cross_attn_kv(enc))
        return cached_kv

    def forward_fast(
        self,
        hidden_states: torch.Tensor,
        step_idx: int,
        cached_cross_kv: Sequence[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        output_last_k: Optional[int] = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe single denoising step using static caches and precomputed cross-KV."""
        hidden_states = hidden_states.contiguous()
        for block, kv in zip(self.transformer_blocks, cached_cross_kv):
            hidden_states = block.forward_fast(hidden_states, step_idx, cached_kv=kv)

        if output_last_k is not None:
            hidden_states = hidden_states[:, -output_last_k:]

        hidden_states = torch.addcmul(
            self._fast_out_shift[step_idx],
            self.norm_out(hidden_states),
            self._fast_out_scale_plus_1[step_idx],
        )
        return self.proj_out_2(hidden_states)


class SelfAttentionTransformer(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention=False,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = False

        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    dropout=self.config.dropout,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    final_dropout=final_dropout,
                )
                for _ in range(self.config.num_layers)
            ]
        )
        print(
            "Total number of SelfAttentionTransformer parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        return_all_hidden_states: bool = False,
    ):
        # Process through transformer blocks - single pass through the blocks
        hidden_states = hidden_states.contiguous()
        all_hidden_states = [hidden_states]

        # Process through transformer blocks
        for idx, block in enumerate(self.transformer_blocks):
            hidden_states = block(hidden_states)
            all_hidden_states.append(hidden_states)

        if return_all_hidden_states:
            return hidden_states, all_hidden_states
        else:
            return hidden_states
