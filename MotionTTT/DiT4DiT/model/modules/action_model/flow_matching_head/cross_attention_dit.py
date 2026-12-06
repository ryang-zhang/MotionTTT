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

import logging
from typing import Optional

import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import (
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    Timesteps,
)
from torch import nn
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from .ttt_layer import TTTLayer, TTTState

logger = logging.getLogger(__name__)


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
        use_ttt: bool = False,
        ttt_kwargs: Optional[dict] = None,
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

        # TTT exists only in Action DiT self-attention blocks. Visual-language
        # tokens stay on the cross-attention path and never enter fast memory.
        self.ttt = TTTLayer(dim=dim, **(ttt_kwargs or {})) if use_ttt else None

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

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.LongTensor] = None,
        ttt_state: Optional[TTTState] = None,
        token_valid_mask=None,
        ttt_update_mask=None,
        _skip_step_sync: bool = False,
    ):

        if token_valid_mask is not None:
            hidden_states = torch.where(token_valid_mask[..., None], hidden_states, 0.0)
            if encoder_hidden_states is None:
                encoder_attention_mask = token_valid_mask[:, None, :]
        # 0. Self-Attention
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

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

        # The fixed order is self-attention -> TTT -> FFN. TTT sees the full
        # action-side sequence [register tokens, state token, action tokens].
        next_ttt_state = None
        if self.ttt is not None:
            if token_valid_mask is None and ttt_update_mask is None:
                hidden_states, next_ttt_state = self.ttt(
                    hidden_states, ttt_state, _skip_step_sync=_skip_step_sync
                )
            else:
                hidden_states, next_ttt_state = self.ttt(
                    hidden_states, ttt_state, token_valid_mask=token_valid_mask,
                    update_mask=ttt_update_mask, _skip_step_sync=_skip_step_sync,
                )

        # 4. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)

        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        if token_valid_mask is not None:
            hidden_states = torch.where(token_valid_mask[..., None], hidden_states, 0.0)
        if self.ttt is not None:
            return hidden_states, next_ttt_state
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
        ttt_enabled: bool = False,
        ttt_memory_hidden_dim: Optional[int] = None,
        ttt_base_inner_lr: float = 0.1,
        ttt_gate_init: float = 1e-3,
        ttt_rope_theta: Optional[float] = 10_000.0,
        ttt_qk_norm: bool = False,
        ttt_out_norm: bool = False,
        ttt_memory_summary: bool = False,
        ttt_memory_summary_rank: Optional[int] = 0,
        gradient_checkpointing: bool = False,
        ttt_tbptt_chunk_size: Optional[int] = None,
        compile_dit_step: bool = False,
        **kwargs
    ):
        super().__init__()
        self.attention_head_dim = attention_head_dim
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.compile_dit_step = bool(compile_dit_step)
        if ttt_tbptt_chunk_size is not None and int(ttt_tbptt_chunk_size) <= 0:
            raise ValueError("ttt_tbptt_chunk_size must be positive when enabled")
        self.ttt_tbptt_chunk_size = (
            None if ttt_tbptt_chunk_size is None else int(ttt_tbptt_chunk_size)
        )
        if ttt_enabled and not interleave_self_attention:
            raise ValueError("TTT requires interleave_self_attention=True")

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
            ttt_kwargs = {
                "memory_hidden_dim": ttt_memory_hidden_dim,
                "base_inner_lr": ttt_base_inner_lr,
                "gate_init": ttt_gate_init,
                "rope_theta": ttt_rope_theta,
                "qk_norm": ttt_qk_norm,
                "out_norm": ttt_out_norm,
                "memory_summary": ttt_memory_summary,
                "memory_summary_rank": ttt_memory_summary_rank,
                "memory_summary_label": f"transformer_block_{idx}",
            }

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
                    use_ttt=ttt_enabled and use_self_attn,
                    ttt_kwargs=ttt_kwargs,
                )
            ]
        self.transformer_blocks = nn.ModuleList(all_blocks)
        self.num_ttt_layers = sum(block.ttt is not None for block in self.transformer_blocks)
        self._ttt_blocks = [block for block in self.transformer_blocks if block.ttt is not None]
        self._ttt_param_keys = [
            tuple(name for name, _ in block.ttt.fast_model.named_parameters())
            for block in self._ttt_blocks
        ]
        self._compiled_train_step_cache: dict = {}
        self._compiled_infer_step_cache: dict = {}
        self._compile_warned: bool = False

        # Output blocks
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, self.config.output_dim)
        print(
            "Total number of DiT parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def _validate_ttt_states(self, ttt_states):
        if ttt_states is None:
            return [None] * self.num_ttt_layers
        if len(ttt_states) != self.num_ttt_layers:
            raise ValueError(
                f"Expected {self.num_ttt_layers} TTT states, got {len(ttt_states)}"
            )
        return list(ttt_states)

    def _apply(self, fn, recurse: bool = True):
        if hasattr(self, "_compiled_train_step_cache"):
            self._compiled_train_step_cache.clear()
        if hasattr(self, "_compiled_infer_step_cache"):
            self._compiled_infer_step_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _can_compile_ttt_step(self, device: torch.device) -> bool:
        if device.type != "cuda" or self.num_ttt_layers <= 0:
            return False
        for blk in self._ttt_blocks:
            if blk.ttt.memory_summary or blk.ttt._capture_diagnostics:
                return False
        return True

    def _prepare_initial_compiled_states(
        self,
        ttt_states,
        batch_size: int,
        device: torch.device,
        *,
        per_example_step: bool,
    ):
        """Validate incoming states eagerly and fill None entries so k=0 shares the exact compiled graph."""
        validated = self._validate_ttt_states(ttt_states)
        orig_int_steps: list[Optional[int]] = []
        prepared: list[TTTState] = []
        for blk, st in zip(self._ttt_blocks, validated):
            if st is None:
                # Materialize contiguous initial fast weights so k=0 and k>=1 share
                # identical batch-dim strides (1 Dynamo compilation instead of 2).
                fw = {
                    name: val.contiguous()
                    for name, val in blk.ttt._initial_fast_weights(batch_size).items()
                }
                if per_example_step:
                    step_t = torch.zeros((batch_size,), dtype=torch.long, device=device)
                    orig_int_steps.append(None)
                else:
                    step_t = torch.zeros((), dtype=torch.long, device=device)
                    orig_int_steps.append(0)
                prepared.append(TTTState(fast_weights=fw, step=step_t))
            else:
                blk.ttt._validate_state(st, batch_size)
                if isinstance(st.step, int):
                    if per_example_step:
                        step_t = torch.full((batch_size,), st.step, dtype=torch.long, device=device)
                        orig_int_steps.append(None)
                    else:
                        step_t = torch.tensor(st.step, dtype=torch.long, device=device)
                        orig_int_steps.append(int(st.step))
                else:
                    step_t = st.step.to(device=device, dtype=torch.long)
                    if per_example_step and step_t.ndim == 0:
                        step_t = step_t.expand(batch_size)
                    orig_int_steps.append(None)
                prepared.append(TTTState(fast_weights=st.fast_weights, step=step_t))
        return prepared, orig_int_steps

    def _get_compiled_infer_step(self, cache_key):
        fn = self._compiled_infer_step_cache.get(cache_key)
        if fn is not None:
            return fn
        output_keys = self._ttt_param_keys
        dit_ref = self

        def _infer_step(hidden, conditioning, time, encoder_mask, token_mask, update_mask, *state_values):
            states = dit_ref._unpack_ttt_states(output_keys, state_values)
            out, nxt = dit_ref.forward(
                hidden,
                conditioning,
                timestep=time,
                encoder_attention_mask=encoder_mask,
                ttt_states=states,
                return_ttt_states=True,
                token_valid_mask=token_mask,
                ttt_update_mask=update_mask,
            )
            _, next_values = dit_ref._pack_ttt_states(nxt)
            return (out, *next_values)

        compiled = torch.compile(_infer_step, mode="reduce-overhead", fullgraph=True)
        self._compiled_infer_step_cache[cache_key] = compiled
        return compiled

    def _get_compiled_train_step(self, cache_key, *, use_ckpt: bool):
        fn = self._compiled_train_step_cache.get(cache_key)
        if fn is not None:
            return fn
        output_keys = self._ttt_param_keys
        dit_ref = self

        def _train_step_core(hidden, conditioning, time, encoder_mask, token_mask, update_mask, *state_values):
            states = dit_ref._unpack_ttt_states(output_keys, state_values)
            out, nxt = dit_ref.forward(
                hidden,
                conditioning,
                timestep=time,
                encoder_attention_mask=encoder_mask,
                ttt_states=states,
                return_ttt_states=True,
                token_valid_mask=token_mask,
                ttt_update_mask=update_mask,
            )
            _, next_values = dit_ref._pack_ttt_states(nxt)
            return (out, *next_values)

        if use_ckpt:
            def _train_step_ckpt(hidden, conditioning, time, encoder_mask, token_mask, update_mask, *state_values):
                return checkpoint(
                    _train_step_core,
                    hidden,
                    conditioning,
                    time,
                    encoder_mask,
                    token_mask,
                    update_mask,
                    *state_values,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            compiled = torch.compile(_train_step_ckpt, mode="default", fullgraph=True)
        else:
            compiled = torch.compile(_train_step_core, mode="default", fullgraph=True)
        self._compiled_train_step_cache[cache_key] = compiled
        return compiled

    def forward_compiled_infer(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: Optional[torch.LongTensor] = None,
        *,
        encoder_attention_mask=None,
        ttt_states=None,
        token_valid_mask=None,
        ttt_update_mask=None,
    ):
        """CUDA-Graphed single-step inference (eval + no_grad) with zero step-recompilation."""
        if torch.is_inference_mode_enabled():
            raise RuntimeError(
                "TTTLayer requires torch.func.grad for its fast-weight update; "
                "use torch.no_grad(), not torch.inference_mode(), during prediction."
            )
        if self.training or torch.is_grad_enabled() or not self._can_compile_ttt_step(hidden_states.device):
            return self.forward(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timestep,
                encoder_attention_mask=encoder_attention_mask,
                ttt_states=ttt_states,
                return_ttt_states=True,
                token_valid_mask=token_valid_mask,
                ttt_update_mask=ttt_update_mask,
            )
        batch_size = hidden_states.shape[0]
        per_ex_step = ttt_update_mask is not None
        prepared_states, orig_int_steps = self._prepare_initial_compiled_states(
            ttt_states,
            batch_size,
            hidden_states.device,
            per_example_step=per_ex_step,
        )
        _, state_values = self._pack_ttt_states(prepared_states)
        step_is_0d = not per_ex_step and all(s.step.ndim == 0 for s in prepared_states)
        cache_key = (
            encoder_attention_mask is not None,
            token_valid_mask is not None,
            ttt_update_mask is not None,
            step_is_0d,
            tuple(hidden_states.shape),
            tuple(encoder_hidden_states.shape),
            hidden_states.dtype,
            hidden_states.device,
        )
        try:
            compiled = self._get_compiled_infer_step(cache_key)
            torch.compiler.cudagraph_mark_step_begin()
            res = compiled(
                hidden_states,
                encoder_hidden_states,
                timestep,
                encoder_attention_mask,
                token_valid_mask,
                ttt_update_mask,
                *state_values,
            )
            # Clone outputs out of CUDAGraph static buffers so chained rollouts cannot alias.
            out = res[0].clone()
            cloned_vals = [v.clone() if torch.is_tensor(v) else v for v in res[1:]]
            next_states = self._unpack_ttt_states(self._ttt_param_keys, cloned_vals)
            if not per_ex_step:
                restored: list[TTTState] = []
                for orig_s, st in zip(orig_int_steps, next_states):
                    if orig_s is not None:
                        restored.append(TTTState(fast_weights=st.fast_weights, step=orig_s + 1))
                    else:
                        restored.append(st)
                next_states = restored
            return out, next_states
        except Exception as exc:
            if not self._compile_warned:
                logger.warning("DiT compiled inference failed (%s); falling back to eager.", exc)
                self._compile_warned = True
            return self.forward(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                timestep=timestep,
                encoder_attention_mask=encoder_attention_mask,
                ttt_states=ttt_states,
                return_ttt_states=True,
                token_valid_mask=token_valid_mask,
                ttt_update_mask=ttt_update_mask,
            )

    def _forward_single_step_blocks(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        encoder_attention_mask,
        ttt_states=None,
        collect_hidden_states=False,
        token_valid_mask=None,
        ttt_update_mask=None,
        _skip_step_sync: bool = False,
    ):
        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()
        current_ttt_states = self._validate_ttt_states(ttt_states)
        next_ttt_states = []
        ttt_index = 0
        all_hidden_states = [hidden_states] if collect_hidden_states else None

        mask_kwargs = {}
        if token_valid_mask is not None:
            mask_kwargs["token_valid_mask"] = token_valid_mask
        if ttt_update_mask is not None:
            mask_kwargs["ttt_update_mask"] = ttt_update_mask
        for idx, block in enumerate(self.transformer_blocks):
            if idx % 2 == 1 and self.config.interleave_self_attention:
                if block.ttt is not None:
                    hidden_states, next_state = block(
                        hidden_states,
                        attention_mask=None,
                        encoder_hidden_states=None,
                        encoder_attention_mask=None,
                        temb=temb,
                        ttt_state=current_ttt_states[ttt_index],
                        _skip_step_sync=_skip_step_sync,
                        **mask_kwargs,
                    )
                    next_ttt_states.append(next_state)
                    ttt_index += 1
                else:
                    hidden_states = block(
                        hidden_states,
                        attention_mask=None,
                        encoder_hidden_states=None,
                        encoder_attention_mask=None,
                        temb=temb,
                        **mask_kwargs,
                    )
            else:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    temb=temb,
                    **mask_kwargs,
                )
            if all_hidden_states is not None:
                all_hidden_states.append(hidden_states)

        return hidden_states, next_ttt_states, all_hidden_states

    def _project_output(self, hidden_states, temb):
        shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        return self.proj_out_2(hidden_states)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: Optional[torch.LongTensor] = None,
        return_all_hidden_states: bool = False,
        encoder_attention_mask=None,
        ttt_states=None,
        return_ttt_states: bool = False,
        token_valid_mask=None,
        ttt_update_mask=None,
        _skip_step_sync: bool = False,
    ):
        """Process one robot decision, optionally exposing committed TTT state."""
        temb = self.timestep_encoder(timestep)
        hidden_states, next_ttt_states, all_hidden_states = self._forward_single_step_blocks(
            hidden_states,
            encoder_hidden_states,
            temb,
            encoder_attention_mask,
            ttt_states=ttt_states,
            collect_hidden_states=return_all_hidden_states,
            token_valid_mask=token_valid_mask,
            ttt_update_mask=ttt_update_mask,
            _skip_step_sync=_skip_step_sync,
        )
        output = self._project_output(hidden_states, temb)

        if return_all_hidden_states:
            if return_ttt_states:
                return output, all_hidden_states, next_ttt_states
            return output, all_hidden_states
        if return_ttt_states:
            return output, next_ttt_states
        return output

    @staticmethod
    def _pack_ttt_states(states):
        """Expose recurrent tensors to reentrant checkpoint's autograd boundary."""
        keys, values = [], []
        for state in states:
            keys.append(None if state is None else tuple(state.fast_weights))
            if state is not None:
                values.extend(state.fast_weights.values())
                values.append(state.step)
        return keys, values

    @staticmethod
    def _unpack_ttt_states(keys, values):
        states, offset = [], 0
        for names in keys:
            if names is None:
                states.append(None)
            else:
                weights = dict(zip(names, values[offset:offset + len(names)]))
                states.append(TTTState(weights, values[offset + len(names)]))
                offset += len(names) + 1
        return states

    def _checkpoint_sequence_step(
        self, hidden_states, encoder_hidden_states, timestep,
        encoder_attention_mask, ttt_states, token_valid_mask, ttt_update_mask,
        *, _skip_step_sync: bool = False,
    ):
        # Recompute one complete decision with reentrant checkpoint, passing slow
        # parameters & fast weights explicitly so ZeRO-2 hooks fire exactly once.
        state_keys, state_values = self._pack_ttt_states(ttt_states)
        output_keys = self._ttt_param_keys
        trainable = {name: param for name, param in self.named_parameters() if param.requires_grad}
        num_parameters = len(trainable)

        def run_step(hidden, conditioning, time, encoder_mask, token_mask, update_mask, *values):
            # Pass slow parameters through the checkpoint too. During replay,
            # functional_call uses checkpoint's detached leaves; their gradients
            # return to the original parameters in the outer graph exactly once.
            # Otherwise each decision's nested backward would trigger ZeRO-2's
            # reduction hooks again for the same shared parameter.
            parameters = dict(zip(trainable, values[:num_parameters]))
            states = self._unpack_ttt_states(state_keys, values[num_parameters:])
            output, next_states = functional_call(
                self, parameters, (hidden, conditioning),
                dict(timestep=time, encoder_attention_mask=encoder_mask,
                     ttt_states=states, return_ttt_states=True,
                     token_valid_mask=token_mask, ttt_update_mask=update_mask,
                     _skip_step_sync=_skip_step_sync),
            )
            _, next_values = self._pack_ttt_states(next_states)
            return (output, *next_values)

        result = checkpoint(
            run_step, hidden_states, encoder_hidden_states, timestep,
            encoder_attention_mask, token_valid_mask, ttt_update_mask,
            *trainable.values(), *state_values,
            use_reentrant=True, preserve_rng_state=True,
        )
        return result[0], self._unpack_ttt_states(output_keys, result[1:])

    def forward_sequence(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_attention_mask=None,
        ttt_states=None,
        token_valid_mask=None,
        sequence_valid_mask=None,
    ):
        """Scan K robot decisions in order while carrying per-layer TTT state.

        ``ttt_tbptt_chunk_size`` detaches the recurrent TTT state between
        fixed-size decision chunks. The loss may still cover every decision;
        only gradients crossing a chunk boundary are truncated.
        """
        if hidden_states.ndim != 4:
            raise ValueError(
                "hidden_states must have shape (B, K, T, D), "
                f"got {tuple(hidden_states.shape)}"
            )
        if encoder_hidden_states.ndim != 4:
            raise ValueError(
                "encoder_hidden_states must have shape (B, K, S, C), "
                f"got {tuple(encoder_hidden_states.shape)}"
            )
        if timestep.shape != hidden_states.shape[:2]:
            raise ValueError(
                f"timestep must have shape {tuple(hidden_states.shape[:2])}, "
                f"got {tuple(timestep.shape)}"
            )
        batch_size, sequence_length = hidden_states.shape[:2]
        if encoder_hidden_states.shape[:2] != (batch_size, sequence_length):
            raise ValueError("Action and conditioning sequences must share B and K")

        current_states = self._validate_ttt_states(ttt_states)
        has_trainable_params = any(p.requires_grad for p in self.parameters())

        # Optional fullgraph compiled single-step sequence scan on CUDA (3.0-4.0x faster).
        if (
            self.compile_dit_step
            and self.training
            and torch.is_grad_enabled()
            and self._can_compile_ttt_step(hidden_states.device)
        ):
            per_ex_step = sequence_valid_mask is not None
            try:
                prepared_states, orig_int_steps = self._prepare_initial_compiled_states(
                    current_states,
                    batch_size,
                    hidden_states.device,
                    per_example_step=per_ex_step,
                )
                step_needs_grad = (
                    hidden_states.requires_grad
                    or encoder_hidden_states.requires_grad
                    or has_trainable_params
                    or any(
                        any(w.requires_grad for w in state.fast_weights.values())
                        for state in prepared_states
                    )
                )
                use_ckpt = bool(self.gradient_checkpointing and step_needs_grad)
                step_is_0d = not per_ex_step and all(s.step.ndim == 0 for s in prepared_states)
                cache_key = (
                    use_ckpt,
                    encoder_attention_mask is not None,
                    token_valid_mask is not None,
                    sequence_valid_mask is not None,
                    step_is_0d,
                    hidden_states.dtype,
                    hidden_states.device,
                )
                compiled_step = self._get_compiled_train_step(cache_key, use_ckpt=use_ckpt)
                outputs = []
                cur = prepared_states
                for decision_index in range(sequence_length):
                    step_mask = (
                        None
                        if encoder_attention_mask is None
                        else encoder_attention_mask[:, decision_index]
                    )
                    tok_mask = (
                        None if token_valid_mask is None else token_valid_mask[:, decision_index]
                    )
                    upd_mask = (
                        None if sequence_valid_mask is None else sequence_valid_mask[:, decision_index]
                    )
                    _, state_values = self._pack_ttt_states(cur)
                    res = compiled_step(
                        hidden_states[:, decision_index],
                        encoder_hidden_states[:, decision_index],
                        timestep[:, decision_index],
                        step_mask,
                        tok_mask,
                        upd_mask,
                        *state_values,
                    )
                    outputs.append(res[0])
                    cur = self._unpack_ttt_states(self._ttt_param_keys, res[1:])
                    if (
                        self.ttt_tbptt_chunk_size is not None
                        and (decision_index + 1) % self.ttt_tbptt_chunk_size == 0
                        and decision_index + 1 < sequence_length
                    ):
                        cur = [state.detach() for state in cur]
                if not per_ex_step:
                    restored: list[TTTState] = []
                    for orig_s, st in zip(orig_int_steps, cur):
                        if orig_s is not None:
                            restored.append(
                                TTTState(fast_weights=st.fast_weights, step=orig_s + sequence_length)
                            )
                        else:
                            restored.append(st)
                    cur = restored
                return torch.stack(outputs, dim=1), cur
            except Exception as exc:
                if not self._compile_warned:
                    logger.warning("DiT compiled training step failed (%s); falling back to eager.", exc)
                    self._compile_warned = True

        outputs = []
        for decision_index in range(sequence_length):
            step_mask = (
                None
                if encoder_attention_mask is None
                else encoder_attention_mask[:, decision_index]
            )
            step_needs_grad = (
                hidden_states.requires_grad
                or encoder_hidden_states.requires_grad
                or has_trainable_params
                or any(
                    state is not None and any(w.requires_grad for w in state.fast_weights.values())
                    for state in current_states
                )
            )
            skip_sync = decision_index > 0
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and step_needs_grad:
                output, current_states = self._checkpoint_sequence_step(
                    hidden_states[:, decision_index],
                    encoder_hidden_states[:, decision_index],
                    timestep[:, decision_index], step_mask, current_states,
                    None if token_valid_mask is None else token_valid_mask[:, decision_index],
                    None if sequence_valid_mask is None else sequence_valid_mask[:, decision_index],
                    _skip_step_sync=skip_sync,
                )
                outputs.append(output)
            else:
                temb = self.timestep_encoder(timestep[:, decision_index])
                step_hidden, current_states, _ = self._forward_single_step_blocks(
                    hidden_states[:, decision_index],
                    encoder_hidden_states[:, decision_index],
                    temb,
                    step_mask,
                    ttt_states=current_states,
                    collect_hidden_states=False,
                    token_valid_mask=None if token_valid_mask is None else token_valid_mask[:, decision_index],
                    ttt_update_mask=None if sequence_valid_mask is None else sequence_valid_mask[:, decision_index],
                    _skip_step_sync=skip_sync,
                )
                outputs.append(self._project_output(step_hidden, temb))

            if (
                self.ttt_tbptt_chunk_size is not None
                and (decision_index + 1) % self.ttt_tbptt_chunk_size == 0
                and decision_index + 1 < sequence_length
            ):
                current_states = [
                    None if state is None else state.detach()
                    for state in current_states
                ]

        return torch.stack(outputs, dim=1), current_states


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
