"""Fast, mathematically equivalent CosmosTransformer3DModel ops (B3 + A2 + B4).

Lives entirely inside DiT4DiT (never modifies site-packages/diffusers) and keeps
100% identical ``state_dict()`` parameter/buffer keys:
  - T-compact AdaLN: computes ``CosmosAdaLayerNormZero`` / ``CosmosAdaLayerNorm``
    LoRA MLPs on ``(B, T, C)`` instead of ``(B, T*H_p*W_p, C)`` (196x less FLOPs
    and ~19-31 GiB less uncheckpointed activation memory at 224x224).
  - Unique-prompt cross-attention path: when all prompts in a batch are identical
    (``encoder_hidden_states.shape[0] == 1`` or ``stride(0) == 0`` with no mask),
    runs ``crossattn_proj`` and per-block ``attn2.to_k`` / ``to_v`` / ``norm_k``
    on ``B_unique = 1`` with autograd and folds ``Q`` into ``(1, H, B*S_q, D)``
    for contiguous Flash/cuDNN SDPA (exact forward & backward gradients).
  - Guards ``repeat_interleave(1)`` in ``FastCosmosAttnProcessor2_0`` (avoids 448
    full K/V copies/step when ``query_dim == key_dim``).
  - Casts ``norm_q`` / ``norm_k`` output to ``value.dtype`` so FP32 master weights
    under ``torch.autocast("cuda", dtype=torch.bfloat16)`` (DDP) never trigger an
    SDPA fp32/bf16 dtype mismatch.
  - Caches RoPE ``(cos, sin)`` and zero ``padding_mask`` per shape/device/dtype
    outside ``state_dict()``.
  - Direct early-exit after ``stop_after_layer`` (A2) with zero forward hooks and
    selective gradient checkpointing over the first ``num_checkpoint_layers`` blocks
    (B4), staying graph-break-free under ``torch.compile`` (B5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from diffusers.models.attention import GELU as DiffusersGELU
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_cosmos import (
    CosmosAttnProcessor2_0,
    CosmosTransformerBlock,
)


def _adaln_zero_apply(
    norm_mod: nn.Module,
    hidden_states: torch.Tensor,
    embedded_timestep: torch.Tensor,
    temb: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact equivalent of ``CosmosAdaLayerNormZero.forward`` supporting compact ``(B, T, C)``."""
    mod = norm_mod.activation(embedded_timestep)
    mod = norm_mod.linear_1(mod)
    mod = norm_mod.linear_2(mod)
    if temb is not None:
        mod = mod + temb

    shift, scale, gate = mod.chunk(3, dim=-1)
    normed = norm_mod.norm(hidden_states).to(hidden_states.dtype)

    if embedded_timestep.ndim == 2:
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
        gate = gate.unsqueeze(1)
        out = normed * (1 + scale) + shift
        return out, gate

    bsz, seq_len, dim = hidden_states.shape
    t_dim = embedded_timestep.shape[1]
    if t_dim != seq_len:
        hw = seq_len // t_dim
        out = (
            normed.view(bsz, t_dim, hw, dim) * (1 + scale.unsqueeze(2))
            + shift.unsqueeze(2)
        ).reshape(bsz, seq_len, dim)
        return out, gate

    out = normed * (1 + scale) + shift
    return out, gate


def _adaln_out_apply(
    norm_mod: nn.Module,
    hidden_states: torch.Tensor,
    embedded_timestep: torch.Tensor,
    temb: Optional[torch.Tensor],
) -> torch.Tensor:
    """Exact equivalent of ``CosmosAdaLayerNorm.forward`` supporting compact ``(B, T, C)``."""
    mod = norm_mod.activation(embedded_timestep)
    mod = norm_mod.linear_1(mod)
    mod = norm_mod.linear_2(mod)
    if temb is not None:
        mod = mod + temb[..., : 2 * norm_mod.embedding_dim]

    shift, scale = mod.chunk(2, dim=-1)
    normed = norm_mod.norm(hidden_states).to(hidden_states.dtype)

    if embedded_timestep.ndim == 2:
        return normed * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    bsz, seq_len, dim = hidden_states.shape
    t_dim = embedded_timestep.shape[1]
    if t_dim != seq_len:
        hw = seq_len // t_dim
        return (
            normed.view(bsz, t_dim, hw, dim) * (1 + scale.unsqueeze(2))
            + shift.unsqueeze(2)
        ).reshape(bsz, seq_len, dim)

    return normed * (1 + scale) + shift


def _gated_residual(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    sub_out: torch.Tensor,
) -> torch.Tensor:
    """Exact equivalent of ``hidden_states + gate * sub_out`` for compact ``(B, T, C)`` or full ``(B, S, C)``."""
    bsz, seq_len, dim = hidden_states.shape
    if gate.ndim == 3 and gate.shape[1] != seq_len and gate.shape[1] != 1:
        t_dim = gate.shape[1]
        hw = seq_len // t_dim
        gated = (gate.unsqueeze(2) * sub_out.view(bsz, t_dim, hw, dim)).reshape(bsz, seq_len, dim)
        return hidden_states + gated
    return hidden_states + gate * sub_out


class FastCosmosAttnProcessor2_0:
    """Drop-in fast replacement for diffusers ``CosmosAttnProcessor2_0``.

    Improvements over vanilla ``CosmosAttnProcessor2_0``:
      1. Guards ``repeat_interleave(query_idx // key_idx)`` when ``query_idx == key_idx``
         (eliminating useless K/V tensor copies and backward nodes).
      2. Casts ``norm_q`` / ``norm_k`` outputs back to ``value.dtype`` so FP32 master
         weights under ``torch.autocast("cuda", dtype=torch.bfloat16)`` keep Q/K/V
         dtype-consistent for Flash/cuDNN SDPA.
      3. When cross-attending to a single shared prompt (``encoder_hidden_states`` of
         shape ``(1, S_kv, C)`` or stride-0 ``(B, S_kv, C)`` with ``attention_mask is None``),
         computes ``to_k``, ``to_v``, ``norm_k`` once on ``B=1`` and folds ``Q`` into
         ``(1, H, B*S_q, D)`` for contiguous SDPA (exact forward + backward).
    """

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        is_cross = encoder_hidden_states is not None
        bsz, seq_q, _ = hidden_states.shape
        heads = attn.heads

        # 1. Shared single-prompt cross-attention fast path (B_unique == 1)
        if is_cross and attention_mask is None and bsz > 1:
            if encoder_hidden_states.shape[0] == 1:
                enc_u = encoder_hidden_states
            elif encoder_hidden_states.stride(0) == 0:
                enc_u = encoder_hidden_states[:1]
            else:
                enc_u = None

            if enc_u is not None:
                query = attn.to_q(hidden_states)
                key_u = attn.to_k(enc_u)
                val_u = attn.to_v(enc_u)

                query = query.unflatten(2, (heads, -1)).transpose(1, 2)  # (B, H, S_q, D)
                key_u = key_u.unflatten(2, (heads, -1)).transpose(1, 2)  # (1, H, S_kv, D)
                val_u = val_u.unflatten(2, (heads, -1)).transpose(1, 2)  # (1, H, S_kv, D)

                q_dtype = val_u.dtype
                query = attn.norm_q(query).to(q_dtype)
                key_u = attn.norm_k(key_u).to(q_dtype)

                if image_rotary_emb is not None:
                    query = apply_rotary_emb(query, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
                    key_u = apply_rotary_emb(key_u, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)

                q_dim = query.size(3)
                k_dim = key_u.size(3)
                if q_dim != k_dim:
                    rep = q_dim // k_dim
                    key_u = key_u.repeat_interleave(rep, dim=3)
                    val_u = val_u.repeat_interleave(rep, dim=3)

                # Fold B into S_q so Q, K_u, V_u are all contiguous with batch=1
                query_f = query.transpose(0, 1).reshape(1, heads, bsz * seq_q, q_dim)
                out_f = F.scaled_dot_product_attention(
                    query_f, key_u, val_u, attn_mask=None, dropout_p=0.0, is_causal=False
                )
                out = (
                    out_f.view(heads, bsz, seq_q, q_dim)
                    .permute(1, 2, 0, 3)
                    .reshape(bsz, seq_q, heads * q_dim)
                    .to(q_dtype)
                )
                out = attn.to_out[0](out)
                out = attn.to_out[1](out)
                return out

        # 2. Standard path (self-attention or heterogeneous cross-attention)
        if not is_cross:
            encoder_hidden_states = hidden_states
        elif encoder_hidden_states.shape[0] == 1 and bsz > 1:
            # Masked cross-attention with B_unique == 1: expand to B after KV proj
            query = attn.to_q(hidden_states).unflatten(2, (heads, -1)).transpose(1, 2)
            key_u = attn.to_k(encoder_hidden_states).unflatten(2, (heads, -1)).transpose(1, 2)
            val_u = attn.to_v(encoder_hidden_states).unflatten(2, (heads, -1)).transpose(1, 2)
            q_dtype = val_u.dtype
            query = attn.norm_q(query).to(q_dtype)
            key_u = attn.norm_k(key_u).to(q_dtype)
            q_dim = query.size(3)
            k_dim = key_u.size(3)
            if q_dim != k_dim:
                rep = q_dim // k_dim
                key_u = key_u.repeat_interleave(rep, dim=3)
                val_u = val_u.repeat_interleave(rep, dim=3)
            key = key_u.expand(bsz, -1, -1, -1).contiguous()
            value = val_u.expand(bsz, -1, -1, -1).contiguous()
            out = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )
            out = out.transpose(1, 2).flatten(2, 3).to(q_dtype)
            out = attn.to_out[0](out)
            out = attn.to_out[1](out)
            return out

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = query.unflatten(2, (heads, -1)).transpose(1, 2)
        key = key.unflatten(2, (heads, -1)).transpose(1, 2)
        value = value.unflatten(2, (heads, -1)).transpose(1, 2)

        q_dtype = value.dtype
        query = attn.norm_q(query).to(q_dtype)
        key = attn.norm_k(key).to(q_dtype)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)
            key = apply_rotary_emb(key, image_rotary_emb, use_real=True, use_real_unbind_dim=-2)

        q_dim = query.size(3)
        k_dim = key.size(3)
        if q_dim != k_dim:
            rep = q_dim // k_dim
            key = key.repeat_interleave(rep, dim=3)
            value = value.repeat_interleave(rep, dim=3)

        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        out = out.transpose(1, 2).flatten(2, 3).to(q_dtype)

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


class FastCosmosTransformerBlock(CosmosTransformerBlock):
    """Subclass of ``CosmosTransformerBlock`` supporting compact ``(B, T, C)`` AdaLN.

    Assigned via ``block.__class__ = FastCosmosTransformerBlock`` so parameter/buffer
    names and ``state_dict()`` keys remain 100% identical to diffusers.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        embedded_timestep: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        extra_pos_emb: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if extra_pos_emb is not None:
            hidden_states = hidden_states + extra_pos_emb

        # 1. Self Attention
        norm_hidden_states, gate = _adaln_zero_apply(self.norm1, hidden_states, embedded_timestep, temb)
        attn_output = self.attn1(norm_hidden_states, image_rotary_emb=image_rotary_emb)
        hidden_states = _gated_residual(hidden_states, gate, attn_output)

        # 2. Cross Attention
        norm_hidden_states, gate = _adaln_zero_apply(self.norm2, hidden_states, embedded_timestep, temb)
        attn_output = self.attn2(
            norm_hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask
        )
        hidden_states = _gated_residual(hidden_states, gate, attn_output)

        # 3. Feed Forward
        norm_hidden_states, gate = _adaln_zero_apply(self.norm3, hidden_states, embedded_timestep, temb)
        ff_output = self.ff(norm_hidden_states)
        hidden_states = _gated_residual(hidden_states, gate, ff_output)

        return hidden_states


def _unwrap_compiled(mod: nn.Module) -> nn.Module:
    return getattr(mod, "_orig_mod", mod)


def install_fast_cosmos_ops(transformer: nn.Module) -> None:
    """Install fast attention processors and compact-AdaLN block forward in-place."""
    if not hasattr(transformer, "transformer_blocks"):
        return
    # Share a single stateless processor instance across all blocks so torch.compile
    # does not trigger per-block `___check_obj_id(attn.processor)` guard misses.
    shared_proc = FastCosmosAttnProcessor2_0()
    for block in transformer.transformer_blocks:
        raw_block = _unwrap_compiled(block)
        if type(raw_block) is CosmosTransformerBlock:
            raw_block.__class__ = FastCosmosTransformerBlock
        raw_block.attn1.set_processor(shared_proc)
        raw_block.attn2.set_processor(shared_proc)
    if not hasattr(transformer, "_fast_rope_cache"):
        transformer._fast_rope_cache = {}
    if not hasattr(transformer, "_fast_zero_pad_cache"):
        transformer._fast_zero_pad_cache = {}


def uninstall_fast_cosmos_ops(transformer: nn.Module) -> None:
    """Restore vanilla diffusers ``CosmosTransformerBlock`` & ``CosmosAttnProcessor2_0``."""
    if not hasattr(transformer, "transformer_blocks"):
        return
    for block in transformer.transformer_blocks:
        raw_block = _unwrap_compiled(block)
        if type(raw_block) is FastCosmosTransformerBlock:
            raw_block.__class__ = CosmosTransformerBlock
        raw_block.attn1.set_processor(CosmosAttnProcessor2_0())
        raw_block.attn2.set_processor(CosmosAttnProcessor2_0())


def _get_cached_rope(
    transformer: nn.Module,
    hidden_states: torch.Tensor,
    fps: Optional[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    cache = getattr(transformer, "_fast_rope_cache", None)
    if cache is None:
        cache = {}
        transformer._fast_rope_cache = cache
    _, _, num_frames, height, width = hidden_states.shape
    key = (num_frames, height, width, fps, hidden_states.device)
    cached = cache.get(key)
    if cached is not None:
        return cached
    with torch.no_grad():
        cos, sin = transformer.rope(hidden_states, fps=fps)
    cached = (cos.detach(), sin.detach())
    cache[key] = cached
    return cached


def _get_cached_zero_padding_mask(
    transformer: nn.Module,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    cache = getattr(transformer, "_fast_zero_pad_cache", None)
    if cache is None:
        cache = {}
        transformer._fast_zero_pad_cache = cache
    key = (height, width, device, dtype)
    cached = cache.get(key)
    if cached is not None:
        return cached
    cached = torch.zeros((1, 1, 1, height, width), device=device, dtype=dtype)
    cache[key] = cached
    return cached


def fast_cosmos_forward(
    transformer: nn.Module,
    *,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    fps: Optional[int] = None,
    condition_mask: Optional[torch.Tensor] = None,
    padding_mask: Optional[torch.Tensor] = None,
    return_dict: bool = True,
    stop_after_layer: Optional[int] = None,
    num_checkpoint_layers: int = 0,
    is_zero_padding_mask: bool = False,
):
    """Fast, mathematically equivalent forward for ``CosmosTransformer3DModel``.

    Supports:
      - Direct early-exit after ``stop_after_layer`` (returns ``(B, S, D)`` hidden states
        directly without running tail blocks or forward hooks).
      - Compact ``(B, T, C)`` AdaLN broadcast over ``H_p * W_p``.
      - Unique-prompt ``B_unique == 1`` path for ``crossattn_proj`` and 28x ``attn2`` K/V.
      - Selective non-reentrant gradient checkpointing on blocks ``0..num_checkpoint_layers-1``.
    """
    batch_size, _, num_frames, height, width = hidden_states.shape

    # 1. Concatenate condition & padding masks
    if condition_mask is not None:
        hidden_states = torch.cat([hidden_states, condition_mask], dim=1)

    if transformer.config.concat_padding_mask:
        if is_zero_padding_mask or padding_mask is None:
            pad_1 = _get_cached_zero_padding_mask(
                transformer, height, width, hidden_states.device, hidden_states.dtype
            )
            pad_5d = pad_1.expand(batch_size, 1, num_frames, height, width)
        else:
            if padding_mask.shape[-2] != height or padding_mask.shape[-1] != width:
                padding_mask = F.interpolate(padding_mask, size=(height, width), mode="nearest")
            pad_5d = padding_mask.to(dtype=hidden_states.dtype).unsqueeze(2).expand(
                batch_size, 1, num_frames, height, width
            )
        hidden_states = torch.cat([hidden_states, pad_5d], dim=1)

    if attention_mask is not None:
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, S]

    # 2. Cached RoPE & optional learnable positional embeddings
    image_rotary_emb = _get_cached_rope(transformer, hidden_states, fps=fps)
    extra_pos_emb = (
        transformer.learnable_pos_embed(hidden_states)
        if transformer.config.extra_pos_embed_type
        else None
    )

    # 3. Patchify input
    p_t, p_h, p_w = transformer.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    hidden_states = transformer.patch_embed(hidden_states)
    hidden_states = hidden_states.flatten(1, 3)  # [B, THW, C]

    # 4. Compact timestep embeddings: keep (B, T, C) instead of expanding over H_p * W_p
    if timestep.ndim == 1:
        temb, embedded_timestep = transformer.time_embed(hidden_states, timestep)
        embedded_timestep = embedded_timestep.to(temb.dtype)
    elif timestep.ndim == 5:
        if timestep.shape != (batch_size, 1, num_frames, 1, 1):
            raise ValueError(
                f"Expected timestep to have shape [B, 1, T, 1, 1], but got {tuple(timestep.shape)}"
            )
        temb, embedded_timestep = transformer.time_embed(hidden_states, timestep.flatten())
        embedded_timestep = embedded_timestep.to(temb.dtype)
        # Keep compact (B, T, C) when p_t == 1 (Cosmos-2.5 uses patch_size=[1, 2, 2]).
        if p_t == 1:
            temb = temb.view(batch_size, post_patch_num_frames, -1)
            embedded_timestep = embedded_timestep.view(batch_size, post_patch_num_frames, -1)
        else:
            temb, embedded_timestep = (
                x.view(batch_size, post_patch_num_frames, 1, 1, -1)
                .expand(-1, -1, post_patch_height, post_patch_width, -1)
                .flatten(1, 3)
                for x in (temb, embedded_timestep)
            )
    else:
        raise ValueError(f"Unsupported timestep ndim={timestep.ndim}")

    # 5. Unique-prompt cross-attention projection (B_unique == 1 fast path)
    if (
        encoder_hidden_states.ndim == 3
        and encoder_hidden_states.shape[0] > 1
        and encoder_hidden_states.stride(0) == 0
        and attention_mask is None
    ):
        encoder_hidden_states = encoder_hidden_states[:1]

    if transformer.config.use_crossattn_projection:
        encoder_hidden_states = transformer.crossattn_proj(encoder_hidden_states)

    # 6. Transformer blocks (selective checkpointing + optional direct early-exit)
    blocks = transformer.transformer_blocks
    num_blocks = len(blocks)
    if stop_after_layer is not None:
        if stop_after_layer < 0 or stop_after_layer >= num_blocks:
            raise ValueError(f"stop_after_layer={stop_after_layer} out of bounds for {num_blocks} blocks")
        end_idx = stop_after_layer + 1
    else:
        end_idx = num_blocks

    use_ckpt = torch.is_grad_enabled() and num_checkpoint_layers > 0
    for idx in range(end_idx):
        block = blocks[idx]
        if use_ckpt and idx < num_checkpoint_layers:
            hidden_states = torch_checkpoint(
                block,
                hidden_states,
                encoder_hidden_states,
                embedded_timestep,
                temb,
                image_rotary_emb,
                extra_pos_emb,
                attention_mask,
                use_reentrant=False,
            )
        else:
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                embedded_timestep,
                temb,
                image_rotary_emb,
                extra_pos_emb,
                attention_mask,
            )

    if stop_after_layer is not None:
        return hidden_states

    # 7. Output norm (compact T AdaLN) & projection & unpatchify
    hidden_states = _adaln_out_apply(transformer.norm_out, hidden_states, embedded_timestep, temb)
    hidden_states = transformer.proj_out(hidden_states)
    hidden_states = hidden_states.unflatten(2, (p_h, p_w, p_t, -1))
    hidden_states = hidden_states.unflatten(1, (post_patch_num_frames, post_patch_height, post_patch_width))
    hidden_states = hidden_states.permute(0, 7, 1, 6, 2, 4, 3, 5)
    hidden_states = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    if not return_dict:
        return (hidden_states,)
    return Transformer2DModelOutput(sample=hidden_states)


def vanilla_cosmos_early_exit(
    transformer: nn.Module,
    *,
    hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    fps: Optional[int] = None,
    condition_mask: Optional[torch.Tensor] = None,
    padding_mask: Optional[torch.Tensor] = None,
    stop_after_layer: int,
) -> torch.Tensor:
    """Early-exit helper for vanilla (non-fast-ops) Cosmos Pass #1 under ``no_grad``."""
    batch_size, _, num_frames, height, width = hidden_states.shape

    if condition_mask is not None:
        hidden_states = torch.cat([hidden_states, condition_mask], dim=1)

    if transformer.config.concat_padding_mask:
        if padding_mask is None:
            pad_5d = torch.zeros(
                (batch_size, 1, num_frames, height, width),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        else:
            if padding_mask.shape[-2] != height or padding_mask.shape[-1] != width:
                padding_mask = F.interpolate(padding_mask, size=(height, width), mode="nearest")
            pad_5d = padding_mask.to(dtype=hidden_states.dtype).unsqueeze(2).expand(
                batch_size, 1, num_frames, height, width
            )
        hidden_states = torch.cat([hidden_states, pad_5d], dim=1)

    if attention_mask is not None:
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)

    image_rotary_emb = transformer.rope(hidden_states, fps=fps)
    extra_pos_emb = (
        transformer.learnable_pos_embed(hidden_states)
        if transformer.config.extra_pos_embed_type
        else None
    )

    p_t, p_h, p_w = transformer.config.patch_size
    post_patch_num_frames = num_frames // p_t
    post_patch_height = height // p_h
    post_patch_width = width // p_w

    hidden_states = transformer.patch_embed(hidden_states).flatten(1, 3)

    if timestep.ndim == 1:
        temb, embedded_timestep = transformer.time_embed(hidden_states, timestep)
    elif timestep.ndim == 5:
        temb, embedded_timestep = transformer.time_embed(hidden_states, timestep.flatten())
        temb, embedded_timestep = (
            x.view(batch_size, post_patch_num_frames, 1, 1, -1)
            .expand(-1, -1, post_patch_height, post_patch_width, -1)
            .flatten(1, 3)
            for x in (temb, embedded_timestep)
        )
    else:
        raise ValueError(f"Unsupported timestep ndim={timestep.ndim}")

    if transformer.config.use_crossattn_projection:
        encoder_hidden_states = transformer.crossattn_proj(encoder_hidden_states)

    blocks = transformer.transformer_blocks
    if stop_after_layer < 0 or stop_after_layer >= len(blocks):
        raise ValueError(f"stop_after_layer={stop_after_layer} out of bounds for {len(blocks)} blocks")
    for idx in range(stop_after_layer + 1):
        hidden_states = blocks[idx](
            hidden_states,
            encoder_hidden_states,
            embedded_timestep,
            temb,
            image_rotary_emb,
            extra_pos_emb,
            attention_mask,
        )
    return hidden_states


@dataclass(slots=True)
class CosmosFastAdaLNParams:
    """Precomputed static AdaLN modulation tensors for a single CosmosAdaLayerNormZero."""

    shift: torch.Tensor
    scale_plus_1: torch.Tensor
    gate: torch.Tensor
    eps: float


@dataclass(slots=True)
class CosmosFastBlockCache:
    """Precomputed static tensors & weight references for one Cosmos transformer block."""

    adaln1: CosmosFastAdaLNParams
    adaln2: CosmosFastAdaLNParams
    adaln3: CosmosFastAdaLNParams

    # Self-attention (attn1)
    a1_w_qkv: torch.Tensor
    a1_b_qkv: Optional[torch.Tensor]
    a1_wq: torch.Tensor
    a1_bq: Optional[torch.Tensor]
    a1_wk: torch.Tensor
    a1_bk: Optional[torch.Tensor]
    a1_wv: torch.Tensor
    a1_bv: Optional[torch.Tensor]
    a1_q_out: int
    a1_k_out: int
    a1_v_out: int
    a1_heads: int
    a1_head_dim: int
    a1_kv_repeat: int
    a1_can_pack_qk: bool
    a1_w_nqk: Optional[torch.Tensor]
    a1_eps_qk: float
    a1_norm_q: nn.Module
    a1_norm_k: nn.Module
    a1_w_out: torch.Tensor
    a1_b_out: Optional[torch.Tensor]

    # Cross-attention (attn2) with static precomputed prompt (K_txt, V_txt)
    a2_wq: torch.Tensor
    a2_bq: Optional[torch.Tensor]
    a2_heads: int
    a2_head_dim: int
    a2_w_nq: Optional[torch.Tensor]
    a2_eps_nq: float
    a2_norm_q: nn.Module
    a2_k_txt: torch.Tensor
    a2_v_txt: torch.Tensor
    a2_w_out: torch.Tensor
    a2_b_out: Optional[torch.Tensor]

    # Feed-forward (ff)
    ff_w1: Optional[torch.Tensor]
    ff_b1: Optional[torch.Tensor]
    ff_w2: Optional[torch.Tensor]
    ff_b2: Optional[torch.Tensor]
    ff_gelu_approx: str
    ff_fallback: Optional[nn.Module]


@dataclass
class CosmosFastInferenceCache:
    """GPU-resident static cache for zero-compile, CUDA-Graph-safe Cosmos B=1 inference."""

    blocks: List[CosmosFastBlockCache]
    use_fused_qkv: bool
    compact_adaln: bool
    patch_embed: nn.Module
    cos_4d: torch.Tensor
    sin_4d: torch.Tensor
    extra_pos_emb: Optional[torch.Tensor]
    static_mask_channels: torch.Tensor
    cond_mask: torch.Tensor
    cond_indicator: torch.Tensor
    padding_mask: Optional[torch.Tensor]
    in_timestep: torch.Tensor
    latents_mean_f32: torch.Tensor
    latents_std_f32: torch.Tensor
    height: int
    width: int
    num_frames_out: int
    t_out_lat: int
    h_lat: int
    w_lat: int
    t_p: int
    hw_p: int
    seq_len: int
    hidden_dim: int
    dtype: torch.dtype
    vae_dtype: torch.dtype
    prompt_kv_mb: float


def _precompute_static_adaln(
    norm_mod: nn.Module,
    embedded_timestep: torch.Tensor,
    temb: Optional[torch.Tensor],
    compact: bool,
) -> CosmosFastAdaLNParams:
    mod = norm_mod.activation(embedded_timestep)
    mod = norm_mod.linear_1(mod)
    mod = norm_mod.linear_2(mod)
    if temb is not None:
        mod = mod + temb
    shift, scale, gate = mod.chunk(3, dim=-1)
    scale_plus_1 = 1 + scale
    if compact:
        shift = shift.unsqueeze(2)
        scale_plus_1 = scale_plus_1.unsqueeze(2)
        gate = gate.unsqueeze(2)
    return CosmosFastAdaLNParams(
        shift=shift.detach().contiguous(),
        scale_plus_1=scale_plus_1.detach().contiguous(),
        gate=gate.detach().contiguous(),
        eps=float(norm_mod.norm.eps),
    )


@torch.no_grad()
def _benchmark_qkv_mode(
    block0: CosmosFastBlockCache,
    *,
    seq_len: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> bool:
    """Microbenchmark fused QKV vs 3x contiguous-slice QKV on block 0 (~5 ms)."""
    if device.type != "cuda" or not (block0.a1_q_out == block0.a1_k_out == block0.a1_v_out):
        return True

    x = torch.randn((1, seq_len, hidden_dim), device=device, dtype=dtype)

    def _run_fused() -> torch.Tensor:
        return F.linear(x, block0.a1_w_qkv, block0.a1_b_qkv)

    def _run_split() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            F.linear(x, block0.a1_wq, block0.a1_bq),
            F.linear(x, block0.a1_wk, block0.a1_bk),
            F.linear(x, block0.a1_wv, block0.a1_bv),
        )

    for _ in range(5):
        _run_fused()
        _run_split()
    torch.cuda.synchronize(device)

    iters = 12
    sf = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ef = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        sf[i].record()
        _run_fused()
        ef[i].record()

    ss = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    es = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        ss[i].record()
        _run_split()
        es[i].record()
    torch.cuda.synchronize(device)

    t_fused = sorted(a.elapsed_time(b) for a, b in zip(sf, ef))[iters // 2]
    t_split = sorted(a.elapsed_time(b) for a, b in zip(ss, es))[iters // 2]
    del x
    return t_fused <= t_split


@torch.no_grad()
def build_cosmos_fast_inference_cache(
    transformer: nn.Module,
    *,
    prompt_embeds_cpu_or_gpu: torch.Tensor,
    latents_mean: torch.Tensor,
    latents_std: torch.Tensor,
    sigma_0: float,
    extract_layer: int,
    height: int,
    width: int,
    num_frames_out: int,
    vae_scale_factor_temporal: int,
    vae_scale_factor_spatial: int,
    conditional_frame_timestep: float,
    vae_dtype: torch.dtype,
    device: torch.device,
) -> CosmosFastInferenceCache:
    """Build GPU-resident static caches for Cosmos2.5 B=1 fast inference (Measures #2 & #4).

    All caches and fused weights are built strictly post-load; original submodule names
    and ``state_dict()`` keys remain 100% intact. Self-attention ``to_q/to_k/to_v``
    weights are aliased onto contiguous slices of the fused ``w_qkv`` tensor so QKV
    fusion incurs 0 extra VRAM.
    """
    dtype = transformer.dtype
    blocks = transformer.transformer_blocks
    num_blocks = len(blocks)
    if extract_layer < 0 or extract_layer >= num_blocks:
        raise ValueError(f"extract_layer={extract_layer} out of bounds for {num_blocks} blocks")
    end_idx = int(extract_layer) + 1

    temporal_factor = max(1, int(vae_scale_factor_temporal))
    spatial_factor = max(1, int(vae_scale_factor_spatial))
    t_out_lat = (int(num_frames_out) - 1) // temporal_factor + 1
    h_lat = int(height) // spatial_factor
    w_lat = int(width) // spatial_factor

    p_t, p_h, p_w = transformer.config.patch_size
    t_p = t_out_lat // p_t
    h_p = h_lat // p_h
    w_p = w_lat // p_w
    hw_p = h_p * w_p
    seq_len = t_p * hw_p
    hidden_dim = int(transformer.config.num_attention_heads) * int(transformer.config.attention_head_dim)
    num_channels_latents = int(transformer.config.in_channels) - 1

    # 1. Static masks, RoPE, extra_pos_emb, and latents_mean/std on GPU
    cond_indicator = torch.zeros((1, 1, t_out_lat, 1, 1), device=device, dtype=dtype)
    cond_indicator[:, :, 0:1] = 1.0
    cond_mask = cond_indicator.expand(1, 1, t_out_lat, h_lat, w_lat).contiguous()

    if transformer.config.concat_padding_mask:
        padding_mask = torch.zeros((1, 1, t_out_lat, h_lat, w_lat), device=device, dtype=dtype)
        static_mask_channels = torch.cat([cond_mask, padding_mask], dim=1).contiguous()
    else:
        padding_mask = None
        static_mask_channels = cond_mask

    in_ch_total = num_channels_latents + int(static_mask_channels.shape[1])
    dummy_5d = torch.empty((1, in_ch_total, t_out_lat, h_lat, w_lat), device=device, dtype=dtype)
    cos, sin = transformer.rope(dummy_5d, fps=None)
    cos_4d = cos.detach()[None, None, :, :].contiguous()
    sin_4d = sin.detach()[None, None, :, :].contiguous()
    extra_pos_emb = (
        transformer.learnable_pos_embed(dummy_5d).detach().contiguous()
        if transformer.config.extra_pos_embed_type
        else None
    )
    del dummy_5d

    # 2. Static timestep & time_embed -> compact (1, T_p, D) when p_t == 1
    cond_timestep = torch.full((1, 1, t_out_lat, 1, 1), float(conditional_frame_timestep), device=device, dtype=dtype)
    sigma_t = torch.full((1,), float(sigma_0), device=device, dtype=dtype)
    in_timestep = (cond_indicator * cond_timestep + (1 - cond_indicator) * sigma_t).to(dtype).contiguous()

    dummy_hs = torch.empty((1, seq_len, hidden_dim), device=device, dtype=dtype)
    temb, embedded_timestep = transformer.time_embed(dummy_hs, in_timestep.flatten())
    embedded_timestep = embedded_timestep.to(temb.dtype)
    compact_adaln = p_t == 1
    if compact_adaln:
        temb = temb.view(1, t_p, -1)
        embedded_timestep = embedded_timestep.view(1, t_p, -1)
    else:
        temb, embedded_timestep = (
            x.view(1, t_p, 1, 1, -1).expand(-1, -1, h_p, w_p, -1).flatten(1, 3)
            for x in (temb, embedded_timestep)
        )
    del dummy_hs

    # 3. Measure #2: Move prompt_embeds to GPU once, project via crossattn_proj, then drop raw GPU copy
    prompt_gpu = prompt_embeds_cpu_or_gpu.to(device=device, dtype=dtype)
    if prompt_gpu.shape[0] > 1:
        prompt_gpu = prompt_gpu[:1]
    if transformer.config.use_crossattn_projection:
        enc_hs = transformer.crossattn_proj(prompt_gpu)
    else:
        enc_hs = prompt_gpu
    del prompt_gpu

    # 4. Per-block caches: static prompt KV, static 3x AdaLN, and zero-extra-VRAM fused Self-Attn QKV
    block_caches: List[CosmosFastBlockCache] = []
    prompt_kv_bytes = 0

    for idx in range(end_idx):
        raw_block = _unwrap_compiled(blocks[idx])
        adaln1 = _precompute_static_adaln(raw_block.norm1, embedded_timestep, temb, compact_adaln)
        adaln2 = _precompute_static_adaln(raw_block.norm2, embedded_timestep, temb, compact_adaln)
        adaln3 = _precompute_static_adaln(raw_block.norm3, embedded_timestep, temb, compact_adaln)

        # Self-attention (attn1): build fused QKV and alias original weight slices (0 extra VRAM)
        a1 = raw_block.attn1
        wq, wk, wv = a1.to_q.weight, a1.to_k.weight, a1.to_v.weight
        q_out, k_out, v_out = int(wq.shape[0]), int(wk.shape[0]), int(wv.shape[0])
        can_alias_w = (
            wq.dtype == wk.dtype == wv.dtype
            and wq.device == wk.device == wv.device
            and wq.shape[1] == wk.shape[1] == wv.shape[1]
        )
        w_qkv = torch.cat([wq.detach(), wk.detach(), wv.detach()], dim=0).contiguous()
        if can_alias_w:
            a1.to_q.weight.data = w_qkv[:q_out]
            a1.to_k.weight.data = w_qkv[q_out : q_out + k_out]
            a1.to_v.weight.data = w_qkv[q_out + k_out :]

        bq, bk, bv = a1.to_q.bias, a1.to_k.bias, a1.to_v.bias
        if bq is None and bk is None and bv is None:
            b_qkv = None
        else:
            zq = bq.detach() if bq is not None else torch.zeros(q_out, device=w_qkv.device, dtype=w_qkv.dtype)
            zk = bk.detach() if bk is not None else torch.zeros(k_out, device=w_qkv.device, dtype=w_qkv.dtype)
            zv = bv.detach() if bv is not None else torch.zeros(v_out, device=w_qkv.device, dtype=w_qkv.dtype)
            b_qkv = torch.cat([zq, zk, zv], dim=0).contiguous()
            if (
                bq is not None
                and bk is not None
                and bv is not None
                and bq.dtype == bk.dtype == bv.dtype
                and bq.device == bk.device == bv.device
            ):
                a1.to_q.bias.data = b_qkv[:q_out]
                a1.to_k.bias.data = b_qkv[q_out : q_out + k_out]
                a1.to_v.bias.data = b_qkv[q_out + k_out :]

        # Store non-persistent attribute on block (plain tensor in __dict__, never in state_dict)
        raw_block._fast_qkv_weight = w_qkv
        raw_block._fast_qkv_bias = b_qkv

        a1_heads = int(a1.heads)
        a1_q_dim = q_out // a1_heads
        a1_k_dim = k_out // a1_heads
        a1_kv_repeat = a1_q_dim // a1_k_dim
        a1_nq = a1.norm_q
        a1_nk = a1.norm_k
        a1_can_pack_qk = (
            q_out == k_out
            and getattr(a1_nq, "weight", None) is not None
            and getattr(a1_nk, "weight", None) is not None
            and getattr(a1_nq, "bias", None) is None
            and getattr(a1_nk, "bias", None) is None
            and a1_nq.weight.dtype in (torch.float16, torch.bfloat16)
            and a1_nk.weight.dtype == a1_nq.weight.dtype
            and float(a1_nq.eps) == float(a1_nk.eps)
        )
        a1_w_nqk = (
            torch.stack([a1_nq.weight.detach(), a1_nk.weight.detach()], dim=0)
            .view(2, 1, 1, a1_q_dim)
            .contiguous()
            if a1_can_pack_qk
            else None
        )
        a1_eps_qk = float(getattr(a1_nq, "eps", 1e-6))

        # Cross-attention (attn2): precompute GPU-resident (K_txt, V_txt) ready for SDPA
        a2 = raw_block.attn2
        a2_heads = int(a2.heads)
        a2_q_dim = int(a2.to_q.weight.shape[0]) // a2_heads
        k_txt = a2.to_k(enc_hs).unflatten(2, (a2_heads, -1)).transpose(1, 2)
        v_txt = a2.to_v(enc_hs).unflatten(2, (a2_heads, -1)).transpose(1, 2)
        kv_dtype = v_txt.dtype
        k_txt = a2.norm_k(k_txt).to(kv_dtype)
        k_dim = int(k_txt.size(3))
        v_dim = int(v_txt.size(3))
        if a2_q_dim != k_dim:
            k_txt = k_txt.repeat_interleave(a2_q_dim // k_dim, dim=3)
        if a2_q_dim != v_dim:
            v_txt = v_txt.repeat_interleave(a2_q_dim // v_dim, dim=3)
        k_txt = k_txt.detach().contiguous()
        v_txt = v_txt.detach().contiguous()
        prompt_kv_bytes += k_txt.numel() * k_txt.element_size() + v_txt.numel() * v_txt.element_size()

        a2_nq = a2.norm_q
        a2_w_nq = (
            a2_nq.weight.detach()
            if (
                getattr(a2_nq, "weight", None) is not None
                and getattr(a2_nq, "bias", None) is None
                and a2_nq.weight.dtype in (torch.float16, torch.bfloat16)
            )
            else None
        )
        a2_eps_nq = float(getattr(a2_nq, "eps", 1e-6))

        # Feed-forward (ff): direct linear+gelu fast path when standard GELU FFN
        ff_net = getattr(raw_block.ff, "net", None)
        if (
            ff_net is not None
            and len(ff_net) == 3
            and isinstance(ff_net[0], DiffusersGELU)
            and isinstance(ff_net[1], nn.Dropout)
            and isinstance(ff_net[2], nn.Linear)
        ):
            ff_w1 = ff_net[0].proj.weight.detach()
            ff_b1 = ff_net[0].proj.bias.detach() if ff_net[0].proj.bias is not None else None
            ff_w2 = ff_net[2].weight.detach()
            ff_b2 = ff_net[2].bias.detach() if ff_net[2].bias is not None else None
            ff_gelu_approx = str(getattr(ff_net[0], "approximate", "none"))
            ff_fallback = None
        else:
            ff_w1 = ff_b1 = ff_w2 = ff_b2 = None
            ff_gelu_approx = "none"
            ff_fallback = raw_block.ff

        block_caches.append(
            CosmosFastBlockCache(
                adaln1=adaln1,
                adaln2=adaln2,
                adaln3=adaln3,
                a1_w_qkv=w_qkv,
                a1_b_qkv=b_qkv,
                a1_wq=a1.to_q.weight.detach(),
                a1_bq=a1.to_q.bias.detach() if a1.to_q.bias is not None else None,
                a1_wk=a1.to_k.weight.detach(),
                a1_bk=a1.to_k.bias.detach() if a1.to_k.bias is not None else None,
                a1_wv=a1.to_v.weight.detach(),
                a1_bv=a1.to_v.bias.detach() if a1.to_v.bias is not None else None,
                a1_q_out=q_out,
                a1_k_out=k_out,
                a1_v_out=v_out,
                a1_heads=a1_heads,
                a1_head_dim=a1_q_dim,
                a1_kv_repeat=a1_kv_repeat,
                a1_can_pack_qk=a1_can_pack_qk,
                a1_w_nqk=a1_w_nqk,
                a1_eps_qk=a1_eps_qk,
                a1_norm_q=a1_nq,
                a1_norm_k=a1_nk,
                a1_w_out=a1.to_out[0].weight.detach(),
                a1_b_out=a1.to_out[0].bias.detach() if a1.to_out[0].bias is not None else None,
                a2_wq=a2.to_q.weight.detach(),
                a2_bq=a2.to_q.bias.detach() if a2.to_q.bias is not None else None,
                a2_heads=a2_heads,
                a2_head_dim=a2_q_dim,
                a2_w_nq=a2_w_nq,
                a2_eps_nq=a2_eps_nq,
                a2_norm_q=a2_nq,
                a2_k_txt=k_txt,
                a2_v_txt=v_txt,
                a2_w_out=a2.to_out[0].weight.detach(),
                a2_b_out=a2.to_out[0].bias.detach() if a2.to_out[0].bias is not None else None,
                ff_w1=ff_w1,
                ff_b1=ff_b1,
                ff_w2=ff_w2,
                ff_b2=ff_b2,
                ff_gelu_approx=ff_gelu_approx,
                ff_fallback=ff_fallback,
            )
        )

    del enc_hs, temb, embedded_timestep

    # Auto-select fused vs 3x-slice QKV on the active GPU (both read the same aliased w_qkv buffer)
    use_fused_qkv = _benchmark_qkv_mode(
        block_caches[0],
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        device=device,
        dtype=dtype,
    )

    latents_mean_f32 = latents_mean.detach().to(device=device, dtype=torch.float32).contiguous()
    latents_std_f32 = latents_std.detach().to(device=device, dtype=torch.float32).contiguous()
    if latents_mean_f32.ndim == 5 and latents_mean_f32.shape[2] > 1:
        latents_mean_f32 = latents_mean_f32[:, :, :1].contiguous()
    if latents_std_f32.ndim == 5 and latents_std_f32.shape[2] > 1:
        latents_std_f32 = latents_std_f32[:, :, :1].contiguous()

    return CosmosFastInferenceCache(
        blocks=block_caches,
        use_fused_qkv=use_fused_qkv,
        compact_adaln=compact_adaln,
        patch_embed=_unwrap_compiled(transformer.patch_embed),
        cos_4d=cos_4d,
        sin_4d=sin_4d,
        extra_pos_emb=extra_pos_emb,
        static_mask_channels=static_mask_channels,
        cond_mask=cond_mask,
        cond_indicator=cond_indicator,
        padding_mask=padding_mask,
        in_timestep=in_timestep,
        latents_mean_f32=latents_mean_f32,
        latents_std_f32=latents_std_f32,
        height=int(height),
        width=int(width),
        num_frames_out=int(num_frames_out),
        t_out_lat=t_out_lat,
        h_lat=h_lat,
        w_lat=w_lat,
        t_p=t_p,
        hw_p=hw_p,
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        dtype=dtype,
        vae_dtype=vae_dtype,
        prompt_kv_mb=float(prompt_kv_bytes) / (1024.0 * 1024.0),
    )


def _apply_static_adaln(
    hs: torch.Tensor,
    params: CosmosFastAdaLNParams,
    *,
    compact: bool,
    t_p: int,
    hw_p: int,
    seq_len: int,
    hidden_dim: int,
) -> torch.Tensor:
    normed = F.layer_norm(hs, (hidden_dim,), None, None, params.eps)
    if compact:
        return (normed.view(1, t_p, hw_p, hidden_dim) * params.scale_plus_1 + params.shift).reshape(
            1, seq_len, hidden_dim
        )
    return normed * params.scale_plus_1 + params.shift


def _apply_static_gated_residual(
    hs: torch.Tensor,
    gate: torch.Tensor,
    sub_out: torch.Tensor,
    *,
    compact: bool,
    t_p: int,
    hw_p: int,
    seq_len: int,
    hidden_dim: int,
) -> torch.Tensor:
    if compact:
        return hs + (gate * sub_out.view(1, t_p, hw_p, hidden_dim)).reshape(1, seq_len, hidden_dim)
    return hs + gate * sub_out


def fast_cosmos_inference_forward(
    cache: CosmosFastInferenceCache,
    in_latents: torch.Tensor,
) -> torch.Tensor:
    """Zero-compile, 100% CUDA-Graph-capturable, bit-exact Cosmos2.5 B=1 forward."""
    hs_5d = torch.cat([in_latents, cache.static_mask_channels], dim=1)
    hs = cache.patch_embed(hs_5d).flatten(1, 3)

    cos_4d = cache.cos_4d
    sin_4d = cache.sin_4d
    extra_pos_emb = cache.extra_pos_emb
    compact = cache.compact_adaln
    t_p = cache.t_p
    hw_p = cache.hw_p
    seq_len = cache.seq_len
    hidden_dim = cache.hidden_dim
    dtype = cache.dtype
    use_fused_qkv = cache.use_fused_qkv

    for b in cache.blocks:
        if extra_pos_emb is not None:
            hs = hs + extra_pos_emb

        # 1. Self-Attention (static AdaLN + fused/sliced QKV + packed QK RMSNorm & RoPE)
        nh = _apply_static_adaln(
            hs, b.adaln1, compact=compact, t_p=t_p, hw_p=hw_p, seq_len=seq_len, hidden_dim=hidden_dim
        )
        if use_fused_qkv:
            qkv = F.linear(nh, b.a1_w_qkv, b.a1_b_qkv)
            if b.a1_can_pack_qk and b.a1_q_out == b.a1_v_out:
                qkv = qkv.view(1, seq_len, 3, b.a1_heads, b.a1_head_dim)
                qk = qkv[0, :, :2].permute(1, 2, 0, 3)  # (2, H, S, D)
                v = qkv[:, :, 2].transpose(1, 2)        # (1, H, S, D)
            else:
                q, k, v = qkv.split((b.a1_q_out, b.a1_k_out, b.a1_v_out), dim=-1)
                q = q.unflatten(2, (b.a1_heads, -1)).transpose(1, 2)
                k = k.unflatten(2, (b.a1_heads, -1)).transpose(1, 2)
                v = v.unflatten(2, (b.a1_heads, -1)).transpose(1, 2)
                qk = None
        else:
            q = F.linear(nh, b.a1_wq, b.a1_bq).view(1, seq_len, b.a1_heads, b.a1_head_dim).transpose(1, 2)
            k = F.linear(nh, b.a1_wk, b.a1_bk).unflatten(2, (b.a1_heads, -1)).transpose(1, 2)
            v = F.linear(nh, b.a1_wv, b.a1_bv).unflatten(2, (b.a1_heads, -1)).transpose(1, 2)
            qk = torch.cat([q, k], dim=0) if b.a1_can_pack_qk else None

        if qk is not None:
            qkf = qk.float()
            qk = (qkf * torch.rsqrt(qkf.pow(2).mean(-1, keepdim=True) + b.a1_eps_qk)).to(dtype) * b.a1_w_nqk
            qkf = qk.float()
            x1, x2 = qkf.chunk(2, dim=-1)
            qk = (qkf * cos_4d + torch.cat((-x2, x1), dim=-1) * sin_4d).to(dtype)
            q, k = qk.split(1, dim=0)
        else:
            q = b.a1_norm_q(q).to(dtype)
            k = b.a1_norm_k(k).to(dtype)
            qf = q.float()
            q1, q2 = qf.chunk(2, dim=-1)
            q = (qf * cos_4d + torch.cat((-q2, q1), dim=-1) * sin_4d).to(dtype)
            kf = k.float()
            k1, k2 = kf.chunk(2, dim=-1)
            k = (kf * cos_4d + torch.cat((-k2, k1), dim=-1) * sin_4d).to(dtype)
            if b.a1_kv_repeat > 1:
                k = k.repeat_interleave(b.a1_kv_repeat, dim=3)
                v = v.repeat_interleave(b.a1_kv_repeat, dim=3)

        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        ao = F.linear(ao.transpose(1, 2).reshape(1, seq_len, hidden_dim), b.a1_w_out, b.a1_b_out)
        hs = _apply_static_gated_residual(
            hs, b.adaln1.gate, ao, compact=compact, t_p=t_p, hw_p=hw_p, seq_len=seq_len, hidden_dim=hidden_dim
        )

        # 2. Cross-Attention (static AdaLN + GPU-resident precomputed prompt K/V)
        nh = _apply_static_adaln(
            hs, b.adaln2, compact=compact, t_p=t_p, hw_p=hw_p, seq_len=seq_len, hidden_dim=hidden_dim
        )
        q = F.linear(nh, b.a2_wq, b.a2_bq).view(1, seq_len, b.a2_heads, b.a2_head_dim).transpose(1, 2)
        if b.a2_w_nq is not None:
            qf = q.float()
            q = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + b.a2_eps_nq)).to(dtype) * b.a2_w_nq
        else:
            q = b.a2_norm_q(q).to(dtype)
        ao = F.scaled_dot_product_attention(q, b.a2_k_txt, b.a2_v_txt, attn_mask=None, dropout_p=0.0, is_causal=False)
        ao = F.linear(ao.transpose(1, 2).reshape(1, seq_len, hidden_dim), b.a2_w_out, b.a2_b_out)
        hs = _apply_static_gated_residual(
            hs, b.adaln2.gate, ao, compact=compact, t_p=t_p, hw_p=hw_p, seq_len=seq_len, hidden_dim=hidden_dim
        )

        # 3. Feed-Forward (static AdaLN + direct linear/GELU)
        nh = _apply_static_adaln(
            hs, b.adaln3, compact=compact, t_p=t_p, hw_p=hw_p, seq_len=seq_len, hidden_dim=hidden_dim
        )
        if b.ff_fallback is None:
            ff_o = F.linear(
                F.gelu(F.linear(nh, b.ff_w1, b.ff_b1), approximate=b.ff_gelu_approx),
                b.ff_w2,
                b.ff_b2,
            )
        else:
            ff_o = b.ff_fallback(nh)
        hs = _apply_static_gated_residual(
            hs, b.adaln3.gate, ff_o, compact=compact, t_p=t_p, hw_p=hw_p, seq_len=seq_len, hidden_dim=hidden_dim
        )

    return hs


@dataclass(slots=True)
class _WanConv3dSpec:
    weight: torch.Tensor
    bias: Optional[torch.Tensor]
    stride: Tuple[int, int, int]
    dilation: Tuple[int, int, int]
    groups: int
    pad: Tuple[int, int, int, int, int, int]
    needs_pad: bool


@dataclass(slots=True)
class _WanRMSNormSpec:
    scale: float
    gamma_f32: torch.Tensor
    bias_f32: Optional[torch.Tensor]
    dim: int


@dataclass(slots=True)
class _WanResBlockSpec:
    shortcut: Optional[_WanConv3dSpec]
    norm1: _WanRMSNormSpec
    conv1: _WanConv3dSpec
    norm2: _WanRMSNormSpec
    conv2: _WanConv3dSpec


@dataclass(slots=True)
class _WanResampleSpec:
    resample: nn.Module


@dataclass(slots=True)
class _WanAttnSpec:
    norm: _WanRMSNormSpec
    to_qkv_w: torch.Tensor
    to_qkv_b: Optional[torch.Tensor]
    proj_w: torch.Tensor
    proj_b: Optional[torch.Tensor]


@dataclass(slots=True)
class FastWanVAEEncoderPlan:
    """Pre-parsed bit-exact T=1 WanVAE encoder execution plan (zero autocast / zero feat_cache)."""

    conv_in: _WanConv3dSpec
    layers: Tuple[object, ...]
    norm_out: _WanRMSNormSpec
    conv_out: _WanConv3dSpec
    quant_conv: _WanConv3dSpec


def _wan_conv3d_spec(conv: nn.Module) -> _WanConv3dSpec:
    pad = tuple(int(p) for p in conv._padding)
    return _WanConv3dSpec(
        weight=conv.weight.detach(),
        bias=conv.bias.detach() if conv.bias is not None else None,
        stride=tuple(int(s) for s in conv.stride),
        dilation=tuple(int(d) for d in conv.dilation),
        groups=int(conv.groups),
        pad=pad,
        needs_pad=any(p != 0 for p in pad),
    )


def _wan_norm_spec(norm: nn.Module) -> _WanRMSNormSpec:
    return _WanRMSNormSpec(
        scale=float(norm.scale),
        gamma_f32=norm.gamma.detach().float().contiguous(),
        bias_f32=norm.bias.detach().float().contiguous() if torch.is_tensor(norm.bias) else None,
        dim=1 if bool(norm.channel_first) else -1,
    )


@torch.no_grad()
def build_fast_wan_vae_encoder_plan(vae: nn.Module) -> Optional[FastWanVAEEncoderPlan]:
    """Parse ``AutoencoderKLWan`` encoder into a flat, zero-overhead T=1 CUDA-Graph plan.

    Matches ``with torch.autocast("cuda", dtype=torch.bfloat16): vae.encode(x)`` bit-for-bit
    without entering ``torch.autocast`` or allocating per-layer ``feat_cache`` clones.
    Returns ``None`` if the VAE uses an unsupported layout (caller falls back safely).
    """
    try:
        from diffusers.models.autoencoders.autoencoder_kl_wan import (
            WanAttentionBlock,
            WanCausalConv3d,
            WanEncoder3d,
            WanResample,
            WanResidualBlock,
            WanRMS_norm,
        )
    except Exception:
        return None

    encoder = getattr(vae, "encoder", None)
    quant_conv = getattr(vae, "quant_conv", None)
    cfg = getattr(vae, "config", None)
    if (
        not isinstance(encoder, WanEncoder3d)
        or not isinstance(quant_conv, WanCausalConv3d)
        or getattr(cfg, "patch_size", None) is not None
        or bool(getattr(vae, "use_tiling", False))
        or not isinstance(encoder.nonlinearity, nn.SiLU)
        or not isinstance(encoder.conv_in, WanCausalConv3d)
        or not isinstance(encoder.norm_out, WanRMS_norm)
        or not isinstance(encoder.conv_out, WanCausalConv3d)
    ):
        return None

    def _parse_resblock(blk: nn.Module) -> Optional[_WanResBlockSpec]:
        if not isinstance(blk, WanResidualBlock) or not isinstance(blk.nonlinearity, nn.SiLU):
            return None
        if isinstance(blk.conv_shortcut, WanCausalConv3d):
            sc = _wan_conv3d_spec(blk.conv_shortcut)
        elif isinstance(blk.conv_shortcut, nn.Identity):
            sc = None
        else:
            return None
        if not (
            isinstance(blk.norm1, WanRMS_norm)
            and isinstance(blk.conv1, WanCausalConv3d)
            and isinstance(blk.norm2, WanRMS_norm)
            and isinstance(blk.conv2, WanCausalConv3d)
        ):
            return None
        return _WanResBlockSpec(
            shortcut=sc,
            norm1=_wan_norm_spec(blk.norm1),
            conv1=_wan_conv3d_spec(blk.conv1),
            norm2=_wan_norm_spec(blk.norm2),
            conv2=_wan_conv3d_spec(blk.conv2),
        )

    def _parse_attn(attn: nn.Module) -> Optional[_WanAttnSpec]:
        if not isinstance(attn, WanAttentionBlock) or not isinstance(attn.norm, WanRMS_norm):
            return None
        return _WanAttnSpec(
            norm=_wan_norm_spec(attn.norm),
            to_qkv_w=attn.to_qkv.weight.detach(),
            to_qkv_b=attn.to_qkv.bias.detach() if attn.to_qkv.bias is not None else None,
            proj_w=attn.proj.weight.detach(),
            proj_b=attn.proj.bias.detach() if attn.proj.bias is not None else None,
        )

    layers: List[object] = []
    for layer in encoder.down_blocks:
        if isinstance(layer, WanResidualBlock):
            spec = _parse_resblock(layer)
            if spec is None:
                return None
            layers.append(spec)
        elif isinstance(layer, WanResample):
            if layer.mode not in ("downsample2d", "downsample3d", "none"):
                return None
            layers.append(_WanResampleSpec(resample=layer.resample))
        elif isinstance(layer, WanAttentionBlock):
            spec = _parse_attn(layer)
            if spec is None:
                return None
            layers.append(spec)
        else:
            return None

    mid = encoder.mid_block
    first_mid = _parse_resblock(mid.resnets[0])
    if first_mid is None:
        return None
    layers.append(first_mid)
    for attn, resnet in zip(mid.attentions, mid.resnets[1:]):
        if attn is not None:
            aspec = _parse_attn(attn)
            if aspec is None:
                return None
            layers.append(aspec)
        rspec = _parse_resblock(resnet)
        if rspec is None:
            return None
        layers.append(rspec)

    return FastWanVAEEncoderPlan(
        conv_in=_wan_conv3d_spec(encoder.conv_in),
        layers=tuple(layers),
        norm_out=_wan_norm_spec(encoder.norm_out),
        conv_out=_wan_conv3d_spec(encoder.conv_out),
        quant_conv=_wan_conv3d_spec(quant_conv),
    )


def _run_wan_conv3d(spec: _WanConv3dSpec, x: torch.Tensor) -> torch.Tensor:
    if spec.needs_pad:
        x = F.pad(x, spec.pad)
    return F.conv3d(x, spec.weight, spec.bias, spec.stride, (0, 0, 0), spec.dilation, spec.groups)


def _run_wan_norm(spec: _WanRMSNormSpec, x: torch.Tensor, *, with_silu: bool) -> torch.Tensor:
    # Exact op order matching WanRMS_norm under torch.autocast("cuda", dtype=torch.bfloat16)
    y = F.normalize(x.float(), dim=spec.dim) * spec.scale * spec.gamma_f32
    if spec.bias_f32 is not None:
        y = y + spec.bias_f32
    if with_silu:
        y = F.silu(y)
    return y.to(x.dtype)


def fast_wan_vae_encode_t1(plan: FastWanVAEEncoderPlan, x: torch.Tensor) -> torch.Tensor:
    """Bit-exact, CUDA-Graph-safe T=1 WanVAE encode returning posterior ``parameters`` (B, 2C, 1, H', W')."""
    t = _run_wan_conv3d(plan.conv_in, x)
    for layer in plan.layers:
        if type(layer) is _WanResBlockSpec:
            h = _run_wan_conv3d(layer.shortcut, t) if layer.shortcut is not None else t
            t = _run_wan_conv3d(layer.conv1, _run_wan_norm(layer.norm1, t, with_silu=True))
            t = _run_wan_conv3d(layer.conv2, _run_wan_norm(layer.norm2, t, with_silu=True))
            t = t + h
        elif type(layer) is _WanResampleSpec:
            # B=1, T=1: squeeze(2)/unsqueeze(2) is zero-copy (bit-identical to permute+reshape)
            t = layer.resample(t.squeeze(2)).unsqueeze(2)
        else:
            # _WanAttnSpec (B=1, T=1)
            ident = t
            x2 = t.squeeze(2)
            b, c, h_sp, w_sp = x2.shape
            x2 = _run_wan_norm(layer.norm, x2, with_silu=False)
            qkv = F.conv2d(x2, layer.to_qkv_w, layer.to_qkv_b)
            qkv = qkv.reshape(b, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous()
            q, k, v = qkv.chunk(3, dim=-1)
            x2 = F.scaled_dot_product_attention(q, k, v)
            x2 = x2.squeeze(1).permute(0, 2, 1).reshape(b, c, h_sp, w_sp)
            x2 = F.conv2d(x2, layer.proj_w, layer.proj_b)
            t = x2.unsqueeze(2) + ident

    t = _run_wan_conv3d(plan.conv_out, _run_wan_norm(plan.norm_out, t, with_silu=True))
    return _run_wan_conv3d(plan.quant_conv, t)
