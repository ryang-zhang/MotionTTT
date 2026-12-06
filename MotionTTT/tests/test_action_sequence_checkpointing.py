"""Recomputation must preserve TTT's full recurrent/meta-gradient graph."""

import copy

import pytest
import torch

from DiT4DiT.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT
from DiT4DiT.model.modules.action_model.flow_matching_head.ttt_layer import TTTState


def make_model(checkpointing=False, tbptt_chunk_size=None):
    return DiT(
        num_attention_heads=2, attention_head_dim=4, output_dim=8,
        num_layers=4, dropout=0.2, final_dropout=True,
        interleave_self_attention=True, cross_attention_dim=6,
        positional_embeddings=None, ttt_enabled=True, ttt_memory_hidden_dim=16,
        gradient_checkpointing=checkpointing,
        ttt_tbptt_chunk_size=tbptt_chunk_size,
    )


@pytest.mark.parametrize("frozen_inputs", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_recomputation_preserves_outputs_states_rng_and_all_gradients(frozen_inputs, padded):
    torch.manual_seed(41)
    eager = make_model()
    if frozen_inputs:
        for name, param in eager.named_parameters():
            param.requires_grad_(".ttt." in name)
    recompute = copy.deepcopy(eager)
    recompute.gradient_checkpointing = True
    hidden = torch.randn(2, 3, 5, 8)
    conditioning = torch.randn(2, 3, 4, 6)
    timesteps = torch.randint(1000, (2, 3))
    masks = {}
    if padded:
        valid = torch.tensor([[True, True, True], [True, True, False]])
        tokens = valid[..., None].expand(-1, -1, 5).clone()
        tokens[0, 1, -2:] = False
        masks = dict(sequence_valid_mask=valid, token_valid_mask=tokens)
    records = []
    for model in (eager, recompute):
        x = hidden.clone().requires_grad_(not frozen_inputs)
        c = conditioning.clone().requires_grad_(not frozen_inputs)
        hook_calls = {name: 0 for name, p in model.named_parameters() if p.requires_grad}
        handles = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                def count(grad, name=name):
                    hook_calls[name] += 1
                handles.append(param.register_hook(count))
        torch.manual_seed(93)
        output, states = model.forward_sequence(x, c, timesteps, **masks)
        next_random = torch.rand(3)
        # The final decision must still train the earliest decisions through
        # recurrent fast weights; no loss is applied to earlier outputs.
        loss = output[:, -1].square().mean()
        for state in states:
            loss = loss + sum(w.square().mean() * 0.01 for w in state.fast_weights.values())
        loss.backward()
        assert all(count == 1 for count in hook_calls.values())
        for handle in handles:
            handle.remove()
        gradients = {name: p.grad for name, p in model.named_parameters()}
        records.append((output, states, next_random, gradients, x.grad, c.grad))
        if not frozen_inputs:
            assert x.grad[:, 0].abs().sum() > 0
            if padded:
                assert x.grad[1, 2].count_nonzero() == 0
    left, right = records
    torch.testing.assert_close(left[0], right[0], rtol=0, atol=0)
    torch.testing.assert_close(left[2], right[2], rtol=0, atol=0)
    for a, b in zip(left[1], right[1]):
        torch.testing.assert_close(a.step, b.step, rtol=0, atol=0)
        for name in a.fast_weights:
            torch.testing.assert_close(a.fast_weights[name], b.fast_weights[name], rtol=0, atol=0)
    for name in left[3]:
        torch.testing.assert_close(left[3][name], right[3][name], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(left[4], right[4], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(left[5], right[5], rtol=2e-5, atol=2e-6)


def test_checkpointed_sequence_preserves_gradients_to_supplied_fast_weights():
    torch.manual_seed(17)
    eager = make_model()
    recompute = copy.deepcopy(eager)
    recompute.gradient_checkpointing = True
    inputs = torch.randn(2, 3, 5, 8)
    conditioning = torch.randn(2, 3, 4, 6)
    timesteps = torch.randint(1000, (2, 3))
    incoming = [TTTState(
        {name: p.detach().unsqueeze(0).expand(2, *p.shape).clone()
         for name, p in block.ttt.fast_model.named_parameters()},
        torch.tensor([2, 4]),
    ) for block in eager.transformer_blocks if block.ttt is not None]
    results = []
    for model in (eager, recompute):
        states = [TTTState({k: v.clone().requires_grad_() for k, v in s.fast_weights.items()}, s.step)
                  for s in incoming]
        torch.manual_seed(8)
        output, after = model.forward_sequence(inputs, conditioning, timesteps, ttt_states=states)
        output[:, -1].square().mean().backward()
        results.append([w.grad for s in states for w in s.fast_weights.values()])
        for before, state in zip(incoming, after):
            torch.testing.assert_close(state.step, before.step + 3)
    for left, right in zip(*results):
        assert left is not None and left.abs().sum() > 0
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)


def test_no_grad_prediction_bypasses_recomputation():
    model = make_model(checkpointing=True)
    def forbidden(*args, **kwargs):
        raise AssertionError("Inference must not enter activation checkpointing")
    model._checkpoint_sequence_step = forbidden
    with torch.no_grad():
        output, states = model.forward_sequence(
            torch.randn(2, 3, 5, 8), torch.randn(2, 3, 4, 6), torch.zeros(2, 3, dtype=torch.long),
        )
    assert not output.requires_grad
    assert all(state.step == 3 for state in states)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_sequence_tbptt_detaches_recurrent_gradient_at_chunk_boundary(checkpointing):
    model = make_model(checkpointing=checkpointing, tbptt_chunk_size=2)
    hidden = torch.randn(1, 4, 5, 8, requires_grad=True)
    conditioning = torch.randn(1, 4, 4, 6)
    timesteps = torch.randint(1000, (1, 4))

    output, states = model.forward_sequence(hidden, conditioning, timesteps)
    output[:, -1].square().mean().backward()

    assert torch.count_nonzero(hidden.grad[:, :2]).item() == 0
    assert torch.count_nonzero(hidden.grad[:, 2:]).item() > 0
    assert [state.step for state in states] == [4, 4]


def test_sequence_tbptt_rejects_nonpositive_chunk_size():
    with pytest.raises(ValueError, match="ttt_tbptt_chunk_size"):
        make_model(tbptt_chunk_size=0)
