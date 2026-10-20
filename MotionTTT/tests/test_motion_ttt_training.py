"""CPU checks for fixed-window sequence forcing and Action-DiT TTT state."""

from __future__ import annotations

import importlib.util
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from DiT4DiT.dataloader.gr00t_lerobot.datasets import CompactStepIndex
from DiT4DiT.dataloader.lerobot_datasets import collate_fn, get_vla_dataset
from DiT4DiT.dataloader.lerobot_sequence_dataset import (
    LeRobotSequenceDataset,
    valid_window_starts,
)
from DiT4DiT.model.modules.action_model.ActionDiT import (
    DiTConfig,
    FlowmatchingActionHead,
)
from DiT4DiT.model.modules.action_model.flow_matching_head.cross_attention_dit import (
    DiT,
)
from DiT4DiT.training.trainer_utils.trainer_tools import (
    TrainerUtils,
    build_warmup_stable_decay_scheduler,
)


def _make_tiny_ttt_action_head(tiny_name):
    DiTConfig[tiny_name] = {
        "input_embedding_dim": 8,
        "attention_head_dim": 4,
        "num_attention_heads": 2,
    }
    action_config = SimpleNamespace(
        action_model_type=tiny_name,
        hidden_size=16,
        diffusion_model_cfg={
            "cross_attention_dim": 6,
            "dropout": 0.0,
            "final_dropout": False,
            "interleave_self_attention": True,
            "norm_type": "ada_norm",
            "num_layers": 4,
            "output_dim": 8,
            "positional_embeddings": None,
            "ttt_enabled": True,
            "ttt_memory_hidden_dim": 16,
            "ttt_base_inner_lr": 0.1,
            "ttt_gate_init": 0.001,
            "ttt_rope_theta": 10000.0,
        },
        num_register_tokens=2,
        action_dim=3,
        state_dim=4,
        future_action_window_size=4,
        num_inference_timesteps=4,
        multi_embodiment=False,
        max_num_embodiments=4,
        add_pos_embed=True,
        max_seq_len=32,
        noise_beta_alpha=1.5,
        noise_beta_beta=1.0,
        noise_s=0.999,
        num_timestep_buckets=1000,
    )
    full_config = SimpleNamespace(framework=SimpleNamespace(action_model=action_config))
    return FlowmatchingActionHead(full_config)


def _max_fast_weight_delta(left, right):
    assert left.keys() == right.keys()
    return max(
        (left[name] - right[name]).abs().max().item()
        for name in left
    )


def test_action_and_state_masks_remove_invalid_values_before_projection():
    actions = torch.tensor([[[1.0, float("nan"), 3.0, float("inf")]]])
    noise = torch.tensor([[[5.0, 7.0, 9.0, 11.0]]])
    action_mask = torch.tensor([[[True, False, True, False]]])
    t = torch.tensor([[[0.25]]])

    noisy, velocity, valid_mask = FlowmatchingActionHead._build_masked_flow_inputs(
        actions, action_mask, noise, t
    )

    assert valid_mask.dtype == torch.bool
    assert torch.isfinite(noisy).all()
    assert torch.isfinite(velocity).all()
    assert torch.equal(noisy[..., [1, 3]], torch.zeros_like(noisy[..., [1, 3]]))
    assert torch.equal(
        velocity[..., [1, 3]], torch.zeros_like(velocity[..., [1, 3]])
    )
    assert torch.allclose(noisy[..., [0, 2]], torch.tensor([[[2.0, 4.5]]]))
    assert torch.allclose(velocity[..., [0, 2]], torch.tensor([[[4.0, 6.0]]]))

    state = torch.tensor([[[1.0, float("nan"), 3.0, float("inf")]]])
    state_mask = torch.tensor([[[True, False, True, False]]])
    masked_state = FlowmatchingActionHead._apply_state_mask(state, state_mask)
    assert torch.isfinite(masked_state).all()
    assert torch.equal(
        masked_state,
        torch.tensor([[[1.0, 0.0, 3.0, 0.0]]]),
    )


@pytest.mark.parametrize("sequence", [False, True])
def test_invalid_body_targets_do_not_change_loss_or_receive_gradients(sequence):
    tiny_name = "DiT-Test-BodyMask"
    try:
        head = _make_tiny_ttt_action_head(tiny_name)
        action_shape = (1, 2, 5, 3) if sequence else (1, 5, 3)
        vl_shape = (1, 2, 4, 6) if sequence else (1, 4, 6)
        state_shape = (1, 2, 1, 4) if sequence else (1, 1, 4)
        actions = torch.randn(action_shape)
        mask = torch.ones_like(actions, dtype=torch.bool)
        mask[..., 0, 0] = False
        mask[..., 1:3, 1] = False
        mask[..., 3:, 2] = False
        vl, state = torch.randn(vl_shape), torch.randn(state_shape)
        forward = head.forward_sequence if sequence else head.forward
        losses = []
        gradients = []
        for invalid_value in (float("nan"), 1.0e6):
            targets = actions.masked_fill(~mask, invalid_value).requires_grad_()
            head.zero_grad(set_to_none=True)
            torch.manual_seed(319)
            loss, diagnostics = forward(
                vl, targets, mask, state, return_diagnostics=True
            )
            loss.backward()
            assert torch.isfinite(loss)
            assert diagnostics["valid_action_count"].item() == mask.sum().item()
            assert torch.count_nonzero(targets.grad[~mask]).item() == 0
            assert torch.count_nonzero(targets.grad[mask]).item() > 0
            losses.append(loss.detach())
            gradients.append(head.action_decoder.layer2.weight.grad.clone())
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
        torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    finally:
        DiTConfig.pop(tiny_name, None)


def test_stage1_allowlist_only_enables_registers_and_ttt_parameters():
    class TinyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = torch.nn.Linear(2, 2)
            self.ttt = torch.nn.Linear(2, 2)

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone_interface = torch.nn.Linear(2, 2)
            self.action_model = torch.nn.Module()
            self.action_model.register_tokens = torch.nn.Parameter(
                torch.zeros(1, 2, 2)
            )
            self.action_model.model = torch.nn.Module()
            self.action_model.model.transformer_blocks = torch.nn.ModuleList(
                [TinyBlock(), TinyBlock()]
            )

    model = TinyModel()
    TrainerUtils.configure_trainable_parameters(
        model,
        trainable_modules=(
            "action_model.register_tokens,"
            "action_model.model.transformer_blocks.*.ttt.*"
        ),
    )
    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert "action_model.register_tokens" in trainable_names
    assert trainable_names - {"action_model.register_tokens"}
    assert all(
        name == "action_model.register_tokens" or ".ttt." in name
        for name in trainable_names
    )


def test_wsd_scheduler_has_warmup_stable_and_cosine_decay_phases():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=2.0e-5)
    scheduler = build_warmup_stable_decay_scheduler(
        optimizer,
        num_warmup_steps=2,
        num_stable_steps=4,
        num_decay_steps=2,
        min_lr_ratio=0.0,
    )
    factor = scheduler.lr_lambdas[0]
    assert factor(0) == 0.0
    assert factor(1) == 0.5
    assert factor(2) == 1.0
    assert factor(6) == 1.0
    assert abs(factor(7) - 0.5) < 1.0e-8
    assert factor(8) == 0.0


def test_valid_window_starts_are_strictly_in_episode():
    # K=2 trains two complete 50-step chunks at s and s+50.
    assert valid_window_starts(99, 2, 50) == []
    assert valid_window_starts(100, 2, 50) == [0]
    assert valid_window_starts(101, 2, 50) == [0, 1]

    # Candidate filtering also requires every decision anchor to be sampleable.
    assert valid_window_starts(
        101,
        2,
        50,
        candidate_starts={0, 1, 50},
    ) == [0]

    # An explicit stride can overlap the 50-step chunks. K=3, stride=30
    # covers [s,s+50), [s+30,s+80), and [s+60,s+110).
    assert valid_window_starts(109, 3, 50, anchor_stride=30) == []
    assert valid_window_starts(110, 3, 50, anchor_stride=30) == [0]
    assert valid_window_starts(111, 3, 50, anchor_stride=30) == [0, 1]
    assert valid_window_starts(
        111,
        3,
        50,
        candidate_starts={0, 1, 30, 31, 60},
        anchor_stride=30,
    ) == [0]


@pytest.mark.parametrize(
    "length, expected",
    [
        (139, []),
        (140, [0]),
        (239, [0]),
        (240, [0, 100]),
        (339, [0, 100]),
        (340, [0, 100, 200]),
    ],
)
def test_sequence_start_stride_keeps_complete_chunks(length, expected):
    assert valid_window_starts(
        length, 4, 50, anchor_stride=30, start_stride=100
    ) == expected


def test_sequence_start_stride_respects_filtered_anchors():
    candidates = set(range(340)) - {130}
    assert valid_window_starts(
        340, 4, 50, candidate_starts=candidates,
        anchor_stride=30, start_stride=100,
    ) == [0, 200]


@pytest.mark.parametrize("start_stride", [0, -1])
def test_sequence_start_stride_must_be_positive(start_stride):
    with pytest.raises(ValueError, match="start_stride must be positive"):
        valid_window_starts(340, 4, 50, start_stride=start_stride)
    with pytest.raises(ValueError, match="start_stride must be positive"):
        LeRobotSequenceDataset(
            SimpleNamespace(datasets=[]), sequence_length=4,
            start_stride=start_stride,
        )


@pytest.mark.parametrize("compact", [False, True])
def test_sequence_start_stride_maps_across_episode_and_dataset_boundaries(compact):
    def leaf(ids, lengths):
        steps = (
            CompactStepIndex(ids, lengths)
            if compact else [
                (episode, step)
                for episode, length in zip(ids, lengths)
                for step in range(length)
            ]
        )
        return SimpleNamespace(
            trajectory_ids=ids, trajectory_lengths=lengths, all_steps=steps,
        )

    class FakeMixture:
        datasets = [
            leaf([0, 1, 2, 3, 4, 5], [139, 140, 239, 240, 339, 340]),
            leaf([7], [240]),
        ]

        def __getitem__(self, reference):
            return {"reference": reference}

    dataset = LeRobotSequenceDataset(
        FakeMixture(), sequence_length=4, action_horizon=50,
        anchor_stride=30, start_stride=100, verify_video_paths=False,
    )
    expected = [
        (0, 1, 0), (0, 2, 0), (0, 3, 0), (0, 3, 100),
        (0, 4, 0), (0, 4, 100), (0, 5, 0), (0, 5, 100),
        (0, 5, 200), (1, 7, 0), (1, 7, 100),
    ]
    assert len(dataset) == len(expected)
    assert dataset.per_dataset_window_counts == (9, 2)
    for index, (leaf_index, episode, start) in enumerate(expected):
        sample = dataset[index]
        anchors = tuple(start + offset for offset in (0, 30, 60, 90))
        assert sample["start_index"] == start
        assert sample["anchor_indices"] == anchors
        assert [step["reference"] for step in sample["steps"]] == [
            (leaf_index, episode, anchor) for anchor in anchors
        ]
    assert dataset[-1]["anchor_indices"] == (100, 130, 160, 190)
    with pytest.raises(IndexError):
        dataset[len(dataset)]


@pytest.mark.parametrize("start_stride, expected_count", [(None, 201), (100, 3)])
def test_dataset_factory_passes_sequence_start_stride(monkeypatch, tmp_path, start_stride, expected_count):
    leaf = SimpleNamespace(
        trajectory_ids=[7], trajectory_lengths=[340],
        all_steps=CompactStepIndex([7], [340]),
    )
    module = "DiT4DiT.dataloader.lerobot_datasets"
    monkeypatch.setattr(
        f"{module}.discover_lerobot_collection",
        lambda *args: [("ttt_pretrain/source/task", 1.0, "fake_robot")],
    )
    monkeypatch.setattr(f"{module}.make_LeRobotSingleDataset", lambda *args, **kwargs: leaf)
    monkeypatch.setattr(
        f"{module}.LeRobotMixtureDataset",
        lambda *args, **kwargs: SimpleNamespace(datasets=[leaf]),
    )
    cfg = OmegaConf.create({
        "data_root_dir": str(tmp_path), "data_mix": "unused",
        "dataset_collection_rel": "ttt_pretrain", "sequence_length": 4,
        "sequence_action_horizon": 50, "sequence_anchor_stride": 30,
        "verify_sequence_video_paths": False,
    })
    if start_stride is not None:
        cfg.sequence_start_stride = start_stride
    dataset = get_vla_dataset(cfg)
    assert dataset.start_stride == (1 if start_stride is None else start_stride)
    assert len(dataset) == expected_count


def test_sequence_dataset_and_collate_keep_b_major_k_minor_order():
    class FakeSingleDataset:
        trajectory_ids = [7]
        trajectory_lengths = [101]
        all_steps = [(7, step) for step in range(101)]

    class FakeMixture:
        datasets = [FakeSingleDataset()]

        def __init__(self):
            self.references = []

        def __getitem__(self, reference):
            self.references.append(reference)
            return {"reference": reference}

        def set_epoch(self, epoch):
            self.epoch = epoch

        def save_dataset_statistics(self, *args, **kwargs):
            return None

    mixture = FakeMixture()
    dataset = LeRobotSequenceDataset(
        mixture,
        sequence_length=2,
        action_horizon=50,
        verify_video_paths=False,
    )
    assert len(dataset) == 2
    batch = collate_fn([dataset[0], dataset[1]])
    assert batch["batch_size"] == 2
    assert batch["sequence_length"] == 2
    assert [item["reference"] for item in batch["flat_examples"]] == [
        (0, 7, 0),
        (0, 7, 50),
        (0, 7, 1),
        (0, 7, 51),
    ]
    assert batch["anchor_indices"].tolist() == [[0, 50], [1, 51]]


def test_sequence_dataset_supports_overlapping_action_chunks():
    class FakeSingleDataset:
        trajectory_ids = [7]
        trajectory_lengths = [111]
        all_steps = [(7, step) for step in range(111)]

    class FakeMixture:
        datasets = [FakeSingleDataset()]

        def __getitem__(self, reference):
            return {"reference": reference}

        def set_epoch(self, epoch):
            self.epoch = epoch

        def save_dataset_statistics(self, *args, **kwargs):
            return None

    dataset = LeRobotSequenceDataset(
        FakeMixture(),
        sequence_length=3,
        action_horizon=50,
        anchor_stride=30,
        verify_video_paths=False,
    )
    assert len(dataset) == 2
    assert dataset[0]["anchor_indices"] == (0, 30, 60)
    assert dataset[1]["anchor_indices"] == (1, 31, 61)


def test_dit_sequence_carries_one_state_per_self_attention_block():
    model = DiT(
        num_attention_heads=2,
        attention_head_dim=4,
        output_dim=8,
        num_layers=4,
        dropout=0.0,
        final_dropout=False,
        interleave_self_attention=True,
        cross_attention_dim=6,
        positional_embeddings=None,
        ttt_enabled=True,
        ttt_memory_hidden_dim=16,
    )
    hidden = torch.randn(2, 3, 5, 8, requires_grad=True)
    conditioning = torch.randn(2, 3, 4, 6)
    timesteps = torch.randint(0, 1000, (2, 3))

    output, states = model.forward_sequence(hidden, conditioning, timesteps)

    assert output.shape == hidden.shape
    assert model.num_ttt_layers == 2
    assert len(states) == 2
    assert [state.step for state in states] == [3, 3]
    output.square().mean().backward()
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()


def test_sequence_action_forcing_uses_brk_noise_and_learned_registers():
    tiny_name = "DiT-Tiny-TTT-Test"
    DiTConfig[tiny_name] = {
        "input_embedding_dim": 8,
        "attention_head_dim": 4,
        "num_attention_heads": 2,
    }
    try:
        action_config = SimpleNamespace(
            action_model_type=tiny_name,
            hidden_size=16,
            diffusion_model_cfg={
                "cross_attention_dim": 6,
                "dropout": 0.0,
                "final_dropout": False,
                "interleave_self_attention": True,
                "norm_type": "ada_norm",
                "num_layers": 4,
                "output_dim": 8,
                "positional_embeddings": None,
                "ttt_enabled": True,
                "ttt_memory_hidden_dim": 16,
                "ttt_base_inner_lr": 0.1,
                "ttt_gate_init": 0.001,
                "ttt_rope_theta": 10000.0,
            },
            num_register_tokens=2,
            action_dim=3,
            state_dim=4,
            future_action_window_size=4,
            num_inference_timesteps=4,
            multi_embodiment=False,
            max_num_embodiments=4,
            add_pos_embed=True,
            max_seq_len=32,
            noise_beta_alpha=1.5,
            noise_beta_beta=1.0,
            noise_s=0.999,
            num_timestep_buckets=1000,
        )
        full_config = SimpleNamespace(
            framework=SimpleNamespace(action_model=action_config)
        )
        head = FlowmatchingActionHead(full_config)

        sampled_batch_sizes = []

        def deterministic_times(batch_size, device, dtype):
            sampled_batch_sizes.append(batch_size)
            return torch.linspace(0.1, 0.9, batch_size, device=device, dtype=dtype)

        head.sample_time = deterministic_times

        batch_size, repeats, sequence_length = 2, 2, 3
        vl = torch.randn(batch_size, sequence_length, 4, 6)
        actions = torch.randn(batch_size, sequence_length, 5, 3)
        action_mask = torch.ones_like(actions, dtype=torch.bool)
        action_mask[..., -1] = False
        actions[..., -1] = float("nan")
        state = torch.randn(batch_size, sequence_length, 1, 4)
        state_mask = torch.ones_like(state, dtype=torch.bool)
        state_mask[..., -1] = False
        state[..., -1] = float("nan")

        loss, diagnostics = head.forward_sequence(
            vl,
            actions,
            action_mask,
            state,
            state_mask=state_mask,
            repeated_diffusion_steps=repeats,
            return_diagnostics=True,
        )
        loss.backward()

        assert sampled_batch_sizes == [batch_size * repeats * sequence_length]
        assert torch.isfinite(loss)
        assert diagnostics["valid_action_count"].item() == 120
        assert head.register_tokens.shape == (1, 2, 8)
        assert head.register_tokens.grad is not None
        assert torch.isfinite(head.register_tokens.grad).all()
        assert head.model.num_ttt_layers == 2
        assert all(
            any(parameter.grad is not None for parameter in block.ttt.parameters())
            for block in head.model.transformer_blocks
            if block.ttt is not None
        )
    finally:
        DiTConfig.pop(tiny_name, None)


def test_predict_action_queries_one_base_state_and_commits_only_last_candidate():
    class StubTTTState:
        def __init__(self, label, *, detached=False):
            self.label = label
            self.detached = detached
            self.detach_calls = 0

        def detach(self):
            self.detach_calls += 1
            return StubTTTState(self.label, detached=True)

    class SpyDenoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.received_states = []
            self.timesteps = []
            self.candidates = []

        def forward(
            self,
            hidden_states,
            encoder_hidden_states,
            timestep,
            *,
            ttt_states=None,
            return_ttt_states=False,
            **kwargs,
        ):
            assert return_ttt_states is True
            self.received_states.append(ttt_states)
            self.timesteps.append(timestep.detach().cpu().tolist())
            candidate = StubTTTState(len(self.candidates) + 1)
            self.candidates.append(candidate)
            return torch.zeros_like(hidden_states), [candidate]

    tiny_name = "DiT-Tiny-TTT-Inference-Spy-Test"
    try:
        head = _make_tiny_ttt_action_head(tiny_name)
        spy = SpyDenoiser()
        head.model = spy
        vl = torch.randn(1, 4, 6)
        state = torch.randn(1, 1, 4)
        base_states = [StubTTTState("history")]

        actions, next_states = head.predict_action(
            vl,
            state,
            ttt_states=base_states,
            return_ttt_states=True,
        )

        assert actions.shape == (1, 5, 3)
        assert len(spy.received_states) == 4
        assert all(received is base_states for received in spy.received_states)
        assert [values[0] for values in spy.timesteps] == [1000, 750, 500, 250]
        assert [candidate.detach_calls for candidate in spy.candidates] == [0, 0, 0, 1]
        assert len(next_states) == 1
        assert next_states[0].label == 4
        assert next_states[0].detached is True

        # Existing callers that do not opt into recurrent state still receive
        # exactly the historical Tensor-only result.
        legacy_actions = head.predict_action(vl, state)
        assert isinstance(legacy_actions, torch.Tensor)
        assert legacy_actions.shape == actions.shape
    finally:
        DiTConfig.pop(tiny_name, None)


def test_predict_action_carries_detached_state_across_decisions_and_resets():
    tiny_name = "DiT-Tiny-TTT-Inference-State-Test"
    try:
        head = _make_tiny_ttt_action_head(tiny_name)
        head.eval()
        vl = torch.randn(1, 4, 6)
        state = torch.randn(1, 1, 4)
        ttt_layers = [
            block.ttt
            for block in head.model.transformer_blocks
            if block.ttt is not None
        ]
        initial_weight_snapshots = [
            {
                name: parameter.detach().clone().unsqueeze(0)
                for name, parameter in layer.fast_model.named_parameters()
            }
            for layer in ttt_layers
        ]

        # Rollout inference must use no_grad rather than inference_mode:
        # torch.func.grad still computes the inner TTT update under no_grad.
        with torch.no_grad():
            torch.manual_seed(1234)
            first_actions, first_states = head.predict_action(
                vl,
                state,
                return_ttt_states=True,
            )
            first_weight_snapshots = [
                {
                    name: value.detach().clone()
                    for name, value in ttt_state.fast_weights.items()
                }
                for ttt_state in first_states
            ]
            torch.manual_seed(1234)
            second_actions, second_states = head.predict_action(
                vl,
                state,
                ttt_states=first_states,
                return_ttt_states=True,
            )
            torch.manual_seed(1234)
            reset_actions, reset_states = head.predict_action(
                vl,
                state,
                ttt_states=None,
                return_ttt_states=True,
            )

        assert first_actions.shape == second_actions.shape == reset_actions.shape == (1, 5, 3)
        assert [ttt_state.step for ttt_state in first_states] == [1, 1]
        assert [ttt_state.step for ttt_state in second_states] == [2, 2]
        assert [ttt_state.step for ttt_state in reset_states] == [1, 1]

        assert len(initial_weight_snapshots) == len(first_states) == len(second_states)
        initial_to_first_deltas = [
            _max_fast_weight_delta(initial_weights, first_weights)
            for initial_weights, first_weights in zip(
                initial_weight_snapshots, first_weight_snapshots
            )
        ]
        first_to_second_deltas = [
            _max_fast_weight_delta(first_weights, second_state.fast_weights)
            for first_weights, second_state in zip(
                first_weight_snapshots, second_states
            )
        ]
        first_to_reset_deltas = [
            _max_fast_weight_delta(first_weights, reset_state.fast_weights)
            for first_weights, reset_state in zip(
                first_weight_snapshots, reset_states
            )
        ]
        assert all(delta > 0.0 for delta in initial_to_first_deltas)
        assert all(delta > 0.0 for delta in first_to_second_deltas)
        assert all(delta == 0.0 for delta in first_to_reset_deltas)
        assert torch.equal(first_actions, reset_actions)

        for ttt_state in first_states + second_states + reset_states:
            assert all(
                not fast_weight.requires_grad and fast_weight.grad_fn is None
                for fast_weight in ttt_state.fast_weights.values()
            )
    finally:
        DiTConfig.pop(tiny_name, None)


def test_ttt_rejects_inference_mode_instead_of_silently_skipping_update():
    tiny_name = "DiT-Tiny-TTT-Inference-Mode-Test"
    try:
        head = _make_tiny_ttt_action_head(tiny_name)
        head.eval()
        vl = torch.randn(1, 4, 6)
        state = torch.randn(1, 1, 4)

        with pytest.raises(RuntimeError, match=r"use torch\.no_grad\(\)"):
            with torch.inference_mode():
                head.predict_action(vl, state, return_ttt_states=True)
    finally:
        DiTConfig.pop(tiny_name, None)


def test_framework_prediction_uses_no_grad_without_inference_mode():
    """TTT needs functional inner gradients during rollout prediction."""
    from DiT4DiT.model.framework.DiT4DiT import DiT4DiT as FrameworkModel

    observed_modes = []

    class StubBackbone(torch.nn.Module):
        def build_cosmos_inputs(self, **kwargs):
            return {}

        def forward(self, **kwargs):
            observed_modes.append(
                (torch.is_grad_enabled(), torch.is_inference_mode_enabled())
            )
            return SimpleNamespace(hidden_states=[torch.ones(1, 4, 6)])

    class StubActionHead(torch.nn.Module):
        def predict_action(
            self,
            vl_embs,
            state,
            *,
            embodiment_id=None,
            ttt_states=None,
            return_ttt_states=False,
        ):
            observed_modes.append(
                (torch.is_grad_enabled(), torch.is_inference_mode_enabled())
            )
            actions = torch.zeros(1, 5, 3)
            if return_ttt_states:
                return actions, ["next-state"]
            return actions

    model = object.__new__(FrameworkModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        datasets=SimpleNamespace(vla_data=SimpleNamespace(image_size=[8, 8]))
    )
    model.backbone_interface = StubBackbone()
    model.action_model = StubActionHead()
    example = {
        "image": np.zeros((8, 8, 3), dtype=np.uint8),
        "lang": "test",
        "state": np.zeros((1, 4), dtype=np.float32),
    }

    result, next_states = model.predict_action(
        [example], return_ttt_states=True
    )

    assert result["normalized_actions"].shape == (1, 5, 3)
    assert next_states == ["next-state"]
    assert observed_modes == [(False, False), (False, False)]


@pytest.mark.parametrize("sequence_length", [None, 1, 3])
@pytest.mark.parametrize("last_step_valid", [True, False])
def test_sequence_eval_consumes_next_batch_and_carries_local_ttt_state(
    sequence_length, last_step_valid
):
    from DiT4DiT.training.train import VLATrainer

    decision_count = sequence_length or 1

    class FakeAccelerator:
        device = torch.device("cpu")

        @staticmethod
        def unwrap_model(model):
            return model

        @staticmethod
        def reduce(tensor, reduction="sum"):
            assert reduction == "sum"
            # Another rank has a different number of valid action elements.
            # Its early decisions each have one valid element with error 0.5;
            # its final decision has one valid element with error 3, if enabled.
            last_error, last_count = (9.0, 1.0) if last_step_valid else (0.0, 0.0)
            remote = tensor.new_tensor([
                0.25 * (decision_count - 1) + last_error,
                decision_count - 1 + last_count,
                last_error,
                last_count,
            ])
            return tensor + remote

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def predict_action(
            self,
            *,
            examples,
            ttt_states=None,
            return_ttt_states=False,
        ):
            self.calls.append(
                {
                    "ids": [example["id"] for example in examples],
                    "state": ttt_states,
                    "training": self.training,
                }
            )
            # Exercise the RNG isolation in eval_action_model.
            torch.rand(1)
            output = {
                "normalized_actions": np.stack(
                    [example["prediction"] for example in examples]
                )
            }
            if return_ttt_states:
                next_state = 1 if ttt_states is None else ttt_states + 1
                return output, next_state
            return output

    batch_size = 2
    flat_examples = []
    for batch_index in range(batch_size):
        for decision_index in range(decision_count):
            prediction = np.full((2, 2), batch_index + decision_index, dtype=np.float32)
            action = np.concatenate(
                [np.full((1, 2), -99.0, dtype=np.float32), prediction], axis=0
            )
            action_mask = np.ones_like(action, dtype=bool)
            action[-1, -1] = np.nan
            action_mask[-1, -1] = False
            if decision_index == decision_count - 1:
                action[-2:] += batch_index + 1
                # Final-step valid counts differ between samples (3 versus 1).
                if batch_index == 1:
                    action_mask[-2:] = False
                    action_mask[-2, 0] = True
                if not last_step_valid:
                    action_mask[-2:] = False
            prediction[~action_mask[-2:]] = np.nan
            flat_examples.append(
                {
                    "id": f"b{batch_index}k{decision_index}",
                    "action": action,
                    "action_mask": action_mask,
                    "prediction": prediction,
                }
            )

    batch = {
        "flat_examples": flat_examples,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
    } if sequence_length is not None else flat_examples
    trainer = object.__new__(VLATrainer)
    trainer.model = FakeModel()
    trainer.accelerator = FakeAccelerator()
    following_batch = object()
    trainer.vla_iter = iter([batch, following_batch])

    torch.manual_seed(123)
    rng_before = torch.random.get_rng_state().clone()
    metrics = trainer.eval_action_model({"action_dit_loss": 1.0})

    # Local final-step SSE/count = (3*1 + 1*4, 3+1); remote = (9, 1).
    expected_error = 0.25 * (decision_count - 1) + (16 if last_step_valid else 0)
    expected_count = 7 * (decision_count - 1) + (5 if last_step_valid else 0)
    if expected_count:
        assert metrics["mse_score"] == pytest.approx(expected_error / expected_count)
    else:
        assert np.isnan(metrics["mse_score"])
    if last_step_valid:
        assert metrics["mse_last_step"] == pytest.approx(16 / 5)
    else:
        assert np.isnan(metrics["mse_last_step"])
    assert metrics["action_dit_loss"] == 1.0
    assert trainer._get_next_batch() is following_batch
    assert trainer.model.training is True
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert [call["ids"] for call in trainer.model.calls] == [
        [f"b0k{decision_index}", f"b1k{decision_index}"]
        for decision_index in range(decision_count)
    ]
    assert [call["state"] for call in trainer.model.calls] == [None, *range(1, decision_count)]
    assert all(call["training"] is False for call in trainer.model.calls)


class _FakeStatefulPolicy:
    """Small policy double whose integer state is the committed TTT step."""

    def __init__(self):
        self.received_states = []

    def predict_action(
        self,
        *,
        ttt_states=None,
        return_ttt_states=False,
        fail=False,
        unserializable=False,
        **kwargs,
    ):
        assert return_ttt_states is True
        self.received_states.append(ttt_states)
        if fail:
            raise RuntimeError("injected policy failure")
        next_step = 1 if ttt_states is None else ttt_states + 1
        output = {"action_step": next_step}
        if unserializable:
            output["bad_value"] = object()
        return output, next_step


def _assert_response_hides_ttt_states(response):
    assert "ttt_states" not in response
    data = response.get("data")
    if isinstance(data, dict):
        assert "ttt_states" not in data


def test_zmq_rollout_sessions_are_idempotent_atomic_and_resettable(monkeypatch):
    # The training/test environment need not install the optional socket
    # transport dependency.  This test bypasses socket construction and only
    # exercises the stateful request router.
    if importlib.util.find_spec("zmq") is None:
        monkeypatch.setitem(sys.modules, "zmq", types.ModuleType("zmq"))
    from deployment.model_server.tools.zmq_policy_server import ZmqPolicyServer

    policy = _FakeStatefulPolicy()
    # Bypass __init__ so this core-route test never creates or binds a socket.
    server = ZmqPolicyServer.__new__(ZmqPolicyServer)
    server._policy = policy
    server._rollout_sessions = {}
    server._max_cached_decisions = 64

    first = server._handle_inference(
        {
            "session_id": "robot-1",
            "episode_id": "episode-1",
            "decision_id": "decision-1",
            "examples": [{}],
        }
    )
    second = server._handle_inference(
        {
            "session_id": "robot-1",
            "episode_id": "episode-1",
            "decision_id": "decision-2",
            "examples": [{}],
        }
    )
    retry = server._handle_inference(
        {
            "session_id": "robot-1",
            "episode_id": "episode-1",
            "decision_id": "decision-2",
            "examples": [{}],
        }
    )

    assert first["data"]["action_step"] == 1
    assert second["data"]["action_step"] == 2
    assert retry == second
    assert policy.received_states == [None, 1]
    assert server._rollout_sessions["robot-1"].ttt_states == 2

    failed = server._handle_inference(
        {
            "session_id": "robot-1",
            "episode_id": "episode-1",
            "decision_id": "decision-3",
            "examples": [{}],
            "fail": True,
        }
    )
    assert failed["ok"] is False
    assert policy.received_states == [None, 1, 2]
    assert server._rollout_sessions["robot-1"].ttt_states == 2

    serialization_failure = server._handle_inference(
        {
            "session_id": "robot-1",
            "episode_id": "episode-1",
            "decision_id": "decision-4",
            "examples": [{}],
            "unserializable": True,
        }
    )
    assert serialization_failure["ok"] is False
    assert server._rollout_sessions["robot-1"].ttt_states == 2

    reset = server._handle_reset(
        {"session_id": "robot-1", "episode_id": "episode-2"}
    )
    after_reset = server._handle_inference(
        {
            "session_id": "robot-1",
            "episode_id": "episode-2",
            "decision_id": "decision-1",
            "examples": [{}],
        }
    )
    assert reset["ok"] is True
    assert after_reset["data"]["action_step"] == 1
    assert policy.received_states[-1] is None
    assert server._rollout_sessions["robot-1"].ttt_states == 1

    for response in (
        first,
        second,
        retry,
        failed,
        serialization_failure,
        reset,
        after_reset,
    ):
        _assert_response_hides_ttt_states(response)


def test_websocket_rollout_sessions_are_idempotent_atomic_and_episode_scoped():
    from deployment.model_server.tools.websocket_policy_server import (
        WebsocketPolicyServer,
    )

    policy = _FakeStatefulPolicy()
    server = WebsocketPolicyServer(policy, host="127.0.0.1", port=0)

    def infer(decision_id, *, episode_id="episode-1", **policy_inputs):
        return server._route_message(
            {
                "type": "infer",
                "request_id": f"request-{decision_id}",
                "session_id": "robot-1",
                "episode_id": episode_id,
                "decision_id": decision_id,
                "payload": {"examples": [{}], **policy_inputs},
            }
        )

    # Transport payloads cannot inject or override server-owned fast weights.
    first = infer(
        "decision-1",
        ttt_states=999,
        return_ttt_states=False,
    )
    second = infer("decision-2")
    retry = infer("decision-2")

    assert first["data"]["action_step"] == 1
    assert second["data"]["action_step"] == 2
    assert retry["data"] == second["data"]
    assert policy.received_states == [None, 1]
    assert server._rollout_sessions["robot-1"].ttt_states == 2

    failed = infer("decision-3", fail=True)
    assert failed["ok"] is False
    assert policy.received_states == [None, 1, 2]
    assert server._rollout_sessions["robot-1"].ttt_states == 2

    serialization_failure = infer("decision-4", unserializable=True)
    assert serialization_failure["ok"] is False
    assert server._rollout_sessions["robot-1"].ttt_states == 2

    # Changing episode_id implicitly starts from learned W0 even when the
    # stable robot/session id remains unchanged.
    next_episode = infer("decision-1", episode_id="episode-2")
    assert next_episode["data"]["action_step"] == 1
    assert policy.received_states[-1] is None
    assert server._rollout_sessions["robot-1"].ttt_states == 1

    explicit_reset = server._route_message(
        {
            "type": "reset",
            "request_id": "request-reset",
            "session_id": "robot-1",
            "episode_id": "episode-3",
        }
    )
    after_reset = infer("decision-1", episode_id="episode-3")
    assert explicit_reset["ok"] is True
    assert after_reset["data"]["action_step"] == 1
    assert policy.received_states[-1] is None

    for response in (
        first,
        second,
        retry,
        failed,
        serialization_failure,
        next_episode,
        explicit_reset,
        after_reset,
    ):
        _assert_response_hides_ttt_states(response)


def test_training_config_is_dit_b_with_eight_ttt_layers():
    config = OmegaConf.load(
        "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt.yaml"
    )
    cosmos = config.framework.cosmos25
    action = config.framework.action_model
    data = config.datasets.vla_data
    assert cosmos.extract_layer == 17
    assert cosmos.cache_projected_prompt_embeds is True
    assert cosmos.projected_prompt_cache_size >= 239
    assert cosmos.compute_future_video_loss is False
    assert cosmos.early_exit_after_extract is True
    assert action.action_model_type == "DiT-B"
    assert action.num_register_tokens == 16
    assert action.diffusion_model_cfg.num_layers == 16
    assert action.diffusion_model_cfg.interleave_self_attention is True
    assert action.diffusion_model_cfg.ttt_enabled is True
    assert action.diffusion_model_cfg.ttt_memory_hidden_dim == 1536
    assert action.repeated_diffusion_steps == 1
    assert data.sequence_length == 4
    assert "decision_stride" not in data
    assert data.sequence_action_horizon == 50
    assert data.sequence_anchor_stride == 30
    assert data.sequence_start_stride == 30
    assert data.sequence_sampling_alpha is None
    assert data.sequence_index_rel == "ttt_pretrain_sequence_indices"
    assert data.load_future_video_frames is False
    assert config.trainer.max_train_steps == 22000
    assert config.trainer.num_warmup_steps == 1100
    assert config.trainer.scheduler_specific_kwargs.num_stable_steps == 17600
    assert config.trainer.scheduler_specific_kwargs.num_decay_steps == 3300
    assert (
        config.trainer.num_warmup_steps
        + config.trainer.scheduler_specific_kwargs.num_stable_steps
        + config.trainer.scheduler_specific_kwargs.num_decay_steps
    ) == config.trainer.max_train_steps
    assert config.trainer.lr_scheduler_type == "warmup_stable_decay"
    assert config.trainer.learning_rate.action_model == 2.0e-5
    assert config.trainer.optimizer.weight_decay == 1.0e-5
    assert config.trainer.repeated_diffusion_steps == 1
    assert config.trainer.trainable_modules == (
        "action_model.register_tokens,"
        "action_model.model.transformer_blocks.*.ttt.*"
    )
