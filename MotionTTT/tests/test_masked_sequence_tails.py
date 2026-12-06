"""Padding must not become labels, attention keys or recurrent memory writes."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from DiT4DiT.dataloader.gr00t_lerobot.datasets import CompactStepIndex
from DiT4DiT.dataloader.lerobot_datasets import collate_fn
from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset
from DiT4DiT.model.masked_losses import complete_latent_mask
from DiT4DiT.model.modules.action_model.flow_matching_head.ttt_layer import TTTLayer
from DiT4DiT.model.modules.action_model.flow_matching_head.cross_attention_dit import DiT
from DiT4DiT.model.modules.vlm.Cosmos25 import Cosmos25FeatureExtractor
from test_motion_ttt_training import _make_tiny_ttt_action_head
from DiT4DiT.model.modules.action_model.ActionDiT import DiTConfig


class TailMixture:
    def __init__(self, root, length):
        self.datasets = [SimpleNamespace(dataset_path=root, trajectory_ids=[7],
                         trajectory_lengths=[length], all_steps=CompactStepIndex([7], [length]),
                         modality_keys={"video": []})]
        self.length = length

    def __getitem__(self, reference):
        _, _, anchor = reference
        indices = anchor + np.arange(50)
        real = indices < self.length
        action = np.minimum(indices, self.length - 1)[:, None].astype(np.float32)
        return {"action": action, "action_mask": real[:, None], "action_time_mask": real,
                "state": np.array([[min(anchor, self.length - 1)]], dtype=np.float32),
                "image": [torch.tensor([[[float(min(anchor, self.length - 1))]]])],
                "video_frame_mask": np.array([anchor < self.length])}


@pytest.mark.parametrize("length,starts", [(51, []), (122, []), (140, []), (150, [0]), (200, [0, 110]), (250, [0, 110])])
def test_exact_policy_padding_and_collation(tmp_path, length, starts):
    dataset = LeRobotSequenceDataset(TailMixture(tmp_path, length), 4, 50, False, 30, 110)
    assert [dataset[i]["start_index"] for i in range(len(dataset))] == starts
    for sample in (dataset[i] for i in range(len(dataset))):
        for anchor, example, valid in zip(sample["anchor_indices"], sample["steps"], sample["sequence_valid_mask"]):
            assert example["sequence_valid"] == valid == (anchor < length)
            assert example["action_time_mask"].sum() == max(0, min(50, length - anchor))
            assert not example["action_mask"][~example["action_time_mask"]].any()
            assert (example["action"][~example["action_time_mask"]] == 0).all()
            if not valid:
                assert not example["action_time_mask"].any()
                assert not example["action_mask"].any()
                assert not np.count_nonzero(example["state"])
                assert not torch.count_nonzero(example["image"][0])
    if length == 200:
        batch = collate_fn([dataset[1]])
        assert batch["sequence_valid_mask"].tolist() == [[True, True, True, False]]
        assert [int(ex["action_mask"].sum()) for ex in batch["flat_examples"]] == [50, 50, 30, 0]


@pytest.mark.parametrize("old_version", [1, 2])
def test_old_index_policies_are_rejected(tmp_path, old_version):
    dataset = LeRobotSequenceDataset(TailMixture(tmp_path, 200), 4, 50, False, 30, 110)
    path = tmp_path / "index.npz"
    dataset.save_index(path)
    with np.load(path) as saved:
        arrays = {key: saved[key] for key in saved.files}
    metadata = json.loads(arrays["metadata"].item())
    metadata["format_version"] = old_version
    arrays["metadata"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="metadata mismatch"):
        LeRobotSequenceDataset(TailMixture(tmp_path, 200), 4, 50, False, 30, 110, path)


def test_ttt_padding_preserves_fast_weights_and_per_example_step():
    torch.manual_seed(44)
    layer = TTTLayer(dim=8, memory_hidden_dim=16)
    initial = layer(torch.randn(2, 5, 8))[1]
    inputs = torch.randn(2, 5, 8, requires_grad=True)
    tokens = torch.tensor([[True, True, False, False, False], [False] * 5])
    update = torch.tensor([True, False])
    output, after = layer(inputs, initial, token_valid_mask=tokens, update_mask=update)
    assert after.step.tolist() == [2, 1]
    for name in initial.fast_weights:
        torch.testing.assert_close(after.fast_weights[name][1], initial.fast_weights[name][1], rtol=0, atol=0)
    output[tokens].square().sum().backward()
    assert torch.count_nonzero(inputs.grad[~tokens]) == 0
    assert torch.count_nonzero(inputs.grad[tokens]) > 0
    # An arbitrary padded token must never alter committed memory.
    changed = inputs.detach().masked_fill(~tokens[..., None], float("nan"))
    after_changed = layer(changed, initial, token_valid_mask=tokens, update_mask=update)[1]
    for name in after.fast_weights:
        torch.testing.assert_close(after.fast_weights[name], after_changed.fast_weights[name], rtol=0, atol=0)


def test_all_real_ttt_sequence_matches_original_unmasked_path():
    torch.manual_seed(47)
    layer = TTTLayer(dim=8, memory_hidden_dim=16)
    old, masked = None, None
    for _ in range(3):
        inputs = torch.randn(2, 5, 8)
        expected, old = layer(inputs, old)
        actual, masked = layer(inputs, masked, token_valid_mask=torch.ones(2, 5, dtype=torch.bool),
                               update_mask=torch.ones(2, dtype=torch.bool))
        torch.testing.assert_close(actual, expected)
        assert masked.step.tolist() == [old.step, old.step]
        for name in old.fast_weights:
            torch.testing.assert_close(masked.fast_weights[name], old.fast_weights[name])


def test_dit_masked_tokens_cannot_pollute_real_predictions_or_memory():
    torch.manual_seed(6)
    model = DiT(num_attention_heads=2, attention_head_dim=4, output_dim=8, num_layers=4,
                dropout=0.0, final_dropout=False, interleave_self_attention=True,
                cross_attention_dim=6, positional_embeddings=None, ttt_enabled=True,
                ttt_memory_hidden_dim=16)
    hidden = torch.randn(2, 3, 5, 8)
    conditioning = torch.randn(2, 3, 4, 6)
    times = torch.ones(2, 3, dtype=torch.long)
    valid = torch.tensor([[True, True, False], [True, True, True]])
    tokens = valid[..., None].expand(-1, -1, 5).clone()
    tokens[1, 2, 3:] = False
    first, states = model.forward_sequence(hidden, conditioning, times,
                                           token_valid_mask=tokens, sequence_valid_mask=valid)
    changed = hidden.masked_fill(~tokens[..., None], float("nan"))
    second, states2 = model.forward_sequence(changed, conditioning, times,
                                             token_valid_mask=tokens, sequence_valid_mask=valid)
    torch.testing.assert_close(first[tokens], second[tokens], rtol=0, atol=0)
    for a, b in zip(states, states2):
        assert a.step.tolist() == [2, 3]
        for name in a.fast_weights:
            torch.testing.assert_close(a.fast_weights[name], b.fast_weights[name], rtol=0, atol=0)
    first[tokens].square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_sequence_loss_ignores_wholly_padded_decisions_and_keeps_bptt():
    name = "DiT-Tail-Mask-Test"
    try:
        head = _make_tiny_ttt_action_head(name)
        actions = torch.randn(2, 3, 5, 3)
        vl = torch.randn(2, 3, 4, 6)
        state = torch.randn(2, 3, 1, 4)
        valid = torch.tensor([[True, True, False], [True, True, True]])
        temporal = valid[..., None].expand(-1, -1, 5).clone()
        temporal[0, 1, 3:] = False
        original_mask = torch.ones_like(actions, dtype=torch.bool)
        losses = []
        for value in [1e6, float("nan")]:
            targets = actions.masked_fill(~temporal[..., None], value).requires_grad_()
            torch.manual_seed(81)
            loss = head.forward_sequence(vl, targets, original_mask, state,
                                          sequence_valid_mask=valid, action_time_mask=temporal,
                                          repeated_diffusion_steps=2)
            head.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.isfinite(loss)
            assert torch.count_nonzero(targets.grad[~temporal]) == 0
            assert head.register_tokens.grad.abs().sum() > 0
            losses.append(loss.detach())
        torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    finally:
        DiTConfig.pop(name, None)


def test_vae_complete_causal_groups_exclude_partial_tail():
    frame_mask = torch.arange(9)[None] < torch.tensor([9, 6, 4, 1, 0])[:, None]
    result = complete_latent_mask(frame_mask, 4, 3)
    assert result.tolist() == [[True, True, True], [True, True, False],
                               [True, False, False], [True, False, False], [False, False, False]]


@pytest.mark.parametrize("future_valid", [True, False])
@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_video_mask_reaches_real_extractor_forward_and_backward(future_valid, device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from test_cosmos_ttt_optimizations import _forward_test_extractor
    extractor, _ = _forward_test_extractor(device=device_type)
    _, _, loss = extractor(
        prompts=["move"], videos=torch.ones(1, 3, 1, 16, 16),
        height=16, width=16, num_frames_out=2,
        gt_future_videos=torch.zeros(1, 1, 3, 16, 16),
        video_frame_mask=torch.tensor([[True, future_valid]]),
    )
    assert torch.isfinite(loss) and loss.requires_grad
    loss.backward()
    grad = extractor.transformer.transformer_blocks[0].weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    if not future_valid:
        assert loss.item() == 0 and grad.abs().sum().item() == 0


def test_tuning_split_keeps_grid_and_appended_span_in_same_episode(tmp_path):
    from omegaconf import OmegaConf
    from tools.build_sequence_tuning_subset import build_subset
    root = tmp_path / "ttt_pretrain/simple"
    root.mkdir(parents=True)
    mixture = TailMixture(root, 200)
    leaf = mixture.datasets[0]
    leaf.trajectory_ids = [7, 8, 9, 10]
    leaf.trajectory_lengths = [200, 122, 300, 250]
    leaf.all_steps = CompactStepIndex(leaf.trajectory_ids, leaf.trajectory_lengths)
    dataset = LeRobotSequenceDataset(mixture, 4, 50, False, 30, 110)
    source = tmp_path / "indices/k4.npz"
    dataset.save_index(source)
    config = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"datasets": {"vla_data": {
        "dataset_collection_rel": "ttt_pretrain", "sequence_length": 4,
        "sequence_action_horizon": 50, "sequence_anchor_stride": 30,
        "sequence_start_stride": 110,
    }}}), config)
    result = build_subset(source, tmp_path / "subset", config, .5, .25, 42)
    assert result["eligible_episodes"] == 3
    memberships = []
    for split in ["train", "validation"]:
        path = tmp_path / "subset" / split / source.name
        loaded = LeRobotSequenceDataset(mixture, 4, 50, False, 30, 110, path)
        with np.load(path) as archive:
            rows = archive["spans"]
        episodes = set(rows[:, 1])
        assert len(episodes) == result["splits"][split]["episodes"]
        assert len(loaded) == result["splits"][split]["windows"]
        memberships.append(episodes)
    assert memberships[0].isdisjoint(memberships[1])


def test_evaluation_selects_last_two_real_anchors_before_padding():
    from DiT4DiT.training.train import VLATrainer

    class Model(torch.nn.Module):
        def predict_action(self, examples, ttt_states=None, return_ttt_states=False):
            result = {"normalized_actions": np.zeros((len(examples), 1, 1), dtype=np.float32)}
            return (result, 1) if return_ttt_states else result

    examples = []
    for real_count in [3, 2]:
        for k in range(4):
            real = k < real_count
            examples.append({"action": np.array([[k + 1.0 if real else np.nan]]),
                             "action_mask": np.array([[real]]), "sequence_valid": real})
    trainer = object.__new__(VLATrainer)
    trainer.model = Model()
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda m: m,
                                          reduce=lambda t, reduction: t)
    trainer.vla_iter = iter([{"flat_examples": examples, "batch_size": 2, "sequence_length": 4}])
    result = trainer.eval_action_model({})
    assert result["mse_score"] == pytest.approx(19 / 5)
    assert result["mse_last_two_anchors"] == pytest.approx(18 / 4)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_video_flow_excludes_padded_latents_and_has_differentiable_zero(empty, device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.5))
            self.calls = []

        def forward(self, hidden_states, **kwargs):
            self.calls.append(hidden_states.shape[2])
            # Mix all included temporal slots, like unmasked video attention.
            return (hidden_states * self.weight + hidden_states.mean(dim=2, keepdim=True),)

    extractor = Cosmos25FeatureExtractor.__new__(Cosmos25FeatureExtractor)
    torch.nn.Module.__init__(extractor)
    extractor.transformer = Transformer().to(device_type)
    inputs = torch.randn(2, 1, 3, 1, 1, device=device_type)
    condition = torch.zeros_like(inputs)
    times = torch.ones_like(condition)
    prompts = torch.zeros(2, 4, 1, device=device_type)
    target = torch.randn(2, 1, 2, 1, 1, device=device_type)
    valid = torch.zeros(2, 2, dtype=torch.bool) if empty else torch.tensor([[True, True], [True, False]])
    losses, gradients = [], []
    for value in [1.0, 1e8]:
        edited, truth = inputs.clone(), target.clone()
        edited[1, :, 2] = value
        truth[1, :, 1] = value
        loss = extractor._masked_future_flow_loss(edited, condition, times, prompts,
                                                 torch.zeros(1, 1, 16, 16, device=device_type), truth, valid, 1)
        extractor.zero_grad(set_to_none=True)
        loss.backward()
        losses.append(loss.detach())
        gradients.append(extractor.transformer.weight.grad.clone())
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)
    assert extractor.transformer.calls == [2, 3, 2, 3]
    if empty:
        assert losses[0].item() == 0 and gradients[0].item() == 0
