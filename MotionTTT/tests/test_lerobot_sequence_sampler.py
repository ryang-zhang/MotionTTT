"""CPU checks for source-balanced sampling, shuffle cycles and Accelerate sharding."""

from __future__ import annotations

import bisect
import json
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate.data_loader import BatchSamplerShard, prepare_data_loader
from omegaconf import OmegaConf
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from DiT4DiT.dataloader.gr00t_lerobot.datasets import CompactStepIndex
from DiT4DiT.dataloader.lerobot_datasets import collate_fn
from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset
from DiT4DiT.dataloader.lerobot_sequence_sampler import (
    SourceBalancedSequenceSampler,
    TaskBalancedSequenceSampler,
    build_sequence_sampler,
)


class _Mixture:
    def __init__(self, leaves):
        self.datasets = leaves

    def __getitem__(self, reference):
        return {"reference": reference}

    def set_epoch(self, epoch):
        self.epoch = epoch


def _dataset(tmp_path, specs, task_ids=None):
    """specs contains (source, legal_window_count), including repeated sources."""
    leaves = []
    for index, (source, count) in enumerate(specs):
        length = 141 + (count - 1) * 110  # L>140; one full grid window per requested count.
        dataset_path = tmp_path / "ttt_pretrain" / source / f"task_{index}"
        (dataset_path / "meta").mkdir(parents=True, exist_ok=True)
        task_index = index if task_ids is None else int(task_ids[index])
        (dataset_path / "meta/episodes.jsonl").write_text(
            json.dumps({
                "episode_index": index,
                "tasks": [task_index],
                "length": length,
            }) + "\n"
        )
        leaves.append(
            SimpleNamespace(
                dataset_path=dataset_path,
                trajectory_ids=[index],
                trajectory_lengths=[length],
                all_steps=CompactStepIndex([index], [length]),
            )
        )
    return LeRobotSequenceDataset(
        _Mixture(leaves), sequence_length=4, action_horizon=50,
        anchor_stride=30, start_stride=110, verify_video_paths=False,
    )


def _sampler(tmp_path, specs, **kwargs):
    dataset = _dataset(tmp_path, specs)
    return SourceBalancedSequenceSampler(dataset, [name for name, _ in specs], **kwargs)


def _source_for_index(index, specs):
    leaf = bisect.bisect_right(np.cumsum([count for _, count in specs]), index)
    return specs[leaf][0]


def test_probabilities_aggregate_source_windows_before_applying_alpha(tmp_path):
    specs = [("HIW", 9000), ("other", 500), ("other", 500), ("tiny", 100)]
    sampler = _sampler(tmp_path, specs, alpha=0.4)
    assert sampler.source_names == ("HIW", "other", "tiny")
    assert sampler.source_window_counts == (9000, 1000, 100)
    expected = np.asarray([9000, 1000, 100], dtype=float) ** 0.4
    np.testing.assert_allclose(sampler.source_probabilities, expected / expected.sum())
    assert len(sampler) == 10100


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_alpha_endpoints(tmp_path, alpha):
    sampler = _sampler(tmp_path, [("a", 90), ("b", 10)], alpha=alpha)
    expected = [0.5, 0.5] if alpha == 0 else [0.9, 0.1]
    np.testing.assert_allclose(sampler.source_probabilities, expected)


def test_source_shuffle_cycles_cover_all_windows_before_repeating(tmp_path):
    # Source a has non-adjacent leaf ranges; don't assume it is contiguous.
    specs = [("a", 7), ("b", 13), ("a", 5), ("empty", 0)]
    sampler = _sampler(tmp_path, specs, num_samples=1000)
    assert sampler.source_names == ("a", "b")
    draws = list(sampler)
    assert len(draws) == 1000
    assert all(0 <= index < 25 for index in draws)
    for source, expected in [("a", set(range(7)) | set(range(20, 25))), ("b", set(range(7, 20)))]:
        selected = [index for index in draws if _source_for_index(index, specs) == source]
        size = len(expected)
        cycles = [selected[start : start + size] for start in range(0, len(selected) - size + 1, size)]
        assert len(cycles) > 2
        assert all(set(cycle) == expected for cycle in cycles)
        assert cycles[0] != cycles[1]


def test_seed_epoch_and_prefix_are_reproducible_without_global_rng(tmp_path):
    specs = [("a", 1000), ("b", 100)]
    sampler = _sampler(tmp_path, specs, seed=42, num_samples=100)
    first = list(sampler)
    np.random.seed(981)
    np.random.random(1000)
    torch.manual_seed(192)
    torch.rand(1000)
    assert list(sampler) == first
    longer = _sampler(tmp_path, specs, seed=42, num_samples=5000)
    assert list(islice(longer, 100)) == first
    sampler.set_epoch(1)
    assert list(sampler) != first
    sampler.set_epoch(0)
    assert list(sampler) == first
    assert list(_sampler(tmp_path, specs, seed=43, num_samples=100)) != first


def test_empirical_source_distribution_matches_alpha_point_four(tmp_path):
    specs = [("a", 18000), ("b", 1250), ("c", 550), ("d", 225),
             ("e", 145), ("f", 80), ("g", 30), ("h", 13)]
    sampler = _sampler(tmp_path, specs, num_samples=100000, alpha=0.4)
    indices = np.fromiter(sampler, dtype=np.int64, count=len(sampler))
    source_indices = np.searchsorted(np.cumsum([count for _, count in specs]), indices, side="right")
    observed = np.bincount(source_indices, minlength=8) / len(sampler)
    np.testing.assert_allclose(observed, sampler.source_probabilities, atol=0.005, rtol=0)


@pytest.mark.parametrize("split_batches", [False, True])
def test_eight_rank_shards_partition_the_same_global_stream(tmp_path, split_batches):
    specs = [("a", 4096), ("b", 4096), ("c", 4096)]
    batch_size = 32 if split_batches else 4
    global_indices = list(_sampler(tmp_path, specs, num_samples=4096))
    rank_batches = []
    for rank in range(8):
        sampler = _sampler(tmp_path, specs, num_samples=4096)
        batches = BatchSampler(sampler, batch_size=batch_size, drop_last=False)
        shard = BatchSamplerShard(
            batches, num_processes=8, process_index=rank, split_batches=split_batches
        )
        rank_batches.append(list(shard))
    recovered = [index for step in zip(*rank_batches) for rank_batch in step for index in rank_batch]
    assert recovered == global_indices
    assert len(set(recovered)) == len(recovered)  # no source has exhausted its first cycle
    assert all(len(batches) == 128 for batches in rank_batches)
    assert all(len(batch) == 4 for batches in rank_batches for batch in batches)


def test_accelerate_prepared_loader_updates_sampler_epoch(tmp_path):
    specs = [("a", 90), ("b", 10)]
    dataset = _dataset(tmp_path, specs)
    sampler = SourceBalancedSequenceSampler(dataset, ["a", "b"], num_samples=64)
    loader = DataLoader(dataset, batch_size=4, sampler=sampler, collate_fn=collate_fn)
    prepared = prepare_data_loader(
        loader, num_processes=8, process_index=3, split_batches=False,
        dispatch_batches=False, put_on_device=False, rng_types=[],
    )
    for epoch in [0, 1]:
        actual = [example["reference"] for batch in prepared for example in batch["flat_examples"]]
        expected_sampler = SourceBalancedSequenceSampler(dataset, ["a", "b"], num_samples=64)
        expected_sampler.set_epoch(epoch)
        global_indices = list(expected_sampler)
        rank_indices = global_indices[12:16] + global_indices[44:48]
        expected = [step["reference"] for index in rank_indices for step in dataset[index]["steps"]]
        assert actual == expected
        assert sampler.epoch == epoch


def test_factory_groups_by_collection_source_not_leaf(tmp_path):
    dataset = _dataset(tmp_path, [("HIW", 90), ("other", 6), ("other", 4)])
    cfg = {"data_root_dir": str(tmp_path), "dataset_collection_rel": "ttt_pretrain",
           "sequence_sampling_alpha": 0.4}
    sampler = build_sequence_sampler(dataset, cfg, seed=7)
    assert sampler.source_names == ("HIW", "other")
    assert sampler.source_window_counts == (90, 10)
    assert sampler.seed == 7
    assert build_sequence_sampler(dataset, {**cfg, "sequence_sampling_alpha": None}) is None
    assert build_sequence_sampler(dataset, {}) is None


def test_factory_groups_windows_by_episode_task_index(tmp_path):
    dataset = _dataset(
        tmp_path,
        [("source_a", 90), ("source_b", 6), ("source_a", 4)],
        task_ids=[5, 9, 5],
    )
    cfg = {"sequence_sampling_group": "task", "sequence_sampling_alpha": 0.7}
    sampler = build_sequence_sampler(dataset, cfg, seed=7)
    assert isinstance(sampler, TaskBalancedSequenceSampler)
    assert sampler.grouping == "task"
    assert sampler.group_names == ("5", "9")
    assert sampler.group_window_counts == (94, 6)
    expected = np.asarray([94, 6], dtype=float) ** 0.7
    np.testing.assert_allclose(sampler.group_probabilities, expected / expected.sum())
    assert sampler.seed == 7


def test_task_grouping_requires_one_task_per_episode(tmp_path):
    dataset = _dataset(tmp_path, [("a", 10)])
    episodes_path = dataset.mixture_dataset.datasets[0].dataset_path / "meta/episodes.jsonl"
    episodes_path.write_text(
        json.dumps({"episode_index": 0, "tasks": [1, 2], "length": 1000}) + "\n"
    )
    with pytest.raises(ValueError, match="exactly one task"):
        build_sequence_sampler(
            dataset,
            {"sequence_sampling_group": "task", "sequence_sampling_alpha": 0.7},
        )


def test_unknown_sampling_group_is_rejected(tmp_path):
    dataset = _dataset(tmp_path, [("a", 10)])
    with pytest.raises(ValueError, match="sequence_sampling_group"):
        build_sequence_sampler(
            dataset,
            {"sequence_sampling_group": "episode", "sequence_sampling_alpha": 0.7},
        )


@pytest.mark.parametrize("enabled", [True, False])
def test_training_dataloader_wires_custom_sampler_or_legacy_shuffle(tmp_path, monkeypatch, enabled):
    import DiT4DiT.dataloader as loader_module
    import DiT4DiT.dataloader.lerobot_datasets as datasets_module

    dataset = _dataset(tmp_path, [("a", 100), ("b", 10)])
    cfg = OmegaConf.create({
        "seed": 17,
        "datasets": {"vla_data": {
            "sequence_length": 4, "num_workers": 0, "per_device_batch_size": 4,
            "data_root_dir": str(tmp_path), "dataset_collection_rel": "ttt_pretrain",
            "sequence_sampling_alpha": 0.4 if enabled else None,
        }},
    })
    monkeypatch.setattr(datasets_module, "get_vla_dataset", lambda **kwargs: dataset)
    monkeypatch.setattr(loader_module.dist, "get_rank", lambda: 1)  # no stats output in this test
    loader = loader_module.build_dataloader(cfg, dataset_py="lerobot_datasets")
    if enabled:
        assert isinstance(loader.sampler, SourceBalancedSequenceSampler)
        assert loader.sampler.alpha == 0.4 and loader.sampler.seed == 17
    else:
        assert isinstance(loader.sampler, RandomSampler)
    batch = next(iter(loader))
    assert batch["batch_size"] == batch["sequence_length"] == 4
    assert len(batch["flat_examples"]) == 16
    assert torch.equal(batch["anchor_indices"][:, 1:] - batch["anchor_indices"][:, :-1], torch.full((4, 3), 30))


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_alpha_is_rejected(tmp_path, alpha):
    with pytest.raises(ValueError, match="alpha"):
        _sampler(tmp_path, [("a", 10)], alpha=alpha)


def test_invalid_source_layout_or_draw_budget_is_rejected(tmp_path):
    dataset = _dataset(tmp_path, [("a", 10)])
    with pytest.raises(ValueError, match="source name"):
        SourceBalancedSequenceSampler(dataset, [])
    with pytest.raises(ValueError, match="non-empty"):
        SourceBalancedSequenceSampler(dataset, [""])
    with pytest.raises(ValueError, match="num_samples"):
        SourceBalancedSequenceSampler(dataset, ["a"], num_samples=0)
    with pytest.raises(ValueError, match="seed"):
        SourceBalancedSequenceSampler(dataset, ["a"], seed=-1)
    with pytest.raises(ValueError, match="epoch"):
        SourceBalancedSequenceSampler(dataset, ["a"]).set_epoch(-1)


def test_factory_rejects_non_sequence_or_unidentifiable_sources(tmp_path):
    cfg = {"sequence_sampling_alpha": 0.4}
    with pytest.raises(ValueError, match="sequence_length"):
        build_sequence_sampler(object(), cfg)
    dataset = _dataset(tmp_path, [("a", 10)])
    with pytest.raises(ValueError, match="dataset_collection_rel"):
        build_sequence_sampler(dataset, cfg)
    cfg.update(data_root_dir=str(tmp_path), dataset_collection_rel="../outside")
    with pytest.raises(ValueError, match="safe relative"):
        build_sequence_sampler(dataset, cfg)
    cfg["dataset_collection_rel"] = "different_collection"
    with pytest.raises(ValueError, match="outside collection"):
        build_sequence_sampler(dataset, cfg)


def test_active_ttt_config_disables_source_balancing():
    root = Path(__file__).resolve().parents[1]
    cfg = OmegaConf.load(root / "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt.yaml")
    assert cfg.datasets.vla_data.sequence_sampling_alpha is None
    assert build_sequence_sampler(object(), cfg.datasets.vla_data) is None
    assert cfg.datasets.vla_data.sequence_length == 128
    assert cfg.datasets.vla_data.sequence_start_stride == 60
    assert cfg.trainer.max_train_steps > 0


def test_full_config_enables_task_balancing_with_alpha_point_seven():
    root = Path(__file__).resolve().parents[1]
    cfg = OmegaConf.load(
        root / "DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc_ttt_full.yaml"
    )
    assert cfg.datasets.vla_data.sequence_sampling_group == "task"
    assert cfg.datasets.vla_data.sequence_sampling_alpha == pytest.approx(0.7)
