import json
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from DiT4DiT.dataloader.gr00t_lerobot.datasets import CompactStepIndex
from DiT4DiT.dataloader.sequence_policy import window_count
from DiT4DiT.dataloader.lerobot_datasets import get_vla_dataset
from DiT4DiT.dataloader.lerobot_sequence_dataset import (
    LeRobotSequenceDataset,
    sequence_index_filename,
    sequence_index_path,
)


class FakeMixture:
    def __init__(self, root):
        self.datasets = []
        for name, ids, lengths in [("a", [7, 42], [140, 8000]), ("b", [3], [8100])]:
            self.datasets.append(SimpleNamespace(
                dataset_path=root / name, trajectory_ids=ids, trajectory_lengths=lengths,
                all_steps=CompactStepIndex(ids, lengths), modality_keys={"video": []},
            ))

    def __getitem__(self, reference):
        return {"reference": reference}


def make_dataset(mixture, length=4, **kwargs):
    options = dict(action_horizon=50, anchor_stride=30, start_stride=30, verify_video_paths=False)
    options.update(kwargs)
    return LeRobotSequenceDataset(mixture, length, **options)


@pytest.mark.parametrize("length", [4, 8, 16, 32, 64, 128, 256])
def test_compact_index_round_trip_without_materializing_windows(tmp_path, length):
    mixture = FakeMixture(tmp_path)
    original = make_dataset(mixture, length)
    path = tmp_path / sequence_index_filename(length, 50, 30, 30)
    original.save_index(path)
    loaded = make_dataset(mixture, length, index_path=path)
    assert loaded.index_path == path
    assert loaded.spans == original.spans
    assert loaded.cumulative_window_counts == original.cumulative_window_counts
    assert loaded.per_dataset_window_counts == original.per_dataset_window_counts
    required = (length - 1) * 30 + 50
    assert len(loaded) == sum(
        window_count(episode_length, length, 50, 30, 30)
        for leaf in mixture.datasets for episode_length in leaf.trajectory_lengths
    )
    for index in {0, len(loaded) // 2, len(loaded) - 1, -1}:
        assert loaded[index] == original[index]
        sample = loaded[index]
        leaf = mixture.datasets[sample["dataset_index"]]
        length_at_anchor = leaf.trajectory_lengths[leaf.trajectory_ids.index(sample["trajectory_id"])]
        assert length_at_anchor > required
        assert sample["start_index"] % 30 == 0 or sample["start_index"] == length_at_anchor - required
        assert sample["sequence_valid_mask"] == tuple(a < length_at_anchor for a in sample["anchor_indices"])
    with np.load(path, allow_pickle=False) as archive:
        assert archive["spans"].shape == (len(original.spans), 4)
        assert archive["spans"].dtype == np.int64
        assert len(original.spans) <= 6


@pytest.mark.parametrize("changed", ["length", "path", "order", "sequence", "horizon", "anchor", "start", "verify"])
def test_stale_index_is_rejected(tmp_path, changed):
    mixture = FakeMixture(tmp_path)
    path = tmp_path / "index.npz"
    make_dataset(mixture).save_index(path)
    kwargs = {}
    length = 4
    if changed == "length":
        mixture.datasets[0].trajectory_lengths[1] += 1
        leaf = mixture.datasets[0]
        leaf.all_steps = CompactStepIndex(leaf.trajectory_ids, leaf.trajectory_lengths)
    elif changed == "path":
        mixture.datasets[0].dataset_path = tmp_path / "other"
    elif changed == "order":
        mixture.datasets.reverse()
    elif changed == "sequence":
        length = 8
    else:
        key = {"horizon": "action_horizon", "anchor": "anchor_stride", "start": "start_stride", "verify": "verify_video_paths"}[changed]
        kwargs[key] = True if changed == "verify" else 70
    with pytest.raises(ValueError, match="metadata mismatch"):
        make_dataset(mixture, length, index_path=path, **kwargs)


def test_index_save_never_overwrites_and_requires_compact_steps(tmp_path):
    mixture = FakeMixture(tmp_path)
    dataset = make_dataset(mixture)
    path = tmp_path / "index.npz"
    dataset.save_index(path)
    original_bytes = path.read_bytes()
    with pytest.raises(FileExistsError):
        dataset.save_index(path)
    assert path.read_bytes() == original_bytes
    mixture.datasets[0].all_steps = [(7, 0)]
    with pytest.raises(ValueError, match="compact_all_steps"):
        dataset.save_index(tmp_path / "sparse.npz")
    assert not (tmp_path / "sparse.npz").exists()


def test_missing_index_reports_builder(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_lerobot_sequence_indices"):
        make_dataset(FakeMixture(tmp_path), index_path=tmp_path / "missing.npz")


@pytest.mark.parametrize("corruption", ["count", "start", "episode", "dataset", "duplicate", "totals"])
def test_invalid_index_spans_are_rejected(tmp_path, corruption):
    mixture = FakeMixture(tmp_path)
    path = tmp_path / "index.npz"
    make_dataset(mixture).save_index(path)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if corruption == "totals":
        arrays["per_dataset_window_counts"][0] += 1
    elif corruption == "duplicate":
        arrays["spans"] = np.concatenate([arrays["spans"], arrays["spans"][-1:]])
    else:
        column = {"dataset": 0, "episode": 1, "start": 2, "count": 3}[corruption]
        arrays["spans"][0, column] = 999
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="sequence|Sequence"):
        make_dataset(mixture, index_path=path)


@pytest.mark.parametrize("relative", ["../outside", "/tmp/absolute", "."])
def test_index_directory_must_be_inside_data_root(tmp_path, relative):
    cfg = OmegaConf.create({"data_root_dir": str(tmp_path), "sequence_index_rel": relative})
    with pytest.raises(ValueError, match="subdirectory relative"):
        sequence_index_path(cfg, 4)


def test_dataset_factory_loads_selected_k_index(monkeypatch, tmp_path):
    mixture = FakeMixture(tmp_path)
    cfg = OmegaConf.create({
        "data_root_dir": str(tmp_path), "data_mix": "unused",
        "dataset_collection_rel": "ttt_pretrain", "sequence_length": 8,
        "sequence_action_horizon": 50, "sequence_anchor_stride": 30,
        "sequence_start_stride": 30, "sequence_index_rel": "indices",
        "verify_sequence_video_paths": False,
    })
    path = sequence_index_path(cfg, 8)
    make_dataset(mixture, 8).save_index(path)
    module = "DiT4DiT.dataloader.lerobot_datasets"
    monkeypatch.setattr(f"{module}.discover_lerobot_collection", lambda *args: [("task", 1.0, "fake")])
    monkeypatch.setattr(f"{module}.make_LeRobotSingleDataset", lambda *args, **kwargs: mixture.datasets[0])
    monkeypatch.setattr(f"{module}.LeRobotMixtureDataset", lambda *args, **kwargs: mixture)
    loaded = get_vla_dataset(cfg)
    assert loaded.index_path == path
    assert loaded.sequence_length == 8
    assert len(loaded) == len(make_dataset(mixture, 8))
    assert sequence_index_path(OmegaConf.create({"data_root_dir": str(tmp_path)}), 8) is None


def test_builder_creates_all_seven_indices_without_fetching_data(monkeypatch, tmp_path):
    from tools import build_lerobot_sequence_indices as builder

    mixture = FakeMixture(tmp_path)

    def refuse_decode(*args, **kwargs):
        raise AssertionError("Index generation must not fetch frames or actions")

    monkeypatch.setattr(FakeMixture, "__getitem__", refuse_decode)
    monkeypatch.setattr(builder, "get_vla_dataset", lambda *args, **kwargs: mixture)
    cfg = OmegaConf.create({"datasets": {"vla_data": {
        "data_root_dir": str(tmp_path), "sequence_index_rel": "indices",
        "sequence_action_horizon": 50, "sequence_anchor_stride": 30,
        "sequence_start_stride": 30, "verify_sequence_video_paths": False,
    }}})
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(cfg, config_path)
    lengths = [4, 8, 16, 32, 64, 128, 256]
    manifest = builder.build_indices(config_path, tmp_path, lengths)
    assert manifest["full_windows_only"] is False
    assert manifest["start_stride"] == 30
    assert [entry["sequence_length"] for entry in manifest["indices"]] == lengths
    assert manifest["total_windows"] == sum(entry["num_windows"] for entry in manifest["indices"])
    directory = tmp_path / "indices"
    assert len(list(directory.glob("*.npz"))) == 7
    assert json.loads((directory / "manifest.json").read_text()) == manifest
    with pytest.raises(FileExistsError, match="Output already exists"):
        builder.build_indices(config_path, tmp_path, lengths)
