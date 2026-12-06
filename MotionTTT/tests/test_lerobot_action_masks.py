"""Per-frame action validity must survive time selection, reordering and batching."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from DiT4DiT.dataloader.gr00t_lerobot.datasets import (
    CachedLeRobotSingleDataset,
    CompactStepIndex,
    LeRobotMixtureDataset,
    LeRobotSingleDataset,
)
from DiT4DiT.dataloader.gr00t_lerobot.embodiment_tags import (
    ROBOT_TYPE_TO_EMBODIMENT_TAG,
)
from DiT4DiT.dataloader.lerobot_datasets import collate_fn
from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset


RAW_MASK = np.array(
    [
        [1, 0, 1, 1, 0, 1],
        [0, 1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1, 0],
        [1, 0, 0, 1, 0, 0],
        [0, 1, 1, 1, 1, 0],
    ],
    dtype=bool,
)
MODEL_ORDER = [2, 3, 0, 1, 4, 5]


def _make_dataset(tmp_path, *, raw_mask=RAW_MASK, dataset_type=LeRobotSingleDataset):
    dataset = object.__new__(dataset_type)
    dataset._dataset_path = tmp_path
    dataset._dataset_name = "mask_fixture"
    dataset._trajectory_ids = np.array([7])
    dataset._trajectory_lengths = np.array([5])
    dataset._all_steps = CompactStepIndex([7], [5])
    # Deliberately differ from parquet order, as the real TTT hand/arm order does.
    action_keys = ["action.body_b", "action.body_a", "action.head"]
    dataset._modality_keys = {
        "video": ["video.camera"],
        "state": ["state.position"],
        "action": action_keys,
        "language": ["annotation.task"],
    }
    dataset.modality_configs = {"action": SimpleNamespace(modality_keys=action_keys)}
    dataset._delta_indices = {key: np.arange(3) for key in action_keys}
    layout = {
        name: SimpleNamespace(start=start, end=start + 2, original_key="action")
        for name, start in [("body_a", 0), ("body_b", 2), ("head", 4)]
    }
    dataset._lerobot_modality_meta = SimpleNamespace(action=layout)
    dataset._metadata = SimpleNamespace(
        modalities=SimpleNamespace(
            action={name: SimpleNamespace(absolute=True) for name in layout}
        )
    )
    dataset._native_action_mask = np.ones(6, dtype=bool)
    actions = np.arange(30, dtype=np.float32).reshape(5, 6)
    frame = pd.DataFrame({"action": list(actions)}, index=np.arange(100, 105))
    if raw_mask is not None:
        frame["action_mask"] = list(raw_mask)
    dataset.curr_traj_data = frame
    dataset.get_trajectory_data = lambda trajectory_id: frame

    def get_modality(trajectory_id, modality, key, base_index):
        if modality == "action":
            return dataset.get_state_or_action(trajectory_id, modality, key, base_index)
        if modality == "video":
            return np.zeros((1, 2, 2, 3), dtype=np.uint8)
        if modality == "state":
            return np.zeros((1, 2), dtype=np.float32)
        return ["mask test"]

    dataset.get_data_by_modality = get_modality
    dataset.get_video_path = lambda trajectory_id, key: "/dev/null"
    dataset.tag = ROBOT_TYPE_TO_EMBODIMENT_TAG["g1_dex3_head_wbc"].value

    def transform(data):
        # Exercise an in-place value transform: validity must not be normalized.
        for key in action_keys:
            data[key] = data[key] * 2 - 1
        return data

    dataset.transforms = transform
    return dataset


def _make_mixture(dataset):
    mixture = object.__new__(LeRobotMixtureDataset)
    mixture.datasets = [dataset]
    mixture.data_cfg = {"max_state_dim": 4, "max_action_dim": 8}
    return mixture


def test_explicit_mask_overrides_stats_and_preserves_time_and_channel_order(tmp_path):
    dataset = _make_dataset(tmp_path)
    dataset._native_action_mask[:] = False  # stale aggregate stats must not override rows
    actual = dataset.get_action_mask(7, 1)
    np.testing.assert_array_equal(actual, RAW_MASK[1:4, MODEL_ORDER])
    assert actual.dtype == np.bool_

    mask_at_zero = dataset.get_action_mask(7, 0)
    assert mask_at_zero[0, 2]  # raw action[0, 0] == 0, but it is a valid label
    assert not mask_at_zero[0, 3]  # raw action[0, 1] != 0, but it is invalid


def test_mask_uses_each_modalities_delta_indices(tmp_path):
    dataset = _make_dataset(tmp_path)
    dataset._delta_indices["action.body_b"] = np.array([0, 2, 4])
    expected = np.concatenate(
        [RAW_MASK[[0, 2, 4], 2:4], RAW_MASK[:3, :2], RAW_MASK[:3, 4:6]], axis=1
    )
    np.testing.assert_array_equal(dataset.get_action_mask(7, 0), expected)


@pytest.mark.parametrize("base_index", [-1, 4, 5])
@pytest.mark.parametrize("explicit", [True, False])
def test_out_of_episode_targets_are_invalid(tmp_path, base_index, explicit):
    dataset = _make_dataset(tmp_path, raw_mask=RAW_MASK if explicit else None)
    expected = np.zeros((3, 6), dtype=bool)
    for row, time_index in enumerate(range(base_index, base_index + 3)):
        if 0 <= time_index < 5:
            expected[row] = RAW_MASK[time_index, MODEL_ORDER] if explicit else True
    np.testing.assert_array_equal(dataset.get_action_mask(7, base_index), expected)


@pytest.mark.parametrize(
    "raw_mask",
    [np.ones((5, 5)), np.ones((5, 7)), np.full((5, 6), np.nan), np.full((5, 6), 0.5)],
)
def test_malformed_explicit_mask_is_rejected_not_replaced_by_stats(tmp_path, raw_mask):
    dataset = _make_dataset(tmp_path, raw_mask=raw_mask)
    with pytest.raises(ValueError, match="action_mask"):
        dataset.get_action_mask(7, 0)


def test_binary_integer_masks_are_supported(tmp_path):
    dataset = _make_dataset(tmp_path, raw_mask=RAW_MASK.astype(np.int64))
    np.testing.assert_array_equal(dataset.get_action_mask(7, 0), RAW_MASK[:3, MODEL_ORDER])


@pytest.mark.parametrize("stats_filename", ["stats.json", "stats_gr00t.json"])
def test_missing_row_masks_fall_back_to_body_and_head_counts(tmp_path, stats_filename):
    dataset = _make_dataset(tmp_path, raw_mask=None)
    (tmp_path / "meta").mkdir()
    counts = [0, 3, 4, 0, 1, 0]
    (tmp_path / "meta" / stats_filename).write_text(json.dumps({"action": {"count": counts}}))
    dataset._native_action_mask = dataset._get_native_action_mask()
    expected = (np.asarray(counts) > 0)[MODEL_ORDER]
    np.testing.assert_array_equal(dataset.native_action_mask, expected)
    np.testing.assert_array_equal(dataset.get_action_mask(7, 1), np.tile(expected, (3, 1)))


@pytest.mark.parametrize("count,valid", [(None, True), (5, True), ([5], True), (0, False)])
def test_legacy_scalar_or_missing_counts(tmp_path, count, valid):
    dataset = _make_dataset(tmp_path, raw_mask=None)
    (tmp_path / "meta").mkdir()
    stats = {} if count is None else {"count": count}
    (tmp_path / "meta/stats.json").write_text(json.dumps({"action": stats}))
    np.testing.assert_array_equal(dataset._get_native_action_mask(), np.full(6, valid))


@pytest.mark.parametrize("dataset_type", [LeRobotSingleDataset, CachedLeRobotSingleDataset])
def test_raw_step_includes_mask_for_both_video_loading_paths(tmp_path, dataset_type):
    dataset = _make_dataset(tmp_path, dataset_type=dataset_type)
    step = dataset.get_step_data(7, 1)
    np.testing.assert_array_equal(step["action_mask"], RAW_MASK[1:4, MODEL_ORDER])
    actions = np.concatenate([step[key] for key in dataset.modality_keys["action"]], axis=1)
    expected_actions = np.arange(30).reshape(5, 6)[1:4, MODEL_ORDER]
    np.testing.assert_array_equal(actions, expected_actions)


def test_single_dataset_item_keeps_mask(tmp_path):
    dataset = _make_dataset(tmp_path)
    np.testing.assert_array_equal(dataset[1]["action_mask"], RAW_MASK[1:4, MODEL_ORDER])


def test_mixture_keeps_per_frame_mask_and_masks_model_padding(tmp_path):
    dataset = _make_dataset(tmp_path)
    sample = _make_mixture(dataset)[(0, 7, 1)]
    assert sample["action_mask"].shape == sample["action"].shape == (3, 8)
    np.testing.assert_array_equal(sample["action_mask"][:, :6], RAW_MASK[1:4, MODEL_ORDER])
    assert not sample["action_mask"][:, 6:].any()
    expected_actions = np.arange(30).reshape(5, 6)[1:4, MODEL_ORDER] * 2 - 1
    np.testing.assert_array_equal(sample["action"][:, :6], expected_actions)


def test_mixture_rejects_mask_action_shape_mismatch(tmp_path):
    dataset = _make_dataset(tmp_path)
    get_step_data = dataset.get_step_data

    def bad_step(trajectory_id, base_index):
        sample = get_step_data(trajectory_id, base_index)
        sample["action_mask"] = sample["action_mask"][:, :5]
        return sample

    dataset.get_step_data = bad_step
    with pytest.raises(RuntimeError) as error:
        _make_mixture(dataset)[(0, 7, 0)]
    assert "Sample action mask shape" in str(error.value.__cause__)


def test_overlapping_sequences_and_collation_keep_per_frame_validity(tmp_path):
    dataset = _make_dataset(tmp_path)
    frame = pd.concat([dataset.curr_traj_data] * 12, ignore_index=True)
    dataset._trajectory_lengths = np.array([60])
    dataset._all_steps = CompactStepIndex([7], [60])
    dataset.get_trajectory_data = lambda trajectory_id: frame
    sequences = LeRobotSequenceDataset(
        _make_mixture(dataset), sequence_length=2, action_horizon=3,
        anchor_stride=1, verify_video_paths=False,
    )
    batch = collate_fn([sequences[0], sequences[1]])
    assert batch["batch_size"] == batch["sequence_length"] == 2
    for example, anchor in zip(batch["flat_examples"], [0, 1, 1, 2]):
        np.testing.assert_array_equal(
            example["action_mask"][:, :6], RAW_MASK[anchor : anchor + 3, MODEL_ORDER]
        )
        assert not example["action_mask"][:, 6:].any()
