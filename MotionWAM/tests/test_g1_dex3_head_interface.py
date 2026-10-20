#!/usr/bin/env python3
"""Virtual-data integration check for the G1 dex3+head 38D/68D interface."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "examples" / "Real_G1" / "eval_files"))

from DiT4DiT.dataloader.gr00t_lerobot.data_config import (  # noqa: E402
    ROBOT_TYPE_CONFIG_MAP,
    PsiRealDataConfig,
)
from DiT4DiT.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset  # noqa: E402
from DiT4DiT.dataloader.gr00t_lerobot.embodiment_tags import (  # noqa: E402
    EMBODIMENT_TAG_MAPPING,
    ROBOT_TYPE_TO_EMBODIMENT_TAG,
)
from DiT4DiT.dataloader.gr00t_lerobot.mixtures import (  # noqa: E402
    DATASET_NAMED_MIXTURES,
)
from g1_dex3_head_inference import (  # noqa: E402
    HEAD_ACTION_ORDER,
    dispatch_g1_dex3_head_chunk,
)


SOURCE_SHAPES = {
    "action_model.state_encoder.layer1.weight": (2560, 64),
    "action_model.action_encoder.layer1.weight": (768, 36),
    "action_model.action_decoder.layer2.weight": (36, 2560),
    "action_model.action_decoder.layer2.bias": (36,),
}
TARGET_SHAPES = {
    "action_model.state_encoder.layer1.weight": (2560, 68),
    "action_model.action_encoder.layer1.weight": (768, 38),
    "action_model.action_decoder.layer2.weight": (38, 2560),
    "action_model.action_decoder.layer2.bias": (38,),
}


def _width(layout: dict, key: str) -> int:
    item = layout[key]
    return int(item["end"]) - int(item["start"])


def _run_real_collator(config, layout: dict, max_state_dim: int, max_action_dim: int):
    raw_sample = {
        config.video_keys[0]: np.zeros((1, 2, 2, 3), dtype=np.uint8),
        config.language_keys[0]: np.array(["virtual sample"], dtype=object),
    }
    offset = 0
    for key in config.state_keys:
        width = _width(layout["state"], key.split(".", 1)[1])
        raw_sample[key] = np.arange(offset, offset + width, dtype=np.float32)[None] / 10
        offset += width
    offset = 0
    for key in config.action_keys:
        width = _width(layout["action"], key.split(".", 1)[1])
        raw_sample[key] = np.arange(offset, offset + width, dtype=np.float32)[None]
        offset += width

    tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[
        "g1_dex3_head_wbc" if max_action_dim == 38 and len(config.action_keys) == 11 else "g1_psi_real"
    ].value

    class FakeDataset:
        modality_keys = {
            "video": config.video_keys,
            "state": config.state_keys,
            "action": config.action_keys,
            "language": config.language_keys,
        }
        transforms = config.transform()
        dataset_name = "virtual_g1_dex3_head"

        def __init__(self):
            self.tag = tag

        def get_video_path(self, trajectory_id, key):
            return "/dev/null"

        def get_step_data(self, trajectory_id, step):
            return copy.deepcopy(raw_sample)

    mixture = object.__new__(LeRobotMixtureDataset)
    mixture.data_cfg = OmegaConf.create(
        {
            "max_state_dim": max_state_dim,
            "max_action_dim": max_action_dim,
            "action_video_freq_ratio": 1,
        }
    )
    mixture.sample_step = lambda index: (FakeDataset(), 0, 0)
    return LeRobotMixtureDataset.__getitem__(mixture, 0), raw_sample


def check_config_and_virtual_data() -> None:
    config = ROBOT_TYPE_CONFIG_MAP["g1_dex3_head_wbc"]
    expected_state_keys = [
        "state.left_arm",
        "state.right_arm",
        "state.left_hand",
        "state.right_hand",
        "state.rpy",
        "state.height",
        "state.head",
    ]
    expected_action_keys = [
        "action.left_arm",
        "action.right_arm",
        "action.left_hand",
        "action.right_hand",
        "action.rpy",
        "action.height",
        "action.torso_vx",
        "action.torso_vy",
        "action.torso_vyaw",
        "action.target_yaw",
        "action.head",
    ]
    assert config.state_keys == expected_state_keys
    assert config.action_keys == expected_action_keys
    assert config.video_keys == ["video.rs_view"]

    template_path = (
        PROJECT_ROOT
        / "DiT4DiT"
        / "config"
        / "real_robot"
        / "g1_dex3_head_modality.template.json"
    )
    layout = json.loads(template_path.read_text())
    assert [layout["action"]["head"]["start"], layout["action"]["head"]["end"]] == [36, 38]
    assert [layout["state"]["head"]["start"], layout["state"]["head"]["end"]] == [32, 34]

    batch, raw_sample = _run_real_collator(config, layout, 68, 38)
    assert batch["state"].shape == (1, 68)
    assert batch["action"].shape == (1, 38)
    assert batch["state_mask"].all() and batch["action_mask"].all()
    assert batch["embodiment_id"] == 8
    head_state = raw_sample["state.head"]
    np.testing.assert_allclose(batch["state"][:, 64:66], np.sin(head_state), atol=1e-3)
    np.testing.assert_allclose(batch["state"][:, 66:68], np.cos(head_state), atol=1e-3)
    np.testing.assert_allclose(batch["action"][:, 36:38], raw_sample["action.head"])

    psi_layout = copy.deepcopy(layout)
    del psi_layout["state"]["head"]
    del psi_layout["action"]["head"]
    legacy_batch, _ = _run_real_collator(PsiRealDataConfig(), psi_layout, 68, 38)
    assert legacy_batch["state"].shape == (1, 68)
    assert legacy_batch["action"].shape == (1, 38)
    assert not legacy_batch["state_mask"][:, 64:68].any()
    assert not legacy_batch["action_mask"][:, 36:38].any()
    assert np.count_nonzero(legacy_batch["state"][:, 64:68]) == 0
    assert np.count_nonzero(legacy_batch["action"][:, 36:38]) == 0

    mixture = DATASET_NAMED_MIXTURES["g1_dex3_head"]
    assert len(mixture) == 1 and mixture[0][2] == "g1_dex3_head_wbc"
    assert mixture[0][0] == "real_robot/pico_head2d"
    tag = ROBOT_TYPE_TO_EMBODIMENT_TAG["g1_dex3_head_wbc"]
    assert EMBODIMENT_TAG_MAPPING[tag.value] == 8

    yaml_path = (
        PROJECT_ROOT
        / "DiT4DiT"
        / "config"
        / "real_robot"
        / "dit4dit_g1_dex3_head_wbc.yaml"
    )
    yaml_config = OmegaConf.load(yaml_path)
    action_dim = yaml_config["framework"]["action_model"]["action_dim"]
    state_dim = yaml_config["framework"]["action_model"]["state_dim"]
    max_action_dim = yaml_config["datasets"]["vla_data"]["max_action_dim"]
    max_state_dim = yaml_config["datasets"]["vla_data"]["max_state_dim"]
    assert action_dim == max_action_dim == 38
    assert state_dim == max_state_dim == 68
    flow = OmegaConf.to_container(
        yaml_config["framework"]["cosmos25"]["flow_matching"], resolve=True
    )
    assert flow == {
        "time_distribution": "uniform",
        "high_sigma_ratio": None,
        "high_sigma_min": None,
    }

    script = (PROJECT_ROOT / "train_g1_dex3_head.sh").read_text()
    assert script.startswith("#!/usr/bin/env bash\nset -euo pipefail\n")
    assert "WANDB_API_KEY" not in script
    assert "stage2_psi0_a38_s68" in script
    assert 'dataset_rel="${G1_DEX3_HEAD_DATASET_REL:-real_robot/pico_head2d}"' in script
    assert 'max_train_steps="${MAX_TRAIN_STEPS:-2000}"' in script
    for expected_argument in (
        "--config_yaml DiT4DiT/config/real_robot/dit4dit_g1_dex3_head_wbc.yaml",
        "--datasets.vla_data.data_mix \"${data_mix}\"",
        "--framework.action_model.action_dim 38",
        "--framework.action_model.state_dim 68",
        "--datasets.vla_data.max_action_dim 38",
        "--datasets.vla_data.max_state_dim 68",
    ):
        assert expected_argument in script
    print("PASS config: raw state 34 -> sin/cos state 68; action 38; head action [36:38]")


def check_inference_dispatch() -> None:
    assert HEAD_ACTION_ORDER == ("yaw", "pitch")
    normalized = np.zeros((3, 38), dtype=np.float32)
    normalized[:, 36] = np.array([-1.0, 0.0, 1.0])
    normalized[:, 37] = np.array([1.0, 0.0, -1.0])
    stats = {
        "min": np.arange(38, dtype=np.float32) - 0.5,
        "max": np.arange(38, dtype=np.float32) + 0.5,
    }
    body_calls: list[np.ndarray] = []
    head_calls: list[tuple[float, float]] = []
    raw = dispatch_g1_dex3_head_chunk(
        normalized,
        stats,
        body_sender=lambda action: body_calls.append(action),
        head_sender=lambda yaw, pitch: head_calls.append((yaw, pitch)),
        execution_horizon=3,
    )
    assert raw.shape == (3, 38)
    assert len(body_calls) == 3 and all(action.shape == (36,) for action in body_calls)
    np.testing.assert_allclose(np.asarray(head_calls), raw[:, 36:38])
    np.testing.assert_allclose(raw[0, 36:38], [35.5, 37.5])
    print("PASS inference: denormalized head [36:38] dispatched as (yaw, pitch)")


def _load_checkpoint(path: Path):
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def check_expanded_checkpoint(source_path: Path, expanded_path: Path) -> None:
    source = _load_checkpoint(source_path)
    expanded = _load_checkpoint(expanded_path)
    assert list(source.keys()) == list(expanded.keys())

    changed_shapes = {
        key: (tuple(source[key].shape), tuple(expanded[key].shape))
        for key in source
        if tuple(source[key].shape) != tuple(expanded[key].shape)
    }
    expected_changes = {
        key: (SOURCE_SHAPES[key], TARGET_SHAPES[key]) for key in SOURCE_SHAPES
    }
    assert changed_shapes == expected_changes

    for key, source_shape in SOURCE_SHAPES.items():
        source_slices = tuple(slice(0, size) for size in source_shape)
        assert torch.equal(expanded[key][source_slices], source[key])
        mask = torch.ones(TARGET_SHAPES[key], dtype=torch.bool)
        mask[source_slices] = False
        assert torch.count_nonzero(expanded[key][mask]).item() == 0

    state_out = F.linear(
        torch.zeros(2, 68),
        expanded["action_model.state_encoder.layer1.weight"].float(),
        expanded["action_model.state_encoder.layer1.bias"].float(),
    )
    action_out = F.linear(
        torch.zeros(2, 50, 38),
        expanded["action_model.action_encoder.layer1.weight"].float(),
        expanded["action_model.action_encoder.layer1.bias"].float(),
    )
    decoded = F.linear(
        torch.zeros(2, 50, 2560),
        expanded["action_model.action_decoder.layer2.weight"].float(),
        expanded["action_model.action_decoder.layer2.bias"].float(),
    )
    assert state_out.shape == (2, 2560)
    assert action_out.shape == (2, 50, 768)
    assert decoded.shape == (2, 50, 38)
    print("PASS checkpoint: four tensors expanded, old blocks exact, new channels zero")
    print("PASS boundary forward: state 68, action 38, decoded action 38")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path)
    parser.add_argument("--expanded-checkpoint", type=Path)
    args = parser.parse_args()
    if (args.source_checkpoint is None) != (args.expanded_checkpoint is None):
        parser.error("pass both checkpoint paths or neither")

    check_config_and_virtual_data()
    check_inference_dispatch()
    if args.source_checkpoint is not None:
        check_expanded_checkpoint(args.source_checkpoint, args.expanded_checkpoint)


if __name__ == "__main__":
    main()
