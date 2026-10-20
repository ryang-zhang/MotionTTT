"""CPU checks for the multi-task TTT dataset and prompt-cache contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from DiT4DiT.dataloader.gr00t_lerobot.datasets import (
    CompactStepIndex,
    compose_ttt_pretrain_video_streams,
)
from DiT4DiT.dataloader.lerobot_datasets import discover_lerobot_collection
from DiT4DiT.dataloader.lerobot_sequence_dataset import LeRobotSequenceDataset
from DiT4DiT.model.framework.base_framework import baseframework
from DiT4DiT.model.modules.vlm.prompt_cache import (
    CACHE_FORMAT_VERSION,
    SYSTEM_PROMPT_SHA256,
    ShardedPromptEmbeddingCache,
    cached_prompt_batch,
    collect_lerobot_prompts,
    prompt_sha256,
)


def _write_cache(root: Path, prompts: list[str], *, model: str = "tiny-model") -> Path:
    cache_dir = root / "cache"
    shards_dir = cache_dir / "shards"
    shards_dir.mkdir(parents=True)
    entries = {}
    for index, prompt in enumerate(prompts, start=1):
        digest = prompt_sha256(prompt)
        embeds = torch.full((1, 4, 3), float(index), dtype=torch.bfloat16)
        relative = f"shards/{digest}.pt"
        torch.save(
            {
                "format_version": CACHE_FORMAT_VERSION,
                "prompt": prompt,
                "prompt_sha256": digest,
                "max_sequence_length": 4,
                "model_id_or_path": model,
                "revision": "test-revision",
                "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
                "dtype": str(embeds.dtype),
                "shape": list(embeds.shape),
                "prompt_embeds": embeds,
            },
            cache_dir / relative,
        )
        entries[digest] = {
            "prompt": prompt,
            "prompt_sha256": digest,
            "file": relative,
            "dtype": str(embeds.dtype),
            "shape": list(embeds.shape),
        }
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "model_id_or_path": model,
        "revision": "test-revision",
        "max_sequence_length": 4,
        "dtype": str(torch.bfloat16),
        "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
        "prompt_count": len(entries),
        "prompts": entries,
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest))
    return cache_dir


def test_ttt_camera_composition_is_horizontal_and_timestamp_aligned():
    left = [torch.zeros(3, 224, 224), torch.ones(3, 224, 224)]
    right = [torch.full((3, 224, 224), 2), torch.full((3, 224, 224), 3)]
    stereo = compose_ttt_pretrain_video_streams([left, right])
    assert [tuple(frame.shape) for frame in stereo] == [(3, 224, 448)] * 2
    assert torch.equal(stereo[0][..., :224], left[0])
    assert torch.equal(stereo[0][..., 224:], right[0])

    mono = compose_ttt_pretrain_video_streams([left])
    assert torch.equal(mono[1][..., :224], mono[1][..., 224:])
    with pytest.raises(ValueError, match="matching sampled frame counts"):
        compose_ttt_pretrain_video_streams([left, right[:1]])


def test_compact_sequence_index_maps_uniform_windows_without_expansion():
    class FakeSingleDataset:
        trajectory_ids = [7, 8]
        trajectory_lengths = [100, 101]
        all_steps = CompactStepIndex(trajectory_ids, trajectory_lengths)

    class FakeMixture:
        datasets = [FakeSingleDataset()]

        def __getitem__(self, reference):
            return {"reference": reference}

        def set_epoch(self, epoch):
            self.epoch = epoch

    dataset = LeRobotSequenceDataset(
        FakeMixture(),
        sequence_length=2,
        action_horizon=50,
        verify_video_paths=False,
    )
    assert len(dataset) == 3
    assert len(dataset.spans) == 2
    assert dataset[0]["start_index"] == 0
    assert dataset[0]["trajectory_id"] == 7
    assert dataset[1]["start_index"] == 0
    assert dataset[1]["trajectory_id"] == 8
    assert dataset[2]["start_index"] == 1
    assert dataset[2]["trajectory_id"] == 8


def test_sharded_cache_deduplicates_batch_and_evicts_lru(tmp_path):
    cache_dir = _write_cache(tmp_path, ["alpha", "beta", "gamma"])
    store = ShardedPromptEmbeddingCache(
        cache_dir,
        model_id_or_path="tiny-model",
        revision="test-revision",
        max_sequence_length=4,
        required_prompts=["alpha", "beta"],
        lru_size=2,
    )
    batch = store.get_batch(
        ["alpha", "alpha"], device=torch.device("cpu"), num_videos_per_prompt=1
    )
    assert batch.shape == (2, 4, 3)
    assert store.shard_load_count == 1

    mixed = store.get_batch(
        ["alpha", "beta", "alpha"],
        device=torch.device("cpu"),
        num_videos_per_prompt=2,
    )
    assert mixed.shape == (6, 4, 3)
    assert store.shard_load_count == 2
    assert torch.equal(mixed[0], mixed[1])
    assert torch.equal(mixed[4], mixed[5])

    store.get_cpu("gamma")
    assert store.cached_prompts == ("beta", "gamma")
    with pytest.raises(KeyError, match="offline cache"):
        store.get_cpu("missing")


def test_sharded_cache_fails_fast_on_missing_dataset_prompt(tmp_path):
    cache_dir = _write_cache(tmp_path, ["alpha"])
    with pytest.raises(ValueError, match="missing 1 dataset prompt"):
        ShardedPromptEmbeddingCache(
            cache_dir,
            model_id_or_path="tiny-model",
            revision="test-revision",
            max_sequence_length=4,
            required_prompts=["alpha", "not cached"],
        )


def test_framework_loads_v2_without_registering_cache_and_offloads_encoder(tmp_path):
    cache_dir = _write_cache(tmp_path, ["alpha"])

    class Extractor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model_id_or_path = "tiny-model"
            self.revision = "test-revision"
            self.max_sequence_length = 4
            self.text_encoder = torch.nn.Linear(2, 2)
            self.tokenizer = object()

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.extractor = Extractor()

    model = baseframework()
    model.backbone_interface = Backbone()
    model.load_cached_prompt_embeds(
        str(cache_dir), required_prompts=["alpha"], prompt_cache_lru_size=1
    )
    extractor = model.backbone_interface.extractor
    assert "_cached_prompt_embeds" not in extractor._buffers
    assert len(extractor._prompt_cache_store._lru) == 0
    model.offload_text_encoder()
    assert not hasattr(extractor, "text_encoder")
    assert not hasattr(extractor, "tokenizer")
    batch = cached_prompt_batch(
        extractor,
        ["alpha", "alpha"],
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        num_videos_per_prompt=1,
    )
    assert batch.shape == (2, 4, 3)


def test_legacy_v1_cache_remains_supported(tmp_path):
    embeds = torch.ones(1, 4, 3, dtype=torch.bfloat16)
    cache_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "format_version": 1,
            "prompt": "legacy",
            "prompt_sha256": prompt_sha256("legacy"),
            "max_sequence_length": 4,
            "model_id_or_path": "tiny-model",
            "revision": "test-revision",
            "dtype": str(embeds.dtype),
            "shape": list(embeds.shape),
            "prompt_embeds": embeds,
        },
        cache_path,
    )

    class Extractor(torch.nn.Module):
        model_id_or_path = "tiny-model"
        revision = "test-revision"
        max_sequence_length = 4

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.extractor = Extractor()

    model = baseframework()
    model.backbone_interface = Backbone()
    model.load_cached_prompt_embeds(str(cache_path), expected_prompt="legacy")
    batch = cached_prompt_batch(
        model.backbone_interface.extractor,
        ["legacy", "legacy"],
        device=torch.device("cpu"),
        dtype=None,
        num_videos_per_prompt=2,
    )
    assert batch.shape == (4, 4, 3)
    assert "_cached_prompt_embeds" in model.backbone_interface.extractor._buffers


def test_actual_ttt_pretrain_inventory_when_available():
    data_root = Path("/home/ruiyangz/motionwam/data")
    collection = data_root / "ttt_pretrain"
    if not collection.is_dir():
        pytest.skip("local ttt_pretrain collection is unavailable")
    specs = discover_lerobot_collection(data_root, "ttt_pretrain")
    camera_counts = {}
    for _, _, robot_type in specs:
        camera_counts[robot_type] = camera_counts.get(robot_type, 0) + 1
    assert len(specs) == 67
    assert camera_counts == {
        "g1_ttt_pretrain_rs_view": 36,
        "g1_ttt_pretrain_egocentric_stereo": 24,
        "g1_ttt_pretrain_head_stereo": 7,
    }
    assert len(collect_lerobot_prompts(collection)) == 239
