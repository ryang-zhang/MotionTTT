"""Video metadata supports exports with only a dataset-level frame rate."""

import json

import pytest

from DiT4DiT.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset
from DiT4DiT.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag


def _dataset(tmp_path, video, fps):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "modality.json").write_text(json.dumps({
        "state": {}, "action": {},
        "video": {"rs_view": {"original_key": "image"}},
    }))
    (meta / "info.json").write_text(json.dumps({
        "fps": fps, "features": {"image": video},
    }))
    (meta / "stats_gr00t.json").write_text("{}")
    dataset = object.__new__(LeRobotSingleDataset)
    dataset._dataset_path = tmp_path
    return dataset


@pytest.mark.parametrize("video,expected_fps", [
    ({"shape": [360, 640, 3], "names": ["height", "width", "channel"],
      "video_info": {}}, 50),
    ({"shape": [360, 640, 3], "names": ["height", "width", "channels"],
      "video_info": {"video.fps": 30}}, 30),
    ({"shape": [360, 640], "names": ["height", "width"],
      "info": {"video.fps": 25, "video.channels": 3}}, 25),
])
def test_video_frame_rate_fallback_preserves_existing_formats(tmp_path, video, expected_fps):
    dataset = _dataset(tmp_path, video, fps=50)
    metadata = dataset._get_metadata(EmbodimentTag.G1_DEX3_WBC).modalities.video["rs_view"]
    assert metadata.fps == expected_fps
    assert metadata.channels == 3
    assert metadata.resolution == (640, 360)


@pytest.mark.parametrize("fps", [None, 0, -1])
def test_missing_or_nonpositive_frame_rate_is_rejected(tmp_path, fps):
    dataset = _dataset(tmp_path, {
        "shape": [360, 640, 3], "names": ["height", "width", "channel"],
        "video_info": {},
    }, fps=fps)
    with pytest.raises(ValueError, match="positive video fps"):
        dataset._get_metadata(EmbodimentTag.G1_DEX3_WBC)
