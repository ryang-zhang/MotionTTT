"""SIMPLE task selection and exact training-interface conversions."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "ckpts_simple_24_v20_full/motionttt_simple_24_v20_joint_full_k4_20261018_113430/checkpoints/steps_3190_pytorch_model.pt"
PATH_ALIASES = {"/home/ruiyangz/motionwam": str(ROOT.parents[1])}
MODES = ("per_decision", "per_denoise")
TASK_NAMES = (
    "BendHandoverTeleop", "BendPickAndPlaceTeleop", "BendPickMP",
    "BendPickTeleop", "CloseDoorTeleop", "HandoverTeleop",
    "LocomotionPickBetweenTablesTeleop", "OpenFaucetTeleop", "OpenOvenTeleop",
    "OpenTrashCanTeleop", "PickAndBendPlaceMP", "PickAndPlaceAndHugContainerTeleop",
    "PushOfficeChairTeleop", "TabletopGraspMP", "TabletopHandoverMP", "XMovePickTeleop",
)
TASKS = tuple(f"G1Wholebody{name}-v0" for name in TASK_NAMES)
# BendPickAndPlace, OpenFaucet, PickAndBendPlace and XMovePick use audited
# cached episode-task prompts matching their basket/faucet/cushion/pick goals.
# Their saved language is legacy metadata; task_preflight still records it.
KNOWN_ERRORS = {}


def relocate(value: str) -> str:
    for old, new in PATH_ALIASES.items():
        if value == old or value.startswith(old + "/"):
            return new + value[len(old):]
    return value


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def stable_seed(*values) -> int:
    return int(hashlib.sha256(json.dumps(values).encode()).hexdigest()[:8], 16)


def encode_numpy(value):
    if isinstance(value, np.ndarray):
        value = np.ascontiguousarray(value)
        return {"__numpy__": base64.b64encode(value.tobytes()).decode(),
                "dtype": np.lib.format.dtype_to_descr(value.dtype), "shape": value.shape}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: encode_numpy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_numpy(v) for v in value]
    return value


def decode_numpy(value):
    if isinstance(value, dict):
        if "__numpy__" in value:
            return np.frombuffer(base64.b64decode(value["__numpy__"]),
                                 dtype=np.lib.format.descr_to_dtype(value["dtype"])).reshape(value["shape"])
        return {k: decode_numpy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_numpy(v) for v in value]
    return value


def preprocess_state(states) -> np.ndarray:
    raw = np.asarray(states, dtype=np.float32)
    if raw.shape != (1, 32) or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite raw SIMPLE state [1,32], got {raw.shape}")
    blocks = [raw[:, 14:21], raw[:, 21:28], raw[:, :7], raw[:, 7:14],
              raw[:, 28:31], raw[:, 31:32]]
    state = np.concatenate([p for b in blocks for p in (np.sin(b), np.cos(b))], axis=-1)
    # Training pads AFTER the per-key sin/cos transform: no cos(0)=1 head entries.
    return np.pad(state, ((0, 0), (0, 4)))


def validate_stats(stats):
    action = stats["g1_dex3_wbc"]["action"]
    for key in ("min", "max", "mask"):
        values = np.asarray(action[key])
        if values.shape != (36,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid training action stats: {key}")
    if np.any(np.asarray(action["min"]) > np.asarray(action["max"])):
        raise ValueError("Training action min exceeds max")
    return action


def restore_actions(normalized, stats) -> np.ndarray:
    values = np.asarray(normalized, dtype=np.float32)
    if values.shape != (50, 38) or not np.isfinite(values).all():
        raise ValueError(f"Expected finite normalized action [50,38], got {values.shape}")
    if np.any(values[:, 36:] != 0):
        raise ValueError("Padded head action channels were not masked during inference")
    values = np.clip(values[:, :36], -1, 1)
    lo, hi, mask = (np.asarray(stats[k]) for k in ("min", "max", "mask"))
    values = np.where(mask, (values + 1) * .5 * (hi - lo) + lo, values).astype(np.float32)
    return np.concatenate([values[:, 14:28], values[:, :14], values[:, 28:]], axis=-1)


def task_preflight(data_dir: Path, task: str, cache_dir: Path, start=0, count=10):
    episodes = [json.loads(line) for line in (data_dir / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    chosen = episodes[start:start + count]
    if len(chosen) != count:
        raise ValueError(f"Requested {count} episodes from {start}; only {len(chosen)} available")
    cached = {e["prompt"] for e in json.loads((cache_dir / "manifest.json").read_text())["prompts"].values()}
    evidence = []
    for episode in chosen:
        prompts = episode["tasks"]
        if not prompts or not isinstance(prompts[0], str):
            raise ValueError("Eval episode must contain string task prompts")
        env = episode["environment_config"]
        env = json.loads(env) if isinstance(env, str) else env
        language = env.get("dr_state_dict", {}).get("language")
        evidence.append({"episode": episode["episode_index"], "policy_prompt": prompts[0],
                         "environment_language": language, "prompt_cached": prompts[0] in cached})
    error = KNOWN_ERRORS.get(task)
    if not error and any(not e["prompt_cached"] for e in evidence):
        error = "PROMPT_CACHE_MISS"
    return {"task": task, "status": "ERROR" if error else "READY", "error": error,
            "prompt_source": "episode_task", "evidence": evidence}
