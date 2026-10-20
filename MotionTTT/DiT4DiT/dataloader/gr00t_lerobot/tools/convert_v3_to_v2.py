"""
Convert a LeRobot v3.0 dataset to v2 layout (compatible with the existing v2 loader
in this repo). One subset (one source dataset directory) at a time.

Usage:
    python -m DiT4DiT.dataloader.gr00t_lerobot.tools.convert_v3_to_v2 \
        --src /data/nas_ray/project/rx/dataset/UnifoLM_WBT_teli/G1_WBT_Inspire_Pick_Up_Drinks \
        --dst /data/nas_ray/project/rx/dataset/UnifoLM_WBT_teli_v2/G1_WBT_Inspire_Pick_Up_Drinks \
        --workers 32

Layout produced:
    {dst}/meta/info.json          (v2.1-style)
    {dst}/meta/episodes.jsonl
    {dst}/meta/tasks.jsonl
    {dst}/meta/modality.json      (G1: state.full=36, state.ee=12, state.hand=12, action.* mirror)
    {dst}/data/chunk-XXX/episode_NNNNNN.parquet
    {dst}/videos/chunk-XXX/{video_key}/episode_NNNNNN.mp4

Notes:
    * Video uses ffmpeg `-c copy` (stream copy) — fast, no re-encode, AV1 preserved.
    * Targeted at G1 with 4 cameras (head_stereo_left/right, wrist_left/right) and
      36-dim robot_q_current/desired + 12-dim ee/hand. Falls back gracefully to a
      "state.full / action.full" minimal modality.json for other shapes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm


# ---------- ffmpeg location -----------------------------------------------------------------
def _resolve_ffmpeg() -> str:
    env = os.environ.get("FFMPEG_BINARY")
    if env and Path(env).exists():
        return env
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError("Cannot find ffmpeg. Set $FFMPEG_BINARY or install imageio-ffmpeg / system ffmpeg.")


FFMPEG = _resolve_ffmpeg()


# ---------- modality.json builder ------------------------------------------------------------
DEFAULT_egoview_key = "observation.images.head_stereo_left"


def build_modality_json(features: dict, egoview_key: str = DEFAULT_egoview_key) -> dict:
    """Build a v2 modality.json from v3 info.features.

    G1 specific: prefer robot_q_current/desired (36-dim) as state.full / action.full,
    and additionally expose ee/hand 12-dim subkeys when present.

    Only the egoview camera (`egoview_key`) is exposed as `video.ego_view`; other
    cameras are dropped to match the existing v2 mixture which uses a single egocentric view.
    """
    state_keys = sorted(k for k in features if k.startswith("observation.state."))
    action_keys = sorted(k for k in features if k.startswith("action."))

    modality = {"state": {}, "action": {}, "video": {}, "annotation": {}}

    def _add_full(group: str, key_pref: str, candidates: list[str]):
        for k in candidates:
            if k in features:
                dim = features[k]["shape"][0]
                modality[group]["full"] = {
                    "start": 0,
                    "end": dim,
                    "original_key": k,
                }
                return k
        return None

    # Prefer 36-dim robot_q_current / robot_q_desired as the "full" key.
    _add_full("state", "state", ["observation.state.robot_q_current"])
    _add_full("action", "action", ["action.robot_q_desired"])

    # NOTE: previously we also exposed ee/hand subkeys (12-dim each) here, but some
    # subsets (e.g. Dex1) have non-uniform hand dims (2 vs 12), which breaks the
    # mixture stats merge. Keep only `full` (36-dim robot_q) for cross-subset uniformity.
    # If neither robot_q_* present, fall back: use first state / action key as "full".
    if "full" not in modality["state"] and state_keys:
        k = state_keys[0]
        modality["state"]["full"] = {"start": 0, "end": features[k]["shape"][0], "original_key": k}
    if "full" not in modality["action"] and action_keys:
        k = action_keys[0]
        modality["action"]["full"] = {"start": 0, "end": features[k]["shape"][0], "original_key": k}

    # Videos: only egoview, exposed as `ego_view` (matches v2 convention).
    if egoview_key in features and features[egoview_key].get("dtype") == "video":
        modality["video"]["ego_view"] = {"original_key": egoview_key}
    else:
        raise RuntimeError(f"Egoview key {egoview_key!r} not found in features")

    modality["annotation"]["human.task_description"] = {"original_key": "task_index"}
    return modality


# ---------- per-episode workers --------------------------------------------------------------
def _split_one_video_segment(args) -> str:
    """Stream-copy one segment from a v3 mp4.

    args = (src_mp4, dst_mp4, from_ts, to_ts)
    """
    src_mp4, dst_mp4, from_ts, to_ts = args
    Path(dst_mp4).parent.mkdir(parents=True, exist_ok=True)
    if Path(dst_mp4).exists():
        return dst_mp4
    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-ss", f"{from_ts:.6f}", "-to", f"{to_ts:.6f}",
        "-i", src_mp4,
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        dst_mp4,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {dst_mp4}: {res.stderr}")
    return dst_mp4


def _split_one_parquet(args) -> str:
    """Extract rows for one episode from a v3 file-NNN.parquet, write episode_NNNNNN.parquet."""
    src_parquet, dst_parquet, episode_index, from_ts = args
    Path(dst_parquet).parent.mkdir(parents=True, exist_ok=True)
    if Path(dst_parquet).exists():
        return dst_parquet
    df = pd.read_parquet(src_parquet)
    ep = df.loc[df["episode_index"] == episode_index].copy()
    # Reset frame_index to per-episode 0..N-1 (v2 convention).
    ep["frame_index"] = list(range(len(ep)))
    # v3 timestamps are global within a file; v2 expects per-episode timestamps starting at 0.
    ep["timestamp"] = ep["timestamp"] - ep["timestamp"].iloc[0]
    ep.to_parquet(dst_parquet, index=False)
    return dst_parquet


# ---------- main conversion ------------------------------------------------------------------
def convert(src: Path, dst: Path, workers: int, dry_run: bool, egoview_key: str = DEFAULT_egoview_key):
    assert (src / "meta" / "info.json").exists(), f"No info.json under {src}"
    with open(src / "meta" / "info.json") as f:
        info_v3 = json.load(f)
    assert info_v3.get("codebase_version", "").startswith("v3"), \
        f"Source is not v3: {info_v3.get('codebase_version')}"

    chunks_size = info_v3["chunks_size"]
    features_full = info_v3["features"]
    all_video_keys = sorted(k for k in features_full if features_full[k].get("dtype") == "video")
    if egoview_key not in all_video_keys:
        raise RuntimeError(f"Egoview {egoview_key} not in source cameras: {all_video_keys}")
    video_keys = [egoview_key]  # only keep egoview
    dropped = [k for k in all_video_keys if k != egoview_key]
    print(f"[info] keeping egoview only: {egoview_key}; dropping: {dropped}")
    # Strip non-egoview cameras from features so the v2 info.json is consistent.
    features = {k: v for k, v in features_full.items() if v.get("dtype") != "video" or k == egoview_key}

    # 1) episode metadata: meta/episodes/*/*.parquet  →  list of episode rows.
    ep_meta_files = sorted((src / "meta" / "episodes").rglob("*.parquet"))
    eps = pd.concat([pd.read_parquet(f) for f in ep_meta_files], ignore_index=True)
    eps = eps.sort_values("episode_index").reset_index(drop=True)
    print(f"[info] {len(eps)} episodes")

    # 2) tasks
    tasks_df = pd.read_parquet(src / "meta" / "tasks.parquet").reset_index()
    if "task" not in tasks_df.columns and "index" in tasks_df.columns:
        tasks_df = tasks_df.rename(columns={"index": "task"})

    dst.mkdir(parents=True, exist_ok=True)
    (dst / "meta").mkdir(exist_ok=True)
    (dst / "data").mkdir(exist_ok=True)
    (dst / "videos").mkdir(exist_ok=True)

    # ---- write meta/tasks.jsonl
    tasks_jsonl = dst / "meta" / "tasks.jsonl"
    with open(tasks_jsonl, "w") as f:
        for _, r in tasks_df.iterrows():
            f.write(json.dumps({"task_index": int(r["task_index"]), "task": str(r["task"])}) + "\n")

    # ---- write meta/episodes.jsonl
    episodes_jsonl = dst / "meta" / "episodes.jsonl"
    with open(episodes_jsonl, "w") as f:
        for _, r in eps.iterrows():
            tasks_field = r["tasks"]
            tasks_indices = []
            for t in (tasks_field if isinstance(tasks_field, (list, tuple)) else [tasks_field]):
                match = tasks_df.index[tasks_df["task"] == t]
                tasks_indices.append(int(tasks_df.loc[match[0], "task_index"]) if len(match) else 0)
            entry = {
                "episode_index": int(r["episode_index"]),
                "tasks": tasks_indices,
                "length": int(r["length"]),
                "dataset_from_index": int(r["dataset_from_index"]),
                "dataset_to_index": int(r["dataset_to_index"]),
            }
            f.write(json.dumps(entry) + "\n")

    # ---- write meta/modality.json
    modality = build_modality_json(features, egoview_key=egoview_key)
    with open(dst / "meta" / "modality.json", "w") as f:
        json.dump(modality, f, indent=2)
    print(f"[info] modality.json: state={list(modality['state'])}, action={list(modality['action'])}, video={list(modality['video'])}")

    # ---- write meta/info.json (v2-shape)
    info_v2 = {
        "codebase_version": "2.1",
        "robot_type": info_v3.get("robot_type", "g1"),
        "total_episodes": int(info_v3.get("total_episodes", len(eps))),
        "total_frames": int(info_v3.get("total_frames", int(eps["length"].sum()))),
        "total_tasks": int(info_v3.get("total_tasks", len(tasks_df))),
        "total_videos": int(len(eps) * len(video_keys)),
        "total_chunks": int((len(eps) + chunks_size - 1) // chunks_size),
        "chunks_size": chunks_size,
        "fps": info_v3.get("fps", 30),
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/ego_view/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    with open(dst / "meta" / "info.json", "w") as f:
        json.dump(info_v2, f, indent=2)

    if dry_run:
        print("[dry-run] meta written; skipping data/video.")
        return

    # ---- 3) split parquet files per episode (parallel)
    print(f"[info] splitting parquets ({workers} workers)...")
    parquet_jobs = []
    for _, r in eps.iterrows():
        ep_idx = int(r["episode_index"])
        ep_chunk = ep_idx // chunks_size
        src_parquet = src / info_v3["data_path"].format(
            chunk_index=int(r["data/chunk_index"]), file_index=int(r["data/file_index"])
        )
        dst_parquet = dst / info_v2["data_path"].format(episode_chunk=ep_chunk, episode_index=ep_idx)
        from_ts = float(r[f"videos/{video_keys[0]}/from_timestamp"])
        parquet_jobs.append((str(src_parquet), str(dst_parquet), ep_idx, from_ts))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in tqdm(ex.map(_split_one_parquet, parquet_jobs, chunksize=4),
                       total=len(parquet_jobs), desc="parquets"):
            pass

    # ---- 4) split egoview video per episode (parallel)
    print(f"[info] splitting egoview videos ({workers} workers, {len(eps)} eps)...")
    video_jobs = []
    vk = egoview_key
    for _, r in eps.iterrows():
        ep_idx = int(r["episode_index"])
        ep_chunk = ep_idx // chunks_size
        src_mp4 = src / info_v3["video_path"].format(
            video_key=vk,
            chunk_index=int(r[f"videos/{vk}/chunk_index"]),
            file_index=int(r[f"videos/{vk}/file_index"]),
        )
        dst_mp4 = dst / info_v2["video_path"].format(
            episode_chunk=ep_chunk, episode_index=ep_idx
        )
        from_ts = float(r[f"videos/{vk}/from_timestamp"])
        to_ts = float(r[f"videos/{vk}/to_timestamp"])
        video_jobs.append((str(src_mp4), str(dst_mp4), from_ts, to_ts))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _ in tqdm(ex.map(_split_one_video_segment, video_jobs, chunksize=8),
                       total=len(video_jobs), desc="videos"):
            pass

    print(f"[done] {dst}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True, help="source v3 dataset dir")
    p.add_argument("--dst", type=Path, required=True, help="output v2 dataset dir")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--dry-run", action="store_true", help="only write meta/* (no parquet/video)")
    p.add_argument("--egoview", type=str, default=DEFAULT_egoview_key,
                   help=f"video feature key to use as egoview (default: {DEFAULT_egoview_key})")
    args = p.parse_args()
    convert(args.src, args.dst, args.workers, args.dry_run, egoview_key=args.egoview)


if __name__ == "__main__":
    main()
