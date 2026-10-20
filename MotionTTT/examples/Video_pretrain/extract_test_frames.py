"""
Extract test frames from a training video to benchmark video pretrain inference.

Saves:
  - cond_frame.png           : frame 0 of the video (use as --image for inference)
  - gt_future.gif            : ground truth future frames for comparison
  - prompt.txt               : the instruction/task text (if available in meta)
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def extract_frames(video_path: str, num_future_frames: int, stride: int, size: int):
    """Try decord first, fall back to pyav if decord can't parse the codec."""
    idxs_needed = [0] + [i * stride for i in range(1, num_future_frames + 1)]
    try:
        import decord
        decord.bridge.set_bridge("native")
        vr = decord.VideoReader(video_path)
        n = len(vr)
        idxs = [min(i, n - 1) for i in idxs_needed]
        frames = vr.get_batch(idxs).asnumpy()
    except Exception as e:
        print(f"⚠️  decord failed ({type(e).__name__}), falling back to pyav: {e}")
        import av
        container = av.open(video_path)
        stream = container.streams.video[0]
        all_frames = []
        for packet in container.demux(stream):
            for frame in packet.decode():
                all_frames.append(frame.to_ndarray(format="rgb24"))
        container.close()
        n = len(all_frames)
        idxs = [min(i, n - 1) for i in idxs_needed]
        frames = np.stack([all_frames[i] for i in idxs], axis=0)

    # Resize to square `size`.
    out = []
    for f in frames:
        im = Image.fromarray(f).resize((size, size), Image.BICUBIC)
        out.append(np.asarray(im, dtype=np.uint8))
    return np.stack(out, axis=0)


def _save_gif(frames, path, fps=8):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pil = [Image.fromarray(f) for f in frames]
    pil[0].save(path, save_all=True, append_images=pil[1:],
                duration=int(1000 / fps), loop=0, disposal=2)


def _find_instruction(video_path: str) -> str:
    """Best-effort: lerobot-format datasets keep instructions in meta/tasks.jsonl."""
    p = Path(video_path)
    # walk up to dataset root
    for _ in range(6):
        if (p / "meta").is_dir():
            tasks_file = p / "meta" / "tasks.jsonl"
            if tasks_file.exists():
                try:
                    with open(tasks_file) as f:
                        lines = [json.loads(l) for l in f if l.strip()]
                    if lines:
                        return lines[0].get("task", "")
                except Exception:
                    pass
            break
        p = p.parent
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, required=True, help="Path to input .mp4")
    ap.add_argument("--output_dir", type=str, default="playground/infer_test_input")
    ap.add_argument("--num_future_frames", type=int, default=16,
                    help="How many future frames to extract after the cond frame")
    ap.add_argument("--stride", type=int, default=3,
                    help="Frame stride in source video (matches action_video_freq_ratio=3)")
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    frames = extract_frames(args.video, args.num_future_frames, args.stride, args.size)

    os.makedirs(args.output_dir, exist_ok=True)
    cond = frames[0]
    Image.fromarray(cond).save(os.path.join(args.output_dir, "cond_frame.png"))
    _save_gif(frames, os.path.join(args.output_dir, "gt_future.gif"), fps=8)

    prompt = _find_instruction(args.video)
    with open(os.path.join(args.output_dir, "prompt.txt"), "w") as f:
        f.write(prompt or "")

    print(f"✅ Saved:")
    print(f"   cond:     {args.output_dir}/cond_frame.png")
    print(f"   gt gif:   {args.output_dir}/gt_future.gif  ({frames.shape[0]} frames)")
    print(f"   prompt:   {prompt!r}")


if __name__ == "__main__":
    main()
