"""
Unified video reader with selectable backend.

Three backends are supported:

  * decord     - fastest random access; bundled ffmpeg doesn't support AV1.
  * torchcodec - needs system ffmpeg 4-7 with libdav1d; handles AV1 well.
  * pyav       - bundled with its own ffmpeg (with libdav1d) in the wheel,
                 works out of the box for AV1 on any system (slower random
                 access because it demuxes sequentially).

Use ``open_video(path, backend=...)`` where ``backend`` is one of:

  * ``"decord"``     force decord (fail hard if the file is AV1)
  * ``"torchcodec"`` force torchcodec
  * ``"pyav"``       force pyav
  * ``"auto"``       try decord, fall back to torchcodec, then pyav (default)

All backends expose the same minimal interface::

    reader = open_video(path, backend="auto")
    len(reader)                  # int: total frame count
    reader.fps                   # float
    reader.get_batch(indices)    # np.ndarray (T, H, W, 3) uint8
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------- backends


class _DecordBackend:
    """Lazy wrapper around decord.VideoReader.

    decord keeps an internal per-reader frame pool on the C heap that is not
    returned to the OS even after the reader is destroyed. We call malloc_trim
    after every batch to push those freed pages back.
    """

    def __init__(self, path: str) -> None:
        from decord import VideoReader, cpu
        self._vr = VideoReader(path, ctx=cpu(0))

    def __len__(self) -> int:
        return len(self._vr)

    @property
    def fps(self) -> float:
        return float(self._vr.get_avg_fps())

    def get_batch(self, indices: Sequence[int]) -> np.ndarray:
        arr = self._vr.get_batch(list(indices)).asnumpy()
        _libc_malloc_trim()
        return arr


class _TorchcodecBackend:
    """Lazy wrapper around torchcodec.decoders.VideoDecoder."""

    def __init__(self, path: str) -> None:
        from torchcodec.decoders import VideoDecoder
        self._v = VideoDecoder(path, device="cpu")

    def __len__(self) -> int:
        return int(self._v.metadata.num_frames)

    @property
    def fps(self) -> float:
        fps = self._v.metadata.average_fps
        return float(fps) if fps is not None else 30.0

    def get_batch(self, indices: Sequence[int]) -> np.ndarray:
        frames = self._v.get_frames_at(indices=list(indices)).data
        # (T, C, H, W) uint8 -> (T, H, W, C) numpy
        arr = frames.permute(0, 2, 3, 1).contiguous().numpy()
        _libc_malloc_trim()
        return arr


def _libc_malloc_trim() -> None:
    """Best-effort: ask glibc to return free arena memory back to the OS.

    libdav1d (and libav in general) allocates large working buffers on the C
    heap. When PyAV closes a container those buffers are freed back to glibc,
    but glibc keeps them in per-thread arenas for reuse; RSS never shrinks.
    Calling malloc_trim periodically lets RSS track actual liveness.
    """
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).malloc_trim(0)
    except Exception:
        pass


class _PyAVBackend:
    """PyAV backend that aggressively recycles libav state.

    Background: PyAV/libav (and libdav1d in particular) holds internal buffers
    and a decoder arena on the C heap. Keeping the same ``av.Container`` alive
    across many ``get_batch`` calls and decoding tens of thousands of frames
    sequentially causes a slow, visible leak in RSS that ``gc.collect()`` cannot
    reclaim (the arena is not on Python's heap).

    To avoid the leak we:
      - Probe ``num_frames`` / ``fps`` once, then close the container.
      - On every ``get_batch``, open a fresh container, seek to the earliest
        needed PTS, decode only what is needed, and close the container again.
      - Cap the number of frames any single call will walk forward after a seek
        (``max_seek_walk``) so a pathological caller can't accidentally demux a
        whole 12k-frame file.
    """

    # When we can't land exactly on an index via seek, walk forward at most this
    # many frames per sample. The datasets ask for ~17 frames spanning <60 raw
    # frames, so anything reasonable plus a safety margin works.
    MAX_SEEK_WALK = 512

    # We trim after every get_batch. Under stress testing libdav1d/libav hold
    # ~50-200 MB per decoded file segment in glibc arenas that are freed but
    # not returned to the OS; trimming after every call keeps RSS flat across
    # many iterations.

    def __init__(self, path: str) -> None:
        import av

        self._path = path
        with av.open(path) as container:
            stream = container.streams.video[0]
            fps = stream.average_rate
            self._fps = float(fps) if fps else 30.0
            self._time_base = float(stream.time_base) if stream.time_base else (1.0 / self._fps)
            self._start_pts = int(stream.start_time) if stream.start_time is not None else 0
            self._nb_frames = int(stream.frames) if stream.frames else None
            if self._nb_frames is None:
                n = 0
                for _ in container.decode(video=0):
                    n += 1
                self._nb_frames = n

    def __len__(self) -> int:
        return int(self._nb_frames)

    @property
    def fps(self) -> float:
        return self._fps

    def _frame_to_pts(self, frame_idx: int) -> int:
        # 1/time_base = ticks per second, so pts = frame/fps / time_base
        return self._start_pts + int(round(frame_idx / self._fps / self._time_base))

    def get_batch(self, indices: Sequence[int]) -> np.ndarray:
        import av

        idx_sorted = sorted(set(int(i) for i in indices))
        want = set(idx_sorted)
        min_needed = idx_sorted[0]
        max_needed = idx_sorted[-1]

        out: dict[int, np.ndarray] = {}
        with av.open(self._path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"

            # Seek to the nearest keyframe at or before min_needed.
            seek_pts = self._frame_to_pts(min_needed)
            try:
                container.seek(seek_pts, any_frame=False, backward=True, stream=stream)
            except av.AVError:
                # Seek failed (corrupt index etc.); fall back to demux-from-start.
                pass

            walked = 0
            cur_idx: int | None = None
            for frame in container.decode(video=0):
                # Translate frame pts back to a frame index.
                frame_pts = frame.pts if frame.pts is not None else 0
                est_idx = int(round(
                    (frame_pts - self._start_pts) * self._time_base * self._fps
                ))
                cur_idx = est_idx
                if est_idx in want:
                    out[est_idx] = frame.to_ndarray(format="rgb24")
                    want.discard(est_idx)
                    if not want:
                        break
                if est_idx >= max_needed:
                    break
                walked += 1
                if walked > self.MAX_SEEK_WALK and want:
                    raise RuntimeError(
                        f"PyAV: walked {walked} frames past seek without hitting "
                        f"remaining targets {sorted(want)[:5]}... in {self._path}"
                    )

        try:
            stacked = np.stack([out[i] for i in indices], axis=0)
        except KeyError as exc:
            raise RuntimeError(
                f"PyAV: failed to decode frame {exc.args[0]} from {self._path} "
                f"(last seen idx {cur_idx}, file has {self._nb_frames} frames, "
                f"still wanted {sorted(want)[:5]})"
            ) from None

        _libc_malloc_trim()
        return stacked


# --------------------------------------------------------------------- dispatch


_BACKEND_TABLE = {
    "decord": _DecordBackend,
    "torchcodec": _TorchcodecBackend,
    "pyav": _PyAVBackend,
}

# Order of attempts when backend == "auto". torchcodec is skipped automatically
# if not importable (see _try_backend).
_AUTO_ORDER = ("decord", "torchcodec", "pyav")


def _try_backend(name: str, path: str):
    cls = _BACKEND_TABLE[name]
    return cls(path)


def open_video(path: str, backend: str = "auto"):
    """Open a video with the requested backend.

    Args:
        path: path to mp4 file.
        backend: one of {"auto", "decord", "torchcodec", "pyav"}.

    Returns:
        An object exposing ``__len__``, ``fps``, ``get_batch(indices)``.
    """
    backend = (backend or "auto").lower()
    if backend not in {"auto", "decord", "torchcodec", "pyav"}:
        raise ValueError(
            f"Unknown video backend {backend!r}; expected auto/decord/torchcodec/pyav"
        )

    if backend != "auto":
        return _try_backend(backend, path)

    # Auto: try in priority order, swallowing errors that look like codec mismatches.
    last_err: Exception | None = None
    for name in _AUTO_ORDER:
        try:
            return _try_backend(name, path)
        except ImportError as exc:
            # Backend not installed -- try the next one.
            last_err = exc
            continue
        except Exception as exc:  # noqa: BLE001
            # Likely codec mismatch (e.g. decord + AV1); try the next backend.
            last_err = exc
            continue
    raise RuntimeError(
        f"open_video({path!r}): no backend succeeded. Last error: {last_err}"
    )
