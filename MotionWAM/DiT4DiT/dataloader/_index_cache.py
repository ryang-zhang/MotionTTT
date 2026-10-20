"""
Tiny helper for caching per-dataset episode index lists.

Each video-only dataset builds a list of `(mp4_path, length, instruction, ...)`
tuples at __init__ by scanning `episodes.jsonl` / `data/chunk-*/`. That scan
touches ~O(episodes) files on NAS and dominates wall-clock startup (we've
measured 228s for 630k episodes across the stage-1 mixture).

The payload is pure metadata (paths + ints + short strings), a few hundred
bytes per episode, so caching the whole list to pickle is cheap. Invalidation
is keyed on:

  1. `mtime` of the source manifest file(s) (e.g. `episodes.jsonl`)
  2. A small `params` dict that captures derived filtering thresholds
     (min_episode_len, video_subdir, etc.) -- if any of those change, the old
     cache is no longer valid.

Nothing video-related is cached; this is strictly index metadata.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any, Iterable, Tuple

logger = logging.getLogger(__name__)

# Bump this whenever the on-disk pickle schema changes.
CACHE_SCHEMA_VERSION = 1

_DEFAULT_CACHE_NAME = ".dit4dit_video_only_cache.pkl"


def _mtimes(paths: Iterable[str | os.PathLike]) -> Tuple[float, ...]:
    out = []
    for p in paths:
        try:
            out.append(float(os.path.getmtime(str(p))))
        except FileNotFoundError:
            out.append(0.0)
    return tuple(out)


def default_cache_path(root: str | os.PathLike, name: str = _DEFAULT_CACHE_NAME) -> Path:
    """Return the default pickle location inside a dataset root."""
    return Path(root) / name


def load_index_cache(
    cache_path: str | os.PathLike,
    *,
    manifest_files: Iterable[str | os.PathLike],
    params: dict[str, Any],
    rebuild: bool = False,
) -> Any | None:
    """Load a cached index if it's still valid, otherwise return None.

    Validity checks (in order):
      - `rebuild=True`      -> skip (force rebuild)
      - file exists
      - pickle schema matches CACHE_SCHEMA_VERSION
      - mtimes of `manifest_files` match the cached snapshot
      - `params` match the cached params verbatim
    """
    cache_path = Path(cache_path)
    if rebuild:
        return None
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, "rb") as f:
            blob = pickle.load(f)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Index cache %s unreadable (%s); rebuilding.", cache_path, exc)
        return None

    if not isinstance(blob, dict) or blob.get("schema") != CACHE_SCHEMA_VERSION:
        return None
    if blob.get("params") != params:
        return None
    if blob.get("manifest_mtimes") != _mtimes(manifest_files):
        return None
    return blob.get("episodes")


def save_index_cache(
    cache_path: str | os.PathLike,
    episodes: Any,
    *,
    manifest_files: Iterable[str | os.PathLike],
    params: dict[str, Any],
) -> None:
    """Persist an index list to pickle, recording mtimes + params for validation."""
    cache_path = Path(cache_path)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    blob = {
        "schema": CACHE_SCHEMA_VERSION,
        "params": params,
        "manifest_mtimes": _mtimes(manifest_files),
        "episodes": episodes,
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as f:
            pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, cache_path)
    except OSError as exc:
        logger.warning("Could not write index cache %s: %s", cache_path, exc)
        try:
            tmp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
