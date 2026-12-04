"""Validated offline prompt-embedding caches for Cosmos 2.5."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Sequence

import torch


CACHE_FORMAT_VERSION = 2
SYSTEM_PROMPT = (
    "You are a helpful assistant who will provide prompts to an image generator."
)
SYSTEM_PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def collect_lerobot_prompts(collection_dir: str | Path) -> list[str]:
    """Read exact prompt strings from every leaf ``meta/tasks.jsonl`` file."""

    root = Path(collection_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"LeRobot collection not found: {root}")

    prompts: set[str] = set()
    task_files = sorted(root.rglob("meta/tasks.jsonl"))
    if not task_files:
        raise ValueError(f"No meta/tasks.jsonl files found below {root}")
    for task_file in task_files:
        with task_file.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {task_file}:{line_number}: {exc}"
                    ) from exc
                prompt = record.get("task")
                if not isinstance(prompt, str):
                    raise ValueError(
                        f"Missing string task in {task_file}:{line_number}"
                    )
                prompts.add(prompt)
    return sorted(prompts)


def _same_model_id(cached: str, expected: str) -> bool:
    cached_path = Path(cached).expanduser()
    expected_path = Path(expected).expanduser()
    if cached_path.exists() and expected_path.exists():
        return cached_path.resolve() == expected_path.resolve()
    return cached == expected


class ShardedPromptEmbeddingCache:
    """A manifest-validated, lazy CPU LRU over per-prompt tensor shards."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        model_id_or_path: str,
        revision: str,
        max_sequence_length: int,
        required_prompts: Iterable[str] | None = None,
        lru_size: int = 4,
        gpu_cache_max_entries: int = 16,
    ) -> None:
        if int(lru_size) <= 0:
            raise ValueError("prompt cache LRU size must be positive")
        if int(gpu_cache_max_entries) < 0:
            raise ValueError("prompt cache GPU max entries must be non-negative")
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Prompt cache manifest not found: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid prompt cache manifest: {exc}") from exc
        if not isinstance(manifest, dict):
            raise TypeError("Prompt cache manifest must be a JSON object")

        required_fields = {
            "format_version",
            "model_id_or_path",
            "revision",
            "max_sequence_length",
            "dtype",
            "system_prompt_sha256",
            "prompt_count",
            "prompts",
        }
        missing = sorted(required_fields.difference(manifest))
        if missing:
            raise KeyError(f"Prompt cache manifest is missing fields: {missing}")
        if int(manifest["format_version"]) != CACHE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported sharded prompt cache format {manifest['format_version']!r}; "
                f"expected {CACHE_FORMAT_VERSION}"
            )
        if str(manifest["dtype"]) != str(torch.bfloat16):
            raise TypeError("Sharded prompt cache must use torch.bfloat16")
        if str(manifest["system_prompt_sha256"]) != SYSTEM_PROMPT_SHA256:
            raise ValueError("Prompt cache was encoded with a different system prompt")
        if int(manifest["max_sequence_length"]) != int(max_sequence_length):
            raise ValueError(
                "Prompt cache sequence length mismatch: "
                f"cache={manifest['max_sequence_length']}, model={max_sequence_length}"
            )
        if str(manifest["revision"]) != str(revision):
            raise ValueError(
                "Prompt cache revision mismatch: "
                f"cache={manifest['revision']!r}, model={revision!r}"
            )
        if not _same_model_id(str(manifest["model_id_or_path"]), str(model_id_or_path)):
            raise ValueError(
                "Prompt cache model mismatch: "
                f"cache={manifest['model_id_or_path']!r}, model={model_id_or_path!r}"
            )

        entries = manifest["prompts"]
        if not isinstance(entries, dict):
            raise TypeError("Prompt cache manifest prompts must be an object keyed by hash")
        if int(manifest["prompt_count"]) != len(entries):
            raise ValueError(
                "Prompt cache prompt_count mismatch: "
                f"metadata={manifest['prompt_count']}, entries={len(entries)}"
            )
        validated_entries: dict[str, dict] = {}
        prompt_to_hash: dict[str, str] = {}
        for digest, entry in entries.items():
            if not isinstance(entry, dict):
                raise TypeError(f"Prompt entry {digest!r} must be an object")
            for field in ("prompt", "prompt_sha256", "file", "dtype", "shape"):
                if field not in entry:
                    raise KeyError(f"Prompt entry {digest!r} is missing {field!r}")
            prompt = entry["prompt"]
            if not isinstance(prompt, str):
                raise TypeError(f"Prompt entry {digest!r} has a non-string prompt")
            actual_digest = prompt_sha256(prompt)
            if digest != actual_digest or str(entry["prompt_sha256"]) != actual_digest:
                raise ValueError(f"Prompt cache hash mismatch for {prompt!r}")
            if prompt in prompt_to_hash:
                raise ValueError(f"Duplicate prompt in cache manifest: {prompt!r}")
            if str(entry["dtype"]) != str(torch.bfloat16):
                raise TypeError(f"Prompt shard {digest} must use torch.bfloat16")
            shape = tuple(int(value) for value in entry["shape"])
            if len(shape) != 3 or shape[0] != 1 or shape[1] != int(max_sequence_length):
                raise ValueError(f"Invalid prompt shard shape for {prompt!r}: {shape}")
            relative_file = Path(str(entry["file"]))
            if relative_file.is_absolute() or ".." in relative_file.parts:
                raise ValueError(f"Unsafe prompt shard path: {relative_file}")
            shard_path = self.cache_dir / relative_file
            if not shard_path.is_file():
                raise FileNotFoundError(f"Prompt cache shard not found: {shard_path}")
            validated_entries[digest] = dict(entry)
            prompt_to_hash[prompt] = digest

        required = set(required_prompts or ())
        unavailable = sorted(required.difference(prompt_to_hash))
        if unavailable:
            preview = ", ".join(repr(prompt) for prompt in unavailable[:8])
            suffix = "" if len(unavailable) <= 8 else f" (+{len(unavailable) - 8} more)"
            raise ValueError(
                f"Prompt cache is missing {len(unavailable)} dataset prompt(s): {preview}{suffix}"
            )

        self.manifest = manifest
        self.entries = validated_entries
        self.prompt_to_hash = prompt_to_hash
        self.lru_size = int(lru_size)
        self._lru: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.gpu_cache_max_entries = int(gpu_cache_max_entries)
        self._gpu_lru: OrderedDict[tuple[str, torch.device, torch.dtype], torch.Tensor] = OrderedDict()
        self.shard_load_count = 0

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def cached_prompts(self) -> tuple[str, ...]:
        return tuple(self._lru.keys())

    @property
    def gpu_cached_prompts(self) -> tuple[str, ...]:
        return tuple(key[0] for key in self._gpu_lru.keys())

    def set_gpu_cache_max_entries(self, max_entries: int) -> None:
        max_entries = int(max_entries)
        if max_entries < 0:
            raise ValueError("prompt cache GPU max entries must be non-negative")
        self.gpu_cache_max_entries = max_entries
        while len(self._gpu_lru) > self.gpu_cache_max_entries:
            self._gpu_lru.popitem(last=False)

    @staticmethod
    def _normalize_device(device: torch.device | str) -> torch.device:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        return dev

    def _get_pinned_cpu(self, prompt: str) -> torch.Tensor:
        embeds = self.get_cpu(prompt)
        if not embeds.is_pinned():
            try:
                embeds = embeds.pin_memory()
                if prompt in self._lru:
                    self._lru[prompt] = embeds
            except RuntimeError:
                pass
        return embeds

    def get_device(
        self,
        prompt: str,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        dev = self._normalize_device(device)
        if dev.type == "cuda" and self.gpu_cache_max_entries > 0:
            key = (prompt, dev, dtype)
            if key in self._gpu_lru:
                self._gpu_lru.move_to_end(key)
                return self._gpu_lru[key]
            cpu_embeds = self.get_cpu(prompt)
            gpu_embeds = cpu_embeds.to(
                device=dev, dtype=dtype, non_blocking=cpu_embeds.is_pinned()
            ).contiguous()
            self._gpu_lru[key] = gpu_embeds
            while len(self._gpu_lru) > self.gpu_cache_max_entries:
                self._gpu_lru.popitem(last=False)
            return gpu_embeds
        if dev.type == "cuda":
            cpu_embeds = self._get_pinned_cpu(prompt)
            return cpu_embeds.to(
                device=dev, dtype=dtype, non_blocking=cpu_embeds.is_pinned()
            )
        return self.get_cpu(prompt).to(device=dev, dtype=dtype)

    def get_cpu(self, prompt: str) -> torch.Tensor:
        if prompt in self._lru:
            embeds = self._lru.pop(prompt)
            self._lru[prompt] = embeds
            return embeds
        digest = self.prompt_to_hash.get(prompt)
        if digest is None:
            raise KeyError(f"Prompt is not present in the offline cache: {prompt!r}")
        entry = self.entries[digest]
        shard_path = self.cache_dir / str(entry["file"])
        data = torch.load(shard_path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or "prompt_embeds" not in data:
            raise TypeError(f"Invalid prompt cache shard: {shard_path}")
        if str(data.get("prompt")) != prompt:
            raise ValueError(f"Prompt shard content mismatch: {shard_path}")
        if str(data.get("prompt_sha256")) != digest:
            raise ValueError(f"Prompt shard hash mismatch: {shard_path}")
        if int(data.get("format_version", -1)) != CACHE_FORMAT_VERSION:
            raise ValueError(f"Prompt shard format mismatch: {shard_path}")
        if int(data.get("max_sequence_length", -1)) != int(
            self.manifest["max_sequence_length"]
        ):
            raise ValueError(f"Prompt shard sequence length mismatch: {shard_path}")
        if str(data.get("dtype")) != str(torch.bfloat16):
            raise ValueError(f"Prompt shard dtype metadata mismatch: {shard_path}")
        if str(data.get("system_prompt_sha256")) != SYSTEM_PROMPT_SHA256:
            raise ValueError(f"Prompt shard system prompt mismatch: {shard_path}")
        if str(data.get("revision")) != str(self.manifest["revision"]):
            raise ValueError(f"Prompt shard revision mismatch: {shard_path}")
        if not _same_model_id(
            str(data.get("model_id_or_path")),
            str(self.manifest["model_id_or_path"]),
        ):
            raise ValueError(f"Prompt shard model mismatch: {shard_path}")
        embeds = data["prompt_embeds"]
        if not isinstance(embeds, torch.Tensor):
            raise TypeError(f"prompt_embeds is not a tensor in {shard_path}")
        if embeds.dtype != torch.bfloat16:
            raise TypeError(f"Prompt shard must use torch.bfloat16: {shard_path}")
        expected_shape = tuple(int(value) for value in entry["shape"])
        if tuple(embeds.shape) != expected_shape:
            raise ValueError(
                f"Prompt shard shape mismatch for {prompt!r}: "
                f"metadata={expected_shape}, tensor={tuple(embeds.shape)}"
            )
        if not bool(torch.isfinite(embeds).all().item()):
            raise ValueError(f"Prompt shard contains non-finite values: {shard_path}")
        embeds = embeds.detach().contiguous()
        self._lru[prompt] = embeds
        self.shard_load_count += 1
        while len(self._lru) > self.lru_size:
            self._lru.popitem(last=False)
        return embeds

    def get_batch(
        self,
        prompts: Sequence[str],
        *,
        device: torch.device,
        dtype: torch.dtype | None = None,
        num_videos_per_prompt: int = 1,
    ) -> torch.Tensor:
        if not prompts:
            raise ValueError("Prompt batch must contain at least one item")
        if int(num_videos_per_prompt) <= 0:
            raise ValueError("num_videos_per_prompt must be positive")
        prompts = [str(prompt) for prompt in prompts]
        target_dtype = dtype or torch.bfloat16
        dev = self._normalize_device(device)

        if len(set(prompts)) == 1:
            embeds = self.get_device(prompts[0], device=dev, dtype=target_dtype)
            batch = embeds.expand(len(prompts), -1, -1)
        else:
            unique_prompts = list(dict.fromkeys(prompts))
            if dev.type == "cuda" and self.gpu_cache_max_entries >= len(unique_prompts):
                unique_device = torch.cat(
                    [
                        self.get_device(prompt, device=dev, dtype=target_dtype)
                        for prompt in unique_prompts
                    ],
                    dim=0,
                )
            elif dev.type == "cuda":
                unique_cpu = torch.cat(
                    [self._get_pinned_cpu(prompt) for prompt in unique_prompts], dim=0
                )
                try:
                    unique_cpu = unique_cpu.pin_memory()
                except RuntimeError:
                    pass
                unique_device = unique_cpu.to(
                    device=dev, dtype=target_dtype, non_blocking=unique_cpu.is_pinned()
                )
            else:
                unique_cpu = torch.cat(
                    [self.get_cpu(prompt) for prompt in unique_prompts], dim=0
                )
                unique_device = unique_cpu.to(device=dev, dtype=target_dtype)
            unique_indices = {prompt: index for index, prompt in enumerate(unique_prompts)}
            selection = torch.tensor(
                [unique_indices[prompt] for prompt in prompts],
                device=dev,
                dtype=torch.long,
            )
            batch = unique_device.index_select(0, selection)

        if num_videos_per_prompt != 1:
            batch = batch.repeat_interleave(num_videos_per_prompt, dim=0)
        return batch


def cached_prompt_batch(
    extractor,
    prompt_list: Sequence[str],
    *,
    device: torch.device,
    dtype: torch.dtype | None,
    num_videos_per_prompt: int,
) -> torch.Tensor | None:
    """Resolve either a v2 sharded cache or the legacy v1 buffer."""

    store = getattr(extractor, "_prompt_cache_store", None)
    if store is not None:
        return store.get_batch(
            [str(prompt) for prompt in prompt_list],
            device=device,
            dtype=dtype,
            num_videos_per_prompt=num_videos_per_prompt,
        )

    cached = getattr(extractor, "_cached_prompt_embeds", None)
    if cached is None:
        return None
    metadata = getattr(extractor, "_cached_prompt_metadata", None)
    if not isinstance(metadata, dict) or "prompt" not in metadata:
        raise RuntimeError("Cached prompt embeddings are missing validated metadata")
    expected_prompt = str(metadata["prompt"])
    mismatched = [
        (index, value)
        for index, value in enumerate(prompt_list)
        if str(value) != expected_prompt
    ]
    if mismatched:
        preview = ", ".join(
            f"index={index} value={value!r}" for index, value in mismatched[:4]
        )
        raise ValueError(
            f"Prompt cache is for {expected_prompt!r}, but batch contains: {preview}"
        )
    if cached.ndim != 3 or cached.shape[0] != 1:
        raise ValueError(
            f"Single-prompt cache must have shape [1, L, D], got {tuple(cached.shape)}"
        )
    if not prompt_list:
        raise ValueError("Prompt batch must contain at least one item")
    if num_videos_per_prompt <= 0:
        raise ValueError("num_videos_per_prompt must be positive")
    batch = cached.to(device=device, dtype=dtype or cached.dtype, non_blocking=True)
    batch = batch.expand(len(prompt_list), -1, -1)
    if num_videos_per_prompt != 1:
        batch = batch.repeat_interleave(num_videos_per_prompt, dim=0)
    return batch
