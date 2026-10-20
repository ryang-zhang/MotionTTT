"""
Base framework abstraction providing:
- Pretrained loading (config + normalization stats + weights)
- Action space utilities (dimension, stats, (un)normalization)
- Trainable module discovery helper
Note: No device placement or optimizer concerns handled here (delegated to trainer).
"""

import torch.nn as nn
from typing import List

from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from typing import List

from pathlib import Path
from typing import Dict, List
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
import numpy as np
from DiT4DiT.model.tools import auto_get_trainable_modules

from DiT4DiT.model.framework.share_tools import read_mode_config
from DiT4DiT.training.trainer_utils import initialize_overwatch
from DiT4DiT.model.framework.share_tools import dict_to_namespace
from DiT4DiT.model.framework.__init__ import build_framework

logger = initialize_overwatch(__name__)



class baseframework(PreTrainedModel):
    """
    Lightweight base class for higher-level VLA model assemblies.
    Subclasses are expected to:
      - Accept a structured config
      - Register components in __init__
      - Use provided helpers for action normalization handling
    """

    def __init__(
        self,
        hf_config = PretrainedConfig()
    ) -> None:
        """
        Initialize base nn.Module. Subclasses add components.
        """
        
        super().__init__(hf_config)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_checkpoint: str,
        **kwargs,
    ) -> None:
        """
        Restore a model instance from a saved checkpoint.

        Workflow:
            1. Resolve checkpoint path
            2. Load config + dataset normalization statistics
            3. Build model with loaded config
            4. Load state_dict strictly (reports missing/unexpected keys)
            5. Attach normalization stats for later un-normalization

        Args:
            pretrained_checkpoint: Path to .pt file inside run/checkpoints directory.
            **kwargs: Extra constructor overrides passed to subclass.

        Returns:
            baseframework: Instantiated model (left on CPU; caller decides device).

        Raises:
            RuntimeError: If state_dict key mismatch occurs under strict=True.
            FileNotFoundError: If underlying files are missing (surfaced earlier).
        """
        pretrained_checkpoint = Path(pretrained_checkpoint)
        model_config, norm_stats = read_mode_config(pretrained_checkpoint)  # read config and norm_stats

        config = dict_to_namespace(model_config)
        model_config = config
        model_config.trainer.pretrained_checkpoint = None
        FrameworkModel = build_framework(cfg=model_config)
        # set for action un-norm
        FrameworkModel.norm_stats = norm_stats
        # Load from Checkpoint (Custom --> should load both *projector* and *llm* weights)
        model_state_dict = torch.load(pretrained_checkpoint, map_location="cpu")
        # logger.info(f"Loading model weights from `{pretrained_checkpoint}`")
        model_keys = set(FrameworkModel.state_dict().keys())
        checkpoint_keys = set(model_state_dict.keys())
        try:
            FrameworkModel.load_state_dict(model_state_dict, strict=True)
        except RuntimeError as e:
            # must keep all keys matched
            common_keys = model_keys.intersection(checkpoint_keys)
            missing_keys = model_keys - common_keys
            unexpected_keys = checkpoint_keys - common_keys
            if missing_keys:
                logger.warning(f"Missing keys in state_dict: {missing_keys}")
            if unexpected_keys:
                logger.warning(f"Unexpected keys in state_dict: {unexpected_keys}")

            raise e

        # **ensure model is on GPU**
        FrameworkModel = FrameworkModel
        return FrameworkModel

    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        """
        Infer or validate the dataset stats key used for un-normalization.

        Args:
            norm_stats: Dict[str, dict] mapping dataset key -> stats block.
            unnorm_key: Optional explicit dataset key.

        Returns:
            str: Resolved key.

        Raises:
            AssertionError: If multiple datasets present and key not provided,
                            or provided key not found.
        """
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                f"Your model was trained on more than one dataset, "
                f"please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            f"The `unnorm_key` you chose is not in the set of available dataset statistics, "
            f"please choose from: {norm_stats.keys()}"
        )
        return unnorm_key

    @classmethod
    def get_action_stats(self, unnorm_key=None):
        """
        Retrieve raw action normalization statistics.

        Args:
            unnorm_key: Optional dataset stats key.

        Returns:
            dict: Stats structure (e.g. q01, q99, mask).
        """
        unnorm_key = self._check_unnorm_key(self.norm_stats, unnorm_key)
        return self.norm_stats[unnorm_key]["action"]

    @property
    def trainable_module_keys(self, max_depth=1) -> List[str]:
        """
        Enumerate trainable submodule names up to a depth.

        Args:
            max_depth: Descent depth when traversing module tree.

        Returns:
            List[str]: Module path names considered trainable.
        """
        keys = auto_get_trainable_modules(self, max_depth=max_depth)  # auto check which modules are trainable
        return keys

    @staticmethod
    def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Map normalized actions (≈[-1, 1]) back to original value range.

        Steps:
            - Clamp values to [-1, 1]
            - Threshold channel index 6 to {0,1} (binary semantic)
            - Apply linear scaling for masked dimensions using:
                original = 0.5 * (norm + 1) * (q99 - q01) + q01

        Args:
            normalized_actions: Array shape [T, D] (or chunk length × action_dim).
            action_norm_stats: Dict containing:
                q01 (array-like): Lower percentile (per-dimension).
                q99 (array-like): Upper percentile (per-dimension).
                mask (optional bool array): True => apply de-normalization; False => keep original normalized value.

        Returns:
            np.ndarray: Unnormalized actions (same shape as input).
        """
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
        normalized_actions = np.clip(normalized_actions, -1, 1)
        normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1)
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )

        return actions

    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        """
        Duplicate helper (retained for backward compatibility).
        See primary _check_unnorm_key above.
        """
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                f"Your model was trained on more than one dataset, "
                f"please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            f"The `unnorm_key` you chose is not in the set of available dataset statistics, "
            f"please choose from: {norm_stats.keys()}"
        )
        return unnorm_key

    @classmethod
    def get_action_stats(self, unnorm_key=None, norm_stats=None):
        """
        Duplicate stats accessor (retained for backward compatibility).
        # in future, it will own to policy interface and pack as
        """
        if norm_stats ==None:
            norm_stats = self.norm_stats
        unnorm_key = self._check_unnorm_key(norm_stats, unnorm_key)
        return norm_stats[unnorm_key]["action"]

    def load_cached_prompt_embeds(
        self,
        path: str,
        *,
        expected_prompt: str | None = None,
        required_prompts: list[str] | None = None,
        prompt_cache_lru_size: int = 4,
        model_path_aliases: dict[str, str] | None = None,
    ) -> None:
        """Load a v1 single-prompt file or v2 sharded prompt cache.

        V2 stores remain CPU-side and load prompt shards lazily. V1 keeps its
        legacy non-persistent model buffer for deployment compatibility.
        """
        import hashlib
        from pathlib import Path

        import torch

        cache_path = Path(path).expanduser().resolve()
        extractor = self.backbone_interface.extractor
        if cache_path.is_dir():
            from DiT4DiT.model.modules.vlm.prompt_cache import (
                ShardedPromptEmbeddingCache,
            )

            store = ShardedPromptEmbeddingCache(
                cache_path,
                model_id_or_path=str(extractor.model_id_or_path),
                revision=str(extractor.revision),
                max_sequence_length=int(extractor.max_sequence_length),
                required_prompts=required_prompts,
                lru_size=prompt_cache_lru_size,
                model_path_aliases=model_path_aliases,
            )
            if hasattr(extractor, "_cached_prompt_embeds"):
                delattr(extractor, "_cached_prompt_embeds")
            if hasattr(extractor, "_cached_prompt_metadata"):
                delattr(extractor, "_cached_prompt_metadata")
            extractor._prompt_cache_store = store
            logger.info(
                "[load_cached_prompt_embeds] loaded sharded manifest with "
                "%s prompts from %s (CPU LRU=%s)",
                len(store),
                cache_path,
                prompt_cache_lru_size,
            )
            return

        if not cache_path.is_file():
            raise FileNotFoundError(f"Prompt embedding cache not found: {cache_path}")

        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            raise TypeError(
                f"Prompt embedding cache must be a dict, got {type(data).__name__}"
            )

        required = {
            "format_version",
            "prompt",
            "prompt_sha256",
            "max_sequence_length",
            "model_id_or_path",
            "revision",
            "dtype",
            "shape",
            "prompt_embeds",
        }
        missing = sorted(required.difference(data))
        if missing:
            raise KeyError(f"Prompt embedding cache is missing fields: {missing}")
        if int(data["format_version"]) != 1:
            raise ValueError(
                "Unsupported prompt embedding cache format: "
                f"{data['format_version']!r}; expected 1"
            )

        prompt = str(data["prompt"])
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if str(data["prompt_sha256"]) != prompt_sha256:
            raise ValueError("Prompt embedding cache prompt hash does not match its prompt")
        if expected_prompt is not None and prompt != str(expected_prompt):
            raise ValueError(
                f"Prompt embedding cache contains {prompt!r}, "
                f"but training expects {str(expected_prompt)!r}"
            )

        cached_sequence_length = int(data["max_sequence_length"])
        extractor_sequence_length = int(extractor.max_sequence_length)
        if cached_sequence_length != extractor_sequence_length:
            raise ValueError(
                "Prompt embedding cache sequence length mismatch: "
                f"cache={cached_sequence_length}, model={extractor_sequence_length}"
            )

        cached_revision = str(data["revision"])
        extractor_revision = str(extractor.revision)
        if cached_revision != extractor_revision:
            raise ValueError(
                "Prompt embedding cache revision mismatch: "
                f"cache={cached_revision!r}, model={extractor_revision!r}"
            )

        cached_model = str(data["model_id_or_path"])
        extractor_model = str(extractor.model_id_or_path)
        cached_model_path = Path(cached_model).expanduser()
        extractor_model_path = Path(extractor_model).expanduser()
        if cached_model_path.exists() and extractor_model_path.exists():
            same_model = cached_model_path.resolve() == extractor_model_path.resolve()
        else:
            same_model = cached_model == extractor_model
        if not same_model:
            raise ValueError(
                "Prompt embedding cache model mismatch: "
                f"cache={cached_model!r}, model={extractor_model!r}"
            )

        embeds = data["prompt_embeds"]
        if not isinstance(embeds, torch.Tensor):
            raise TypeError("prompt_embeds must be a torch.Tensor")
        if embeds.ndim != 3 or embeds.shape[0] != 1:
            raise ValueError(
                "Single-prompt cache must have shape [1, L, D], "
                f"got {tuple(embeds.shape)}"
            )
        if embeds.dtype != torch.bfloat16:
            raise TypeError(
                f"Prompt embedding cache must use torch.bfloat16, got {embeds.dtype}"
            )
        declared_shape = tuple(int(v) for v in data["shape"])
        if declared_shape != tuple(embeds.shape):
            raise ValueError(
                "Prompt embedding cache shape metadata mismatch: "
                f"metadata={declared_shape}, tensor={tuple(embeds.shape)}"
            )
        if str(data["dtype"]) != str(embeds.dtype):
            raise ValueError(
                "Prompt embedding cache dtype metadata mismatch: "
                f"metadata={data['dtype']!r}, tensor={str(embeds.dtype)!r}"
            )
        if not bool(torch.isfinite(embeds).all().item()):
            raise ValueError("Prompt embedding cache contains non-finite values")

        embeds = embeds.detach().contiguous()
        if "_cached_prompt_embeds" in extractor._buffers:
            extractor._buffers["_cached_prompt_embeds"] = embeds
        else:
            if hasattr(extractor, "_cached_prompt_embeds"):
                delattr(extractor, "_cached_prompt_embeds")
            extractor.register_buffer(
                "_cached_prompt_embeds",
                embeds,
                persistent=False,
            )
        extractor._cached_prompt_metadata = {
            key: value for key, value in data.items() if key != "prompt_embeds"
        }
        if hasattr(extractor, "_prompt_cache_store"):
            delattr(extractor, "_prompt_cache_store")
        logger.info(
            f"[load_cached_prompt_embeds] loaded prompt={prompt!r} "
            f"shape={tuple(embeds.shape)} dtype={embeds.dtype} from {cache_path}"
        )

    def offload_text_encoder(self) -> None:
        """Remove the cached text encoder before Accelerator/DeepSpeed setup."""
        import gc

        import torch

        extractor = self.backbone_interface.extractor
        has_v1_cache = getattr(extractor, "_cached_prompt_embeds", None) is not None
        has_v2_cache = getattr(extractor, "_prompt_cache_store", None) is not None
        if not has_v1_cache and not has_v2_cache:
            raise RuntimeError(
                "offload_text_encoder() called before load_cached_prompt_embeds(). "
                "Load the cache first or encode_prompt will fail."
            )

        removed_parameters = 0
        text_encoder = getattr(extractor, "text_encoder", None)
        if text_encoder is not None:
            removed_parameters = sum(parameter.numel() for parameter in text_encoder.parameters())

        for attr in ("text_encoder", "tokenizer"):
            if hasattr(extractor, attr):
                delattr(extractor, attr)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info(
            "[offload_text_encoder] removed text_encoder/tokenizer "
            "(parameters=%s); cached prompt embeddings remain active",
            f"{removed_parameters:,}",
        )
