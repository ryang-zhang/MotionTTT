# Copyright 2025 DiT4DiT team. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Teli Ma/ HKUST GZ] in [2025].

"""
Multi-view Cosmos 2.5 interface for DiT4DiT.

Extends the standard Cosmos25 interface to support multiple camera views
(e.g. cam_high + cam_left_wrist + cam_right_wrist) by packing them into
the temporal dimension of the video tensor:  (B, N_views, C, H, W).

The underlying Cosmos25FeatureExtractor already handles T > 1, so no
changes to the extractor itself are needed.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

from .Cosmos25 import (
    BackboneOutput,
    Cosmos25FeatureExtractor,
    _Cosmos25_Interface,
)


class _Cosmos25_MultiView_Interface(_Cosmos25_Interface):
    """
    Multi-view variant of _Cosmos25_Interface.

    The only difference is in ``build_cosmos_inputs``: instead of taking
    the first view and discarding the rest, **all** views are stacked
    along the temporal axis so the extractor sees (B, N_views, C, H, W).
    """

    # __init__, device property, _to_chw_float01, _hidden_to_bsd
    # are all inherited from _Cosmos25_Interface unchanged.

    def build_cosmos_inputs(
        self,
        images: Sequence[Sequence[Any]],
        instructions: Sequence[str],
        future_images: Optional[Sequence[Sequence[Any]]] = None,
        **kwargs,
    ) -> dict:
        """
        Convert multi-view images + instruction into Cosmos inputs.

        Unlike the base class which takes only ``views[0]``, this version
        keeps **all** views and stacks them as temporal frames.

        Args:
            images: ``[B, [view_0, view_1, ...]]`` – each view is a
                PIL/numpy/torch image.
            instructions: ``[B]`` text prompts.
            future_images: Optional future-frame views with the same
                structure as *images*.

        Returns:
            dict with keys ``prompts``, ``videos`` (B, N_views, C, H, W),
            ``height``, ``width``, ``future_videos``.
        """
        if len(images) != len(instructions):
            raise ValueError("images and instructions must have the same batch size")

        frames = []
        for views in images:
            if not isinstance(views, (list, tuple)) or len(views) == 0:
                raise ValueError("Each sample must provide at least 1 view image")
            # Convert every view and stack along a new T dimension
            view_tensors = [self._to_chw_float01(v) for v in views]
            # (N_views, C, H, W)
            frames.append(torch.stack(view_tensors, dim=0))

        # videos: (B, N_views, C, H, W)
        videos = torch.stack(frames, dim=0)
        height, width = int(videos.shape[-2]), int(videos.shape[-1])

        future_videos = None
        if future_images is not None:
            if len(future_images) != len(images):
                raise ValueError("future_images and images must have the same batch size")
            fut_frames = []
            for views in future_images:
                if not isinstance(views, (list, tuple)) or len(views) == 0:
                    raise ValueError("Each sample must provide at least 1 future view image")
                view_tensors = [self._to_chw_float01(v) for v in views]
                fut_frames.append(torch.stack(view_tensors, dim=0))
            future_videos = torch.stack(fut_frames, dim=0)  # (B, N_views, C, H, W)

        return {
            "prompts": list(instructions),
            "videos": videos,
            "height": height,
            "width": width,
            "future_videos": future_videos,
        }
