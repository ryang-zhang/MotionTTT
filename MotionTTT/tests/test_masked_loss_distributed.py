"""Unequal valid counts, including empty ranks, must yield the global mean gradient."""
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from DiT4DiT.model.masked_losses import valid_element_mean


def _worker(rank, store):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
    try:
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.constant_(model.weight, 2)
        wrapped = DistributedDataParallel(model)
        for counts in [(1, 3), (0, 3), (0, 0)]:
            wrapped.zero_grad(set_to_none=True)
            prediction = wrapped(torch.ones(counts[rank], 1))
            loss = valid_element_mean(prediction.square().sum(), prediction.numel())
            loss.backward()
            expected = 4.0 if sum(counts) else 0.0
            torch.testing.assert_close(model.weight.grad, torch.tensor([[expected]]))
            assert torch.isfinite(loss)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
def test_global_valid_mean_with_unequal_and_empty_ranks(tmp_path: Path):
    mp.spawn(_worker, args=(str(tmp_path / "store"),), nprocs=2, join=True)
