"""Valid-element means with data-parallel count normalization."""
import torch
import torch.distributed as dist


def valid_element_mean(numerator, count):
    count = torch.as_tensor(count, device=numerator.device, dtype=torch.float32).detach()
    # DDP/DeepSpeed average parameter gradients across ranks. Compensate for
    # that average so every real target has the same weight within a microbatch.
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        count = count.clone()
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
    return numerator * world / count.clamp_min(1)


def complete_latent_mask(frame_mask, temporal_factor, num_latents):
    """Wan's causal first-frame + factor-frame groups, valid only as real prefixes."""
    if frame_mask.ndim != 2:
        raise ValueError("video_frame_mask must have shape (B, T)")
    factor = max(1, int(temporal_factor))
    mask = frame_mask.bool()
    endpoints = torch.arange(num_latents, device=mask.device) * factor
    prefix = mask.long().cumprod(dim=1).bool()
    if mask.shape[1] == 0:
        return torch.zeros((len(mask), num_latents), dtype=torch.bool, device=mask.device)
    return prefix[:, endpoints.clamp_max(mask.shape[1] - 1)] & (endpoints < mask.shape[1])[None]
