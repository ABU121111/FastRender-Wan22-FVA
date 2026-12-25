"""Training-only, token-sampled hidden-state alignment for Wan."""

import torch
from torch import nn
from torch.nn import functional as F


def make_projector(dim, device, dtype):
    opts = dict(device=device, dtype=dtype)
    return nn.Sequential(
        nn.LayerNorm(dim, **opts),
        nn.Linear(dim, 2 * dim, **opts),
        nn.GELU(),
        nn.Linear(2 * dim, dim, **opts),
    )


def future_time(latent):
    # Both branches use the same conditioning. Only the teacher input varies with r.
    return latent.new_full((len(latent),), 660.)


def teacher_input(proxy, truth, anchor, ratio):
    # Only the teacher sees future RGB. Never interpolate or noise the anchor.
    future = torch.lerp(truth[:, :, 1:], proxy[:, :, 1:], ratio)
    return torch.cat((anchor, future), dim=2), future_time(proxy)


def sample_indices(latent, stride):
    # Flattening order matches Wan patchify (T,H,W), with 2x2 latent patches.
    groups, height, width = latent.shape[-3:]
    spatial = (height // 2) * (width // 2)
    if not 1 <= stride <= spatial:
        raise ValueError("FVA stride must allow at least one token per group")
    base = torch.arange(groups - 1, device=latent.device)[:, None] * spatial
    offset = torch.randint(stride, base.shape, device=latent.device)
    positions = torch.arange(spatial // stride, device=latent.device) * stride
    return (spatial + base + offset + positions).flatten()


@torch.no_grad()
def change_statistics(pred, truth, anchor):
    """One score per future token, plus change-weighted RGB error on real pixels.

    Inputs are RGB in [-1,1]. Motion and lighting also change color, so this
    diagnostic is a proxy for unseen content, not a geometric visibility map.
    """
    changes = []
    numerator = truth.new_zeros((), dtype=torch.float32)
    denominator = torch.zeros_like(numerator)
    for start in range(1, truth.shape[2], 4):
        y = truth[:, :, start:start + 4].float()
        delta = (y - anchor.float()).abs().mean(1) * 0.5
        error = (pred[:, :, start:start + 4].float() - y).abs().mean(1)
        numerator += (error * delta).sum()
        denominator += delta.sum()
        changes.append(F.avg_pool2d(delta.mean(1, keepdim=True), 32).flatten())
    return torch.cat(changes), numerator / denominator.clamp_min(1e-8)


def token_weights(indices, changes, valid_groups, boost):
    spatial = changes.numel() // (valid_groups.numel() - 1)
    coverage = changes.index_select(0, indices - spatial)
    return valid_groups.index_select(0, indices // spatial) * (1 + boost * coverage)


def alignment_loss(predictions, targets, weights):
    def center(x):
        x = x.float()
        return x - x.mean(1, keepdim=True)

    losses = []
    for prediction, target in zip(predictions, targets, strict=True):
        cosine = F.cosine_similarity(center(prediction), center(target.detach()), dim=-1)
        error = (1 - cosine).mean(dim=0)
        losses.append((error * weights).sum() / weights.sum())
    return torch.stack(losses).mean()
