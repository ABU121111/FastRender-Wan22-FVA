"""Frame-level conditions. All RNG is independent of worker order and rank."""
import random

import torch
from torch import nn


def sample_frames(key, epoch, seed, frames=158):
    if epoch not in (0, 1) or frames < 6:
        raise ValueError("Two epochs and at least six valid frames required")
    count = random.Random(f"{seed}:count:{key}").sample(range(1, 7), 2)[epoch]
    n = count - 1
    if not n:
        return (0,)
    rng = random.Random(f"{seed}:positions:{epoch}:{key}")
    if n == 1:
        return (0, frames - 1 if rng.randrange(2) else rng.randrange(1, frames - 1))
    mode = rng.randrange(3)
    if mode == 0:
        ids = sorted(rng.sample(range(1, frames), n))
    elif mode == 1:
        edges = [1 + (frames - 1) * i // n for i in range(n + 1)]
        ids = [rng.randrange(a, b) for a, b in zip(edges, edges[1:])]
    else:
        start = rng.randrange(1, frames - n + 1)
        ids = range(start, start + n)
    return (0, *ids)


def supervision(length, padded, known, device):
    if padded % 4 != 1 or not 0 <= padded - length <= 3:
        raise ValueError("Invalid causal VAE padding")
    known = tuple(known)
    if not known or known[0] != 0 or len(set(known)) != len(known) or not all(0 <= i < length for i in known):
        raise ValueError("Known frames must be unique, valid and include frame zero")
    unknown = [i for i in range(length) if i not in known]
    # Strictly exclude mixed groups. Their unknown RGB frames still receive L1.
    weights = [0.] + [0. if any(i in known for i in range(a, a + 4))
                      else min(4, length - a) / 4 for a in range(1, padded, 4)]
    if not unknown or not any(weights):
        raise ValueError("Empty training supervision")
    return unknown, torch.tensor(weights, device=device, dtype=torch.float32)


def pack_slots(extra, reference, groups):
    # No time-0 input in this path. Its separate latent is clamped by Wan.
    slots = reference.new_zeros((1, 196, groups - 1, *reference.shape[-2:]))
    for t, latent in extra.items():
        if not 1 <= t <= (groups - 1) * 4:
            raise ValueError(f"Invalid reference frame {t}")
        group, slot = divmod(t - 1, 4)
        slots[:, 48 * slot:48 * (slot + 1), group] = latent[:, :, 0]
        slots[:, 192 + slot, group] = 1
    return slots


def reference_projection(device, dtype, width=3072):
    layer = nn.Conv3d(196, width, (1, 2, 2), (1, 2, 2), bias=False, device=device, dtype=dtype)
    nn.init.zeros_(layer.weight)
    return layer


def masked_mse(pred, truth, weights):
    # [B,C,T,H,W]. FP32 reduction avoids a BF16 precision loss in time weights.
    err = (pred - truth).square().mean(dim=(0, 1, 3, 4), dtype=torch.float32)
    return (err * weights).sum() / weights.sum()


def replace_known(frames, references):
    result = list(frames)
    for t, rgb in references.items():
        result[t] = rgb.copy()
    return result
