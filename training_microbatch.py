"""Bound visual-loss graphs while preserving the optimizer's global batch."""

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


class EpochPaddedSampler(Sampler):
    """Visit each clip once and append zero-weight indices to the final global batch."""

    def __init__(self, sample_count, global_batch_size, seed):
        self.sample_count = sample_count
        self.padding_count = -sample_count % global_batch_size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.sample_count + self.padding_count

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.sample_count, generator=generator).tolist()
        yield from order
        for index in range(self.padding_count):
            yield self.sample_count + order[index % self.sample_count]


def configure_global_batch(cfg, ranks):
    batch = cfg["micro_batch_size"]
    accumulation = cfg["gradient_accumulation_steps"]
    if type(batch) is not int or batch < 1:
        raise ValueError("Per-GPU batch must be a positive integer")
    if accumulation is None:
        accumulation, remainder = divmod(cfg["global_batch_size"], ranks * batch)
        if remainder:
            raise ValueError("Global batch must be divisible by the number of ranks times the per-GPU batch")
        cfg["gradient_accumulation_steps"] = accumulation
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("Gradient accumulation must be a positive integer")
    global_batch = cfg.setdefault("global_batch_size", ranks * batch * accumulation)
    if global_batch != ranks * batch * accumulation:
        raise ValueError("Per-GPU batch and accumulation must match the global batch")
    return batch, accumulation, global_batch


def backward_training_batch(model, pairs, accelerator, *, loss_micro_batch_size, padding_scale=1.0):
    if type(loss_micro_batch_size) is not int or loss_micro_batch_size < 1:
        raise ValueError("loss_micro_batch_size must be a positive integer")
    if not pairs:
        raise ValueError("Cannot optimize an empty batch")
    records = []
    component_sums = {}
    for start in range(0, len(pairs), loss_micro_batch_size):
        part = pairs[start:start + loss_micro_batch_size]
        fraction = padding_scale * len(part) / len(pairs)
        real = ([not row.get("_training_padding", False) for row in part]
                if padding_scale != 1.0 else [True] * len(part))
        loss = model(part) if all(real) else model(part, sample_mask=real)
        invalid = (~torch.isfinite(loss.detach())).to(torch.int32)
        if dist.is_initialized():
            # Reject invalid loss symmetrically before entering FSDP backward.
            dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
        if invalid.item():
            raise RuntimeError("Non-finite training loss before backward")
        accelerator.backward(loss * fraction)
        records.extend(record for keep, record in zip(real, model.per_sample_metrics, strict=True) if keep)
        for key, value in model.loss_components.items():
            component_sums[key] = component_sums.get(key, 0) + value.detach() * fraction
        del loss
    return records, component_sums
