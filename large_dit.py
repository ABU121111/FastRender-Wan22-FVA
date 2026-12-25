"""Wan DiT sharding, checkpoints and the per-device CUDA memory budget."""

import os
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from train_bridge import ProxyBridge
from training_recovery import training_state_path

GIB = 1024 ** 3


class WanDenoiser(nn.Module):
    """Keep DiffSynth's function-style Wan forward inside FSDP root hooks."""

    def __init__(self, dit, model_fn):
        super().__init__()
        self.dit = dit
        self.model_fn = model_fn

    def forward(self, inputs, timestep, context, slots=None, **kwargs):
        return self.model_fn(
            dit=self.dit, latents=inputs, timestep=timestep, context=context,
            **({"slots": slots} if slots is not None else {}),
            fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=False, **kwargs,
        )


class LargeBridge(ProxyBridge):
    def __init__(self, cfg, device, *, mesh=None):
        super().__init__(cfg, device)
        self.loss_components = {}
        dit = self.pipe.dit
        self.pipe.dit = None
        self.denoiser = self.make_denoiser(dit)
        if mesh is not None:
            dit.requires_grad_(True)
            if cfg["stage"] == "stage2" and hasattr(dit, "ref_embed"):
                dit.ref_embed.requires_grad_(False)
            if any(p.dtype != torch.bfloat16 for p in dit.parameters()):
                raise TypeError("Expected BF16 Wan DiT parameters for sharding and backward")
            policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
            shard_options = {"mesh": mesh, "mp_policy": policy, "reshard_after_forward": True}
            tail_blocks = cfg.get("dit_retained_tail_blocks", 0)
            if type(tail_blocks) is not int or not 0 <= tail_blocks <= len(dit.blocks):
                raise ValueError("dit_retained_tail_blocks must be between zero and the number of DiT blocks")
            checkpointed = len(dit.blocks) - tail_blocks
            for index, block in enumerate(dit.blocks):
                if index < checkpointed:
                    block = checkpoint_wrapper(block)
                dit.blocks[index] = fully_shard(block, **shard_options)
            for key, head in getattr(dit, "fva_heads", {}).items():
                dit.fva_heads[key] = fully_shard(checkpoint_wrapper(head), **shard_options)
            fully_shard(self.denoiser, **shard_options)

    def make_denoiser(self, dit):
        return WanDenoiser(dit, self.pipe.model_fn)

    def predict_velocity(self, inputs, timestep, context, checkpoint):
        return self.denoiser(inputs, timestep, context)


def configure_memory_budget(device, limit_gib, *, reserve_gib=0.0):
    total = torch.cuda.get_device_properties(device).total_memory / GIB
    # Resolve on the rank's own CUDA device, including fractional GiB capacities.
    limit_gib = total if limit_gib == "auto" else min(limit_gib, total)
    if not 0 <= reserve_gib < limit_gib <= total:
        raise ValueError(f"Invalid memory budget {limit_gib} GiB with {reserve_gib} GiB reserve for a {total:.2f} GiB GPU")
    torch.cuda.set_per_process_memory_fraction((limit_gib - reserve_gib) / total, device)
    return limit_gib


def check_memory_budget(device, limit_gib):
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    outside_allocator = max(0, total - free - reserved)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    estimated = peak_reserved + outside_allocator
    # Compare each peak with that rank's budget before reducing across unequal GPUs.
    over = estimated - int(limit_gib * GIB)
    measurements = torch.tensor([
        torch.cuda.max_memory_allocated(device), peak_reserved, estimated, over,
        max(0, over) if limit_gib < total / GIB else 0,
    ], device=device, dtype=torch.int64)
    dist.all_reduce(measurements, op=dist.ReduceOp.MAX)
    allocated, max_reserved, estimated_device_used, worst_over, excess = (
        value / GIB for value in measurements.tolist()
    )
    if excess > 0:
        raise torch.OutOfMemoryError(f"Estimated device use exceeded a configured limit by {excess:.2f} GiB")
    return {
        "gpu_peak_allocated_gib": allocated,
        "gpu_peak_reserved_gib": max_reserved,
        "gpu_estimated_peak_device_gib": estimated_device_used,
        "gpu_min_headroom_gib": -worst_over,
    }


def save_dit(model, path, *, optimizer=None, training_state=None):
    path = Path(path)
    rank = dist.get_rank()
    name = [f".{path.name}-{uuid4().hex}.incomplete" if rank == 0 else None]
    dist.broadcast_object_list(name, src=0)
    staging = path.with_name(name[0])
    if rank == 0:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        staging.mkdir()
    dist.barrier()
    dcp.save({"dit": model.denoiser.dit.state_dict()}, checkpoint_id=staging)
    if training_state is not None:
        torch.save(training_state, training_state_path(staging, rank))
    if optimizer is not None and optimizer.ema_decay is not None:
        with optimizer.ema_parameters():
            dcp.save({"dit": model.denoiser.dit.state_dict()}, checkpoint_id=staging / "ema")
    dist.barrier()
    if rank == 0:
        os.rename(staging, path)
    dist.barrier()


def load_dit(model, path):
    path = Path(path)
    if not (path / ".metadata").is_file():
        raise FileNotFoundError(f"DiT checkpoint is incomplete or missing: {path}")
    state = {"dit": model.denoiser.dit.state_dict()}
    dcp.load(state, checkpoint_id=path)
    model.denoiser.dit.load_state_dict(state["dit"], strict=True)
