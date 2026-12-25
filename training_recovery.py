"""Save and restore the training state that belongs to each DiT shard."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch


def validate_training_options(cfg):
    warmup = cfg.get("lr_warmup_steps", 0)
    if type(warmup) is not int or not 0 <= warmup <= cfg["max_steps"]:
        raise ValueError("lr_warmup_steps must be an integer from 0 to max_steps")
    decay = cfg.get("ema_decay", 0.995)
    if not 0 <= decay < 1:
        raise ValueError("ema_decay must be in [0, 1)")


def learning_rate_at_step(cfg, step):
    warmup = cfg.get("lr_warmup_steps", 0)
    return cfg["learning_rate"] * (min(step / warmup, 1.0) if warmup else 1.0)


def config_signature(cfg):
    ignored = {"init_dit", "resume_step", "resume_training", "data_workers", "memory_limit_gib", "allocator_reserve_gib",
               "save_every", "log_every", "output_dir", "validation"}
    settings = {name: value for name, value in cfg.items() if name not in ignored}
    # Keep stage-one checkpoints compatible with configs predating the stage-two coefficient.
    if cfg.get("stage") == "stage1" and "stage2" in cfg.get("curriculum", {}):
        stage2 = cfg["curriculum"]["stage2"].copy()
        stage2.pop("latent_weight", None)
        settings["curriculum"] = {**cfg["curriculum"], "stage2": stage2}
    encoded = json.dumps(settings, sort_keys=True)
    return hashlib.sha256(encoded.encode()).hexdigest()


def matches_training_config(signature, cfg):
    if signature == config_signature(cfg):
        return True
    if "fva" not in cfg:
        return False
    # Earlier FVA checkpoints used smaller VAE chunks and DISTS microbatches.
    # Compare the old execution settings without changing the active configuration.
    previous = dict(
        cfg, vae_encoder_chunk_size=1, decoder_chunk_size=1, decoder_gpu_cache_tail=0,
        decoder_max_gpu_cache_tail=0, decoder_retain_lowres_stages=0, decoder_prefetch_cache=False,
        dists=dict(cfg["dists"], microbatch=1),
    )
    return signature == config_signature(previous)


def training_state_path(checkpoint, rank):
    return checkpoint / f"trainer-rank-{rank:03d}.pt"


def training_generators(model):
    return {
        name: generator for name in ("feature_generator", "pixel_generator")
        if (generator := getattr(model, name, None)) is not None
    }


def capture_training_state(optimizer, model, device, cfg, *, step, world_size):
    algorithm, values, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "step": step, "world_size": world_size, "config_signature": config_signature(cfg),
        "optimizer": optimizer.rank_state_dict(),
        **({"fva_weight": cfg["fva_weight"]} if "fva" in cfg and "fva_ratio" in cfg else {}),
        "python_rng": random.getstate(),
        "numpy_rng": (algorithm, torch.from_numpy(values.astype(np.int64)), position, has_gauss, cached_gaussian),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "generators": {name: gen.get_state() for name, gen in training_generators(model).items()},
    }


def load_training_state(checkpoint, optimizer, cfg, *, step, rank, world_size):
    path = training_state_path(checkpoint, rank)
    if not any(checkpoint.glob("trainer-rank-*.pt")):
        return None
    missing = [i for i in range(world_size) if not training_state_path(checkpoint, i).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing trainer state for ranks {missing}: {checkpoint}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    saved_weight = state.get("fva_weight")
    candidate = dict(cfg, fva_weight=saved_weight) if saved_weight is not None else cfg
    matches = matches_training_config(state["config_signature"], candidate)
    if not matches and "fva" in cfg and saved_weight is None and "fva_ratio" in cfg:
        # Previous default was a constant 0.2. Recalibrate after restoring its EMA.
        legacy_fixed = dict(cfg, fva_weight=0.2)
        legacy_fixed.pop("fva_ratio")
        matches = matches_training_config(state["config_signature"], legacy_fixed)
    legacy_path = checkpoint.parent / "fva_weights.json"
    if not matches and "fva" in cfg and saved_weight is None and legacy_path.is_file():
        # Verify the previous release's signature without applying its FVA weight.
        old_weights = json.loads(legacy_path.read_text())["weights"]
        if len(old_weights) == 3:
            legacy = dict(cfg, fva_weight=old_weights[2], fva_ratio=0.1, curriculum=cfg["curriculum"].copy())
            for stage in ("stage1", "stage2"):
                legacy["curriculum"][stage] = dict(cfg["curriculum"][stage], fva_ratio=0.1)
            matches = matches_training_config(state["config_signature"], legacy)
    if (state["step"], state["world_size"]) != (step, world_size) or not matches:
        raise ValueError("Trainer checkpoint requires the original configuration and world size")
    optimizer.load_rank_state_dict(state.pop("optimizer"))
    if saved_weight is not None:
        cfg["fva_weight"] = saved_weight
    return state


def restore_training_rng(state, model, device):
    generators = training_generators(model)
    if generators.keys() != state["generators"].keys():
        raise ValueError("Trainer checkpoint does not match the model's random generators")
    random.setstate(state["python_rng"])
    algorithm, values, position, has_gauss, cached_gaussian = state["numpy_rng"]
    np.random.set_state((algorithm, values.numpy().astype(np.uint32), position, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    for name, generator in generators.items():
        generator.set_state(state["generators"][name])


def configure_resume(cfg):
    out = Path(cfg['output_dir'])
    last = out / 'last'
    target = last.resolve() if last.is_symlink() else None
    if target is not None and (target.parent != out.resolve() or not target.name.startswith('step-')):
        raise ValueError('Latest checkpoint must stay inside this stage output')
    # A checkpoint directory can be published just before the last-link update is interrupted.
    completed = [
        path.parent.resolve() for path in out.glob('step-*/.metadata')
        if path.parent.name[5:].isdigit() and not path.parent.is_symlink()
        and (path.parent / 'trainer-rank-000.pt').is_file()
    ]
    if target is not None and target.name[5:].isdigit() and (target / '.metadata').is_file():
        completed.append(target)
    if not completed:
        if target is not None or list(out.glob('step-*/.metadata')):
            raise RuntimeError('Checkpoint exists without a valid last link; inspect before recovery')
        cfg['resume_step'] = 0
        cfg['resume_training'] = True
        return cfg
    target = max(completed, key=lambda path: int(path.name[5:]))
    step = int(target.name[5:])
    if not 0 < step <= cfg['max_steps']:
        raise ValueError('Invalid checkpoint step')
    cfg.update(init_dit=str(target), resume_step=step, resume_training=True)
    return cfg
