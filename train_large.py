"""Train and render the two-stage FastRender Wan2.2 model with FVA or legacy MaskDISTS."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
from itertools import batched, chain
import json
import math
import os
import shutil
from pathlib import Path
import time
from uuid import uuid4

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, set_seed
from diffsynth.utils.data import save_video
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader

from bf16_adamw import BF16AdamW, clip_sharded_grad_norm_
from gradient_ratios import GradientRatioProbe, sample_due
from large_dit import check_memory_budget, configure_memory_budget, load_dit, save_dit
from mask_bridge import MaskBridge, calibrate, validate_config
from fva_bridge import FVABridge, calibrate_alignment, validate_fva_config
from proxy_types import PROXY_TYPES
from solar_pairs import read_clip, read_ref
from step_metrics import StepLogger, collect_step_metrics
from training_microbatch import EpochPaddedSampler, backward_training_batch, configure_global_batch
from training_recovery import (
    capture_training_state, configure_resume, learning_rate_at_step, load_training_state,
    restore_training_rng, validate_training_options,
)
from train_bridge import collate_pairs, load_config, setup_data, validate_video_shape
from validation import load_validation_cases, render_validation_case, validation_video_record

DEFAULT_CONFIG = "configs/train_fva.json"
LEGACY_CONFIG = "configs/train_maskdists.json"


def load_large_config(path, stage=None):
    cfg = load_config(path, stage)
    if "fva" in cfg:
        # A resolved training_config.json may contain a previous run's coefficient.
        cfg.pop("fva_weight", None)
    if cfg.get("stage") == "stage2":
        cfg["init_dit"] = str(Path(cfg["curriculum"]["stage1"]["output_dir"]) / "last")
    validate_video_shape(cfg)
    (validate_fva_config if "fva" in cfg else validate_config)(cfg)
    validate_training_options(cfg)
    return cfg


@torch.no_grad()
def validate(model, cfg, cases, checkpoint=None, *, weights="live"):
    if not cases:
        return {}
    rank, world_size = dist.get_rank(), dist.get_world_size()
    frames_per_video = cfg["source_frames"]
    names = [f"{case[1].name}.mp4" for case in cases]
    jobs = [(None, names)]
    model.eval()
    local_scores = {}
    try:
        torch.cuda.reset_peak_memory_stats(model.pipe.device)
        if checkpoint is not None:
            step = int(checkpoint.name.split("-")[-1])
            out = checkpoint.parent / "validation" / checkpoint.name
            staging_name = [f".{out.name}-{uuid4().hex}.incomplete" if rank == 0 else None]
            dist.broadcast_object_list(staging_name, src=0)
            staging = out.with_name(staging_name[0])
            if len(set(names)) != len(names):
                raise ValueError("Validation output filenames must be unique")
            if rank == 0:
                if out.exists():
                    raise FileExistsError(out)
                staging.mkdir(parents=True)
            dist.barrier()
        for frame_range, filenames in jobs:
            for offset in range(0, len(cases), world_size):
                index = offset + rank
                # FSDP requires all ranks to participate in each forward collective.
                case = cases[min(index, len(cases) - 1)]
                score = {}
                frames = render_validation_case(model, cfg, case, frame_range=frame_range, scores=score)
                if index < len(cases):
                    local_scores[filenames[index]] = score
                    if checkpoint is not None:
                        save_video(frames, str(staging / filenames[index]), fps=cfg["fps"], quality=5)
                del frames
        per_rank = [None] * world_size
        dist.all_gather_object(per_rank, local_scores)
        scores = {name: score for results in per_rank for name, score in results.items()}
        if checkpoint is not None:
            dist.barrier()
            if rank == 0:
                rows = [validation_video_record(case, name) for case, name in zip(cases, names, strict=True)]
                metadata = {
                    "optimizer_step": step, "dit": str((checkpoint / "ema" if weights == "ema" else checkpoint).resolve()),
                    "weights": weights, "width": cfg["width"], "height": cfg["height"],
                    "denoiser_steps": cfg.get("inference_steps", 3), "frames": frames_per_video, "fps": cfg["fps"], "cases": rows,
                }
                for row in metadata["cases"]:
                    score = scores.get(row["generated"])
                    if score is not None:
                        row["first_frame"] = score["reference"]
                        row["metrics"] = {key: value for key, value in score.items() if key != "reference"}
                (staging / "cases.json").write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                )
                os.rename(staging, out)
                print(f"Validation step {step}: saved {len(cases) * len(jobs)} videos to {out}", flush=True)
            dist.barrier()
        return check_memory_budget(model.pipe.device, cfg["memory_limit_gib"])
    finally:
        model.train()
        model.eval_conditioning_encoders()


def last_target(link):
    if not link.is_symlink():
        return None
    name = Path(os.readlink(link))
    if name.parent == Path(".") and name.name.startswith("step-") and name.name[5:].isdigit():
        return link.parent / name
    raise ValueError(f"Unexpected checkpoint link: {link}")


def publish_latest(out, checkpoint):
    next_link = out / f".last-{uuid4().hex}"
    next_link.symlink_to(checkpoint.name, target_is_directory=True)
    os.replace(next_link, out / "last")


def save_latest(model, optimizer, state, out, step):
    checkpoint = out / f"step-{step:06d}"
    save_dit(model, checkpoint, optimizer=optimizer, training_state=state)
    if dist.get_rank() == 0:
        last = out / "last"
        old = last_target(last)
        publish_latest(out, checkpoint)
        if old is not None:
            shutil.rmtree(old)
        print(f"Saved latest checkpoint at step {step}: {last}", flush=True)
    dist.barrier()
    return checkpoint


def validate_checkpoint(model, optimizer, cfg, cases, checkpoint):
    index = checkpoint.parent / "validation" / checkpoint.name / "cases.json"
    if not cases or index.is_file():
        return
    use_ema = (checkpoint / "ema" / ".metadata").is_file()
    with optimizer.ema_parameters() if use_ema else nullcontext():
        memory = validate(model, cfg, cases, checkpoint, weights="ema" if use_ema else "live")
    if memory and dist.get_rank() == 0:
        print(f"Validation estimated peak {memory['gpu_estimated_peak_device_gib']:.2f} GiB", flush=True)


def run_steps(cfg, accelerator, out, logger, probe_steps):
    ranks = cfg.setdefault("world_size", accelerator.num_processes)
    if accelerator.num_processes != ranks:
        raise ValueError(f"This configuration expects {ranks} ranks on one node")
    batch, accumulation, global_batch = configure_global_batch(cfg, ranks)
    device = accelerator.device
    cfg["memory_limit_gib"] = configure_memory_budget(
        device, cfg["memory_limit_gib"], reserve_gib=cfg.get("allocator_reserve_gib", 0.0)
    )
    set_seed(cfg["seed"], device_specific=True)
    validation = cfg.get("validation")
    cases = load_validation_cases(validation, default_proxy_type=cfg.get("default_proxy_type"),
                                  use_text_conditioning=cfg.get("use_text_conditioning", True))
    data = setup_data(cfg)
    sampler = None
    if cfg.get("pad_epoch_to_global_batch", False):
        if cfg.get("drop_last", False):
            raise ValueError("Exact dataset coverage cannot be combined with drop_last")
        sampler = EpochPaddedSampler(len(data), global_batch, cfg["seed"])
        expected_steps = len(sampler) // global_batch * cfg["epochs"]
        if not probe_steps and cfg["max_steps"] != expected_steps:
            raise ValueError(f"Exact dataset coverage requires max_steps={expected_steps}")
    loader = accelerator.prepare(DataLoader(
        data, batch_size=batch, shuffle=sampler is None, sampler=sampler,
        drop_last=cfg.get("drop_last", False), collate_fn=collate_pairs,
        num_workers=cfg["data_workers"], persistent_workers=cfg["data_workers"] > 0,
        **({"multiprocessing_context": "spawn", "prefetch_factor": 1} if cfg["data_workers"] > 0 else {}),
        generator=torch.Generator().manual_seed(cfg["seed"]),
    ))
    mesh = init_device_mesh("cuda", (accelerator.num_processes,))
    fva = "fva" in cfg
    model = (FVABridge if fva else MaskBridge)(cfg, device, mesh=mesh)
    parameters = [p for p in model.denoiser.parameters() if p.requires_grad]
    optimizer = BF16AdamW(
        parameters, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
        ema_decay=cfg.get("ema_decay", 0.995),
    )
    if fva:
        model.optimizer = optimizer
    if cfg.get("init_dit") and (not probe_steps or (Path(cfg["init_dit"]) / ".metadata").is_file()):
        if fva and model.stage2 and not cfg.get("resume_step"):
            load_dit(model, Path(cfg["init_dit"]) / "ema")
            optimizer.initialize_ema()
        load_dit(model, cfg["init_dit"])
        accelerator.print(f"Loaded {cfg['init_dit']}")
    if model.use_visual:
        calibrate(model, data, cfg, out, probe_steps)
    if probe_steps and cfg.get("preflight_reserve_optimizer_state", False):
        optimizer.reserve_state_for_preflight()
    limit = probe_steps or cfg["max_steps"]
    # Logging options are independent of the checkpoint configuration signature.
    ratio_every = int(os.environ.get("GRAD_RATIO_EVERY", cfg["save_every"])) if not probe_steps else 0
    if accelerator.is_main_process:
        print(
            f"{cfg['stage']} · {len(data)} samples · {sum(p.numel() for p in parameters):,} trainable DiT parameters "
            f"· {cfg['learning_rate']:.2g} LR · {ranks} GPUs × {batch} samples × {accumulation} accumulation "
            f"· {cfg['memory_limit_gib']:.2f} GiB target "
            f"· loss forward batch {cfg.get('loss_micro_batch_size', cfg['micro_batch_size'])}",
            flush=True,
        )
    step = cfg.get("resume_step", 0)
    recovered = None
    if step:
        checkpoint = Path(cfg["init_dit"])
        recovered = load_training_state(
            checkpoint, optimizer, cfg, step=step,
            rank=accelerator.process_index, world_size=accelerator.num_processes,
        )
        if fva and recovered is None:
            raise RuntimeError("FVA resume requires trainer shards including EMA and optimizer moments")
        dist.barrier()
        if accelerator.is_main_process:
            if (out / "last").resolve() != checkpoint.resolve():
                publish_latest(out, checkpoint)
            restored = "optimizer, EMA and RNG state restored" if recovered is not None else "legacy weights only; fresh optimizer and RNG"
            print(f"RECOVERY: step {step}, {restored}", flush=True)
    completed_steps = step
    if step == limit:
        validate_checkpoint(model, optimizer, cfg, cases, out / f"step-{step:06d}")
        return
    if fva:
        # Restore EMA before calibrating a checkpoint from the fixed-weight release.
        calibrate_alignment(model, data, cfg, out, probe_steps)
        accelerator.print(f"FVA target gradient ratio={cfg['fva_ratio']} weight={cfg['fva_weight']:.8g}")
        check_memory_budget(device, cfg["memory_limit_gib"])
    model.train()
    model.eval_conditioning_encoders()
    if accelerator.is_main_process and not probe_steps:
        (out / "training_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    started_at = time.monotonic()
    step_started_at = started_at
    for epoch in range(cfg["epochs"]):
        model.epoch = epoch
        loader.set_epoch(epoch)
        if sampler is not None:
            sampler.set_epoch(epoch)
        for epoch_update, batches in enumerate(batched(loader, accumulation)):
            if len(batches) < accumulation and cfg.get("drop_last", False):
                break
            if completed_steps:
                completed_steps -= 1
                continue
            # The loader yields CPU samples. Loss microbatches move one group to the GPU at a time.
            pairs = tuple(chain.from_iterable(batches))
            actual_batch = min(global_batch, len(data) - epoch_update * global_batch) if sampler is not None else None
            padding_scale = global_batch / actual_batch if actual_batch is not None else 1.0
            if recovered is not None:
                restore_training_rng(recovered, model, device)
                recovered = None
            model.update = step
            ratio_due = accelerator.is_main_process and sample_due(step + 1, limit, ratio_every)
            model.ratio_probe = GradientRatioProbe() if ratio_due else None
            torch.cuda.reset_peak_memory_stats(device)
            batch_records, loss_components = backward_training_batch(
                model, pairs, accelerator,
                loss_micro_batch_size=cfg.get("loss_micro_batch_size", cfg["micro_batch_size"]),
                padding_scale=padding_scale,
            )
            grad_norm = clip_sharded_grad_norm_(parameters, cfg["gradient_clip"], device)
            metrics = collect_step_metrics(
                accelerator, batch_records,
                grad_norm,
            )
            if actual_batch is not None and metrics["samples"] != actual_batch:
                raise RuntimeError(f"Expected {actual_batch} real clips, got {metrics['samples']}")
            if loss_components:
                values = accelerator.reduce(
                    torch.stack(tuple(loss_components.values())),
                    reduction="mean",
                )
                metrics.update(zip(loss_components, values.tolist(), strict=True))
            if not all(math.isfinite(metrics[key]) for key in ("bridge_loss", "grad_norm")):
                raise RuntimeError(f"Non-finite loss or gradient norm before optimizer step {step + 1}")
            step += 1
            learning_rate = learning_rate_at_step(cfg, step)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if model.ratio_probe is not None:
                probe, model.ratio_probe = model.ratio_probe, None
                ratios = probe.finish(model)
                metrics.update(ratios)
                if ratios:
                    detail = " ".join(f"{name}={value:.6g}" for name, value in ratios.items())
                    print(f"step={step} endpoint gradients (rank 0, one clip) {detail}", flush=True)
            # Include rank-zero diagnostics in the per-device high-water mark.
            memory = check_memory_budget(device, cfg["memory_limit_gib"])
            memory["decoder_gpu_cache_tail"] = model.cache_tail
            if ranks == 8 and 2 <= step - cfg.get("resume_step", 0) <= 6:
                model.tune_cache(memory)
            now = time.monotonic()
            elapsed = now - started_at
            step_time = max(now - step_started_at, 1e-9)
            if logger is not None:
                logger.record({
                    **metrics, **memory, "step": step, "epoch": epoch + 1,
                    "learning_rate": learning_rate, "step_time_s": step_time, "elapsed_s": elapsed,
                    "samples_per_s": metrics["samples"] / step_time,
                })
            if (probe_steps or step == 1 or step % cfg["log_every"] == 0) and accelerator.is_main_process:
                components = "".join(
                    f" {name}={metrics[name]:.6f}" for name in loss_components
                )
                print(f"step={step} loss={metrics['bridge_loss']:.6f} "
                      f"estimated_peak={memory['gpu_estimated_peak_device_gib']:.2f} GiB "
                      f"allocated_peak={memory['gpu_peak_allocated_gib']:.2f} GiB "
                      f"step_time={step_time:.2f}s samples={metrics['samples']} "
                      f"grad_norm={metrics['grad_norm']:.6f}{components}", flush=True)
            if not probe_steps and (step % cfg["save_every"] == 0 or step == limit):
                state = capture_training_state(
                    optimizer, model, device, cfg, step=step, world_size=accelerator.num_processes,
                )
                checkpoint = save_latest(model, optimizer, state, out, step)
                validate_checkpoint(model, optimizer, cfg, cases, checkpoint)
                restore_training_rng(state, model, device)
            step_started_at = time.monotonic()
            if step == limit:
                break
        if step == limit:
            break
    if step != limit:
        raise RuntimeError(f"Stage ended at step {step}, expected {limit}")
    if probe_steps:
        if cfg.get("_save_probe"):
            save_dit(model, cfg["_save_probe"], optimizer=optimizer if fva else None)
        with optimizer.ema_parameters() if cases else nullcontext():
            val_memory = validate(model, cfg, cases)
        if accelerator.is_main_process:
            print(f"PREFLIGHT OK · {step} in-memory updates · validation memory {val_memory}", flush=True)


def train(cfg, probe_steps=0):
    accelerator = Accelerator(
        mixed_precision="no",
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=30))],
    )
    if accelerator.device.type != "cuda":
        raise ValueError("Full DiT training requires CUDA")
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    out = Path(cfg["output_dir"])
    if not probe_steps and accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=cfg.get("resume_training", False))
    accelerator.wait_for_everyone()
    logger = StepLogger(out, cfg["stage"]) if accelerator.is_main_process and not probe_steps else nullcontext()
    with logger as step_logger:
        run_steps(cfg, accelerator, out, step_logger, probe_steps)
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    training.add_argument("--resume", action="store_true", help="Resume from the latest training checkpoint")
    probe = modes.add_parser("preflight")
    for mode in (training, probe):
        mode.add_argument("--stage", choices=("stage1", "stage2"), required=True)
    probe.add_argument("--steps", type=int, default=1)
    probe.add_argument("--save-probe", help="Export updated preflight weights to a new directory")
    probe.add_argument("--load-probe", help="Start from preflight weights")
    probe.add_argument("--refs", type=int, nargs="+")
    probe.add_argument("--chunk", type=int, choices=[1, 2])
    render = modes.add_parser("render")
    render.add_argument("--checkpoint", required=True)
    render.add_argument("--weights", choices=("auto", "live", "ema"), default="auto",
                        help="Use EMA by default when the checkpoint contains it")
    render.add_argument("--proxy", required=True)
    render.add_argument("--reference", required=True)
    render.add_argument("--extra", action="append", default=[], help="Extra frame as INDEX=PATH")
    render.add_argument("--proxy-type", choices=tuple(PROXY_TYPES))
    render.add_argument("--output", required=True)
    render.add_argument("--steps", type=int, choices=(1,), default=1)
    args = parser.parse_args()
    cfg = load_large_config(args.config, getattr(args, "stage", None))
    if args.mode == "train":
        if args.resume:
            configure_resume(cfg)
        if cfg.get("init_dit") and not (Path(cfg["init_dit"]) / ".metadata").is_file():
            raise FileNotFoundError(f"Stage two needs the stage1 DiT: {cfg['init_dit']}")
        train(cfg)
    elif args.mode == "preflight":
        if "fva" in cfg and args.refs:
            parser.error("FVA training uses only the clip first frame")
        if not 1 <= args.steps <= cfg["max_steps"]:
            parser.error("--steps must be between 1 and this stage's max_steps")
        cfg.update(validation=None, global_batch_size=int(os.environ.get("WORLD_SIZE","1")),
                   data_workers=0, expected_pairs=170, selected_shards="configs/magpie_preflight_shards.json",
                   _save_probe=args.save_probe, _probe_refs=args.refs)
        cfg["curriculum"]["stage1_pairs"] = 80
        if args.load_probe:
            if not (Path(args.load_probe) / ".metadata").is_file():
                raise FileNotFoundError(args.load_probe)
            cfg["init_dit"] = args.load_probe
        if args.chunk or cfg["global_batch_size"] == 1:
            cfg["decoder_chunk_size"] = args.chunk or 1
        train(cfg, args.steps)
    else:
        size = (cfg["width"], cfg["height"])
        native = cfg.get("require_native_size", False)
        proxy_type = args.proxy_type or cfg.get("default_proxy_type")
        proxy, _ = read_clip(
            args.proxy, cfg["source_frames"], size, cfg["fps"], require_full_clip=True,
            proxy_type=proxy_type, require_native_size=native,
        )
        reference = read_ref(args.reference, size, require_native_size=native)
        if "fva" in cfg:
            if args.extra:
                parser.error("FVA accepts only the first RGB frame")
            cfg["memory_limit_gib"] = configure_memory_budget(
                torch.device("cuda"), cfg["memory_limit_gib"], reserve_gib=cfg["allocator_reserve_gib"]
            )
        model = (FVABridge if "fva" in cfg else MaskBridge)(cfg, torch.device("cuda")).eval()
        checkpoint = Path(args.checkpoint)
        use_ema = args.weights == "ema" or (args.weights == "auto" and (checkpoint / "ema" / ".metadata").is_file())
        load_dit(model, checkpoint / "ema" if use_ema else checkpoint)
        extra = {}
        for spec in args.extra:
            idx, path = spec.split("=", 1)
            if not 0 < int(idx) < len(proxy) or int(idx) in extra:
                parser.error("Duplicate or invalid extra RGB frame")
            extra[int(idx)] = read_ref(path, size, require_native_size=native)
        frames = model.render(proxy, reference, None, args.steps, proxy_type=proxy_type, extra=extra)
        save_video(frames, args.output, fps=cfg["fps"], quality=5)


if __name__ == "__main__":
    main()
