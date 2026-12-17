"""Time one local optimizer update with the same per-rank work as eight-GPU training."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_large as tr


def benchmark_config(args):
    cfg = tr.load_large_config(args.config, args.stage)
    batch_size, accumulation, global_size = tr.configure_global_batch(cfg, 8)
    cfg.update(global_batch_size=batch_size * accumulation, validation=None,
               selected_shards="configs/magpie_preflight_shards.json", expected_pairs=170)
    cfg["curriculum"]["stage1_pairs"] = 80
    if args.chunk:
        cfg["decoder_chunk_size"] = args.chunk
    if args.stage == "stage2":
        if args.checkpoint:
            cfg["init_dit"] = args.checkpoint
        if not args.dry_run and not (Path(cfg["init_dit"]) / ".metadata").is_file():
            raise FileNotFoundError("Pass --checkpoint with a stage1 DiT directory")
        # Reference norms from the full-resolution preflight. Only the timing
        # process uses these fixed values. Normal training calibrates on data.
        l1, bottle, dists = .0002042286650976166, .00014644778275396675, .0022691916674375534
        opts = cfg["dists"]
        cfg["visual_weights"] = [opts["decoder_ratio"] * l1 / bottle, opts["dists_ratio"] * l1 / dists]
    print("BENCH", args.stage, "eight_rank_global", global_size, "single_rank", tr.configure_global_batch(cfg, 1),
          "chunk", cfg["decoder_chunk_size"], "coeffs", cfg.get("visual_weights"), flush=True)
    return cfg


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(cfg):
    # Time the original training functions without installing hooks on the model.
    result = {"stage": cfg["stage"], "chunk": cfg["decoder_chunk_size"], "micro": []}
    original_batch = tr.backward_training_batch
    original_forward = tr.MaskBridge.forward
    original_backward = tr.Accelerator.backward
    original_step = tr.BF16AdamW.step
    original_end = tr.check_memory_budget

    def batch(model, pairs, accelerator, **kwargs):
        if len(pairs) != cfg["global_batch_size"]:
            raise RuntimeError("Unexpected local batch size")
        start = result["start"] = now()
        print("BATCH_START", time.strftime("%T"), [p["id"] for p in pairs], flush=True)
        value = original_batch(model, pairs, accelerator, **kwargs)
        result["both_micro_s"] = now() - start
        return value

    def forward(self, pairs, *args, **kwargs):
        start = now()
        row = {"start": start, "index": len(result["micro"]) + 1}
        result["micro"].append(row)
        value = original_forward(self, pairs, *args, **kwargs)
        row["forward_s"] = now() - start
        return value

    def backward(self, *args, **kwargs):
        start = now()
        value = original_backward(self, *args, **kwargs)
        end = now()
        row = result["micro"][-1]
        row.update(backward_s=end - start, full_s=end - row.pop("start"),
                   peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        print("MICRO", time.strftime("%T"), json.dumps(row), flush=True)
        return value

    def step(self, *args, **kwargs):
        start = now()
        value = original_step(self, *args, **kwargs)
        result["adam_s"] = now() - start
        return value

    def finish(*args, **kwargs):
        memory = original_end(*args, **kwargs)
        result["update_s"] = now() - result.pop("start")
        result["after_micro_s"] = result["update_s"] - result["both_micro_s"]
        result["hot_projection_s"] = len(result["micro"]) * result["micro"][-1]["full_s"] + result["after_micro_s"]
        print("MEASURED", time.strftime("%T"), json.dumps(result), flush=True)
        return memory

    with (
        patch.object(tr, "backward_training_batch", batch),
        patch.object(tr.MaskBridge, "forward", forward),
        patch.object(tr.Accelerator, "backward", backward),
        patch.object(tr.BF16AdamW, "step", step),
        patch.object(tr, "check_memory_budget", finish),
    ):
        tr.train(cfg, probe_steps=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "stage2"))
    parser.add_argument("--config", default=tr.DEFAULT_CONFIG)
    parser.add_argument("--chunk", type=int, choices=(1, 2))
    parser.add_argument("--checkpoint", help="Stage one DiT directory to load in stage two")
    parser.add_argument("--dry-run", action="store_true", help="Check sample IDs and settings on CPU")
    args = parser.parse_args()
    if args.stage != "stage2" and args.checkpoint:
        parser.error("--checkpoint is only used in stage2")
    cfg = benchmark_config(args)
    if args.dry_run:
        data = tr.setup_data(cfg)
        sampler = tr.EpochPaddedSampler(len(data), cfg["global_batch_size"], cfg["seed"])
        print("samples", len(data), [data.records[i][1] for i in list(sampler)[:cfg["global_batch_size"]]])
        return
    if torch.cuda.device_count() != 1 or os.environ.get("WORLD_SIZE") != "1":
        parser.error("Use torchrun with one process and a single visible GPU")
    measure(cfg)


if __name__ == "__main__":
    main()
