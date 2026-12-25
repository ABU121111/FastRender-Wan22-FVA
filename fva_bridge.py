"""Single-step proxy rendering with an EMA teacher used only for training."""

import random

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from fva import alignment_loss, future_time, make_projector, sample_indices, teacher_input, token_weights
from large_dit import WanDenoiser
from mask_bridge import MaskBridge
from mask_conditions import masked_mse, supervision
from train_bridge import fix_reference, preprocess_rgb_video
from wan_velocity import wan_velocity


def validate_fva_config(cfg):
    short = cfg["stage"] == "stage1"
    shape = (cfg["frames"], cfg["segments_per_video"], cfg["epochs"])
    if cfg["stage"] not in ("stage1", "stage2") or shape != ((33, 5, 1) if short else (161, 1, 2)):
        raise ValueError("FVA needs five short clips per video, then two full-video epochs")
    if (cfg["source_frames"] != 158 or cfg["use_text_conditioning"] or not cfg["compact_wan_timestep"]
            or cfg["bridge_sigma"] or cfg["bridge_start_time"] != .66 or cfg["inference_steps"] != 1
            or cfg["loss_micro_batch_size"] != 1 or cfg["latent_weight"] != 1):
        raise ValueError("Expected single-clip, pure-proxy Wan FVA with unit latent coefficient")
    opts, visual = cfg["fva"], cfg["dists"]
    if opts["layers"] != [8, 16, 24] or not 0 < opts["stride"] <= (cfg["height"] // 32) * (cfg["width"] // 32):
        raise ValueError("Invalid FVA layers or spatial stride")
    if not 0 < opts["r_min"] <= opts["r_max"] < 1 or opts["change_boost"] < 0:
        raise ValueError("Invalid teacher mixture or change weight")
    if (not visual["scale_schedule"] or any(scale not in (1, 2) for scale in visual["scale_schedule"])
            or visual["calibration_samples"] <= 0 or type(opts["stride"]) is not int):
        raise ValueError("Invalid DISTS scales, calibration sample count or FVA stride")
    if not 0 < cfg["fva_weight"] < float("inf"):
        raise ValueError("Expected a positive finite fixed FVA weight")
    if min(visual["decoder_ratio"], visual["dists_ratio"], visual["microbatch"]) <= 0:
        raise ValueError("Invalid gradient ratios or DISTS batch")
    limit = cfg["memory_limit_gib"]
    if limit != "auto" and (not isinstance(limit, (float, int)) or not 0 < limit < float("inf")):
        raise ValueError("Expected memory_limit_gib to be 'auto' or a positive GiB limit")
    if not 0 <= cfg["allocator_reserve_gib"] < (float("inf") if limit == "auto" else limit):
        raise ValueError("Invalid allocator reserve")


class FVABridge(MaskBridge):
    check_config = staticmethod(validate_fva_config)

    def __init__(self, cfg, device, *, mesh=None):
        self.training_heads = mesh is not None
        super().__init__(cfg, device, mesh=mesh)

    def make_denoiser(self, dit):
        if self.training_heads:
            p = next(dit.parameters())
            layers = self.cfg["fva"]["layers"]
            if layers != sorted(set(layers)) or not 1 <= layers[0] <= layers[-1] <= len(dit.blocks):
                raise ValueError("FVA layers must be increasing, one-based Wan block indices")
            # Use a common seed before sharding, independent of rank-specific data RNG.
            with torch.random.fork_rng(devices=[p.device] if p.is_cuda else []):
                if p.is_cuda:
                    torch.cuda.manual_seed(self.cfg["seed"])
                else:
                    torch.random.default_generator.manual_seed(self.cfg["seed"])
                dit.fva_heads = nn.ModuleDict({
                    str(layer): make_projector(dit.dim, p.device, p.dtype) for layer in layers
                })
        return WanDenoiser(dit, wan_velocity)

    def predict(self, proxy, refs):
        if set(refs) != {0}:
            raise ValueError("FVA accepts only the first RGB frame")
        padded = 1 + 4 * ((len(proxy) + 2) // 4)
        source, anchor, context = self.conditions([proxy], [refs[0]], None, model_frames=padded)
        return self.endpoint(source, anchor, context, None)

    @torch.no_grad()
    def prepare_alignment(self, pair):
        proxy, truth, anchor, context = self.training_latents([pair])
        opts = self.cfg["fva"]
        ratio = random.uniform(opts["r_min"], opts["r_max"])
        indices = sample_indices(proxy, opts["stride"])
        mixed, time = teacher_input(proxy, truth, anchor, ratio)
        # No online graph exists during the swap. Recompute only the student.
        with self.optimizer.ema_parameters(swap=True):
            targets = self.denoiser(mixed, time, context, feature_indices=indices, teacher=True)
        return (proxy, anchor, context, indices), truth, tuple(hidden.detach() for hidden in targets), ratio

    def student(self, proxy, anchor, context, indices):
        state = fix_reference(proxy, anchor)
        velocity, predictions = self.denoiser(state, future_time(state), context,
                                               feature_indices=indices)
        return fix_reference(state - self.bridge_start_time * velocity, anchor), predictions

    def online(self, inputs):
        if self.cfg["checkpoint_endpoint"]:
            return checkpoint(self.student, *inputs, use_reentrant=False, early_stop=False)
        return self.student(*inputs)

    def terms(self, z, pair, truth, indices):
        target = pair["target"]
        unknown, groups = supervision(len(target), self.model_frames, (0,), z.device)
        anchor = preprocess_rgb_video([pair["reference"]], z.device, z.dtype)
        rgb, bottle, dists, parts, (changes, error) = self.visual_terms(
            z, target, truth, unknown, groups, anchor_rgb=anchor)
        weights = token_weights(indices, changes, groups, self.cfg["fva"]["change_boost"])
        return (masked_mse(z, truth, groups), rgb, bottle, dists, parts), weights, error

    def forward(self, pairs, sample_mask=None):
        pair, = pairs
        inputs, truth, targets, ratio = self.prepare_alignment(pair)
        z, predictions = self.online(inputs)
        terms, weights, change_error = self.terms(z, pair, truth, inputs[-1])
        loss, values = self.combine_visual(*terms)
        fva = alignment_loss(predictions, targets, weights)
        weighted = self.cfg["fva_weight"] * fva
        loss = loss + weighted
        values.update(fva_loss=fva, fva_weighted=weighted, teacher_r=loss.new_tensor(ratio),
                      change_rgb_l1=change_error)
        keep = int(sample_mask is None or sample_mask[0])
        if keep and getattr(self, "ratio_probe", None) is not None:
            self.ratio_probe.capture(z, pair["target"], (0,))
        self.loss_components = {k: v.detach() * keep for k, v in values.items()}
        self.per_sample_metrics = [(loss.detach(), 0., 1, len(pair["target"]))]
        return loss * keep
