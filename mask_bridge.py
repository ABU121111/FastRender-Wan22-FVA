"""Single-step causal video renderer with independent, time-labelled RGB anchors."""

import torch
from torch.utils.checkpoint import checkpoint

from gpu_vae_recompute import decode_gpu_for_loss
from large_dit import LargeBridge, WanDenoiser
from mask_conditions import masked_mse, pack_slots, reference_projection, replace_known, sample_frames, supervision
from train_bridge import fix_reference, preprocess_rgb_video
from wan_velocity import wan_velocity


def validate_config(cfg):
    if cfg["stage"] == "stage2":
        if not 0 <= cfg.get("latent_weight", 1.0) < float("inf"):
            raise ValueError("Expected a finite, non-negative latent weight")
        opts = cfg["dists"]
        if not opts["scale_schedule"] or any(i not in (1,2) for i in opts["scale_schedule"]):
            raise ValueError("DISTS scale schedule must contain divisors 1 (native) or 2 (half)")
        if opts["calibration_samples"] <= 0 or min(opts["decoder_ratio"],opts["dists_ratio"]) <= 0:
            raise ValueError("Non-positive DISTS calibration settings")
    if cfg["stage"] not in ("stage1", "stage2") or cfg["epochs"] != 2:
        raise ValueError("MaskDISTS uses two epochs per stage")
    if (cfg["use_text_conditioning"] or not cfg["compact_wan_timestep"] or cfg["bridge_sigma"]
            or cfg["bridge_start_time"] != .66 or cfg["inference_steps"] != 1):
        raise ValueError("Expected zero text, compact timesteps, no noise and a single .66 step")
    if cfg["loss_micro_batch_size"] != 1 or cfg["frames"] != 161 or cfg["source_frames"] != 158:
        raise ValueError("Expected 158 real frames padded to 161, one loss graph per clip")


def pixel_l1(x, y, unknown):
    active = x.new_zeros(x.shape[2])
    active[unknown] = 1
    per_frame = (x - y).abs().mean((0, 1, 3, 4), dtype=torch.float32)
    return (per_frame * active).sum() / len(unknown)


class MaskBridge(LargeBridge):
    check_config = staticmethod(validate_config)

    def __init__(self, cfg, device, *, mesh=None):
        self.check_config(cfg)
        self.stage2 = cfg["stage"] == "stage2"
        self.epoch = self.update = 0
        self.cfg = cfg
        self.decoder_stats = {}
        self.cache_tail = cfg["decoder_gpu_cache_tail"]
        super().__init__(cfg, device, mesh=mesh)
        self.perceptual = None
        self.use_visual = self.stage2 or "fva" in cfg
        if self.use_visual and mesh is not None:
            from video_dists import FrozenDISTS
            self.perceptual = FrozenDISTS(cfg["dists"], device)

    def make_denoiser(self, dit):
        p = next(dit.parameters())
        dit.ref_embed = reference_projection(p.device, p.dtype, dit.dim)
        return WanDenoiser(dit, wan_velocity)

    @torch.no_grad()
    def encode_conditions(self, proxy, refs):
        source, anchor, context = self.conditions([proxy], [refs[0]], None, model_frames=self.model_frames)
        slots = None
        if not self.stage2 or len(refs) > 1:
            extra = {t: self.encode_batch([[frame]]) for t, frame in refs.items() if t}
            slots = pack_slots(extra, anchor, source.shape[2])
        return source, anchor, context, slots

    def endpoint(self, source, anchor, context, slots):
        state = fix_reference(source, anchor)
        t = state.new_full((len(state),), 660.)
        velocity = self.denoiser(state, t, context, slots)
        return fix_reference(state - self.bridge_start_time * velocity, anchor)

    def predict(self, proxy, refs):
        if len(proxy) != self.cfg["source_frames"] or 0 not in refs or not all(0 <= t < len(proxy) for t in refs):
            raise ValueError("Expected full proxy and valid references including frame zero")
        inputs = self.encode_conditions(proxy, refs)
        if self.cfg["checkpoint_endpoint"] and torch.is_grad_enabled():
            return checkpoint(self.endpoint, *inputs, use_reentrant=False, early_stop=False)
        return self.endpoint(*inputs)

    def decode(self, z, bottle=False):
        cfg = self.cfg
        return decode_gpu_for_loss(
            self.pipe.vae, z, self.pipe.device, replay_cache=False, gpu_cache_tail=self.cache_tail, stats=self.decoder_stats,
            chunk_size=cfg["decoder_chunk_size"], retain_lowres_stages=cfg["decoder_retain_lowres_stages"],
            prefetch_cache=cfg["decoder_prefetch_cache"], return_middle=bottle,
        )

    def tune_cache(self, memory):
        # All ranks have the same native shape. Use the worst-rank measured peak,
        # including allocator fragmentation, CUDA and NCCL. Never allocate filler.
        size = self.decoder_stats.get("cache_group_bytes", 0)
        if not size or self.cache_tail is None or self.cache_tail >= self.cfg["decoder_max_gpu_cache_tail"]:
            return
        headroom = self.cfg["memory_limit_gib"] - memory["gpu_estimated_peak_device_gib"]
        if headroom * (1024**3) >= size:
            self.cache_tail += 1

    def losses(self, z, target, known):
        unknown, weights = supervision(len(target), self.model_frames, known, z.device)
        truth = self.encode_batch([target], model_frames=self.model_frames)
        latent = masked_mse(z, truth, weights)
        if self.use_visual:
            return self.visual_losses(z, target, truth, unknown, weights, latent)
        x = self.decode(z)[:, :, :len(target)]
        y = preprocess_rgb_video(target, z.device, z.dtype)
        rgb = checkpoint(pixel_l1, x, y, unknown, use_reentrant=False, preserve_rng_state=False)
        return latent + rgb, dict(latent_loss=latent, rgb_l1=rgb)

    def forward(self, pairs, sample_mask=None):
        pair, = pairs
        known = (0,) if self.stage2 else sample_frames(pair["id"], self.epoch, self.cfg["seed"])
        if self.cfg.get("_probe_refs") and not self.stage2:
            known = tuple(self.cfg["_probe_refs"])
        refs = {t: pair["target"][t] if t else pair["reference"] for t in known}
        z = self.predict(pair["proxy"], refs)
        loss, components = self.losses(z, pair["target"], known)
        components["references"] = loss.new_tensor(len(known))
        keep = int(sample_mask is None or sample_mask[0])
        probe = getattr(self, "ratio_probe", None)
        if keep and probe is not None:
            probe.capture(z, pair["target"], known)
        self.loss_components = {k: v.detach() * keep for k,v in components.items()}
        self.per_sample_metrics = [(loss.detach(), 0., 1, len(pair["target"]))]
        return loss * keep

    @torch.no_grad()
    def render(self, proxy, reference, prompt=None, steps=1, *, proxy_type=None, extra=None):
        refs = {0: reference, **(extra or {})}
        z = self.predict(proxy, refs)
        x = self.pipe.vae.decode(z, device=z.device, tiled=False)
        return replace_known(self.pipe.vae_output_to_video(x[:, :, :len(proxy)]), refs)

    @torch.no_grad()
    def score_validation(self, proxy, reference, target, case_id, seed):
        z = self.predict(proxy, {0: reference})
        padded = 4 * (z.shape[2] - 1) + 1
        truth = self.encode_batch([target], model_frames=padded)
        active, weights = supervision(len(target), padded, (0,), z.device)
        x = self.pipe.vae.decode(z, device=z.device, tiled=False)[:, :, :len(proxy)]
        y = preprocess_rgb_video(target, z.device, z.dtype)
        metrics = dict(latent_loss=masked_mse(z, truth, weights).item(), rgb_l1=pixel_l1(x,y,active).item())
        if "fva" in self.cfg:
            from fva import change_statistics
            anchor = preprocess_rgb_video([reference], z.device, z.dtype)
            metrics["change_rgb_l1"] = change_statistics(x, y, anchor)[1].item()
        if self.perceptual is not None:
            self.validation_metrics(metrics, z, truth, weights, x, y, active)
        return replace_known(self.pipe.vae_output_to_video(x), {0: reference}), metrics


    def visual_terms(self, z, target, truth, unknown, weights, *, anchor_rgb=None):
        from gpu_vae_recompute import decoder_middle
        from video_dists import video_dists
        cfg, opts = self.cfg, self.cfg["dists"]
        expected = decoder_middle(self.pipe.vae, truth, cfg["decoder_chunk_size"])
        raw, middle = self.decode(z, bottle=True)
        bottle = masked_mse(middle, expected, weights)
        x = raw[:, :, :len(target)]
        y = preprocess_rgb_video(target, z.device, z.dtype)
        rgb = checkpoint(pixel_l1, x, y, unknown, use_reentrant=False, preserve_rng_state=False)
        scales = opts["scale_schedule"]
        perceptual, parts = video_dists(x, y, unknown, self.perceptual, scales[self.update % len(scales)])
        if anchor_rgb is not None:
            from fva import change_statistics
            return rgb, bottle, perceptual, parts, change_statistics(x, y, anchor_rgb)
        return rgb, bottle, perceptual, parts

    def visual_losses(self, z, target, truth, unknown, weights, latent):
        rgb, bottle, perceptual, parts = self.visual_terms(z, target, truth, unknown, weights)
        return MaskBridge.combine_visual(self, latent, rgb, bottle, perceptual, parts)

    def combine_visual(self, latent, rgb, bottle, perceptual, parts):
        lb, ld = self.cfg["visual_weights"]
        latent_weighted = self.cfg.get("latent_weight", 1.0) * latent
        loss = latent_weighted + rgb + lb * bottle + ld * perceptual
        return loss, dict(latent_loss=latent, latent_weighted=latent_weighted, rgb_l1=rgb,
                          decoder_mse=bottle, dists=perceptual,
                          dists_texture=parts[0], dists_structure=parts[1],
                          decoder_weighted=lb*bottle, dists_weighted=ld*perceptual)

    @torch.no_grad()
    def validation_metrics(self, metrics, z, truth, weights, x, y, active):
        from gpu_vae_recompute import decoder_middle
        from video_dists import video_dists
        pred, gt = [decoder_middle(self.pipe.vae, t, self.cfg["decoder_chunk_size"]) for t in (z, truth)]
        score, parts = video_dists(x,y,active,self.perceptual)
        metrics.update(decoder_mse=masked_mse(pred,gt,weights).item(), dists=score.item(),
                       dists_texture=parts[0].item(), dists_structure=parts[1].item())

    def calibration_norms(self, pair):
        """No DiT backward or optimizer update. Use the same causal VAE and RGB gradients as training."""
        with torch.no_grad():
            z = self.predict(pair["proxy"], {0:pair["reference"]}).detach()
            target = pair["target"]
            truth = self.encode_batch([target], model_frames=self.model_frames)
            unknown, weights = supervision(len(target), self.model_frames, (0,), z.device)
        z.requires_grad_(True)
        rgb, bottle, perceptual, _ = self.visual_terms(z, target, truth, unknown, weights)
        norms = []
        # Reentrant chunk checkpoints require backward(), not autograd.grad(inputs=...).
        for i, term in enumerate((rgb,bottle,perceptual)):
            z.grad = None
            term.backward(retain_graph=i < 2)
            norms.append(z.grad[:, :, 1:].float().norm())
        return torch.stack(norms).detach()


def calibrate(model, data, cfg, out, probe):
    import json
    import torch.distributed as dist
    opts = cfg["dists"]
    rank, world = dist.get_rank(), dist.get_world_size()
    path = out / "visual_weights.json"
    if "visual_weights" in cfg or cfg.get("resume_step"):
        weights = cfg.get("visual_weights")
        if weights is None:
            if "fva" in cfg and not path.exists():
                # Older FVA runs stored an additional calibrated coefficient.
                weights = json.loads((out / "fva_weights.json").read_text())["weights"][:2]
            else:
                weights = json.loads(path.read_text())["weights"]
        if len(weights) != 2 or not all(0 < w < float("inf") for w in weights):
            raise ValueError("Expected positive finite decoder and DISTS coefficients")
        cfg["visual_weights"] = weights
        return
    count = world if probe else opts["calibration_samples"]
    if count % world or count > len(data):
        raise ValueError("Set calibration_samples to a multiple of world size, within the dataset")
    model.eval()
    local = []
    for i in range(rank, count, world):
        model.update = i
        index = i
        if "fva" in cfg:
            # Spread calibration across distinct videos and short-clip offsets.
            segments = cfg["segments_per_video"]
            sources = len(data) // segments
            index = (i * sources // count) * segments + i % segments
        row = model.calibration_norms(data[index])
        local.append(row)
        print(f"calibration sample={i} norms={row.tolist()}", flush=True)
    gathered = [torch.empty_like(torch.stack(local)) for _ in range(world)]
    dist.all_gather(gathered, torch.stack(local))
    # Restore video order when a rank evaluated more than one sample.
    norms = torch.stack(gathered, dim=1).reshape(count, 3)
    if not torch.isfinite(norms).all() or (norms <= 1e-12).any():
        raise RuntimeError(f"Invalid per-loss endpoint gradients: {norms.tolist()}")
    ratios = norms.new_tensor([opts["decoder_ratio"],opts["dists_ratio"]])
    coeffs = ratios * torch.quantile(norms[:,:1]/norms[:,1:], 0.5, dim=0)
    if not torch.isfinite(coeffs).all() or (coeffs <= 0).any():
        raise RuntimeError("Invalid calibration coefficients")
    cfg["visual_weights"] = coeffs.tolist()
    if rank == 0:
        print(f"fixed decoder, DISTS weights = {cfg['visual_weights']}", flush=True)
        if not probe:
            report = {
                "terms": ["decoder_mse", "dists"],
                "weights": cfg["visual_weights"],
                "norm_columns": ["rgb_l1", "decoder_mse", "dists"],
                "norms": norms.tolist(),
                "target_ratios_to_l1": ratios.tolist(),
                "weighted_ratios_to_l1": (coeffs * norms[:, 1:] / norms[:, :1]).tolist(),
                "within_unit_interval": (coeffs <= 1).tolist(),
            }
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    dist.barrier()
    model.update = 0
