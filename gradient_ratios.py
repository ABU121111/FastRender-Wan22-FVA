"""Read-only per-loss diagnostics on one detached, real training prediction."""

import math
import warnings

import torch


def sample_due(step, limit, interval):
    return interval > 0 and (step == 1 or step == limit or step % interval == 0)


class GradientRatioProbe:
    """Keep only the first real example. Never retain the training graph or call the DiT."""

    def __init__(self):
        self.sample = None

    def capture(self, prediction, target, known):
        if self.sample is None:
            # Keep the existing CPU frames. Copy only the small latent off device.
            self.sample = (prediction.detach().cpu(), target, tuple(known))

    def finish(self, model):
        if self.sample is None:
            return {}
        prediction, target, known = self.sample
        self.sample = None
        device = torch.device(model.pipe.device)
        devices = [device] if device.type == "cuda" else []
        stats = model.decoder_stats.copy()
        try:
            with torch.random.fork_rng(devices=devices), torch.enable_grad():
                # The frozen VAE and VGG are shared read-only. This graph ends at z.
                z = prediction.to(device).requires_grad_(True)
                _, terms = model.losses(z, target, known)
                return endpoint_ratios(z, terms, model.cfg.get("visual_weights"))
        except (RuntimeError, ValueError) as error:
            # A diagnostic failure must not discard an already completed update.
            warnings.warn(f"Skipping gradient ratios: {error}", RuntimeWarning)
            return {}
        finally:
            model.decoder_stats.clear()
            model.decoder_stats.update(stats)


def endpoint_ratios(z, terms, visual_weights):
    """Compare the weighted contributions at the same prediction, relative to L1."""
    latent = terms.get("latent_weighted", terms["latent_loss"])
    items = [("latent", latent, 1.), ("rgb_l1", terms["rgb_l1"], 1.)]
    if "decoder_mse" in terms:
        decoder, dists = visual_weights
        items.extend([("decoder", terms["decoder_mse"], decoder), ("dists", terms["dists"], dists)])

    norms = []
    # Wan's reentrant decoder checkpoints require backward(), not autograd.grad.
    for index, (_, term, weight) in enumerate(items):
        z.grad = None
        term.backward(retain_graph=index + 1 < len(items))
        norms.append(z.grad[:, :, 1:].detach().float().norm() * abs(weight))
    z.grad = None
    values = torch.stack(norms).tolist()
    l1 = values[1]
    # StepLogger serializes undefined ratios as null and skips them in W&B.
    return {
        f"grad_ratio_{name}": value / l1 if math.isfinite(l1) and l1 > 0 else math.nan
        for (name, _, _), value in zip(items, values, strict=True)
    }
