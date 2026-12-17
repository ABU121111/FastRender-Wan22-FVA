import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from gradient_ratios import GradientRatioProbe, endpoint_ratios, sample_due
from mask_bridge import MaskBridge
from step_metrics import StepLogger


class GradientRatiosTests(TestCase):
    def test_sampling_includes_first_and_final_steps(self):
        self.assertEqual([s for s in range(1, 227) if sample_due(s, 226, 100)], [1, 100, 200, 226])
        self.assertFalse(any(sample_due(s, 4, 0) for s in range(1, 5)))

    def test_ratios_are_weighted_exclude_frame_zero_and_handle_reentrant_vae(self):
        z = torch.ones(1, 2, 3, 2, 2, requires_grad=True)
        decoded = checkpoint(lambda x: x * 2, z, use_reentrant=True)
        fixed = z[:, :, 0].sum() * 1000
        terms = dict(latent_loss=fixed + 3 * z.sum(), rgb_l1=decoded.sum(),
                     decoder_mse=decoded.sum() * 4, dists=decoded.sum() * 5)
        ratios = endpoint_ratios(z, terms, [0.25, 0.1])
        self.assertEqual(set(ratios), {"grad_ratio_latent", "grad_ratio_rgb_l1",
                                       "grad_ratio_decoder", "grad_ratio_dists"})
        for key, value in zip(("latent", "rgb_l1", "decoder", "dists"), (1.5, 1., 1., .5)):
            self.assertAlmostEqual(ratios["grad_ratio_" + key], value, places=5)
        self.assertIsNone(z.grad)

    def test_stage_one_uses_first_real_clip_and_does_not_touch_training(self):
        pair = {"id": "sample", "proxy": 1, "target": [0, 1], "reference": 0}

        def run(enabled):
            torch.manual_seed(99)
            weight = torch.nn.Parameter(torch.tensor(2.))
            optimizer = torch.optim.AdamW([weight], lr=0.1)
            probe = GradientRatioProbe() if enabled else None
            model = SimpleNamespace(
                stage2=False, epoch=0, cfg={"seed": 42, "_probe_refs": [0]},
                pipe=SimpleNamespace(device="cpu"), decoder_stats={"cache_group_bytes": 10},
                predict=lambda proxy, refs: (weight * proxy).expand(1, 1, 2, 1, 1),
                ratio_probe=probe,
            )

            def losses(z, target, known):
                torch.rand(3)
                model.decoder_stats["cache_group_bytes"] += 1
                latent, l1 = z.square().sum(), z.sum()
                return latent + l1, {"latent_loss": latent, "rgb_l1": l1}

            model.losses = losses
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                MaskBridge.forward(model, [dict(pair, proxy=77)], sample_mask=[False]).backward()
                for scale in (1, 7):
                    MaskBridge.forward(model, [dict(pair, proxy=scale)]).backward()
                optimizer.step()
                if probe:
                    before = weight.grad.clone()
                    expected = model.decoder_stats.copy()
                    ratios = probe.finish(model)
                    self.assertEqual(set(ratios), {"grad_ratio_latent", "grad_ratio_rgb_l1"})
                    self.assertIsNone(probe.sample)
                    self.assertTrue(torch.equal(weight.grad, before))
                    self.assertEqual(model.decoder_stats, expected)
                    if step == 0:
                        self.assertEqual(ratios["grad_ratio_latent"], 4.)
            return weight.detach().clone(), optimizer.state_dict(), torch.get_rng_state()

        torch.testing.assert_close(run(False), run(True), rtol=0, atol=0)

    def test_zero_l1_is_null_in_step_log(self):
        z = torch.ones(1, 1, 2, 1, 1, requires_grad=True)
        values = endpoint_ratios(z, {"latent_loss": z.sum(), "rgb_l1": z.sum() * 0}, None)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, WANDB_MODE="disabled"):
            with StepLogger(Path(tmp), "stage1") as logger:
                logger.record(dict(step=1, **values))
            row = json.loads(next((Path(tmp) / "metrics").glob("*.jsonl")).read_text())
            self.assertIsNone(row["grad_ratio_latent"])
            self.assertIsNone(row["grad_ratio_rgb_l1"])

    def test_probe_failure_does_not_abort_training_or_consume_rng(self):
        def fail(*args):
            torch.rand(8)
            raise RuntimeError("diagnostic only")

        model = SimpleNamespace(pipe=SimpleNamespace(device="cpu"), decoder_stats={}, losses=fail)
        probe = GradientRatioProbe()
        probe.capture(torch.ones(1), [], (0,))
        before = torch.get_rng_state()
        with self.assertWarnsRegex(RuntimeWarning, "diagnostic only"):
            self.assertEqual(probe.finish(model), {})
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertIsNone(probe.sample)
