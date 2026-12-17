import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import BatchSampler

from bf16_adamw import BF16AdamW
from mask_bridge import MaskBridge, validate_config
from step_metrics import collect_step_metrics
from train_large import DEFAULT_CONFIG, load_large_config, validate
from training_microbatch import EpochPaddedSampler, backward_training_batch, configure_global_batch


class MaskTrainingTests(unittest.TestCase):
    def test_default_config(self):
        a,b = [load_large_config(DEFAULT_CONFIG, s) for s in ("stage1","stage2")]
        for cfg in (a,b):
            self.assertEqual((cfg["frames"],cfg["source_frames"],cfg["epochs"]),(161,158,2))
            self.assertEqual(configure_global_batch(cfg,8),(1,2,16))
            self.assertNotIn("dino",cfg)
        self.assertEqual((a["max_steps"],b["max_steps"]),(1200,2626))
        self.assertEqual(b["init_dit"],str(Path(a["output_dir"]) / "last"))

    def test_stage_two_latent_weight_and_gradient_ratios(self):
        from gradient_ratios import endpoint_ratios
        from training_recovery import config_signature
        for path in (DEFAULT_CONFIG, "configs/train_maskdists_equal.json"):
            first = load_large_config(path, "stage1")
            self.assertEqual(first.get("latent_weight", 1.), 1.)
            legacy = copy.deepcopy(first)
            legacy["curriculum"]["stage2"].pop("latent_weight")
            self.assertEqual(config_signature(first), config_signature(legacy))

            cfg = load_large_config(path, "stage2")
            self.assertEqual(cfg["latent_weight"], .2)
            self.assertNotEqual(config_signature(cfg), config_signature(dict(cfg, latent_weight=1.)))
            cfg["visual_weights"] = [.4, .1]
            z = torch.ones(1, 1, 2, 1, 1, requires_grad=True)
            def losses():
                model = SimpleNamespace(cfg=cfg, visual_terms=lambda *_: (
                    z.sum(), 2 * z.sum(), 3 * z.sum(), (z.sum(), 2 * z.sum())))
                return MaskBridge.visual_losses(model, z, None, None, None, None, 5 * z.sum())

            loss, terms = losses()
            self.assertAlmostEqual(terms["latent_loss"].item(), 10.)
            self.assertAlmostEqual(terms["latent_weighted"].item(), 2.)
            self.assertAlmostEqual(loss.item(), 6.2, places=5)
            loss.backward()
            torch.testing.assert_close(z.grad, torch.full_like(z, 3.1))
            _, terms = losses()
            ratios = endpoint_ratios(z, terms, cfg["visual_weights"])
            self.assertAlmostEqual(ratios["grad_ratio_latent"], 1.)
            self.assertAlmostEqual(ratios["grad_ratio_rgb_l1"], 1.)
            self.assertAlmostEqual(ratios["grad_ratio_decoder"], .8)
            self.assertAlmostEqual(ratios["grad_ratio_dists"], .3)

    def test_equal_config_only_changes_stage_two_ratios_and_destination(self):
        baseline = json.loads(Path(DEFAULT_CONFIG).read_text())
        alternate = "configs/train_maskdists_equal.json"
        equal = json.loads(Path(alternate).read_text())
        stage = baseline["curriculum"]["stage2"]
        stage["output_dir"] = "output/MaskDISTS/stage2_equal"
        stage["dists"].update(decoder_ratio=1.0, dists_ratio=1.0)
        self.assertEqual(baseline, equal)
        cfg = load_large_config(alternate, "stage2")
        self.assertEqual(cfg["init_dit"], load_large_config(DEFAULT_CONFIG, "stage2")["init_dit"])
        self.assertEqual(configure_global_batch(cfg, 8), (1, 2, 16))

    def test_native_validation_uses_aligned_render_if_png_has_other_size(self):
        from PIL import Image
        from validation import validation_reference_path
        cfg = load_large_config(DEFAULT_CONFIG, "stage2")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            case = ("magpie/sample", folder, None, "graybox")
            png = folder / "first_frame.png"
            Image.new("RGB", (1920, 1080)).save(png)
            self.assertEqual(validation_reference_path(cfg, case), folder / "render.mp4")
            self.assertEqual(validation_reference_path(dict(cfg, require_native_size=False), case), png)
            Image.new("RGB", (cfg["width"], cfg["height"])).save(png)
            self.assertEqual(validation_reference_path(cfg, case), png)

    def test_calibration_report_and_resume(self):
        from mask_bridge import calibrate
        from unittest.mock import Mock
        cfg = load_large_config(DEFAULT_CONFIG, "stage2")
        rows = torch.tensor([[.0002042286651, .0001464477828, .0022691916674]] * 8)
        rows[-1, 1] *= 8  # outlier does not dominate the median
        model = Mock()
        model.calibration_norms.return_value = rows[0]

        def gather(outputs, local):
            torch.testing.assert_close(rows[:1], local)
            for dst, sample in zip(outputs, rows, strict=True):
                dst.copy_(sample[None])

        with TemporaryDirectory() as tmp, patch("torch.distributed.get_rank", return_value=0), \
             patch("torch.distributed.get_world_size", return_value=8), \
             patch("torch.distributed.all_gather", side_effect=gather), patch("torch.distributed.barrier"):
            calibrate(model, list(range(8)), cfg, Path(tmp), False)
            report = json.loads((Path(tmp) / "visual_weights.json").read_text())
            self.assertEqual(report["within_unit_interval"], [True, True])
            torch.testing.assert_close(torch.tensor(report["weights"]), torch.tensor([.41836482, .04500031]))
            torch.testing.assert_close(torch.tensor(report["norms"]), rows)
            self.assertAlmostEqual(report["weighted_ratios_to_l1"][0][0], .3, places=6)
            self.assertAlmostEqual(report["weighted_ratios_to_l1"][-1][0], 2.4, places=6)
            self.assertAlmostEqual(report["weighted_ratios_to_l1"][0][1], .5, places=6)
            cfg.pop("visual_weights")
            cfg["resume_step"] = 100
            calibrate(model, [], cfg, Path(tmp), False)
            self.assertEqual(cfg["visual_weights"], report["weights"])
            model.calibration_norms.assert_called_once()

    def test_complete_full_epochs_only_pad_the_last_global_batch(self):
        count = 20997
        sampler = EpochPaddedSampler(count, 16, 42)
        first = list(sampler)
        sampler.set_epoch(1)
        second = list(sampler)
        self.assertEqual(len(first), 1313 * 16)
        self.assertNotEqual(first[:16], second[:16])
        for epoch in (first, second):
            self.assertEqual(sorted(epoch[:count]), list(range(count)))
            self.assertTrue(all(index >= count for index in epoch[count:]))
        for ranks in (4, 8):
            config = load_large_config(DEFAULT_CONFIG, "stage2")
            batch, accumulation, global_batch = configure_global_batch(config, ranks)
            self.assertEqual((batch, accumulation, global_batch), (1, 16 // ranks, 16))
            batches = BatchSampler(sampler, batch, drop_last=False)
            per_rank = [list(BatchSamplerShard(batches, num_processes=ranks, process_index=i)) for i in range(ranks)]
            tail = [index for sequence in per_rank for part in sequence[-accumulation:] for index in part]
            self.assertEqual(len(tail), 16)
            self.assertEqual(sum(index < count for index in tail), 5)

    def test_endpoint_clamp_and_step(self):
        anchor = torch.ones(1,1,1,1,1)
        def velocity(x,t,context,slots):
            self.assertEqual(t.item(),660.)
            torch.testing.assert_close(x[:,:,:1],anchor)
            return torch.ones_like(x)
        stub=SimpleNamespace(bridge_start_time=.66,denoiser=velocity)
        z=MaskBridge.endpoint(stub,torch.zeros(1,1,3,1,1),anchor,None,None)
        torch.testing.assert_close(z[:,:,:1],anchor)
        torch.testing.assert_close(z[:,:,1:],torch.full_like(z[:,:,1:],-.66))

    def test_microbatches_keep_losses_and_progress_for_each_sample(self):
        class Stub:
            def __init__(self):
                self.weight = torch.tensor(2., requires_grad=True)
                self.calls = []

            def __call__(self, rows):
                self.calls.append(tuple(rows))
                terms = self.weight * torch.tensor(rows, dtype=torch.float32)
                self.per_sample_metrics = [(loss.detach(), p, 1, 32) for p, loss in zip(rows, terms)]
                self.loss_components = {"decoder_mse": terms.mean().detach()}
                return terms.mean()

        model = Stub()
        records, terms = backward_training_batch(
            model, (0., .5, 1.), SimpleNamespace(backward=lambda value: value.backward()),
            loss_micro_batch_size=2,
        )
        self.assertEqual(model.calls, [(0., .5), (1.,)])
        self.assertEqual([record[1] for record in records], [0., .5, 1.])
        torch.testing.assert_close(model.weight.grad, torch.tensor(.5))
        torch.testing.assert_close(terms["decoder_mse"], torch.tensor(1.))

    def test_padded_samples_have_no_gradient_or_metrics(self):
        class Stub:
            def __init__(self):
                self.weight = torch.tensor(1., requires_grad=True)

            def __call__(self, rows, sample_mask=None):
                terms = self.weight * torch.tensor([row["value"] for row in rows])
                if sample_mask is not None:
                    terms = torch.where(torch.tensor(sample_mask), terms, 0.)
                self.per_sample_metrics = [(loss.detach(), 0., 1, 158) for loss in terms]
                self.loss_components = {"decoder_mse": terms.mean().detach()}
                return terms.mean()

        acceler = SimpleNamespace(backward=lambda value: value.backward())
        left, right = Stub(), Stub()
        first, _ = backward_training_batch(left, ({"value": 1.}, {"value": 2.}), acceler,
                                           loss_micro_batch_size=1, padding_scale=4 / 3)
        second, _ = backward_training_batch(right, ({"value": 3.}, {"value": 99., "_training_padding": True}),
                                            acceler, loss_micro_batch_size=1, padding_scale=4 / 3)
        self.assertEqual((len(first), len(second)), (2, 1))
        torch.testing.assert_close((left.weight.grad + right.weight.grad) / 2, torch.tensor(2.))

    def test_preflight_reservation_preserves_first_adamw_update(self):
        original = torch.tensor([1., 2.], dtype=torch.bfloat16)
        lazy, reserved = (torch.nn.Parameter(original.clone()) for _ in range(2))
        opts = {"lr": .001, "weight_decay": .01, "ema_decay": .995}
        expected, preflight = BF16AdamW([lazy], **opts), BF16AdamW([reserved], **opts)
        preflight.reserve_state_for_preflight()
        for parameter, optimizer in ((lazy, expected), (reserved, preflight)):
            parameter.grad = torch.tensor([.3, .5], dtype=torch.bfloat16)
            torch.manual_seed(42)
            optimizer.step()
        torch.testing.assert_close(lazy, reserved, rtol=0, atol=0)
        for name in ("exp_avg", "exp_avg_sq", "ema"):
            torch.testing.assert_close(expected.state[lazy][name], preflight.state[reserved][name], rtol=0, atol=0)

    def test_metrics_allow_a_rank_with_only_padding(self):
        def gather(parts):
            loss, counts = parts
            self.assertEqual(counts.tolist(), [[0, 0, 0]])
            peer_loss = torch.tensor([[4., 4., 0., 1.]])
            peer_counts = torch.tensor([[2, 2, 316]])
            return torch.cat((loss, peer_loss)), torch.cat((counts, peer_counts))

        metrics = collect_step_metrics(SimpleNamespace(device=torch.device("cpu"), gather=gather), [], torch.tensor(1.))
        self.assertEqual((metrics["samples"], metrics["frames"], metrics["bridge_loss"]), (2, 316, 2.))

    def test_validation_scores_full_only(self):
        config = load_large_config(DEFAULT_CONFIG)
        model = SimpleNamespace(
            pipe=SimpleNamespace(device=torch.device("cpu")),
            train=lambda: None, eval=lambda: None, eval_conditioning_encoders=lambda: None,
        )

        def score(_model, _cfg, _case, *, frame_range, scores):
            scores.update(reference="rgb.png", p=0., latent_loss=.2, rgb_l1=.1, decoder_mse=.01)
            return [frame_range]

        def gather(results, local):
            results[0] = local

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = ("magpie/sample", root / "sample", None, "graybox")
            checkpoint = root / "step-000100"
            with (
                patch("train_large.dist.get_rank", return_value=0),
                patch("train_large.dist.get_world_size", return_value=1),
                patch("train_large.dist.broadcast_object_list"),
                patch("train_large.dist.barrier"),
                patch("train_large.dist.all_gather_object", side_effect=gather),
                patch("train_large.torch.cuda.reset_peak_memory_stats"),
                patch("train_large.check_memory_budget", return_value={}),
                patch("train_large.render_validation_case", side_effect=score),
                patch("train_large.save_video", side_effect=lambda _frames, path, **unused: Path(path).touch()),
            ):
                validate(model, config, [case], checkpoint)
            meta = json.loads((root / "validation/step-000100/cases.json").read_text())
            self.assertEqual(meta["frames"], 158)
            self.assertNotIn("short_cases",meta)
            self.assertEqual(meta["cases"][0]["metrics"]["decoder_mse"],.01)


if __name__ == "__main__":
    unittest.main()
