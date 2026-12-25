"""Regression checks for the production FVA path, without model downloads."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from diffsynth.models.wan_video_dit import WanModel

from bf16_adamw import BF16AdamW
from forward_precision import configure_wan_bf16
from fva import alignment_loss, change_statistics, sample_indices, teacher_input, token_weights
from fva_bridge import FVABridge, calibrate_alignment
from large_dit import GIB, check_memory_budget, configure_memory_budget
from mask_bridge import calibrate
from training_recovery import config_signature, load_training_state, matches_training_config, training_state_path
from solar_pairs import segment_ranges
from train_large import DEFAULT_CONFIG, LEGACY_CONFIG, load_large_config


class FVATests(TestCase):
    def test_curriculum(self):
        short, full = (load_large_config(DEFAULT_CONFIG, s) for s in ("stage1", "stage2"))
        self.assertEqual(segment_ranges(158, short["segments_per_video"]),
                         ((0, 32), (32, 63), (63, 95), (95, 126), (126, 158)))
        self.assertEqual((short["frames"], full["frames"]), (33, 161))
        self.assertEqual(Path(full["init_dit"]), Path(short["output_dir"]) / "last")
        mask = load_large_config(LEGACY_CONFIG, "stage2")
        for cfg, size in ((short, 48000), (full, 20997)):
            self.assertEqual(cfg["max_steps"], ((size + 15) // 16) * cfg["epochs"])
            self.assertEqual(cfg["fva"]["layers"], [8, 16, 24])
            self.assertEqual(cfg["latent_weight"], 1)
            self.assertEqual(cfg["fva_ratio"], 0.2)
            self.assertNotIn("fva_weight", cfg)
            for name in ("vae_encoder_chunk_size", "decoder_chunk_size", "decoder_gpu_cache_tail",
                         "decoder_max_gpu_cache_tail", "decoder_retain_lowres_stages", "decoder_prefetch_cache"):
                self.assertEqual(cfg[name], mask[name], name)
            self.assertEqual(cfg["dists"]["microbatch"], mask["dists"]["microbatch"])
            self.assertEqual(cfg["fva"]["stride"], 16)
            self.assertTrue(cfg["checkpoint_endpoint"])
            self.assertEqual(cfg["memory_limit_gib"], "auto")
            self.assertEqual(cfg["allocator_reserve_gib"], 0)

    def test_auto_memory_uses_entire_current_device(self):
        cfg = load_large_config(DEFAULT_CONFIG)
        with patch("torch.cuda.get_device_properties") as props, \
                patch("torch.cuda.set_per_process_memory_fraction") as fraction:
            for rank, capacity in enumerate((23.5, 79.1875, 94, 141)):
                device = torch.device("cuda", rank)
                props.return_value.total_memory = int(capacity * GIB)
                limit = configure_memory_budget(device, cfg["memory_limit_gib"],
                                                reserve_gib=cfg["allocator_reserve_gib"])
                props.assert_called_with(device)
                fraction.assert_called_with(1.0, device)
                self.assertEqual(limit, capacity)
            self.assertEqual(configure_memory_budget(device, 80), 80)
            fraction.assert_called_with(80 / capacity, device)

    def test_cache_headroom_uses_per_rank_capacity(self):
        # Local card peaks at 23 of 24 GiB, peer peaks at 85 of 96 GiB.
        def reduce(values, op):
            peer = torch.tensor([84, 85, 85, -11, 0]) * GIB
            values.copy_(torch.maximum(values, peer))

        with patch("torch.cuda.mem_get_info", return_value=(GIB, 24 * GIB)), \
                patch("torch.cuda.memory_reserved", return_value=23 * GIB), \
                patch("torch.cuda.max_memory_reserved", return_value=23 * GIB), \
                patch("torch.cuda.max_memory_allocated", return_value=22 * GIB), \
                patch("torch.distributed.all_reduce", side_effect=reduce):
            metrics = check_memory_budget("cpu", 24)
            self.assertEqual(metrics["gpu_min_headroom_gib"], 1)
            self.assertEqual(metrics["gpu_estimated_peak_device_gib"], 85)
            with self.assertRaises(torch.OutOfMemoryError):
                check_memory_budget("cpu", 21)

    def test_resume_accepts_previous_memory_settings_only(self):
        cfg = load_large_config(DEFAULT_CONFIG, "stage2")
        previous = dict(cfg, vae_encoder_chunk_size=1, decoder_chunk_size=1, decoder_gpu_cache_tail=0,
                        decoder_max_gpu_cache_tail=0, decoder_retain_lowres_stages=0,
                        decoder_prefetch_cache=False, dists=dict(cfg["dists"], microbatch=1))
        signature = config_signature(previous)
        self.assertTrue(matches_training_config(signature, cfg))
        self.assertFalse(matches_training_config(signature, dict(cfg, fva_weight=.4)))

    def test_calibration_uses_per_clip_median_and_restores_weight(self):
        cfg = load_large_config(DEFAULT_CONFIG, "stage1")
        model = Mock()
        model.alignment_norms.return_value = torch.tensor([2., 8.])

        def gather(rows, local):
            for index, row in enumerate(rows):
                row.copy_(local)
                if index == 7:
                    row[0, 1] = 800.  # One outlier should not change the median.

        with TemporaryDirectory() as tmp, patch("torch.distributed.get_rank", return_value=0), \
                patch("torch.distributed.get_world_size", return_value=8), \
                patch("torch.distributed.all_gather", side_effect=gather), patch("torch.distributed.barrier"):
            out = Path(tmp)
            calibrate_alignment(model, list(range(40)), cfg, out, False)
            self.assertAlmostEqual(cfg["fva_weight"], .05)
            report = json.loads((out / "fva_calibration.json").read_text())
            self.assertEqual(report["target_ratio"], .2)
            self.assertAlmostEqual(report["weighted_ratios_to_l1"][0], .2)
            checkpoint = out / "step-000010"
            checkpoint.mkdir()
            torch.save(dict(step=10, world_size=1, optimizer=[], config_signature=config_signature(cfg),
                            fva_weight=cfg.pop("fva_weight")), training_state_path(checkpoint, 0))
            load_training_state(checkpoint, Mock(), cfg, step=10, rank=0, world_size=1)
            calibrate_alignment(model, [], cfg, out, False)
            model.alignment_norms.assert_called_once()
            self.assertAlmostEqual(cfg["fva_weight"], .05)

    def test_fixed_weight_checkpoint_needs_new_calibration(self):
        cfg = load_large_config(DEFAULT_CONFIG, "stage2")
        previous = dict(cfg, fva_weight=.2)
        previous.pop("fva_ratio")
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "step-000010"
            checkpoint.mkdir()
            torch.save(dict(step=10, world_size=1, optimizer=[], config_signature=config_signature(previous)),
                       training_state_path(checkpoint, 0))
            load_training_state(checkpoint, Mock(), cfg, step=10, rank=0, world_size=1)
            self.assertNotIn("fva_weight", cfg)

    def test_legacy_calibration_restores_only_visual_weights(self):
        cfg = load_large_config(DEFAULT_CONFIG, "stage1")
        cfg["resume_step"] = 100
        previous = dict(cfg, visual_weights=[.4, .05], fva_weight=.007, fva_ratio=.1,
                        curriculum=cfg["curriculum"].copy())
        for stage in ("stage1", "stage2"):
            previous["curriculum"][stage] = dict(cfg["curriculum"][stage], fva_ratio=.1)
        with TemporaryDirectory() as tmp, patch("torch.distributed.get_rank", return_value=0), \
                patch("torch.distributed.get_world_size", return_value=1):
            out = Path(tmp)
            checkpoint = out / "step-000100"
            checkpoint.mkdir()
            (out / "fva_weights.json").write_text(json.dumps({"weights": [.4, .05, .007]}))
            torch.save(dict(step=100, world_size=1, optimizer=[], config_signature=config_signature(previous)),
                       training_state_path(checkpoint, 0))
            calibrate(Mock(), [], cfg, out, False)
            load_training_state(checkpoint, Mock(), cfg, step=100, rank=0, world_size=1)
            self.assertEqual(cfg["visual_weights"], [.4, .05])
            self.assertNotIn("fva_weight", cfg)
            with self.assertRaises(ValueError):
                load_training_state(checkpoint, Mock(), dict(cfg, seed=999), step=100, rank=0, world_size=1)

    def test_mixture_and_sampled_future(self):
        proxy = torch.zeros(1, 48, 41, 48, 84)
        anchor = proxy[:, :, :1] + 2
        for ratio in (.5, .6, .75):
            mixed, time = teacher_input(proxy, torch.ones_like(proxy), anchor, ratio)
            torch.testing.assert_close(mixed[:, :, :1], anchor)
            torch.testing.assert_close(mixed[:, :, 1:], proxy[:, :, 1:] + (1 - ratio))
            self.assertEqual(time.item(), 660)
        indices = sample_indices(proxy, 16)
        self.assertEqual(indices.numel(), 2520)
        self.assertEqual(torch.bincount(indices // 1008).tolist(), [0] + [63] * 40)

    def test_change_weights_exclude_anchor_and_discount_tail(self):
        y = torch.full((1, 3, 6, 32, 64), -1.)
        y[:, :, 1:, :, 32:] = 1.
        changes, error = change_statistics(torch.zeros_like(y), y, y[:, :, :1])
        self.assertEqual(error.item(), 1)
        weights = token_weights(torch.arange(2, 6), changes, torch.tensor([0., 1., .25]), 2)
        self.assertEqual(weights.tolist(), [1., 3., .25, .75])
        target = torch.randn(1, 4, 16, requires_grad=True)
        pred = torch.randn_like(target, requires_grad=True)
        loss = alignment_loss([pred], [target], weights)
        torch.testing.assert_close(loss, alignment_loss([pred + 7], [target - 3], weights))
        loss.backward()
        self.assertIsNone(target.grad)
        self.assertGreater(pred.grad.norm(), 0)

    def test_seeded_teacher_and_exception_safe_swap(self):
        p = nn.Parameter(torch.ones(7, dtype=torch.bfloat16))
        opt = BF16AdamW([p], lr=0, weight_decay=0, ema_decay=.5, chunk_size=3)
        opt.initialize_ema()
        with torch.no_grad():
            p.fill_(3)
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with opt.ema_parameters(swap=True):
                self.assertTrue((p == 1).all())
                raise RuntimeError("stop")
        self.assertTrue((p == 3).all())
        p.grad = torch.zeros_like(p)
        opt.step()
        with opt.ema_parameters(swap=True):
            self.assertTrue((p == 2).all())
        self.assertTrue((p == 3).all())

    def test_wan_teacher_early_exit_online_gradients_and_render_equivalence(self):
        torch.manual_seed(42)
        dit = WanModel(dim=24, in_dim=4, ffn_dim=48, out_dim=4, text_dim=8, freq_dim=8,
                       eps=1e-6, patch_size=(1, 2, 2), num_heads=1, num_layers=25,
                       has_image_input=False, seperated_timestep=True, require_vae_embedding=False,
                       require_clip_embedding=False, fuse_vae_embedding_in_latents=True).bfloat16()
        configure_wan_bf16(dit, compact_time=True)
        bridge = FVABridge.__new__(FVABridge)
        nn.Module.__init__(bridge)
        bridge.cfg = load_large_config(DEFAULT_CONFIG)
        bridge.cfg["fva"]["stride"] = 2
        bridge.training_heads = True
        bridge.bridge_start_time = .66
        bridge.denoiser = bridge.make_denoiser(dit)
        for i, block in enumerate(dit.blocks):
            dit.blocks[i] = checkpoint_wrapper(block)
        for key, head in dit.fva_heads.items():
            dit.fva_heads[key] = checkpoint_wrapper(head)
        bridge.optimizer = BF16AdamW(dit.parameters(), lr=1e-5, weight_decay=0, ema_decay=.995)
        proxy = torch.randn(1, 4, 3, 4, 4, dtype=torch.bfloat16)
        truth = torch.randn_like(proxy)
        anchor = truth[:, :, :1]
        context = proxy.new_zeros(1, 1, 8)
        bridge.training_latents = lambda pairs: (proxy, truth, anchor, context)
        captured = []
        hooks = [dit.blocks[i-1].register_forward_hook(
            lambda module, args, output: captured.append(output.detach())) for i in (8, 16, 24)]
        calls = []
        handle = dit.blocks[-1].register_forward_hook(lambda *args: calls.append(1))
        inputs, _, targets, _ = bridge.prepare_alignment({})
        self.assertEqual(calls, [])
        self.assertEqual(len(targets), 3)
        self.assertFalse(hasattr(dit, "ref_embed"))
        self.assertEqual(tuple(dit.fva_heads.keys()), ("8", "16", "24"))
        for hook in hooks:
            hook.remove()
        for target, hidden in zip(targets, captured, strict=True):
            self.assertEqual(target.shape, (1, 4, 24))
            torch.testing.assert_close(target, hidden.index_select(1, inputs[-1]), rtol=0, atol=0)
        self.assertFalse(any(t.requires_grad for t in targets))
        z, predictions = bridge.online(inputs)
        self.assertEqual(calls, [1])
        handle.remove()
        with torch.no_grad():
            torch.testing.assert_close(z, bridge.endpoint(proxy, anchor, context, None), rtol=0, atol=0)
        torch.testing.assert_close(z[:, :, :1], anchor)
        alignment_loss(predictions, targets, torch.ones(4)).backward()
        for head in dit.fva_heads.values():
            self.assertGreater(next(head.parameters()).grad.norm(), 0)
        self.assertGreater(dit.patch_embedding.weight.grad.norm(), 0)
