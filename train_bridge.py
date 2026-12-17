"""Paired proxy-to-RGB bridge on stock Wan2.2 TI2V-5B."""

import json
from pathlib import Path

import numpy as np
import torch

from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

from forward_precision import configure_vae_bf16, configure_wan_bf16
from gpu_vae_recompute import encode_vae_video
from prompt_rewrite import format_proxy_prompt, read_prompt_index, tokenize_prompt_batch
from proxy_types import validate_proxy_type
from solar_pairs import SolarPairs, curriculum_records, segment_ranges


def fix_reference(latent, reference):
    return torch.cat((reference, latent[:, :, 1:]), dim=2)


def preprocess_rgb_video(frames, device, dtype):
    pixels = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames]))
    pixels = pixels.to(device=device).to(dtype=dtype).mul_(2 / 255).sub_(1)
    return pixels.permute(3, 0, 1, 2).unsqueeze(0)


def endpoint_loss(prediction, target, model_frames, frame_counts):
    # The first latent is fixed, and the last latent covers up to four real frames.
    error = (prediction[:, :, 1:] - target[:, :, 1:]).square()
    full, last = error[:, :, :-1], error[:, :, -1:]
    weights = error.new_tensor([(4 - (model_frames - count)) / 4 for count in frame_counts])
    latent_axes = (1, 2, 3, 4)
    numerator = full.sum(dim=latent_axes) + weights * last.sum(dim=latent_axes)
    denominator = full[0].numel() + weights * last[0].numel()
    return (numerator / denominator).mean()


def load_config(path, stage=None):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("default_proxy_type") is not None:
        validate_proxy_type(cfg["default_proxy_type"])
    stage = stage or cfg.get("default_stage")
    if stage is None:
        return cfg

    curriculum = cfg.get("curriculum")
    if curriculum is None:
        raise ValueError("Training with --stage needs a curriculum in the config")
    if stage not in curriculum:
        raise ValueError(f"Stage {stage!r} is not configured")
    cfg.update(curriculum[stage])
    cfg["stage"] = stage
    return cfg


def validate_video_shape(cfg):
    if cfg["frames"] < 5 or cfg["frames"] % 4 != 1 or cfg["width"] % 32 or cfg["height"] % 32:
        raise ValueError("Wan2.2 TI2V requires 4k+1 frames and spatial dimensions divisible by 32")
    source = cfg.get("source_frames", cfg["frames"])
    ranges = segment_ranges(source, cfg.get("segments_per_video", 1))
    lengths = (end - start for start, end in ranges)
    if any(length < 2 or not 0 <= cfg["frames"] - length <= 3 for length in lengths):
        raise ValueError("Every clip needs at least two real frames and zero to three padded frames")


class ProxyBridge(DiffusionTrainingModule):
    def __init__(self, cfg, device):
        super().__init__()
        self.bridge_start_time = cfg.get("bridge_start_time", 1.0)
        if not 0 < self.bridge_start_time <= 1:
            raise ValueError("bridge_start_time must be in (0, 1]")
        self.use_text_conditioning = cfg.get("use_text_conditioning", True)
        if self.use_text_conditioning and cfg.get("prompt_index"):
            header = read_prompt_index(cfg["prompt_index"], header_only=True)
            self.prompt_padding_floor = header["rewritten"]["max_tokens"]
        else:
            self.prompt_padding_floor = 512
        root = Path(cfg["model_dir"])
        index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())
        shards = sorted(set(index["weight_map"].values()))
        models = [
            ModelConfig(path=[str(root / name) for name in shards]),
            ModelConfig(path=str(root / "Wan2.2_VAE.pth")),
        ]
        tokenizer = None
        if self.use_text_conditioning:
            models.append(ModelConfig(path=str(root / "models_t5_umt5-xxl-enc-bf16.pth")))
            tokenizer = ModelConfig(path=str(root / "google" / "umt5-xxl"))
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=models,
            tokenizer_config=tokenizer,
            redirect_common_files=False,
        )
        self.pipe.freeze_except([])
        configure_wan_bf16(self.pipe.dit, compact_time=cfg.get("compact_wan_timestep", False))
        configure_vae_bf16(self.pipe.vae)
        self.context_width = self.pipe.dit.text_embedding[0].in_features
        self.model_frames = cfg["frames"]
        self.encoder_chunk_size = cfg.get("vae_encoder_chunk_size", 1)

    @torch.no_grad()
    def encode_batch(self, videos, *, model_frames=None):
        encoded = []
        for frames in videos:
            if model_frames is not None:
                # Wan's causal VAE consumes one initial frame, then groups of four.
                padding = model_frames - len(frames)
                if not 0 <= padding <= 3:
                    raise ValueError(f"Cannot pad {len(frames)} real frames to {model_frames} frames")
                frames = frames + [frames[-1]] * padding
            pixels = preprocess_rgb_video(frames, self.pipe.device, self.pipe.torch_dtype)
            encoded.append(encode_vae_video(self.pipe.vae, pixels, self.pipe.device, self.encoder_chunk_size)[0])
        return torch.stack(encoded)

    @torch.no_grad()
    def conditions(self, proxies, references, prompts, *, model_frames):
        proxy = self.encode_batch(proxies, model_frames=model_frames)
        reference = self.encode_batch(([frame] for frame in references))
        if not self.use_text_conditioning:
            return proxy, reference, proxy.new_zeros((len(proxies), 1, self.context_width))
        ids, mask = tokenize_prompt_batch(self.pipe.tokenizer, prompts, self.prompt_padding_floor)
        ids, mask = ids.to(self.pipe.device), mask.to(self.pipe.device)
        context = self.pipe.text_encoder(ids, mask)
        context = context.masked_fill(~mask.bool().unsqueeze(-1), 0)
        return proxy, reference, context

    def batch_conditions(self, pairs):
        prompts = None
        if self.use_text_conditioning:
            prompts = [format_proxy_prompt(pair["prompt"], pair.get("proxy_type")) for pair in pairs]
        return self.conditions(
            [pair["proxy"] for pair in pairs], [pair["reference"] for pair in pairs],
            prompts, model_frames=self.model_frames,
        )

    def eval_conditioning_encoders(self):
        self.pipe.vae.eval()
        if self.pipe.text_encoder is not None:
            self.pipe.text_encoder.eval()

    @torch.no_grad()
    def training_latents(self, pairs):
        source, reference, context = self.batch_conditions(pairs)
        target = self.encode_batch(
            (pair["target"] for pair in pairs), model_frames=self.model_frames,
        )
        if source.shape != target.shape or reference.shape != target[:, :, :1].shape:
            raise ValueError(f"Source/target/reference latent shape mismatch for {[pair['id'] for pair in pairs]}")
        return source, target, reference, context

    @torch.no_grad()
    def render(self, proxy, reference, prompt, steps, *, proxy_type=None):
        # Validation uses the full held-out clip, including during short-window training.
        render_frames = 1 + 4 * ((len(proxy) - 1 + 3) // 4)
        prompts = [format_proxy_prompt(prompt, proxy_type)] if self.use_text_conditioning else None
        source, anchor, context = self.conditions(
            [proxy], [reference], prompts, model_frames=render_frames,
        )
        prediction = self.endpoint(source, 0.0, anchor, context)
        video = self.pipe.vae.decode(prediction, device=self.pipe.device, tiled=False)
        return self.pipe.vae_output_to_video(video[:, :, :len(proxy)])


def collate_pairs(rows):
    return tuple(rows)


def setup_data(cfg):
    use_text = cfg.get("use_text_conditioning", True)
    prompts = read_prompt_index(cfg["prompt_index"]) if use_text and cfg.get("prompt_index") else None
    data = SolarPairs(
        cfg["dataset_dir"], cfg["selected_shards"], cfg.get("source_frames", cfg["frames"]),
        cfg["width"], cfg["height"], cfg["fps"], require_full_clip="source_frames" in cfg,
        segments=cfg.get("segments_per_video", 1), prompts=prompts, typed_proxies=cfg.get("typed_proxies", False),
        default_proxy_type=cfg.get("default_proxy_type"), require_native_size=cfg.get("require_native_size", False),
        use_text_conditioning=use_text,
    )
    if "expected_pairs" in cfg and len(data.records) != cfg["expected_pairs"]:
        raise ValueError(f"Expected {cfg['expected_pairs']} source pairs, found {len(data.records)}")
    if cfg.get("stage"):
        curriculum = cfg["curriculum"]
        data.records = curriculum_records(
            data.records, curriculum["stage1_pairs"], curriculum["split_seed"], cfg["stage"],
        )
    return data
