"""Keep causal Wan VAE checkpoint inputs on the training device."""

from contextlib import nullcontext

import torch
from torch.utils.checkpoint import checkpoint

from diffsynth.models.wan_video_vae import (
    CACHE_T, CausalConv3d, Decoder3d_38, ResidualBlock, count_conv3d, patchify, unpatchify,
)


def _checkpoint_decoder_block(layer, x, cache, position, *args):
    def run(current, *previous):
        result, updated, index = layer(current, list(previous), [position], *args)
        return result, *updated, index[0]

    value, *updated, next_position = checkpoint(run, x, *cache, use_reentrant=False)
    return value, updated, next_position


def _checkpointed_decoder(decoder, x, previous_cache, first_chunk, retain_lowres_stages, *, prefix_only=False):
    """Follow Decoder3d_38.forward and checkpoint its cached blocks separately."""
    cache = list(previous_cache)
    position = 0

    def cached_conv(layer, value):
        nonlocal position
        previous = cache[position]
        saved = value[:, :, -CACHE_T:].clone()
        if saved.shape[2] < CACHE_T and previous is not None:
            saved = torch.cat((previous[:, :, -1:].to(saved.device), saved), dim=2)
        output = layer(value, previous)
        cache[position] = saved
        position += 1
        return output

    x = cached_conv(decoder.conv1, x)
    for layer in decoder.middle:
        if isinstance(layer, ResidualBlock) and not retain_lowres_stages:
            x, cache, position = _checkpoint_decoder_block(layer, x, cache, position)
        elif isinstance(layer, ResidualBlock):
            x, cache, next_position = layer(x, cache, [position])
            position = next_position[0]
        else:
            x = layer(x)
    middle = x
    if prefix_only:
        return middle, cache
    for stage, layer in enumerate(decoder.upsamples):
        if stage < retain_lowres_stages:
            x, cache, next_position = layer(x, cache, [position], first_chunk)
            position = next_position[0]
        else:
            x, cache, position = _checkpoint_decoder_block(layer, x, cache, position, first_chunk)
    for layer in decoder.head:
        x = cached_conv(layer, x) if isinstance(layer, CausalConv3d) else layer(x)
    return x, cache, middle


def _native_chunk(decoder, current, cache, first_chunk):
    rgb, updated, _ = decoder(current, feat_cache=list(cache), feat_idx=[0], first_chunk=first_chunk)
    return unpatchify(rgb, patch_size=2).clamp(-1, 1), updated


def _tensor_location(tensor):
    return tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype


class _ReplayCausalCache:
    """Save cache-slot identifiers and reconstruct the original inputs on demand."""

    def __init__(self, decoder, inputs, ranges, cache):
        self.decoder = decoder
        self.inputs = inputs.detach()
        self.ranges = ranges
        self.cache_count = len(cache)
        self.slots = {_tensor_location(value): index for index, value in enumerate(cache) if torch.is_tensor(value)}
        self.expected = sum(torch.is_tensor(value) for value in cache)
        self.saved_count = 0
        self.remaining = 0
        self.replayed = None

    def pack(self, tensor):
        slot = self.slots.get(_tensor_location(tensor))
        if slot is None:
            return None, tensor.detach()
        self.saved_count += 1
        return slot, None

    @torch.no_grad()
    def _replay(self):
        cache = [None] * self.cache_count
        for start, end in self.ranges:
            output, cache, _ = self.decoder(
                self.inputs[:, :, start:end], feat_cache=cache, feat_idx=[0], first_chunk=start == 0,
            )
            del output
        return cache

    def unpack(self, entry):
        slot, tensor = entry
        if slot is None:
            return tensor
        if self.replayed is None:
            self.replayed = self._replay()
            self.remaining = self.saved_count
        tensor = self.replayed[slot]
        self.remaining -= 1
        if self.remaining == 0:
            self.replayed = None
        return tensor


class _PinnedCachePrefetch:
    """Overlap the preceding causal group's transfer with current-group backward."""

    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.host = {}
        self.ready = {}

    def _stage(self, group):
        if group not in self.host or group in self.ready:
            return
        with torch.cuda.stream(self.stream):
            copies = [tensor.to(self.device, non_blocking=True) for tensor in self.host[group]]
            event = self.stream.record_event()
        self.ready[group] = (copies, event)

    def hooks(self, group):
        def pack(tensor):
            saved = torch.empty_like(tensor, device="cpu", pin_memory=True)
            saved.copy_(tensor, non_blocking=True)
            slots = self.host.setdefault(group, [])
            slots.append(saved)
            return len(slots) - 1

        def unpack(index):
            current = torch.cuda.current_stream(self.device)
            if not self.ready:
                self.stream.wait_stream(current)
            self._stage(group)
            copies, event = self.ready[group]
            current.wait_event(event)
            self._stage(group - 1)
            result = copies[index]
            if result is None:
                return self.host[group][index].to(self.device, non_blocking=True)
            result.record_stream(current)
            copies[index] = None
            return result

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def decode_gpu_for_loss(vae, latent, device, *, replay_cache=True, gpu_cache_tail=None, chunk_size=1,
                        retain_lowres_stages=0, prefetch_cache=False, return_middle=False, stats=None):
    """Checkpoint decoder blocks, optionally offloading earlier causal cache inputs."""
    model = vae.model
    decoder = model.decoder
    if not isinstance(decoder, Decoder3d_38):
        raise TypeError("GPU-only recomputation requires Wan 2.2 Decoder3d_38")
    if decoder.training:
        raise ValueError("Causal cache replay requires the frozen decoder in eval mode")
    z = latent.to(device)
    mean, inverse_std = (value.to(device=z.device, dtype=z.dtype) for value in vae.scale)
    x = model.conv2(z / inverse_std.view(1, model.z_dim, 1, 1, 1) + mean.view(1, model.z_dim, 1, 1, 1))
    cache = (None,) * count_conv3d(decoder)
    frames, features = [], []
    ranges = [(0, 1)] + [(start, min(start + chunk_size, x.shape[2]))
                         for start in range(1, x.shape[2], chunk_size)]
    offload = _PinnedCachePrefetch(z.device) if prefetch_cache else None
    for index, (start, end) in enumerate(ranges):
        def decode_chunk(current, *previous, first_chunk=(start == 0)):
            if torch.is_grad_enabled() or return_middle:
                retain = retain_lowres_stages if torch.is_grad_enabled() else len(decoder.upsamples)
                rgb, updated, middle = _checkpointed_decoder(decoder, current, previous, first_chunk, retain)
                rgb = unpatchify(rgb, patch_size=2).clamp(-1, 1)
            else:
                rgb, updated = _native_chunk(decoder, current, previous, first_chunk)
            if return_middle:
                return rgb, middle, *updated
            return rgb, *updated

        current = x[:, :, start:end]
        replay = _ReplayCausalCache(decoder, x, ranges[:index], cache) if replay_cache else None
        if replay is not None:
            saved = torch.autograd.graph.saved_tensors_hooks(replay.pack, replay.unpack)
        elif gpu_cache_tail is not None and index < len(ranges) - gpu_cache_tail:
            saved = offload.hooks(index) if offload is not None else torch.autograd.graph.save_on_cpu(pin_memory=True)
        else:
            saved = nullcontext()
        with saved:
            parts = checkpoint(decode_chunk, current, *cache, use_reentrant=True)
            if return_middle:
                rgb, middle, *cache = parts
                features.append(middle)
            else:
                rgb, *cache = parts
            del parts
        if replay and replay.saved_count != replay.expected:
            raise RuntimeError("Failed to record all causal cache inputs for GPU recomputation")
        frames.append(rgb)
    if stats is not None and offload is not None and offload.host:
        stats["cache_group_bytes"] = max(sum(t.nbytes for t in group) for group in offload.host.values())
    rgb = torch.cat(frames, dim=2)
    return (rgb, torch.cat(features, dim=2)) if return_middle else rgb


@torch.no_grad()
def decoder_middle(vae, z, chunk_size=2):
    """Independent GT cache, stop immediately after decoder.middle."""
    model = vae.model
    mean, inv = (v.to(z).view(1, model.z_dim, 1, 1, 1) for v in vae.scale)
    x = model.conv2(z / inv + mean)
    cache = (None,) * count_conv3d(model.decoder)
    features = []
    for start in [0, *range(1, x.shape[2], chunk_size)]:
        current = x[:, :, start:start + (chunk_size if start else 1)]
        feature, cache = _checkpointed_decoder(model.decoder, current, cache, start == 0, 1, prefix_only=True)
        features.append(feature)
    return torch.cat(features, 2)


@torch.no_grad()
def encode_vae_video(vae, video, device, chunk_size=1):
    """Retain the first frame and batch consecutive four-frame encoder units."""
    if chunk_size == 1:
        return vae.single_encode(video, device)
    model = vae.model
    x = patchify(video.to(device), patch_size=2)
    cache = [None] * count_conv3d(model.encoder)
    first, cache, _ = model.encoder(x[:, :, :1], feat_cache=cache, feat_idx=[0])
    chunks = [first]
    stride = 4 * chunk_size
    for start in range(1, x.shape[2], stride):
        output, cache, _ = model.encoder(x[:, :, start:start + stride], feat_cache=cache, feat_idx=[0])
        chunks.append(output)
    mean = model.conv1(torch.cat(chunks, dim=2)).chunk(2, dim=1)[0]
    shift, multiplier = (value.to(mean).view(1, model.z_dim, 1, 1, 1) for value in vae.scale)
    return (mean - shift) * multiplier
