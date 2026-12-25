"""Per-sample Wan TI2V timesteps for full-length masked videos."""

import torch
from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d
from diffsynth.pipelines.wan_video import model_fn_wan_video


def wan_velocity(dit, latents, timestep, context, *, fuse_vae_embedding_in_latents, use_gradient_checkpointing, slots=None,
                 feature_indices=None, teacher=False):
    compact_time = getattr(dit, "fastrender_compact_time", False)
    if timestep.numel() == 1 and not compact_time:
        return model_fn_wan_video(
            dit, latents=latents, timestep=timestep, context=context,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
    if (not dit.seperated_timestep or not fuse_vae_embedding_in_latents
            or dit.has_image_input or dit.patch_size[0] != 1 or use_gradient_checkpointing):
        raise ValueError("Per-sample timesteps require the Wan TI2V DiT with block checkpointing")
    if timestep.shape != (len(latents),) or context.shape[0] != len(latents):
        raise ValueError("Expected one timestep and one context per clip")

    patches = dit.patchify(latents)
    if slots is not None:
        residual = dit.ref_embed(slots)
        patches = torch.cat((patches[:, :, :1], patches[:, :, 1:] + residual), dim=2)
    frames, height, width = patches.shape[2:]
    tokens = patches.flatten(2).transpose(1, 2).contiguous()
    spatial = height * width
    # TI2V gives all patches in the fixed first frame time zero; the other
    # patches use the clip time. Project just these two values per clip.
    times = torch.stack((torch.zeros_like(timestep), timestep), dim=1)
    if compact_time:
        indices = times.flatten().to(torch.bfloat16).view(torch.int16).long()
        time_embedding = dit.fastrender_time_embeddings.index_select(0, indices)
    else:
        time_embedding = sinusoidal_embedding_1d(dit.freq_dim, times.flatten()).to(latents.dtype)
    time = dit.time_embedding(time_embedding).unflatten(0, (len(latents), 2))
    modulation = dit.time_projection(time).unflatten(-1, (6, dit.dim))

    def spread(values):
        return torch.cat((
            values[:, :1].expand(-1, spatial, *values.shape[2:]),
            values[:, 1:].expand(-1, (frames - 1) * spatial, *values.shape[2:]),
        ), dim=1)

    freqs = torch.cat((
        dit.freqs[0][:frames].view(frames, 1, 1, -1).expand(frames, height, width, -1),
        dit.freqs[1][:height].view(1, height, 1, -1).expand(frames, height, width, -1),
        dit.freqs[2][:width].view(1, 1, width, -1).expand(frames, height, width, -1),
    ), dim=-1).reshape(frames * spatial, 1, -1).to(tokens.device)
    context = dit.text_embedding(context)
    def by_frame(values):
        return torch.cat((values[:, :1], values[:, 1:].expand(-1, frames - 1, *values.shape[2:])), dim=1)

    token_modulation = by_frame(modulation) if compact_time else spread(modulation)
    features = []
    for layer, block in enumerate(dit.blocks, 1):
        tokens = block(tokens, context, None, freqs, t_mod_seq=token_modulation)
        if feature_indices is not None and str(layer) in dit.fva_heads:
            # Post-residual hidden state of the complete block, before the next block.
            features.append(tokens.index_select(1, feature_indices))
            if teacher and len(features) == len(dit.fva_heads):
                return tuple(features)
    if compact_time:
        head = dit.head
        shift, scale = (head.modulation.unsqueeze(0).to(time) + by_frame(time).unsqueeze(2)).unbind(2)
        normalized = head.norm(tokens).unflatten(1, (frames, spatial))
        tokens = head.head((normalized * (1 + scale[:, :, None, :]) + shift[:, :, None, :]).flatten(1, 2))
    else:
        tokens = dit.head(tokens, spread(time))
    velocity = dit.unpatchify(tokens, (frames, height, width))
    if feature_indices is None:
        return velocity
    projected = tuple(head(hidden) for head, hidden in zip(dit.fva_heads.values(), features, strict=True))
    return velocity, projected
