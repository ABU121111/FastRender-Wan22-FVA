"""BF16 rotary embeddings and fused attention for Wan TI2V."""

from types import MethodType

from diffsynth.models.wan_video_dit import DiTBlock, set_to_torch_norm, sinusoidal_embedding_1d
from diffsynth.models.wan_video_vae import AttentionBlock, Upsample
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class WanSDPAttention(nn.Module):
    """Use BF16 FlashAttention for CUDA Wan DiT attention."""

    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, q, k, v):
        q, k, v = (x.unflatten(-1, (self.num_heads, -1)).transpose(1, 2) for x in (q, k, v))
        if q.is_cuda:
            if any(x.dtype != torch.bfloat16 for x in (q, k, v)):
                raise TypeError("Wan FlashAttention requires BF16 Q, K and V")
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                output = F.scaled_dot_product_attention(q, k, v)
        else:
            output = F.scaled_dot_product_attention(q, k, v)
        return output.transpose(1, 2).flatten(2)


def rotary_embedding(x, freqs, num_heads):
    real, imag = x.reshape(*x.shape[:2], num_heads, -1, 2).unbind(-1)
    cosine, sine = freqs.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cosine - imag * sine, imag * cosine + real * sine), dim=-1).flatten(2)


def wan_self_attention(self, x, freqs):
    q = rotary_embedding(self.norm_q(self.q(x)), freqs, self.num_heads)
    k = rotary_embedding(self.norm_k(self.k(x)), freqs, self.num_heads)
    return self.o(self.attn(q, k, self.v(x)))


def compact_dit_block(self, x, context, t_mod, freqs, t_mod_seq=None):
    if t_mod_seq is None or t_mod_seq.shape[1] == x.shape[1]:
        return DiTBlock.forward(self, x, context, t_mod, freqs, t_mod_seq=t_mod_seq)
    frames = t_mod_seq.shape[1]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        self.modulation.to(t_mod_seq) + t_mod_seq
    ).unbind(2)

    def modulate(value, shift, scale):
        value = value.unflatten(1, (frames, -1))
        return (value * (1 + scale[:, :, None, :]) + shift[:, :, None, :]).flatten(1, 2)

    def gated_add(value, residual, gate):
        residual = residual.unflatten(1, (frames, -1))
        return value + (gate[:, :, None, :] * residual).flatten(1, 2)

    x = gated_add(x, self.self_attn(modulate(self.norm1(x), shift_msa, scale_msa), freqs), gate_msa)
    if context.shape[1] == 1 and not self.cross_attn.has_image_input:
        # A singleton softmax always returns its value. Keep the mathematically zero
        # Q/K parameter gradients so AdamW and EMA still see those parameters.
        unused = (self.norm3, self.cross_attn.q, self.cross_attn.k, self.cross_attn.norm_q, self.cross_attn.norm_k)
        zero = sum(param.reshape(-1)[0] for module in unused for param in module.parameters()) * 0
        x = x + (self.cross_attn.o(self.cross_attn.v(context)) + zero)
    else:
        x = x + self.cross_attn(self.norm3(x), context)
    return gated_add(x, self.ffn(modulate(self.norm2(x), shift_mlp, scale_mlp)), gate_mlp)


def configure_wan_bf16(dit, *, compact_time=False):
    # Use the same position frequencies as Wan without promoting full q/k
    # activations to complex128 for every block.
    dit.freqs = tuple(torch.view_as_real(table).flatten(-2).to(torch.bfloat16) for table in dit.freqs)
    set_to_torch_norm([dit])
    dit.fastrender_compact_time = compact_time
    if compact_time:
        # The Wan schedule is bounded by 660. Build the exact BF16 embedding
        # constants once so the training forward needs only integer indexing.
        last = torch.tensor(660, dtype=torch.bfloat16).view(torch.int16).item()
        times = torch.arange(last + 1, dtype=torch.int16).view(torch.bfloat16)
        version = sinusoidal_embedding_1d(dit.freq_dim, times).to(device=next(dit.parameters()).device)
        dit.register_buffer("fastrender_time_embeddings", version, persistent=False)
    for block in dit.blocks:
        for attention in (block.self_attn, block.cross_attn):
            attention.attn = WanSDPAttention(attention.num_heads)
        block.self_attn.forward = MethodType(wan_self_attention, block.self_attn)
        if compact_time:
            block.forward = MethodType(compact_dit_block, block)


def wan_vae_attention_bf16(self, x):
    if not x.is_cuda:
        return AttentionBlock.forward(self, x)
    if x.dtype != torch.bfloat16:
        raise TypeError("Wan VAE attention requires BF16")
    # Wan VAE has a single wide head (640/1024 channels). The A800
    # FlashAttention kernel only handles heads up to 256 channels.
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return AttentionBlock.forward(self, x)


def configure_vae_bf16(vae):
    # PyTorch 2.10 supports the BF16 nearest-exact operation directly.
    for layer in vae.modules():
        if isinstance(layer, Upsample):
            layer.forward = MethodType(nn.Upsample.forward, layer)
        elif isinstance(layer, AttentionBlock):
            layer.forward = MethodType(wan_vae_attention_bf16, layer)
