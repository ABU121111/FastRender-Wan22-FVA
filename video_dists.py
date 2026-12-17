"""DISTS (Ding et al.) with frozen local weights, per-frame FP32 statistics."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.vgg import make_layers, cfgs


class L2Pool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        a = torch.tensor([.25, .5, .25])
        self.register_buffer("kernel", (a[:, None] * a[None, :]).expand(channels, 1, 3, 3).contiguous())

    def forward(self, x):
        pooled = F.conv2d(x.square(), self.kernel, stride=2, padding=1, groups=x.size(1))
        return (pooled + 1e-12).sqrt()


class FrozenDISTS(nn.Module):
    def __init__(self, opts, device):
        super().__init__()
        self.batch = opts['microbatch']
        if self.batch < 1:
            raise ValueError("DISTS microbatch must be positive")
        vgg = make_layers(cfgs["D"])
        state = torch.load(opts['vgg'], map_location="cpu", weights_only=True)
        vgg.load_state_dict({k[9:]:v for k,v in state.items() if k.startswith("features.")}, strict=True)
        del state
        for index, width in zip((4, 9, 16, 23), (64, 128, 256, 512)):
            vgg[index] = L2Pool(width)
        self.blocks = nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23], vgg[23:30]])
        self.blocks.to(device=device, dtype=torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32,
                       memory_format=torch.channels_last)
        weights = torch.load(opts["weights"], map_location="cpu", weights_only=True)
        ab = torch.stack([weights[k].flatten().float() for k in ("alpha", "beta")])
        if ab.shape != (2,1475) or not torch.isfinite(ab).all() or ab.sum() <= 0:
            raise ValueError("Invalid DISTS weights")
        self.register_buffer("ab", ab / ab.sum())
        self.register_buffer("mean", torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std", torch.tensor([.229,.224,.225])[None,:,None,None])
        self.to(device).requires_grad_(False).eval()

    def forward(self, x, y, scale=1):
        # NCHW in [-1,1]. No spatial crop or implicit resize.
        if scale != 1:
            x, y = [F.avg_pool2d(t, scale) for t in (x,y)]
        x,y = [((t.float() + 1) * .5).contiguous(memory_format=torch.channels_last) for t in (x,y)]
        dtype = next(self.blocks.parameters()).dtype
        tex, struct = 0., 0.
        start = 0
        for k in range(6):
            if k:
                if k == 1:
                    x, y = [((t - self.mean) / self.std).to(dtype) for t in (x,y)]
                x = self.blocks[k-1](x)
                with torch.no_grad():
                    y = self.blocks[k-1](y)
            end = start + x.size(1)
            a,b = self.ab[:,start:end].unbind()
            u,v = x.float(), y.float()
            mu,mv = u.mean((2,3)),v.mean((2,3))
            tex = tex + (a * (mu-mv).square() / (mu.square()+mv.square()+1e-6)).sum(1)
            # 1-S = Var(u-v)/(Var(u)+Var(v)+eps). Center first for numerical stability.
            du,dv = u-mu[:,:,None,None], v-mv[:,:,None,None]
            denom = du.square().mean((2,3)) + dv.square().mean((2,3)) + 1e-6
            struct = struct + (b * (du-dv).square().mean((2,3)) / denom).sum(1)
            start = end
        return torch.stack([tex, struct], dim=1)


class _FrameGradient(torch.autograd.Function):
    """Exactly the first derivative of the summed DISTS terms, one microbatch at a time."""
    @staticmethod
    def forward(ctx, rgb, target, indices, network, scale):
        src, dst = (t[0].transpose(0,1) for t in (rgb,target))
        gradient = torch.zeros_like(rgb) if ctx.needs_input_grad[0] else None
        values = torch.zeros(2, device=rgb.device)
        for i in range(0, len(indices), network.batch):
            ids = indices[i:i+network.batch]
            # Index only this microbatch. The decoder graph is not traversed here.
            x, y = src[ids].detach(), dst[ids].detach()
            with torch.set_grad_enabled(gradient is not None):
                parts = network(x.requires_grad_(gradient is not None), y, scale).sum(0) / len(indices)
                values.add_(parts.detach())
                if gradient is not None:
                    grad, = torch.autograd.grad(parts.sum(), x)
                    gradient[0].transpose(0,1)[ids] = grad
            del x,y,parts
        ctx.save_for_backward(gradient)
        ctx.mark_non_differentiable(values)
        return values.sum(), values

    @staticmethod
    def backward(ctx, scalar_grad, _):
        gradient, = ctx.saved_tensors
        return scalar_grad * gradient, None, None, None, None


def video_dists(rgb, target, indices, network, scale=1):
    if not indices or len(rgb) != 1 or rgb.shape != target.shape:
        raise ValueError("Need a single aligned clip and nonempty frame indices")
    return _FrameGradient.apply(rgb, target, indices, network, scale)
