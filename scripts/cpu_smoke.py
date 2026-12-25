"""Run CPU-only training logic on small real clips, without scheduling a GPU job."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from diffsynth.models.wan_video_dit import WanModel
from diffsynth.models.wan_video_vae import VideoVAE38_
from bf16_adamw import BF16AdamW
from mask_bridge import MaskBridge
from video_dists import FrozenDISTS
from forward_precision import configure_wan_bf16
from train_large import load_large_config, LEGACY_CONFIG
from train_bridge import setup_data
from mask_conditions import sample_frames


class SmallBridge(MaskBridge):
    """DiffSynth Wan modules with small randomly initialized channels; full 158-frame timeline."""
    def __init__(self,cfg):
        nn.Module.__init__(self)
        self.use_text_conditioning = False
        self.stage2 = cfg['stage'] == 'stage2'
        self.use_visual = self.stage2
        self.epoch = self.update = 0
        self.cfg = cfg
        self.cache_tail = None
        self.decoder_stats = {}
        self.context_width, self.model_frames, self.encoder_chunk_size = 8, 161, 2
        self.bridge_start_time = cfg['bridge_start_time']
        self.vae = VideoVAE38_(dim=4, dec_dim=4, z_dim=48, num_res_blocks=1).bfloat16().eval().requires_grad_(False)
        vae = SimpleNamespace(model=self.vae, scale=[torch.zeros(48), torch.ones(48)])
        self.pipe = SimpleNamespace(vae=vae, device=torch.device('cpu'), torch_dtype=torch.bfloat16)
        dit = WanModel(dim=48, in_dim=48, ffn_dim=96, out_dim=48, text_dim=8, freq_dim=8,
                       eps=1e-6, patch_size=(1, 2, 2), num_heads=2, num_layers=2,
                       has_image_input=False, seperated_timestep=True, require_vae_embedding=False,
                       require_clip_embedding=False, fuse_vae_embedding_in_latents=True).bfloat16()
        configure_wan_bf16(dit, compact_time=True)
        for i, block in enumerate(dit.blocks):
            dit.blocks[i] = checkpoint_wrapper(block)
        self.denoiser = self.make_denoiser(dit)
        self.denoiser.dit.ref_embed.requires_grad_(not self.stage2)
        self.perceptual = FrozenDISTS(cfg['dists'], 'cpu') if self.stage2 else None


def run(path):
    for stage in ('stage1','stage2'):
        torch.manual_seed(23)
        cfg = load_large_config(LEGACY_CONFIG, stage)
        cfg.update(width=64, height=32, require_native_size=False,
                   selected_shards="configs/magpie_preflight_shards.json",expected_pairs=170,
                   decoder_gpu_cache_tail=None,decoder_prefetch_cache=False)
        cfg["curriculum"]["stage1_pairs"]=80
        data=setup_data(cfg)
        model=SmallBridge(cfg)
        key=next(i for i,rec in enumerate(data.records) if len(sample_frames(rec[1],0,42))>1)
        pair=data[key]
        if model.stage2:
            model.denoiser.load_state_dict(torch.load(path, weights_only=True))
            norms=model.calibration_norms(pair)
            assert torch.isfinite(norms).all() and (norms>0).all()
            cfg["visual_weights"]=(torch.tensor([.3,.5])*norms[0]/norms[1:]).tolist()
            print('gradient calibration',norms.tolist(),cfg["visual_weights"],flush=True)
        params=[p for p in model.denoiser.parameters() if p.requires_grad]
        optimizer=BF16AdamW(params,lr=cfg["learning_rate"],weight_decay=.01,ema_decay=.995)
        before=[p.detach().clone() for p in params]
        loss=model([pair])
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        norm=torch.nn.utils.clip_grad_norm_(params,1.0)
        assert torch.isfinite(loss) and norm>0
        ref=model.denoiser.dit.ref_embed.weight
        if not model.stage2:
            assert ref.grad.norm()>0
        else:
            assert ref.grad is None
        optimizer.step()
        n=sum((p!=q).count_nonzero().item() for p,q in zip(params,before))
        assert n>0
        print(stage, pair['id'], 'loss',loss.item(),'grad',norm.item(),'updated elements',n,
              {k:float(v) for k,v in model.loss_components.items()},flush=True)
        if not model.stage2:
            assert ref.norm()>0
            torch.save(model.denoiser.state_dict(),path)


if __name__ == '__main__':
    with TemporaryDirectory() as td:
        run(Path(td)/'transfer.pt')
    print('CPU SMOKE OK (reduced channels and 64x32 spatial size, 158 real frames)')
