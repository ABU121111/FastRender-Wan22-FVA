"""Offline verification with the actual pretrained Wan and VGG, using reduced spatial size.
No GPU required. Never use these coefficients as full-resolution training calibration.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import time
from train_large import load_large_config, DEFAULT_CONFIG
from train_bridge import setup_data
from mask_bridge import MaskBridge
from mask_conditions import supervision
from video_dists import FrozenDISTS

if __name__ == '__main__':
    torch.manual_seed(42)
    cfg=load_large_config(DEFAULT_CONFIG, 'stage2')
    cfg.update(width=64, height=32, require_native_size=False,
               selected_shards='configs/magpie_preflight_shards.json',expected_pairs=170,
               decoder_gpu_cache_tail=None,decoder_prefetch_cache=False)
    cfg['curriculum']['stage1_pairs']=80
    start=time.monotonic()
    pair=setup_data(cfg)[0]
    m=MaskBridge(cfg,torch.device('cpu')).eval()
    m.perceptual=FrozenDISTS(cfg['dists'],'cpu')
    m.denoiser.float().requires_grad_(False)
    m.pipe.vae.float()
    m.pipe.torch_dtype=torch.float32
    print('Pretrained DiT params',sum(p.numel() for p in m.denoiser.parameters()),'sample',pair['id'],flush=True)
    with torch.no_grad():
        z=m.predict(pair['proxy'],{0:pair['reference']}).detach()
        y=m.encode_batch([pair['target']],model_frames=m.model_frames)
    print('prediction',z.shape,z.dtype,'elapsed',time.monotonic()-start,flush=True)
    indices,w=supervision(len(pair['target']),m.model_frames,(0,),z.device)
    z.requires_grad_(True)
    rgb,bot,dis,parts=m.visual_terms(z,pair['target'],y,indices,w)
    print('L1, bottleneck, DISTS, T/S',rgb.item(),bot.item(),dis.item(),parts.tolist(),flush=True)
    grads=[]
    for i,term in enumerate((rgb,bot,dis)):
        z.grad=None
        term.backward(retain_graph=i<2)
        g=z.grad[:,:,1:].flatten().float()
        assert torch.isfinite(g).all() and g.norm()>0
        grads.append(g)
        print('endpoint grad',i,g.norm().item(),'elapsed',time.monotonic()-start,flush=True)
    norms=torch.stack([g.norm() for g in grads])
    factors=torch.tensor([.3,.5])*norms[0]/norms[1:]
    print('lambdas',factors.tolist(),'ratios',(factors*norms[1:]/norms[0]).tolist())
    unit=torch.stack([g/g.norm() for g in grads])
    print('cosine L1 B D',unit@unit.T)
    print('CPU ENDPOINT OK')
