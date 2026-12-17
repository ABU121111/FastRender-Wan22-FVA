import json
from pathlib import Path
from unittest import TestCase, skipUnless

from PIL import Image
import torch
from mask_bridge import pixel_l1
from mask_conditions import masked_mse, pack_slots, replace_known, sample_frames, supervision
from video_dists import FrozenDISTS, video_dists


class MaskTests(TestCase):
    def test_counts(self):
        counts=set()
        for i in range(9600):
            x,y=[sample_frames(str(i),epoch,42) for epoch in (0,1)]
            self.assertNotEqual(len(x),len(y))
            self.assertEqual(y,sample_frames(str(i),1,42))
            for refs in (x,y):
                self.assertEqual(refs[0],0)
                self.assertEqual(len(set(refs)),len(refs))
                self.assertLess(max(refs),158)
                counts.add(len(refs))
        self.assertEqual(counts,set(range(1,7)))

    def test_masks_gradients_and_tail(self):
        ids,w=supervision(158,161,(0,6,37,157),'cpu')
        self.assertEqual(len(ids),154)
        self.assertEqual(w.sum().item(),37)
        self.assertEqual(torch.where(w==0)[0].tolist(),[0,2,10,40])
        self.assertEqual(supervision(158,161,(0,),'cpu')[1].sum().item(),39.25)
        latent=torch.ones(1,2,41,1,1,requires_grad=True)
        masked_mse(latent,torch.zeros_like(latent),w).backward()
        self.assertEqual(latent.grad[:,:,w==0].abs().sum().item(),0)
        x=torch.ones(1,3,161,2,2,requires_grad=True)
        pixel_l1(x,torch.zeros_like(x),ids).backward()
        self.assertEqual(x.grad[:,:, [0,6,37,157,158,159,160]].count_nonzero().item(),0)
        self.assertTrue((x.grad[:,:, [5,7,8]]>0).all())

    def test_labels_and_slots(self):
        anchor=torch.ones(1,48,1,2,2)
        x=pack_slots({6:anchor*3,8:anchor*2,157:anchor},anchor,41)
        self.assertEqual(tuple(x.shape),(1,196,40,2,2))
        self.assertEqual(x[0,192:,1,0,0].tolist(),[0.,1.,0.,1.])
        self.assertTrue((x[0,48:96,1]==3).all())
        self.assertTrue((x[0,144:192,1]==2).all())
        self.assertEqual(x[0,192:,39,0,0].tolist(),[1.,0.,0.,0.])
        self.assertEqual(x[:,:,0].count_nonzero().item(),0)

    def test_exact_rgb_replacement(self):
        frame=Image.new("RGB",(3,2),(137,29,3))
        pred=[Image.new("RGB",(3,2)) for _ in range(3)]
        out=replace_known(pred,{0:frame,2:frame})
        self.assertEqual(out[0].tobytes(),frame.tobytes())
        self.assertEqual(out[1].tobytes(),pred[1].tobytes())
        self.assertEqual(out[2].tobytes(),frame.tobytes())


@skipUnless(Path("models/vgg16.pth").is_file() and Path("models/dists.pt").is_file(),"local DISTS weights")
class PerceptionTests(TestCase):
    def test_dists_values_and_input_gradients(self):
        opts=json.loads(Path("configs/train_maskdists.json").read_text())["curriculum"]["stage2"]["dists"]
        d=FrozenDISTS(opts,'cpu')
        torch.manual_seed(555)
        x=torch.rand(1,3,5,48,64).requires_grad_()
        y=torch.rand_like(x)
        indices=[1,2,4]
        score,parts=video_dists(x,y,indices,d)
        grad,=torch.autograd.grad(score,x)
        whole=d(x[0].transpose(0,1)[indices],y[0].transpose(0,1)[indices]).mean(0)
        direct,=torch.autograd.grad(whole.sum(),x)
        torch.testing.assert_close(parts,whole,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(grad,direct,atol=1e-6,rtol=1e-4)
        self.assertEqual(grad[:,:,[0,3]].count_nonzero().item(),0)
        self.assertGreater(grad.norm().item(),0)
        self.assertEqual(video_dists(y,y,indices,d)[0].item(),0)



class DecoderTests(TestCase):
    def test_shared_middle_and_causal_gradients(self):
        from types import SimpleNamespace
        from diffsynth.models.wan_video_vae import VideoVAE38_
        from gpu_vae_recompute import decode_gpu_for_loss, decoder_middle

        torch.manual_seed(326)
        net = VideoVAE38_(dim=4,dec_dim=4,z_dim=48,num_res_blocks=1).eval().requires_grad_(False)
        vae = SimpleNamespace(model=net,scale=[torch.zeros(48),torch.ones(48)])
        z = torch.randn(1,48,5,2,4,requires_grad=True)
        taps = []
        hook = net.decoder.middle[-1].register_forward_hook(lambda m,args,out: taps.append(out[0]))
        direct = net.decode(z,vae.scale).clamp(-1,1)
        hook.remove()
        middle = torch.cat(taps,dim=2)
        (direct.square().mean()+middle.square().mean()).backward()
        grad = z.grad.clone()
        z.grad = None
        raw,features = decode_gpu_for_loss(vae,z,'cpu',replay_cache=False,chunk_size=2,
                                           retain_lowres_stages=1,return_middle=True)
        torch.testing.assert_close(raw,direct,atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(features,middle,atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(decoder_middle(vae,z),features)
        (raw.square().mean()+features.square().mean()).backward()
        torch.testing.assert_close(z.grad,grad,atol=2e-6,rtol=1e-4)

    def test_cache_uses_actual_free_space(self):
        from types import SimpleNamespace
        from mask_bridge import MaskBridge
        model=SimpleNamespace(cache_tail=2,decoder_stats={"cache_group_bytes":4*1024**3},
                              cfg={"memory_limit_gib":80,"decoder_max_gpu_cache_tail":3})
        for measured,expected in ((78,2),(76,3),(62,3)):
            MaskBridge.tune_cache(model,{"gpu_estimated_peak_device_gib":measured})
            self.assertEqual(model.cache_tail,expected)
