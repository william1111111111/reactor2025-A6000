"""One follow-up calibration estimated only on training data, without a test-set parameter sweep."""
import json
import sys

import joblib
import numpy as np
import torch

from explore import OUT,PILOT,Samples,setup,baseline,Geometry,LandmarkGeometry,as_regions
from validate import correct,options,Split
from diagnostics import band_energy
from eval_full import resample,read
from paper_table2.table2 import sample_metrics,choose
from collections import defaultdict


def basis(device):
    t=torch.arange(16,device=device)[:,None]+.5
    k=torch.arange(1,16,device=device)[None]
    return (t*k*(np.pi/16)).cos()*np.sqrt(2/16)


def power(p, transform):
    return (transform.T@(p-p.mean(-2,keepdim=True))).square()


def spectral_gains(p,y,transform):
    # Nine learnable slots absorb the missing/residual spectral power of a ten-slot ensemble.
    ypow=power(y,transform).mean(0)
    anchorpow=power(p[:,0],transform).mean(0)
    genpow=power(p[:,1:],transform).mean((0,1))
    gains=torch.ones_like(ypow)
    for sl in (slice(0,3),slice(3,7),slice(7,15)):
        target=(10*ypow[sl].sum(0)-anchorpow[sl].sum(0))/9
        gains[sl]=(target.clamp_min(0)/genpow[sl].sum(0).clamp_min(1e-8)).sqrt().clamp(.5,3.)
    return gains


def channel_match(p,transform,gains):
    z=p[:,1:]
    coeff=transform.T@(z-z.mean(2,keepdim=True))
    out=torch.cat((p[:,:1],z+transform@((gains-1)*coeff)),dim=1)
    torch.testing.assert_close(out.mean(2),p.mean(2),atol=1e-5,rtol=1e-5)
    assert torch.equal(out[:,0],p[:,0])
    return out


def compensate(p,weight,transform):
    # Preserve the mean and variance of each candidate/channel while redistributing temporal power.
    y=p[:,1:]; centered=y-y.mean(2,keepdim=True)
    high=(transform[:,7:]@transform[:,7:].T)@centered
    mod=centered+(weight-1)*high
    scale=(centered.square().mean(2,keepdim=True)/mod.square().mean(2,keepdim=True).clamp_min(1e-12)).sqrt()
    return torch.cat((p[:,:1],y.mean(2,keepdim=True)+scale*mod),dim=1)


@torch.inference_mode()
def run(seed, geometry_band=False):
    setup()
    s=Samples();geo=LandmarkGeometry(Geometry())
    transform=basis('cuda')
    locked=json.loads((OUT/'selection.json').read_text())['selected']['best_05_four']
    spec=options()[locked]
    original=baseline(seed)
    def decode(x):
        p=torch.cat([original(b) for b in x.split(48)])
        return correct(spec,seed,x,p)
    ids=torch.as_tensor(s.train_ids,device='cuda')
    p=decode(s.x[ids])
    gains=spectral_gains(p,s.y[ids],transform)
    suffix='spectrum_geometry' if geometry_band else 'spectrum'
    weight=1.
    def geometric_band(p):
        return torch.cat([band_energy(as_regions(geo.decode(b)).flatten(2)) for b in p.split(192)]).mean().item()
    train_band=None
    if geometry_band:
        # Fit a single scalar on a fixed random train-only sample. Both the fitting
        # statistic and the subsequent held-out diagnostic weight trajectories equally.
        subset=np.random.default_rng(1701).choice(len(ids),1536,replace=False)
        z=channel_match(p[subset],transform,gains)
        train_band=geometric_band(s.y[ids[subset]])
        low,high=.1,3.
        def ratio(w):
            return geometric_band(compensate(z,w,transform).flatten(0,1))
        assert ratio(low)<=train_band<=ratio(high)
        for _ in range(9):
            mid=(low+high)/2
            if ratio(mid)<train_band:low=mid
            else:high=mid
        weight=(low+high)/2
    def apply(p):
        z=channel_match(p,transform,gains)
        if not geometry_band:return z
        out=compensate(z,weight,transform)
        torch.testing.assert_close(out.var(2,unbiased=False),z.var(2,unbiased=False),rtol=2e-4,atol=1e-5)
        return out
    torch.save(dict(gain=gains.cpu(),high_weight=weight,base_setting=locked),OUT/f'seed{seed}'/(suffix+'.pth'))
    centers=torch.as_tensor(np.load(PILOT/'prototype_init/training_prototypes.npz')['centers'],device='cuda')
    report={'base':locked,'high_weight':weight,'train_geom_high_band_target':train_band,'clipped_fraction':float(((gains==.5)|(gains==3.)).float().mean())}
    for splitname in ('dev','test'):
        if splitname=='dev':
            ids=[i for i,r in enumerate(s.rows) if r['split']=='dev']
            texts=[s.rows[i]['text'] for i in ids]
            target=s.y[ids]
        else:
            texts=read('test','text')
            gold=np.stack([resample(v) for v in read('test','exps')])
            target=(torch.from_numpy(gold).cuda()-geo.mean)/geo.std
        rows=defaultdict(list)
        for i,t in enumerate(texts):rows[t].append(i)
        names=list(rows)
        x=torch.from_numpy(joblib.load(PILOT/'text_encoder.joblib').transform([*names,'']).astype('float32')).cuda()
        x=x/x.norm(dim=1,keepdim=True).clamp_min(1e-6)
        p=apply(decode(x))
        split=Split(names,rows,x[:-1],target,geo,centers)
        result,a,keys=split.evaluate(p[:-1],by_text=True)
        idx={t:i for i,t in enumerate(names)}
        ix=np.array([idx[t] for t in texts])
        bands=[]
        for b in p[:-1].split(32):
            features=as_regions(geo.decode(b.flatten(0,1))).flatten(2)
            bands.append(band_energy(features).view(len(b),10).mean(1))
        result['geom_high_band']=torch.cat(bands)[ix].mean().item()
        result['gt_geom_high_band']=band_energy(as_regions(geo.decode(target)).flatten(2)).mean().item()
        if splitname=='test':
            rng=np.random.default_rng(20261211)
            slots=rng.integers(10,size=1500);partner=(slots+rng.integers(1,10,size=1500))%10
            null_slots=rng.integers(10,size=1500)
            phys=(p*geo.std+geo.mean).cpu().numpy()
            y=phys[ix]
            m=sample_metrics(choose(y,slots),choose(y,partner),phys[-1][null_slots],gold)
            result['paper']={k:float(np.mean(v)) for k,v in m.items() if k!='phase16_cross_entropy'}
            np.savez_compressed(OUT/f'seed{seed}'/(suffix+'_by_text.npz'),values=a,keys=keys,texts=names)
            perm=np.random.default_rng(39).permutation(len(names));wrong=np.empty_like(perm);wrong[perm]=np.roll(perm,1)
            swapped=split.evaluate(p[:-1][wrong])
            result['wrong_input']={k:swapped[k] for k in ('g2q','q2g','multi_cov')}
        report[splitname]=result
        print(seed,splitname,result,flush=True)
    (OUT/f'seed{seed}'/(suffix+'.json')).write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    run(int(sys.argv[1]),'--geometry-band' in sys.argv)
