"""Validation-only assessment of motion, distribution, geometry and reference coverage."""
import json
import sys

import numpy as np
import torch

from explore import (ARMS, NEXT_ARMS, CHECK_EPOCHS, GAIN_GRID, OUT, SEEDS, PILOT, Correction, Samples,
                     Geometry, LandmarkGeometry, group_shape, motion_mm, setup, baseline, rescale)


def options():
    result = {'baseline':dict(arm='baseline')}
    for s,d in GAIN_GRID[1:]:
        result[f'gain_s{s}_d{d}'] = dict(arm='gain',style=s,motion=d)
    for arm in ARMS:
        for epoch in CHECK_EPOCHS:
            # Full corrections and a partial correction to test which changes are
            # retained under the pre-defined geometric error budget.
            for blend in (.25,.5,1.):
                result[f'{arm}_e{epoch}_b{blend}'] = dict(arm=arm,epoch=epoch,blend=blend)
    for arm in NEXT_ARMS:
        for epoch in CHECK_EPOCHS:
            for blend in (.5,1.):
                result[f'{arm}_e{epoch}_b{blend}'] = dict(arm=arm,epoch=epoch,blend=blend)
    for arm in ('energy_motion','energy_motion_geometry'):
        for epoch in (2,8):
            for strength in (1.5,2.,2.5):
                result[f'{arm}_e{epoch}_slow{strength}'] = dict(arm=arm,epoch=epoch,blend=1.,slow=strength)
    return result


def correct(spec,seed,x,p):
    if spec['arm']=='baseline':
        return p
    if spec['arm']=='gain':
        return rescale(p,spec['style'],spec['motion'])
    head = Correction().cuda().eval()
    head.load_state_dict(torch.load(OUT/f"seed{seed}"/f"{spec['arm']}_e{spec['epoch']}.pth",weights_only=True))
    corrected = torch.cat([head(a,b) for a,b in zip(x.split(48),p.split(48))])
    corrected=torch.lerp(p,corrected,spec['blend'])
    if 'slow' in spec:
        t=torch.arange(16,device=p.device,dtype=p.dtype)[:,None]+.5
        freq=torch.arange(1,4,device=p.device,dtype=p.dtype)[None,:]
        dct=(t*freq*(np.pi/16)).cos()*np.sqrt(2/16)
        low=(dct@dct.T)@corrected[:,1:]
        return torch.cat((p[:,:1],corrected[:,1:]+(spec['slow']-1)*low),1)
    return corrected


class Split:
    def __init__(self,texts,rows,x,gt,geo,centers):
        self.texts=texts
        self.x=x
        self.rows=rows
        self.gt=gt
        self.geo=geo
        self.centers=centers
        gg = geo.decode(gt)
        self.gtshape = group_shape(gg)
        self.gtmove = motion_mm(gg)
        phys = gt*geo.std
        self.gtvar = phys.var(1,unbiased=False).mean(1)
        self.gtstep = phys.diff(dim=1).norm(dim=-1).mean(1)
        self.groups = [rows[t] for t in texts]
        self.maxref = max(map(len,self.groups))
        self.ref_idx = torch.tensor([g+[g[0]]*(self.maxref-len(g)) for g in self.groups],device='cuda')
        self.mask = torch.arange(self.maxref,device='cuda')[None]<torch.tensor(list(map(len,self.groups)),device='cuda')[:,None]
        # Mean of distinct GT pair distances conditional on the same text.
        within=[];static=[];temporal=[]
        for g in self.groups:
            if len(g)<2:continue
            i,j=torch.triu_indices(len(g),len(g),1,device='cuda')
            diff=phys[g][i]-phys[g][j]
            within.append(diff.norm(dim=-1).mean().item())
            static.append(diff.mean(1).square().sum(-1).mean().item())
            temporal.append((diff-diff.mean(1,keepdim=True)).square().sum(-1).mean().item())
        self.reference=dict(var=self.gtvar.mean().item(),step=self.gtstep.mean().item(),
                            move=self.gtmove.mean().item(),multi_pair=np.mean(within),
                            static_rms=float(np.sqrt(np.mean(static))),temporal_rms=float(np.sqrt(np.mean(temporal))),
                            rows=len(gt),texts=len(texts),multi=len(within))

    def evaluate(self,p,by_text=False):
        refs=self.gtshape[self.ref_idx]
        result=[]
        ii,jj = torch.triu_indices(10,10,1,device='cuda')
        for start in range(0,len(p),32):
            q=p[start:start+32]
            pts=self.geo.decode(q.flatten(0,1))
            shape=group_shape(pts).reshape(len(q),10,-1)
            physical=q*self.geo.std
            var=physical.var(2,unbiased=False).mean((1,2))
            step=physical.diff(dim=2).norm(dim=-1).mean((1,2))
            move=motion_mm(pts).reshape(-1,10).mean(1)
            diff=physical[:,ii]-physical[:,jj]
            pair=diff.norm(dim=-1).mean((1,2))
            avg=diff.mean(2,keepdim=True)
            static=avg.square().sum(-1).mean((1,2))
            temporal=(diff-avg).square().sum(-1).mean((1,2))
            rr=slice(start,start+len(q))
            mask=self.mask[rr]; n=mask.sum(1)
            d=torch.cdist(shape,refs[rr])
            g2q=(d.min(1).values*mask).sum(1)/n
            d=d.masked_fill(~mask[:,None],torch.inf)
            q2g,nearest=d.min(2)
            count=torch.zeros(len(q),self.maxref,device='cuda')
            count.scatter_(1,nearest,1)
            cov=(count>0).sum(1)/n
            vals=torch.stack([var,step,move,pair,static,temporal,g2q,q2g.mean(1),cov,n],1).cpu().numpy()
            result.extend(vals)
        a=np.asarray(result,dtype=np.float64)
        keys=('var','step','move','pair','static','temporal','g2q','q2g','cov','n')
        multi=a[:,-1]>1
        agg=dict(zip(keys,np.average(a,weights=a[:,-1],axis=0)))
        agg.update(multi_pair=a[multi,3].mean(),static_rms=np.sqrt(a[multi,4].mean()),temporal_rms=np.sqrt(a[multi,5].mean()),
                   multi_cov=a[multi,8].mean())
        if 'Okay.' in self.texts:
            j=self.texts.index('Okay.')
            s=group_shape(self.geo.decode(p[j]))
            labels=torch.cdist(s,self.centers).argmin(1).bincount(minlength=4).tolist()
            agg.update(okay_labels=labels,okay_modes=sum(v>0 for v in labels))
        return (agg,a,keys) if by_text else agg
