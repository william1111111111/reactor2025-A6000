"""Frozen paired text anchor, eight learned residual queries, one contextual mixture."""
from collections import defaultdict
import json
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import ROOT
from query_block import QueryMambaConfig, QueryConditionedMambaBlock, masked_sinkhorn_transport

STEPS, CHANNELS, HIDDEN = 16, 53, 32
VARIANTS = ('paired', 'chamfer', 'balanced')
SEEDS = (11,22,33)
DEVICE = 'cuda'

class Samples:
    def __init__(self):
        rows = json.loads((ROOT/'data_rows.json').read_text())
        a = np.load(ROOT/'data.npz')
        self.x = torch.from_numpy(a['x']).to(DEVICE)
        self.y = torch.from_numpy(a['y']).to(DEVICE)
        self.groups = {s:defaultdict(list) for s in ('train','dev','test')}
        for i,r in enumerate(rows):
            self.groups[r['split']][r['text']].append(i)
        self.train_ids = np.array([i for i,r in enumerate(rows) if r['split']=='train'])
        self.multi = [v for v in self.groups['train'].values() if len(v)>1]
        self.rows = rows

    def batch(self,rng,size=32,cap=10):
        texts = rng.choice(len(self.multi),size=size,replace=True)
        selected = np.zeros((size,cap),np.int64)
        valid = np.zeros((size,cap),bool)
        for j,key in enumerate(texts):
            pool=self.multi[key]
            keep=rng.choice(pool,size=min(len(pool),cap),replace=False)
            selected[j,:len(keep)] = keep
            selected[j,len(keep):] = keep[0]
            valid[j,:len(keep)] = True
        return self.x[selected[:,0]],self.y[selected],torch.as_tensor(valid,device=DEVICE)

class Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(128,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,HIDDEN))
        self.temporal = nn.Sequential(nn.Linear(HIDDEN+9,64),nn.SiLU(),nn.Linear(64,HIDDEN))
        self.out = nn.Linear(HIDDEN,CHANNELS)
        t=torch.linspace(0,1,STEPS).unsqueeze(-1)
        a=t*torch.arange(1,5)*torch.pi
        self.register_buffer('phase',torch.cat((t,a.cos(),a.sin()),dim=-1))

    def forward(self,x):
        context = self.text(x)
        h = self.temporal(torch.cat((context[:,None].expand(-1,STEPS,-1),self.phase.expand(len(x),-1,-1)),dim=-1))
        return self.out(h),h,context

class QueryModel(nn.Module):
    def __init__(self,anchor):
        super().__init__()
        self.anchor=anchor.requires_grad_(False)
        self.emb=nn.Parameter(torch.empty(8,HIDDEN))
        nn.init.orthogonal_(self.emb)
        self.mix=nn.Linear(HIDDEN,8)
        self.interact=nn.Sequential(nn.Linear(3*HIDDEN,HIDDEN),nn.SiLU(),nn.LayerNorm(HIDDEN))
        cfg=QueryMambaConfig(query_dim=HIDDEN,d_model=HIDDEN,d_state=8,expand=1)
        self.block=QueryConditionedMambaBlock(cfg)
        self.dynamic=nn.Linear(HIDDEN,CHANNELS)
        self.style=nn.Linear(HIDDEN,CHANNELS)
        for head in [self.dynamic,self.style]:
            nn.init.normal_(head.weight,std=.035)
            nn.init.zeros_(head.bias)

    def forward(self,x):
        with torch.no_grad():
            base,h,s=self.anchor(x)
        mixed=self.mix(s).softmax(-1)@self.emb
        codes=torch.cat((self.emb.expand(len(x),-1,-1),mixed[:,None]),dim=1)
        context=s[:,None].expand_as(codes)
        cond=self.interact(torch.cat((codes,context,codes*context),dim=-1))
        hs=(h[:,None]+cond[:,:,None]).reshape(-1,STEPS,HIDDEN)
        lengths=torch.full((len(hs),),STEPS,device=hs.device,dtype=torch.long)
        dyn=self.block(hs,cond.reshape(-1,HIDDEN),lengths).reshape(len(x),9,STEPS,HIDDEN)
        alt=base[:,None]+1.5*self.dynamic(dyn).tanh()+self.style(cond).tanh()[:,:,None]
        return torch.cat((base[:,None],alt),dim=1)

def costs(pred,target):
    a,b=pred.flatten(2),target.flatten(2)
    return (a.square().mean(-1,keepdim=True)+b.square().mean(-1)[:,None]-2*(a@b.transpose(1,2))/a.shape[-1]).clamp_min(0)

def spread(motion,mask):
    count=mask.sum(1)
    mean=(motion*mask[:,:,None,None]).sum(1)/count[:,None,None]
    var=((motion-mean[:,None]).square().mean((-1,-2))*mask).sum(1)/count
    return 2*var*count/(count-1).clamp_min(1)

def objective(pred,y,mask,variant):
    c=costs(pred,y)
    if variant=='paired':
        # First target is uniformly random after sampling without replacement.
        match=c[:,:,0].mean()
    elif variant=='chamfer':
        forward=c.masked_fill(~mask[:,None],torch.inf).min(2).values.mean(1)
        reverse=(c.min(1).values*mask).sum(1)/mask.sum(1)
        match=(forward+reverse).mean()*.5
    elif variant=='balanced':
        # Envelope gradient of entropic OT w.r.t. cost.
        with torch.no_grad():
            plan=masked_sinkhorn_transport(c,mask,.035,35)
        match=(plan*c).sum((1,2)).mean()
    else:
        raise ValueError(variant)
    # Same weak spread prior for all three controls (not applied to anchor).
    pred_mask=torch.ones_like(pred[:,:,0,0],dtype=torch.bool)
    s=spread(pred,pred_mask)
    target_s=spread(y,mask)
    return match+.08*((s+1e-6).sqrt()-(target_s+1e-6).sqrt()).abs().mean()

@torch.inference_mode()
def val_anchor(model,samples):
    idx=[j for rows in samples.groups['dev'].values() for j in rows]
    losses=[(model(samples.x[b])[0]-samples.y[b]).square().mean((1,2)) for b in np.array_split(idx,12)]
    return torch.cat(losses).mean().item()

def fit_anchor(seed, samples, store):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(seed)
    anchor=Anchor().to(DEVICE)
    opt=torch.optim.AdamW(anchor.parameters(),lr=.001)
    rng=np.random.default_rng(seed)
    history={'anchor':[]}
    best=float('inf')
    for epoch in range(10):
        for b in np.array_split(rng.permutation(samples.train_ids),94):
            pred=anchor(samples.x[b])[0]
            loss=F.mse_loss(pred,samples.y[b])
            opt.zero_grad();loss.backward();opt.step()
        score=val_anchor(anchor,samples)
        history['anchor'].append(score)
        if score<best:
            best=score
            torch.save(anchor.state_dict(),store/'anchor.pth')
    anchor.load_state_dict(torch.load(store/'anchor.pth',weights_only=True))
    anchor.eval()
    print(seed,'anchor dev',best,flush=True)
    return anchor,history
