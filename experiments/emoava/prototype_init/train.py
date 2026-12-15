"""Initialize actual Mam-Reactor query embeddings, optionally calibrate the residual decoder."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

DIR = Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent))
from experiment import Anchor, QueryModel, Samples, ROOT, objective

SETTINGS = [
    ('orthogonal','global',False,False),
    ('global_embedding','global',True,False),
    ('okay_embedding','okay',True,False),
    ('global_shuffled_calibration','global',True,True),
    ('global_calibrated','global',True,True),
    ('okay_calibrated','okay',True,True),
]
@torch.no_grad()
def initial_residuals(data,kind,anchor,samples):
    rows = data[kind+'_rows']
    ids = data['train_ids'][rows]
    codes = torch.tensor(data[kind+'_prototypes'],device='cuda')
    base = torch.cat([anchor(samples.x[batch])[0] for batch in np.array_split(ids,16) if len(batch)])
    labels=data[kind+'_labels']
    means=[]
    for k in range(8):
        mask=labels==k
        w=torch.as_tensor(data['weights'][rows][mask],dtype=base.dtype,device='cuda')
        means.append((base[mask]*(w/w.sum())[:,None,None]).sum(0))
    return codes-torch.stack(means)

def calibrate(model,samples,prototype_residuals,seed,permuted):
    rng=np.random.default_rng(seed+909)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    group_first=np.array([pool[0] for pool in samples.multi])
    curve=[]
    for step in range(160):
        x=samples.x[rng.choice(group_first,32)]
        pred=model(x)
        residual=pred[:,1:9]-pred[:,0:1].detach()
        if permuted:
            order=np.stack([rng.permutation(8) for _ in range(len(x))])
            targets=prototype_residuals[order]
        else:
            targets=prototype_residuals.expand_as(residual)
        loss=F.mse_loss(residual,targets)
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
        curve.append(loss.item())
    return curve
