"""Learn nine conditional trajectory corrections for the frozen full-data λ=16 model."""
import json
from pathlib import Path
import sys
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train_full import Anchor, QueryModel, CenteredModel, Samples, PILOT, HERE as FULL, load_warm, setup
OUT = FULL/'diversity_exploration'
from eval_full import Geometry, LandmarkGeometry, as_regions, group_shape, motion_mm

SEEDS = (11,22,33)
EPOCHS = 8
ARMS = ('energy','energy_motion','energy_motion_geometry')
NEXT_ARMS = ('energy_motion_var4', 'energy_motion_geometry_var4', 'energy_motion_geometry_var16')
CHECK_EPOCHS = (2, 4, 8)
GAIN_GRID = [(1.,1.),(1.5,1.),(2.,1.),(1.,1.25),(1.5,1.25),(2.,1.25),(1.5,1.5)]
# Fixed before inspecting validation or test results.
GEOMETRY_CAP = 1.05
COVERAGE_TOLERANCE = .03


def baseline(seed):
    net = QueryModel(Anchor()).cuda()
    net.load_state_dict(torch.load(FULL/f'seed{seed}/keep_v16.pth', weights_only=True))
    return CenteredModel(net,load_warm(seed)).eval().requires_grad_(False)


def rescale(p, style, motion):
    anchor = p[:, :1]
    alts = p[:, 1:]
    offset = alts.mean(2,keepdim=True)-anchor.mean(2,keepdim=True)
    corrected = alts + (style-1)*offset + (motion-1)*(alts-alts.mean(2,keepdim=True))
    return torch.cat((anchor,corrected),dim=1)


class Correction(nn.Module):
    """Adjust time means and learn an independent, context-modulated curve per slot."""
    def __init__(self):
        super().__init__()
        self.style_gain = nn.Parameter(torch.ones(9))
        self.motion_gain = nn.Parameter(torch.ones(9))
        self.style = nn.Parameter(torch.zeros(9,53))
        self.curve = nn.Parameter(torch.zeros(9,16,53))
        self.modulate = nn.Linear(128,9*3)
        nn.init.zeros_(self.modulate.weight)
        nn.init.zeros_(self.modulate.bias)

    def forward(self,x,p):
        a, y = p[:,:1], p[:,1:]
        mu = y.mean(2,keepdim=True)
        sg, mg, cg = (1+.5*self.modulate(x).view(-1,9,3).tanh()).unbind(-1)
        style = mu + (mu-a.mean(2,keepdim=True))*(sg*self.style_gain-1)[:,:,None,None]
        style = style + (self.style*sg[:,:,None])[:,:,None,:]
        curve = self.curve-self.curve.mean(1,keepdim=True)
        dynamic = (y-mu)*(self.motion_gain*mg)[:,:,None,None] + curve*cg[:,:,None,None]
        return torch.cat((a,style+dynamic),dim=1)


def energy(p, y):
    # Proper energy score for the empirical uniform distribution on ten outputs.
    p = p.flatten(2)
    y = y.flatten(1)[:,None]
    attraction = (p-y).norm(dim=2).mean()
    repulsion = torch.cdist(p,p).mean()
    return (attraction-.5*repulsion)/math.sqrt(p.shape[-1])


def projected_quantiles(p, y, directions):
    # Each training row has equal mass. Quantiles compare a whole batch (inputs
    # generally have only one observed reference), not each single reference to ten poses.
    pred = (p@directions).flatten(0,1).sort(dim=0).values
    true = (y@directions).sort(dim=0).values
    ix = torch.arange(1,32,device=p.device)/32
    return F.smooth_l1_loss(pred[(ix*(len(pred)-1)).long()],true[(ix*(len(true)-1)).long()],beta=.15)


@torch.no_grad()
def geometry_map():
    geo = LandmarkGeometry(Geometry())
    basis = torch.eye(53,device='cuda')[:,None]*.05
    deriv = (geo.decode(basis)-geo.decode(-basis))/.1
    return as_regions(deriv).flatten(1)


def train(seed, arms=ARMS):
    setup()
    s = Samples()
    ids = torch.as_tensor(s.train_ids,device='cuda')
    x, y = s.x[ids], s.y[ids]
    original = baseline(seed)
    with torch.no_grad():
        base = torch.cat([original(b) for b in x.split(64)])
    proj_geo = geometry_map()
    dest = OUT/f'seed{seed}'
    dest.mkdir(exist_ok=True)
    for arm in arms:
        torch.manual_seed(seed+873)
        rng = np.random.default_rng(seed+873)
        head = Correction().cuda()
        with torch.no_grad():
            torch.testing.assert_close(head(x[:5],base[:5]),base[:5],rtol=1e-5,atol=1e-5)
        optimizer = torch.optim.AdamW(head.parameters(),lr=.008,weight_decay=.002)
        for epoch in range(1,EPOCHS+1):
            order = rng.permutation(len(x))
            for batch in np.array_split(order,math.ceil(len(x)/128)):
                ix = torch.as_tensor(batch,device='cuda')
                p = head(x[ix],base[ix]); target = y[ix]
                loss = energy(p,target)
                if arm != 'energy':
                    # Match distributions of both posture and changes between phases.
                    u = F.normalize(torch.randn(53,32,device='cuda'),dim=0)
                    phase = torch.randint(15,(len(ix),),device='cuda')
                    row = torch.arange(len(ix),device='cuda')
                    vel = p.diff(dim=2)
                    gtvel = target.diff(dim=1)
                    loss = loss + .6*energy(vel,gtvel)
                    loss = loss + .7*projected_quantiles(p.mean(2),target.mean(1),u)
                    loss = loss + .7*projected_quantiles(vel[row,:,phase],gtvel[row,phase],u)
                if '_var' in arm:
                    weight = int(arm.rsplit('_var',1)[1])
                    amplitude = (p.var(2,unbiased=False).mean(1)+1e-6).sqrt()
                    gt_amplitude = (target.var(1,unbiased=False)+1e-6).sqrt()
                    loss = loss + weight*F.mse_loss(amplitude,gt_amplitude)
                if 'geometry' in arm:
                    gp, gy = p@proj_geo, target@proj_geo
                    # Distances in geometry are RMS per point; scale to roughly one
                    # for a typical training pair (4 mm).
                    factor = math.sqrt(proj_geo.shape[-1])/4
                    gl = energy(gp,gy)*factor
                    near = (gp-gy[:,None]).square().sum(-1).mean(2).clamp_min(1e-8).sqrt()
                    loss = loss + gl + .12*(near.min(1).values.mean()+near.mean())/4
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),2)
                optimizer.step()
            if epoch in CHECK_EPOCHS:
                torch.save(head.state_dict(),dest/f'{arm}_e{epoch}.pth')
                print(seed,arm,epoch,float(loss),flush=True)


if __name__=='__main__':
    train(int(sys.argv[1]), NEXT_ARMS if '--next' in sys.argv else ARMS)
