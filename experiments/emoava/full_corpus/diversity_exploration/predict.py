"""Produce the ten 16-phase, 53-dimensional FLAME trajectories in original units."""
import argparse
import json
import joblib
import numpy as np
import torch
from explore import OUT, PILOT, SEEDS, setup, baseline
from validate import correct, options
from spectral import basis, channel_match, compensate


@torch.inference_mode()
def predict(texts, seed, mode):
    setup()
    x=torch.from_numpy(joblib.load(PILOT/'text_encoder.joblib').transform(texts).astype('float32')).cuda()
    x=x/x.norm(dim=1,keepdim=True).clamp_min(1e-6)
    p=baseline(seed)(x)
    if mode!='original':
        name=json.loads((OUT/'selection.json').read_text())['selected']['best_05_four']
        p=correct(options()[name],seed,x,p)
        if mode=='calibrated':
            state=torch.load(OUT/f'seed{seed}/spectrum_geometry.pth',map_location='cuda',weights_only=True)
            assert state['base_setting']==name
            transform=basis(x.device)
            p=compensate(channel_match(p,transform,state['gain']),state['high_weight'],transform)
    with np.load(PILOT/'data.npz') as d:
        return p.cpu().numpy()*d['std']+d['mean']


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--text',action='append',required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS,default=11)
    parser.add_argument('--mode',choices=['original','learned','calibrated'],default='calibrated')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    np.savez_compressed(args.output,texts=args.text,flame=predict(args.text,args.seed,args.mode))
