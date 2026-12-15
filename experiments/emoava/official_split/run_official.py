"""Fit the previously specified model on the released EmoAva splits without filtering."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

os.environ['EMOAVA_SPLIT_PROTOCOL'] = 'official'
RUN = Path(__file__).resolve().parent
SOURCE = RUN.parent
sys.path[:0] = [str(SOURCE), str(SOURCE/'full_corpus/diversity_exploration')]
import prepare
import explore
import train_full
import spectral
from experiment import QueryModel, Samples, fit_anchor
from prototype_init import build
from prototype_init.train import calibrate, initial_residuals

HEAD = 'energy_motion_geometry_var16'
BASE_ARMS = ('keep_v4', 'keep_v16')


def prepare_official():
    prepare.main()
    build.main()
    lock_recipe()


def lock_recipe():
    explore.OUT.mkdir(parents=True, exist_ok=True)
    # The architecture and training durations are fixed before this rerun.
    lock = dict(selected=dict(best_05_four=HEAD+'_e8_b1.0'),
                source='Locked from the previous exploratory study; no new sweep.')
    (explore.OUT/'selection.json').write_text(json.dumps(lock,indent=2))


def train_seed(seed):
    train_full.setup()
    samples = Samples()
    assert [sum(map(len,samples.groups[s].values())) for s in prepare.SPLITS] == [12000,1500,1500]
    dest = RUN/f'seed{seed}'
    dest.mkdir(exist_ok=True)
    anchor, history = fit_anchor(seed,samples,dest)
    (dest/'anchor_dev.json').write_text(json.dumps(history['anchor']))
    bank = np.load(RUN/'prototype_init/training_prototypes.npz')
    torch.manual_seed(seed+250)
    warm = QueryModel(anchor).cuda()
    with torch.no_grad():
        warm.emb.copy_(torch.from_numpy(bank['global_emb']))
    calibrate(warm,samples,initial_residuals(bank,'global',anchor,samples),seed,False)
    warm_dir = RUN/'temporal_variance/global'/f'seed{seed}'
    warm_dir.mkdir(parents=True,exist_ok=True)
    torch.save(warm.state_dict(),warm_dir/'calibrated.pth')
    train_full.train(seed,BASE_ARMS)
    explore.train(seed,(HEAD,))
    spectral.run(seed,geometry_band=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare','train'])
    parser.add_argument('--seed', type=int, choices=explore.SEEDS)
    args = parser.parse_args()
    if args.stage=='prepare':
        prepare_official()
    elif args.seed is None:
        parser.error('train requires --seed')
    else:
        train_seed(args.seed)
