"""Evaluate all 1,500 official test rows and all 1,486 clean rows at 16 relative phases."""
import argparse
import csv
import json
from collections import defaultdict

import joblib
import numpy as np
import torch

from train_full import ARMS, HERE, PILOT, Anchor, QueryModel, CenteredModel, Samples, load_warm, setup
from evaluate_sets import Geometry, as_regions, group_shape, lbs
from prepare import read


class LandmarkGeometry:
    """Exact FLAME landmarks with skinning restricted to their source triangles."""
    def __init__(self, source):
        vertices, mapping = source.tri.unique(return_inverse=True)
        self.tri = mapping.reshape_as(source.tri)
        self.bary = source.bary
        self.std, self.mean = source.std, source.mean
        self.parents = source.parents
        nj = source.j.shape[0]
        # regressor is linear in shape. Append the original model's joints as
        # virtual vertices, so the original LBS routine recovers identical transforms.
        self.v = torch.cat((source.v[vertices], source.j @ source.v))
        self.d = torch.cat((source.d[vertices], torch.einsum('jv,vce->jce', source.j, source.d)))
        p = source.p.view(36, -1, 3)[:, vertices]
        self.p = torch.cat((p, p.new_zeros(36, nj, 3)), 1).flatten(1)
        self.j = source.j.new_zeros(nj, len(vertices) + nj)
        self.j[:, -nj:] = torch.eye(nj, device='cuda')
        self.weights = torch.cat((source.weights[vertices], source.weights.new_zeros(nj, nj)))

    def decode(self, x):
        physical = (x*self.std + self.mean).reshape(-1, 53)
        result = []
        for b in physical.split(512):
            pose = b.new_zeros(len(b), 15)
            pose[:, 6:9] = b[:, 50:]
            v, _ = lbs(b[:, :50], pose, self.v.expand(len(b), -1, -1), self.d,
                       self.p, self.j, self.parents, self.weights)
            result.append(torch.einsum('bijc,ij->bic', v[:, self.tri], self.bary) * 1000.)
        return torch.cat(result).reshape(*x.shape[:-1], 68, 3)


def resample(trajectory):
    phase = np.linspace(0, len(trajectory)-1, 16)
    left = np.floor(phase).astype(int)
    frac = (phase-left)[:, None]
    return (trajectory[left]*(1-frac) + trajectory[np.minimum(left+1, len(trajectory)-1)]*frac).astype('float32')


def motion_mm(landmarks):
    points = as_regions(landmarks)
    return points.diff(dim=1).square().sum((2, 3)).mean(1).sqrt()
