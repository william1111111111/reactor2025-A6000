"""Measure roughness and input dependence at the same 16 phases for the locked settings."""
import json
import sys
from collections import defaultdict
import joblib
import numpy as np
import torch
from validate import Split, options, correct
from explore import OUT, PILOT, setup, Geometry, LandmarkGeometry, baseline
from eval_full import resample, read, as_regions


def band_energy(x):
    # Per-sequence fraction of squared displacement from its mean in DCT modes 8..15.
    t=torch.arange(16,device=x.device,dtype=x.dtype)[:,None]+.5
    k=torch.arange(1,16,device=x.device,dtype=x.dtype)[None,:]
    basis=(t*k*(np.pi/16)).cos()*np.sqrt(2/16)
    coeff=(basis.T@(x-x.mean(1,keepdim=True))).square().sum(-1)
    return coeff[:,7:].sum(1)/coeff.sum(1).clamp_min(1e-12)
