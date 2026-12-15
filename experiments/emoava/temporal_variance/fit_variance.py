"""Matched post-calibration ablation on EmoAva. Test labels never enter fitting or selection."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
sys.path.insert(0, str(PILOT))
from experiment import Anchor, QueryModel, Samples, objective
from prototype_init.train import initial_residuals, calibrate

# Use the original dev selection metric and training schedule for every arm.
ARMS = [(name, weight, keep) for keep, prefix in [(False, "free"), (True, "keep")]
        for weight in [0, 4, 16] for name in [f"{prefix}_v{weight}"]]


class CenteredModel(nn.Module):
    """Keep each calibrated candidate's mean pose, train its zero-mean motion."""
    def __init__(self, net, calibrated):
        super().__init__()
        self.net = net
        self.calibrated = calibrated

    def forward(self, x):
        p = self.net(x)
        with torch.no_grad():
            means = self.calibrated(x)[:, 1:].mean(dim=2, keepdim=True)
        alts = means + (p[:, 1:] - p[:, 1:].mean(dim=2, keepdim=True))
        return torch.cat((p[:, :1], alts), dim=1)


def variance_loss(pred, y, mask):
    # Compare RMS within-sequence fluctuations per text and per normalized channel.
    # Only valid GT count. The frozen anchor contributes to the ten-output statistic.
    target_var = y.var(dim=2, unbiased=False)
    target_var = (target_var * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    gen_var = pred.var(dim=2, unbiased=False).mean(1)
    return F.mse_loss((gen_var + 1e-6).sqrt(), (target_var + 1e-6).sqrt())
