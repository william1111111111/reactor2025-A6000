"""Text-conditioned CoReSet for a 16-phase, continuous FLAME trajectory."""

import math
import torch
from torch import nn
from torch.nn import functional as F

HIDDEN = 64
STEPS = 16
CHANNELS = 53


class TextTrajectory(nn.Module):
    def __init__(self, student=False):
        super().__init__()
        self.text = nn.Sequential(
            nn.Linear(128, HIDDEN), nn.LayerNorm(HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN)
        )
        self.phase = nn.Parameter(torch.empty(STEPS, HIDDEN))
        nn.init.normal_(self.phase, std=0.1)
        self.temporal = nn.Sequential(
            nn.Conv1d(HIDDEN, HIDDEN, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(HIDDEN, HIDDEN, 3, padding=1),
        )
        self.hidden = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.initial = nn.Linear(HIDDEN, CHANNELS)
        # Expression and jaw have different dimensionalities and share a token space.
        self.expr_token = nn.Linear(50, 16)
        self.jaw_token = nn.Linear(3, 16)
        self.context_token = nn.Linear(HIDDEN, 16)
        self.identity = nn.Parameter(torch.randn(2, 16) * 0.02)
        self.qkv = nn.Linear(16, 48)
        self.expr_delta = nn.Linear(16, 50)
        self.jaw_delta = nn.Linear(16, 3)
        for head in (self.expr_delta, self.jaw_delta):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        if student:
            self.experts = nn.Embedding(10, HIDDEN)
            nn.init.normal_(self.experts.weight, std=0.15)

    def encode(self, x):
        h = self.text(x)[:, None, :] + self.phase
        return h + self.temporal(h.transpose(1, 2)).transpose(1, 2)

    def decode(self, h):
        h = self.hidden(h)
        raw = self.initial(h)
        tokens = torch.stack(
            (self.expr_token(raw[..., :50]), self.jaw_token(raw[..., 50:])), dim=-2
        )
        tokens = tokens + self.context_token(h).unsqueeze(-2) + self.identity
        q, k, v = self.qkv(tokens).chunk(3, -1)
        weights = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1)
        joint = F.gelu(tokens + weights @ v)
        return raw + torch.cat(
            (self.expr_delta(joint[..., 0, :]), self.jaw_delta(joint[..., 1, :])), dim=-1
        )

    def forward(self, x):
        h = self.encode(x)
        if hasattr(self, "experts"):
            h = h[:, None] + self.experts.weight[None, :, None, :]
        return self.decode(h)


def concordance(p, t):
    """Channel-averaged temporal CCC with broadcastable candidate/reference axes."""
    pm, tm = p.mean(-2, keepdim=True), t.mean(-2, keepdim=True)
    pc, tc = p - pm, t - tm
    den = pc.square().mean(-2) + tc.square().mean(-2) + (pm - tm).squeeze(-2).square()
    return ((2 * (pc * tc).mean(-2)) / den.clamp_min(1e-8)).mean(-1)


def trajectory_loss(p, t):
    return (
        F.mse_loss(p, t)
        + 1
        - concordance(p, t).mean()
        + 0.05 * F.mse_loss(p.diff(dim=-2), t.diff(dim=-2))
    )


def residual_loss(p, t, scales):
    err = p - t
    centered = err - err.mean(1, keepdim=True)
    return 0.5 * (
        (centered[..., :50] / scales[0]).square().mean()
        + (centered[..., 50:] / scales[1]).square().mean()
    )
