import torch
from pathlib import Path
from functools import lru_cache


def head(q, p):
    au, va, ex = q.split([15, 2, 8], -1)

    def dyn(x, g):
        return x + g * (x - x.mean(-2, keepdim=True))

    u = (dyn(au, p[0]) + p[1]).clamp(0, 1)
    u = u + (u.round() - u).detach()
    mu = va.mean(-2, keepdim=True)
    v = (dyn(va, p[2]) + p[3] * (mu.mean(-3, keepdim=True) - mu)).clamp(-1, 1)
    x = (dyn(ex, p[4]) + p[5] * (ex - ex.mean(-3, keepdim=True))).clamp_min(0)
    z = x.sum(-1, keepdim=True)
    return torch.cat((u, v, torch.where(z > 0, x / z.clamp_min(1e-12), ex)), dim=-1)


@lru_cache
def params(mode):
    return torch.load(Path(__file__).parent / "checkpoints" / (mode + ".pt"), weights_only=True)


def apply(x, mode):
    out = x.clone()
    out[..., :15].round_()
    if x.shape[1] > 750 and mode != "linear":
        out[1:] = head(x[1:], params(mode))
    return out
