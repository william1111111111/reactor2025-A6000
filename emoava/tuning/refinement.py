"""A text-conditioned correction and train-fitted FLAME covariance alignment."""

import math

import torch
from torch import nn


def cosine_basis(device):
    t = torch.arange(16, device=device)[:, None] + 0.5
    k = torch.arange(16, device=device)[None]
    basis = (torch.pi * t * k / 16).cos() * math.sqrt(2 / 16)
    basis[:, 0] = 0.25
    return basis


class ResidualHead(nn.Module):
    """Preserve the paired slot, learn offsets and trajectories of the nine alternatives."""

    def __init__(self):
        super().__init__()
        self.style = nn.Parameter(torch.zeros(9, 1, 53))
        self.motion = nn.Parameter(torch.zeros(9, 16, 53))
        self.log_gain = nn.Parameter(torch.zeros(9, 2))
        self.gate = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 9 * 4))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x, base):
        anchor, z = base[:, :1], base[:, 1:]
        mu = z.mean(2, keepdim=True)
        g = (1 + 0.5 * self.gate(x).view(-1, 9, 4).tanh()).unsqueeze(-1).unsqueeze(-1)
        gain = self.log_gain.exp()
        centered = self.motion - self.motion.mean(1, keepdim=True)
        style = (mu - anchor.mean(2, keepdim=True)) * (g[:, :, 0] * gain[:, 0, None, None] - 1)
        dynamic = (z - mu) * (g[:, :, 1] * gain[:, 1, None, None] - 1)
        return torch.cat(
            (anchor, z + style + dynamic + g[:, :, 2] * self.style + g[:, :, 3] * centered), 1
        )


def energy_score(p, y):
    p = p.flatten(2)
    y = y.flatten(1)
    return ((p - y[:, None]).norm(dim=-1).mean() - 0.5 * torch.cdist(p, p).mean()) / math.sqrt(
        p.shape[-1]
    )


def quantile_loss(p, t, u):
    # One observation per record. Match the distribution across a minibatch.
    projected = (p @ u).flatten(0, 1).sort(0).values
    target = (t @ u).sort(0).values
    levels = torch.arange(1, 32, device=p.device) / 32
    return torch.nn.functional.smooth_l1_loss(
        projected[(levels * (len(projected) - 1)).long()],
        target[(levels * (len(target) - 1)).long()],
        beta=0.1,
    )


def fit_head(x, raw, y, seed):
    torch.manual_seed(seed + 761)
    model = ResidualHead().to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.001)
    basis = cosine_basis(x.device)
    gt_amplitude = y.var(1, unbiased=False).clamp_min(1e-8).sqrt()
    for _ in range(8):
        for idx in torch.randperm(len(y), device=x.device).split(128):
            if len(idx) < 2:
                continue
            p = model(x[idx], raw[idx])
            t = y[idx]
            v, w = p.diff(dim=2), t.diff(dim=1)
            u = torch.nn.functional.normalize(torch.randn(53, 24, device=x.device), dim=0)
            phase = torch.randint(15, (len(t),), device=x.device)
            ri = torch.arange(len(t), device=x.device)
            amp = p.var(2, unbiased=False).mean(1).clamp_min(1e-8).sqrt()
            pc = basis.T @ p
            tc = basis.T @ t
            # Average spectral power within each band, applied across training rows.
            spec = (
                sum(
                    (
                        pc[:, :, lo:hi].square().mean((0, 1, 2)).clamp_min(1e-8).sqrt()
                        - tc[:, lo:hi].square().mean((0, 1)).clamp_min(1e-8).sqrt()
                    )
                    .abs()
                    .mean()
                    for lo, hi in ((1, 4), (4, 8), (8, 16))
                )
                / 3
            )
            loss = (
                energy_score(p, t)
                + 0.7 * energy_score(v, w)
                + 0.7 * quantile_loss(p.mean(2), t.mean(1), u)
                + 0.7 * quantile_loss(v[ri, :, phase], w[ri, phase], u)
                + 5 * (amp - gt_amplitude[idx]).square().mean()
                + 0.9 * spec
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
    return model.eval().requires_grad_(False)


def second(v):
    # v has arbitrary sample axes followed by frequency and channel.
    z = v.reshape(-1, 16, 53).transpose(0, 1).double()
    return z.mT @ z / z.shape[1]


def sym_power(c, power, floor):
    e, u = torch.linalg.eigh((c + c.mT) * 0.5)
    return (u * e.clamp_min(floor).pow(power).unsqueeze(-2)) @ u.mT


@torch.no_grad()
def spectral_transform(p, y, basis, kind):
    """Align covariance of coefficients across channels, independently at each frequency."""
    eye = torch.eye(53, device=p.device).expand(16, -1, -1)
    if kind == "identity":
        return eye.clone()
    origins = (basis.T @ y).mean(0)
    # Stream the predicted second moments to bound intermediate storage.
    desired = second(basis.T @ y - origins)
    anchor = torch.zeros_like(desired)
    means = torch.zeros_like(desired)
    source = torch.zeros_like(desired)
    for b in p.split(256):
        c = basis.T @ b
        m = c[:, 1:].mean(1)
        weight = len(b) / len(p)
        anchor += weight * second(c[:, 0] - origins)
        means += weight * second(m - origins)
        source += weight * second(c[:, 1:] - m[:, None])
    target = (desired - 0.1 * anchor - 0.9 * means) / 0.9
    if kind == "diagonal":
        scale = (
            (
                target.diagonal(dim1=-2, dim2=-1).clamp_min(0)
                / source.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8)
            )
            .sqrt()
            .clamp(0.25, 16.0)
        )
        return torch.diag_embed(scale.float())
    if kind != "covariance":
        raise ValueError(kind)
    # Tikhonov regularization stabilizes poorly represented FLAME directions.
    sf = source.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-8)[:, None] * 0.006
    tf = desired.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-8)[:, None] * 0.006
    src_root = sym_power(source, 0.5, sf)
    src_inv = sym_power(source, -0.5, sf)
    target_root = sym_power(target, 0.5, tf)
    mid = src_root @ target_root
    transfer = src_inv @ sym_power(mid @ mid.mT, 0.5, 1e-12) @ src_inv
    eig, u = torch.linalg.eigh((transfer + transfer.mT) * 0.5)
    return ((u * eig.clamp(0.25, 16.0).unsqueeze(-2)) @ u.mT).float()


def apply_transform(p, basis, transform, gains):
    z = p[:, 1:]
    center = z.mean(1, keepdim=True)
    coeff = basis.T @ (z - center)
    aligned = torch.einsum("bnfc,fcd->bnfd", coeff, transform)
    reconstructed = basis @ (aligned * gains[None, None, :, None])
    return torch.cat((p[:, :1], center + reconstructed), dim=1)


@torch.no_grad()
def train_gains(p, y, std, basis, transform):
    """Estimate three band amplitudes from observed training motion and pose spread."""
    one = torch.ones(16, device=y.device)
    base = apply_transform(p, basis, transform, one) * std
    truth = y * std
    m = base[:, 1:].mean(1, keepdim=True)
    coeff = basis.T @ (base[:, 1:] - m)
    static = basis[:, :1] @ coeff[:, :, :1]
    low = basis[:, 1:4] @ coeff[:, :, 1:4]
    high = basis[:, 4:] @ coeff[:, :, 4:]
    q0 = base[:, 0]
    fixed_var = 0.1 * q0.var(1, unbiased=False).mean() + 0.9 * m.var(2, unbiased=False).mean()
    missing = (truth.var(1, unbiased=False).mean() - fixed_var).clamp_min(1e-8)
    low_power = 0.9 * low.square().mean()
    high_power = 0.9 * high.square().mean()
    fg = truth.diff(dim=1).norm(dim=-1).mean()
    fixed_step = 0.1 * q0.diff(dim=1).norm(dim=-1).mean()
    mstep = m.diff(dim=2)
    lstep = low.diff(dim=2)
    hstep = high.diff(dim=2)

    def gains(r):
        a = (missing / (low_power + r * r * high_power).clamp_min(1e-10)).sqrt().clamp(0.12, 10.0)
        return a, (r * a).clamp(0.12, 16.0)

    def motion(r):
        a, b = gains(r)
        return fixed_step + 0.9 * (mstep + a * lstep + b * hstep).norm(dim=-1).mean()

    # Keep the best measured point as well as refining the first bracket.
    ratios = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    values = [float(motion(r) - fg) for r in ratios]
    best = ratios[min(range(len(ratios)), key=lambda i: abs(values[i]))]
    for i in range(len(ratios) - 1):
        if values[i] * values[i + 1] <= 0:
            lo, hi = ratios[i : i + 2]
            for _ in range(10):
                mid = (lo * hi) ** 0.5
                if float(motion(mid) - fg) * values[i] > 0:
                    lo = mid
                else:
                    hi = mid
            best = (lo * hi) ** 0.5
            break
    a, b = gains(best)
    dyn = m + a * low + b * high
    gen = torch.Generator(device=y.device).manual_seed(731)
    # Draw independent training examples and candidate IDs for the pose spread fit.
    ix = torch.arange(len(truth), device=y.device).repeat(4)
    jx = ix[torch.randperm(len(ix), generator=gen, device=y.device)]
    keep = ix != jx
    ix = ix[keep]
    jx = jx[keep]
    qi = torch.randint(10, ix.shape, generator=gen, device=y.device)
    qj = torch.randint(10, jx.shape, generator=gen, device=y.device)
    target_gap = (truth[ix] - truth[jx]).norm(dim=-1).mean()

    def components(ids, slots):
        alt = (slots - 1).clamp_min(0)
        mask = (slots > 0)[:, None, None]
        return torch.where(mask, dyn[ids, alt], q0[ids]), torch.where(mask, static[ids, alt], 0.0)

    i0, i1 = components(ix, qi)
    j0, j1 = components(jx, qj)
    offset = i0 - j0
    slope = i1 - j1
    lo, hi = 0.1, 10.0
    for _ in range(13):
        mid = (lo + hi) / 2
        if (offset + mid * slope).norm(dim=-1).mean() < target_gap:
            lo = mid
        else:
            hi = mid
    return torch.cat((one[:1] * ((lo + hi) / 2), one[1:4] * a, one[4:] * b))


@torch.no_grad()
def fit_slot_mixer(p, strength):
    """Reduce correlations among the nine complementary slots with a regularized Gram matrix."""
    identity = torch.eye(9, device=p.device, dtype=torch.float64)
    if strength == 0:
        return identity.float()
    gram = torch.zeros_like(identity)
    for b in p.split(128):
        z = b[:, 1:].flatten(2).double()
        z = z - z.mean(1, keepdim=True)
        gram += (z @ z.mT).sum(0) / (len(p) * z.shape[-1])
    # Eight directions describe contrasts; the all-ones direction carries the common mean.
    project = identity - torch.ones_like(identity) / 9
    target = gram.trace() / 8
    reg = 0.15 * target
    vals, u = torch.linalg.eigh(gram + reg * identity)
    gain = ((target + reg) / vals.clamp_min(reg)).pow(0.5 * strength).clamp(0.6, 1.8)
    return ((identity - project) + project @ ((u * gain[None]) @ u.T) @ project).float()


def mix_slots(p, mixer):
    z = p[:, 1:]
    mu = z.mean(1, keepdim=True)
    mixed = mu + torch.einsum("ij,bjtc->bitc", mixer, z - mu)
    return torch.cat((p[:, :1], mixed), dim=1)
