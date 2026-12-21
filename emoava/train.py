"""Fit a paired teacher, nine sparsely supervised specialists, then both students."""

import argparse
from copy import deepcopy
import json

import numpy as np
import torch
from torch.nn import functional as F

from data import RESULT, K, inputs, groups, sha, save_json
from model import TextTrajectory, concordance, residual_loss, trajectory_loss

TEACHER_EPOCHS = 10
SPECIALIST_STEPS = 160
STUDENT_EPOCHS = 8
BATCH = 96


def batches(ids, rng, size):
    order = rng.permutation(ids)
    return (order[i : i + size] for i in range(0, len(order), size))


def optimizer(net, lr):
    return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)


def update(loss, net, opt):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
    opt.step()


def checkpoint(net, path):
    tmp = path.with_suffix(".tmp")
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, tmp)
    tmp.replace(path)


def fit_teachers(seed, x, y, assignment, pool, logprior, dest, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    anchor = TextTrajectory().to(device)
    opt = optimizer(anchor, 0.001)
    n = len(assignment)
    for epoch in range(TEACHER_EPOCHS):
        for idx in batches(np.arange(n), rng, BATCH):
            update(trajectory_loss(anchor(x[idx]), y[idx]), anchor, opt)
    checkpoint(anchor, dest / "teacher0.pt")
    models = [anchor.eval().requires_grad_(False)]
    for slot in range(1, K):
        net = deepcopy(anchor).train().requires_grad_(True)
        opt = optimizer(net, 0.0007)
        valid = np.flatnonzero(assignment[:, slot] >= 0)
        step = 0
        while step < SPECIALIST_STEPS:
            for idx in batches(valid, rng, min(48, len(valid))):
                target = assignment[idx, slot]
                prediction = net(x[idx])
                refs = y[pool[target]]
                scores = concordance(prediction[:, None], refs)
                weighted = 0.05 * torch.logsumexp(scores / 0.05 + logprior[target], dim=1)
                loss = F.mse_loss(prediction, y[target]) + 1 - weighted.mean()
                update(loss, net, opt)
                step += 1
                if step == SPECIALIST_STEPS:
                    break
        checkpoint(net, dest / f"teacher{slot}.pt")
        models.append(net.eval().requires_grad_(False))
    return models


@torch.inference_mode()
def cache(models, x):
    return torch.cat([torch.stack([m(a) for m in models], 1) for a in x.split(128)], 0)


def calibrate(net, x, t, seed):
    spread = t - t.mean(1, keepdim=True)
    scales = torch.stack(
        [spread[..., :50].square().mean().sqrt(), spread[..., 50:].square().mean().sqrt()]
    ).clamp_min(0.01)
    del spread
    rng = np.random.default_rng(seed + 36)
    ratios = []
    for idx in list(batches(np.arange(len(x)), rng, 64))[:5]:
        p = net(x[idx])
        base = trajectory_loss(p, t[idx])
        rel = residual_loss(p, t[idx], scales)

        def norm(loss, retain):
            gradients = torch.autograd.grad(loss, net.parameters(), retain_graph=retain)
            return torch.stack([g.norm().square() for g in gradients]).sum().sqrt().item()

        ratios.append(norm(base, True) / max(norm(rel, False), 1e-10))
    return scales, min(1.0, 0.25 * float(np.median(ratios)))


@torch.inference_mode()
def dev_distance(net, dev_x, dev_y, dev_groups):
    """Mean over texts of the average of both directed nearest-trajectory MSEs."""
    ids = list(dev_groups.values())
    scores = []
    for start in range(0, len(ids), 128):
        rows = ids[start : start + 128]
        idx = np.array([v + [v[0]] * (max(map(len, rows)) - len(v)) for v in rows])
        mask = (
            torch.arange(idx.shape[1], device=dev_y.device)[None]
            < torch.tensor(list(map(len, rows)), device=dev_y.device)[:, None]
        )
        p = net(dev_x[idx[:, 0]]).flatten(2)
        refs = dev_y[idx].flatten(2)
        d = torch.cdist(p, refs).square() / p.shape[-1]
        gt = (d.min(1).values * mask).sum(1) / mask.sum(1)
        cand = d.masked_fill(~mask[:, None], torch.inf).min(2).values.mean(1)
        scores.extend(((gt + cand) / 2).tolist())
    return float(np.mean(scores))


def train(seed, device):
    rows, features, targets = inputs()
    x = torch.from_numpy(features[:12000]).to(device)
    y = torch.from_numpy(targets[:12000]).to(device)
    dx = torch.from_numpy(features[12000:13500]).to(device)
    dy = torch.from_numpy(targets[12000:13500]).to(device)
    dev_groups = groups(rows[12000:13500])
    dest = RESULT / f"seed{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    audit = json.loads((RESULT / "assignment_audit.json").read_text())
    assert sha(RESULT / "assignments.npz") == audit["assignment_sha256"]
    with np.load(RESULT / "assignments.npz") as a:
        assignment = a["assignment"]
        pool = torch.from_numpy(a["pool"].astype("int64")).to(device)
        prior = torch.from_numpy(a["log_prior"]).to(device)
    bank = fit_teachers(seed, x, y, assignment, pool, prior, dest, device)
    print(f"seed {seed}: ten teachers trained", flush=True)
    # Clone the inference cache to a normal tensor for autograd in student training.
    t = cache(bank, x).clone()
    assert t.shape == (12000, K, 16, 53) and torch.isfinite(t).all()
    torch.manual_seed(seed + 410)
    initial = TextTrajectory(student=True).to(device)
    load = initial.load_state_dict(bank[0].state_dict(), strict=False)
    assert load.missing_keys == ["experts.weight"] and not load.unexpected_keys
    scales, weight = calibrate(initial, x, t, seed)
    meta = dict(
        seed=seed,
        device=str(device),
        teacher_epochs=TEACHER_EPOCHS,
        specialist_updates=SPECIALIST_STEPS,
        student_epochs=STUDENT_EPOCHS,
        batch=BATCH,
        scales=scales.tolist(),
        weight=weight,
        arms={},
        assignment_sha256=audit["assignment_sha256"],
    )
    for arm in ("trajectory", "centered"):
        net = deepcopy(initial)
        opt = optimizer(net, 0.0015)
        rng = np.random.default_rng(seed + 121)
        best = float("inf")
        history = []
        for epoch in range(1, STUDENT_EPOCHS + 1):
            net.train()
            for idx in batches(np.arange(len(x)), rng, BATCH):
                p = net(x[idx])
                target = t[idx]
                loss = trajectory_loss(p, target)
                if arm == "centered":
                    loss = loss + weight * residual_loss(p, target, scales)
                update(loss, net, opt)
            value = dev_distance(net.eval(), dx, dy, dev_groups)
            history.append(value)
            if value < best:
                best = value
                checkpoint(net, dest / f"{arm}.pt")
        meta["arms"][arm] = dict(dev_history=history, selected_epoch=int(np.argmin(history)) + 1)
        print(f"seed {seed}: {arm} best dev {best:.4f}", flush=True)
    save_json(dest / "fit.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.seed, args.device)
