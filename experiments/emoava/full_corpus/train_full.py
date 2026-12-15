"""Full-corpus factorial retraining from the three archived global calibrations."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import ROOT as PILOT
HERE = PILOT/'full_corpus'
from experiment import Anchor, QueryModel, Samples, costs, objective
from temporal_variance.fit_variance import CenteredModel, variance_loss

ARMS = {'free_v0': (False, 0), 'free_v16': (False, 16),
        'keep_v0': (True, 0), 'keep_v16': (True, 16),
        'free_v4': (False, 4), 'keep_v4': (True, 4)}
EPOCHS, BATCH_SIZE = 10, 96


def setup():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def grouped_batches(groups, rng=None):
    # Partition large pools evenly. All valid rows are used exactly once per pass.
    chunks = []
    for group in groups.values():
        ids = np.asarray(group)
        if len(ids) > 10:
            if rng is not None:
                ids = rng.permutation(ids)
            chunks.extend(np.array_split(ids, (len(ids) + 9) // 10))
        else:
            chunks.append(ids)
    order = np.arange(len(chunks)) if rng is None else rng.permutation(len(chunks))
    for start in range(0, len(order), BATCH_SIZE):
        batch = [chunks[i] for i in order[start:start+BATCH_SIZE]]
        lengths = np.array([len(g) for g in batch])
        mask = np.arange(lengths.max())[None, :] < lengths[:, None]
        padded = np.repeat(np.array([g[0] for g in batch])[:, None], lengths.max(), axis=1)
        padded[mask] = np.concatenate(batch)
        yield padded, mask


def loss_for_set(p, y, mask):
    # With one reference, uniform balanced transport has a unique plan. There is
    # no observation of between-reference spread, so only apply that term on multi-reference inputs.
    multi = mask.sum(1) > 1
    total = p.new_zeros(())
    if (~multi).any():
        total = (p[~multi] - y[~multi, :1]).square().mean(dim=(1, 2, 3)).sum()
    if multi.any():
        total = total + multi.sum() * objective(p[multi], y[multi], mask[multi], 'balanced')
    return total / len(p)


@torch.inference_mode()
def validate(model, samples):
    values = []
    for ids, mask_np in grouped_batches(samples.groups['dev']):
        mask = torch.as_tensor(mask_np, device='cuda')
        index = torch.as_tensor(ids, device='cuda', dtype=torch.long)
        c = costs(model(samples.x[index[:, 0]]), samples.y[index])
        gt_to_q = (c.min(1).values * mask).sum(1) / mask.sum(1)
        q_to_gt = c.masked_fill(~mask[:, None], torch.inf).min(2).values.mean(1)
        values.extend(((gt_to_q + q_to_gt) / 2).tolist())
    assert len(values) == len(samples.groups['dev'])
    return float(np.mean(values))


def load_warm(seed):
    path = PILOT / 'temporal_variance/global' / f'seed{seed}' / 'calibrated.pth'
    m = QueryModel(Anchor()).cuda().eval()
    m.load_state_dict(torch.load(path, weights_only=True))
    return m.requires_grad_(False)


def train(seed, arms):
    setup()
    samples = Samples()
    warm = load_warm(seed)
    dest = HERE / f'seed{seed}'
    dest.mkdir(exist_ok=True)
    expected = np.sort(samples.train_ids)
    log = dest/'fit.json'
    history = json.loads(log.read_text()) if log.exists() else {}
    for name in arms:
        keep, weight = ARMS[name]
        torch.manual_seed(seed + 250)
        net = QueryModel(Anchor()).cuda()
        net.load_state_dict(warm.state_dict())
        model = CenteredModel(net, warm) if keep else net
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.0008)
        rng = np.random.default_rng(seed + 250)
        scores = []
        for epoch in range(1, EPOCHS + 1):
            net.train()
            used = []
            steps = 0
            for ids, mask_np in grouped_batches(samples.groups['train'], rng):
                used.extend(ids[mask_np].tolist())
                mask = torch.as_tensor(mask_np, device='cuda')
                index = torch.as_tensor(ids, device='cuda', dtype=torch.long)
                p = model(samples.x[index[:, 0]])
                y = samples.y[index]
                loss = loss_for_set(p, y, mask)
                if weight:
                    loss = loss + weight * variance_loss(p, y, mask)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
                steps += 1
            np.testing.assert_array_equal(np.sort(used), expected)
            model.eval()
            score = validate(model, samples)
            assert np.isfinite(score)
            if not scores or score < min(scores):
                torch.save(net.state_dict(), dest / f'{name}.pth')
            scores.append(score)
            print(seed, name, epoch, steps, round(score, 5), flush=True)
        history[name] = dict(validation=scores, selected_epoch=1+int(np.argmin(scores)),
                             steps_per_epoch=steps, unique_rows_per_epoch=len(used))
        (dest/'fit.json').write_text(json.dumps(history, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('seed', type=int, choices=[11, 22, 33])
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    args = ap.parse_args()
    train(args.seed, args.arms)
