"""Portable TRAIN search. Reuse group scores across all 18 cubed combinations."""
from itertools import product
from pathlib import Path
import numpy as np
from experiment import setup, save
from sample import sample_train
from evaluate import all_session_targets
from fast_frc import pairwise_frc
from method import adjust, config, grids
from multiscale import branches, fw

indices = np.array(list(product(*(range(len(g)) for g in grids))))


def parts(p, y):
    from tslearn.metrics import dtw
    corr, dist, div = [], [], []
    for a, b, scale in zip(p.split([15, 2, 8], -1), y.split([15, 2, 8], -1), [1/15, 1, 1/8]):
        corr.append(pairwise_frc(b.numpy(), a.numpy()) * a.shape[-1] / 25)
        div.append(2 * a.double().var(0).mean().item() * a.shape[-1] / 25)
        dist.append([[scale * dtw(x, z) for z in b.numpy()] for x in a.numpy()])
    return np.array(corr), np.array(dist), np.array(div)


def combine(values):
    c, d, v = [np.stack(group) for group in zip(*values)]

    def merge(x, idx):
        return sum(x[idx[:, k], k] for k in range(3))

    return np.concatenate([np.stack([merge(c, z).max(-1).sum(-1),
                                     merge(d, z).min(-1).sum(-1), merge(v, z)], axis=1)
                           for z in np.array_split(indices, 60)])


def choose(lengths, scores):
    assert np.isfinite(scores).all()
    bins = {'short': lengths <= 750, 'medium': (lengths > 750) & (lengths <= 1500),
            'long': lengths > 1500}
    ids = {}
    for label, mask in bins.items():
        m = scores[mask].mean(0)
        weighted = np.average(scores[mask, :, 1], axis=0, weights=1 + (lengths[mask] > 3000).astype(int))
        allowed = np.ones(len(indices), bool)
        limits = [(1.22, .162), (1.20, .16)]
        if label == 'short':
            allowed = (indices > 0).all(1) | (indices == 0).all(1)
            limits = [(.98 * m[0, 0], .92 * m[0, 2])]
        for fmin, vmin in limits:
            valid = np.flatnonzero(allowed & (m[:, 0] >= fmin) & (m[:, 2] >= vmin))
            if len(valid):
                break
        choice = min(valid, key=lambda j: (weighted[j], -m[j, 0], j)) if len(valid) else 0
        ids[label] = indices[choice].tolist()
    return ids


if __name__ == '__main__':
    args, processor = setup('train')
    rows = sample_train(args.data)
    model = fw.load_student(args.weights / 'epoch4.pt', device='cuda')
    scores = []
    for key, n in rows:
        x = fw.read_inputs(args.data / 'train', Path(key + '.npy'))
        out, _ = branches(model, x, ['local', 'global'])
        y = all_session_targets(args.data / 'train', key, out['local'], processor)
        scores.append(combine(parts(adjust(out, config([j]*3)), y) for j in range(len(grids[0]))))
        print(len(scores), '/', len(rows), flush=True)
    ids = choose(np.array([n for _, n in rows]), np.stack(scores))
    save(args.output, dict(split='train', index=ids, parameters={k: config(v) for k, v in ids.items()}))
