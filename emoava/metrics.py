"""Five EmoAva Table 2 generation metrics on the shared 16-phase grid."""

import hashlib

import numpy as np
import torch

from prepare import read, SPLITS


def verify_splits(rows):
    for split in SPLITS:
        texts = read(split, "text")
        clips = read(split, "exps")
        entries = [row for row in rows if row["split"] == split]
        assert len(entries) == len(texts) == len(clips)
        for i, (text, clip, row) in enumerate(zip(texts, clips, entries)):
            digest = hashlib.sha256(clip.tobytes()).hexdigest()
            assert (i, text, digest) == (row["index"], row["text"], row["sha"])


def pair_gap(a, b):
    n = min(len(a), len(b))
    return np.linalg.norm(a[:n] - b[:n], axis=1).mean()


def all_pairs(seqs, device):
    # Eq. 15 with the same framewise L2 distance as used for the two pair metrics.
    lengths = np.array([len(s) for s in seqs])
    order = np.argsort(-lengths)
    lens = lengths[order]
    pad = np.zeros((len(seqs), lens[0], 53), np.float32)
    for i, j in enumerate(order):
        pad[i, : lens[i]] = seqs[j]
    x = torch.from_numpy(pad).to(device=device, dtype=torch.float64)
    pair_weight = torch.as_tensor(1 / np.minimum.outer(lens, lens), device=device)
    total = x.new_zeros(())
    for t in range(lens[0]):
        n = int((lens > t).sum())
        if n < 2:
            break
        dist = torch.cdist(x[:n, t], x[:n, t])
        total += (dist * pair_weight[:n, :n]).triu(1).sum()
    return float(2 * total / (len(seqs) * (len(seqs) - 1)))


def sample_metrics(chosen, second, null, device):
    assert len(chosen) == len(second) == len(null) == 1500
    return dict(
        DoT=all_pairs(chosen, device),
        FgD=np.array(
            [
                np.linalg.norm(np.diff(x, axis=0), axis=1).mean() if len(x) > 1 else 0.0
                for x in chosen
            ]
        ),
        Variation=np.array([x.var(axis=0).mean() for x in chosen]),
        MModality=np.array([pair_gap(a, b) for a, b in zip(chosen, second)]),
        Diversity=np.array([pair_gap(a, b) for a, b in zip(null[::2], null[1::2])]),
    )
