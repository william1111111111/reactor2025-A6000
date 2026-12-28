"""Rebuild the 100 TRAIN inputs without distributing clip IDs."""
from collections import defaultdict
import numpy as np
import forward as fw


def sample_train(data):
    paths = fw.sources(data / 'train')
    assert len(paths) == 3320
    groups, short, long = defaultdict(list), defaultdict(list), defaultdict(list)
    rng = np.random.default_rng(2026)

    def draw(pool):
        return [g[rng.integers(len(g))] for _, g in sorted(pool.items())]

    for path in paths:
        n = np.load(data / 'train/facial-attributes' / path, mmap_mode='r').reshape(-1, 25).shape[0]
        row = [path.with_suffix('').as_posix(), n]
        if n <= 750:
            short[path.parts[:2]].append(row)
        else:
            groups[(*path.parts[:2], n > 1500)].append(row)
    base = draw(groups)
    rng = np.random.default_rng(2027)
    for (_, session, is_long), group in groups.items():
        if is_long:
            for row in group:
                if row not in base:
                    long[session].append(row)
    rows = base + draw(short) + draw(long)
    assert len(rows) == len(set(k for k, n in rows)) == 100
    return rows
