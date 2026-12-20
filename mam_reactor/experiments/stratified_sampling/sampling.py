"""MARS training reference selection, extracted from the stratified runs."""

import hashlib
import random

import numpy as np
from sklearn.cluster import KMeans


def standardize(descriptors):
    """Fit on the active training split before indexing a session/role pool."""
    x = np.asarray(descriptors, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 75 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty training matrix of shape (N, 75)")
    return (x - x.mean(axis=0)) / x.std(axis=0).clip(min=1e-8)


def partition(pool, paired_index, k=10):
    """Group the opposite-role alternatives for a fixed pair. Cache across epochs."""
    if not 0 <= paired_index < len(pool) or not 2 <= k <= len(pool):
        raise ValueError("Check the paired index and ensure the pool contains at least k records")
    ids = np.delete(np.arange(len(pool)), paired_index)
    km = KMeans(n_clusters=k - 1, n_init=20, random_state=1, algorithm="lloyd")
    km.fit(pool[ids])
    groups = []
    for label, center in enumerate(km.cluster_centers_):
        members = ids[km.labels_ == label]
        if not len(members):
            raise ValueError("Training pool has too few distinct descriptors")
        distances = np.linalg.norm(pool[members] - center, axis=1)
        groups.append(members[np.argsort(distances, kind="stable")].tolist())
    return groups


def select(paired_index, groups, record, epoch, seed=1, policy="stratified"):
    """Return local pool indices. Use the input's relative POSIX path and global epoch."""
    payload = f"{seed}|{epoch}|{record}|target-selection".encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:8], "big"))
    if policy == "stratified":
        return [paired_index] + [rng.choice(group) for group in groups]
    if policy == "random":
        alternatives = sorted(i for group in groups for i in group)
        rng.shuffle(alternatives)
        return [paired_index] + alternatives[:len(groups)]
    raise ValueError(f"Unknown sampling policy {policy!r}")
