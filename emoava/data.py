"""Prepare fixed FLAME reference assignments using only the official training split."""

import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
RESULT = Path(os.environ.get("EMOAVA_CORESET_RESULTS", HERE / "results")).expanduser().resolve()
SOURCE = RESULT / "prepared"
K = 10


def groups(rows):
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[row["text"]].append(i)
    return result


def inputs():
    rows = json.loads((SOURCE / "data_rows.json").read_text())
    with np.load(SOURCE / "data.npz") as data:
        x, y = data["x"], data["y"]
    assert x.shape == (15000, 128) and y.shape == (15000, 16, 53)
    assert [r["split"] for r in rows] == ["train"] * 12000 + ["dev"] * 1500 + ["test"] * 1500
    return rows, x, y


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare():
    sys.path.insert(0, str(HERE.parent / "release"))
    from coreset_reactor.prepare_references import paired_farthest_indices
    from coreset_reactor.train_mode_reference_teacher import entropy_matched_log_prior

    rows, _, y = inputs()
    rows, y = rows[:12000], y[:12000]
    fields = np.concatenate((y.mean(1), y.std(1), np.abs(np.diff(y, axis=1)).mean(1)), 1)
    mean, std = fields.mean(0), fields.std(0).clip(0.03)
    values = (fields - mean) / std
    centers = KMeans(n_clusters=9, n_init=10, random_state=1).fit(values).cluster_centers_
    prior_scale = fields[:, :106].std(0).clip(0.03)
    by_text = groups(rows)
    max_refs = max(len(v) for v in by_text.values())
    assignment = np.full((len(rows), K), -1, dtype=np.int32)
    assignment[:, 0] = np.arange(len(rows))
    # Each auxiliary teacher's assigned motion keys its same-text prior.
    pool = np.zeros((len(rows), max_refs), dtype=np.int32)
    log_prior = np.full(pool.shape, -np.inf, np.float32)
    histogram = defaultdict(int)
    for ids in by_text.values():
        by_hash = {rows[i]["sha"]: i for i in reversed(ids)}
        unique = sorted(by_hash.values())
        histogram[len(unique)] += 1
        pos = {rows[i]["sha"]: j for j, i in enumerate(unique)}
        flat = y[unique].reshape(len(unique), -1).astype("float64")
        gram = flat @ flat.T
        norm = np.diag(gram)
        dist = np.maximum(norm[:, None] + norm[None, :] - 2 * gram, 0) / flat.shape[1]
        feat = fields[unique, :106] / prior_scale
        prior = entropy_matched_log_prior(
            np.square(feat[:, None] - feat).mean(-1), effective_count=8
        )
        for i in ids:
            q0 = pos[rows[i]["sha"]]
            pool[i, : len(unique)] = unique
            log_prior[i, : len(unique)] = prior[q0]
            if len(unique) == 1:
                continue
            chosen = paired_farthest_indices(dist, q0) if len(unique) > K else range(len(unique))
            others = [unique[t] for t in chosen if t != q0]
            cost = np.square(values[others, None] - centers[None]).mean(-1)
            ref, slot = linear_sum_assignment(cost)
            assignment[i, slot + 1] = np.array(others)[ref]
            used = assignment[i, assignment[i] >= 0]
            assert len(used) == min(len(unique), K)
            assert len({rows[j]["sha"] for j in used}) == len(used)
            assert all(rows[j]["text"] == rows[i]["text"] for j in used)
    RESULT.mkdir(parents=True, exist_ok=True)
    dest = RESULT / "assignments.npz"
    tmp = RESULT / "assignments.tmp.npz"
    np.savez_compressed(
        tmp,
        assignment=assignment,
        pool=pool,
        log_prior=log_prior,
        centers=centers,
        descriptor_mean=mean,
        descriptor_std=std,
    )
    tmp.replace(dest)
    meta = dict(
        records=len(rows),
        texts=len(by_text),
        distinct_references_histogram=histogram,
        per_slot_records=(assignment >= 0).sum(0).tolist(),
        per_slot_unique_targets=[len(set(v[v >= 0].tolist())) for v in assignment.T],
        per_slot_texts=[
            len({rows[i]["text"] for i in np.flatnonzero(v >= 0)}) for v in assignment.T
        ],
        assignment_sha256=sha(dest),
        rows_sha256=sha(SOURCE / "data_rows.json"),
        data_sha256=sha(SOURCE / "data.npz"),
    )
    save_json(RESULT / "assignment_audit.json", meta)
    print("assigned training targets", meta["per_slot_records"], flush=True)


if __name__ == "__main__":
    prepare()
