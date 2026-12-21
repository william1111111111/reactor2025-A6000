"""Fit on official train, choose a shared variant on dev, then evaluate the locked test model."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import RESULT, SOURCE, inputs, save_json, sha
from model import TextTrajectory
from tuning.refinement import (
    ResidualHead,
    apply_transform,
    cosine_basis,
    fit_head,
    fit_slot_mixer,
    mix_slots,
    spectral_transform,
    train_gains,
)

SEEDS = (11, 22, 33)
NAMES = ("DoT", "FgD", "Diversity", "MModality", "Variation")
GT_METRICS = ("DoT", "FgD", "Variation")
OUT = Path(os.environ.get("EMOAVA_TUNING_DIR", RESULT / "official_tuning")).expanduser().resolve()
POLICY = "Across all three seeds and two fixed dev draws, admit settings within 5% of dev GT on each of DoT, FgD and Variation. If none, admit settings within one percentage point of the smallest worst error. Rank admitted settings by the geometric mean of Diversity and MModality; break ties by the worst relative GT error."
DEV_DRAWS = (4013, 8759)


def read_model(seed, device):
    model = TextTrajectory(student=True).to(device).eval().requires_grad_(False)
    model.load_state_dict(
        torch.load(RESULT / f"seed{seed}/centered.pt", map_location=device, weights_only=True)
    )
    return model


def predict_batched(model, x):
    with torch.no_grad():
        return torch.cat([model(b) for b in x.split(80)])


def correct_batched(head, feat, base):
    if head is None:
        return base
    with torch.no_grad():
        return torch.cat([head(x, y) for x, y in zip(feat.split(128), base.split(128))])


def all_pairs(seq):
    total = seq.new_zeros((), dtype=torch.float64)
    for frames in seq.transpose(0, 1).split(4):
        total += torch.cdist(frames, frames).triu(1).sum(dtype=torch.float64)
    return float(total * (2 / (seq.shape[1] * len(seq) * (len(seq) - 1))))


def dev_metrics(pred, gold, std, mean):
    physical = pred * std + mean
    choices = physical[:-1]
    null = physical[-1]
    n = len(gold)
    rows = torch.arange(n, device=gold.device)
    samples = []
    for seed in DEV_DRAWS:
        rng = np.random.default_rng(seed)
        idx = rng.integers(10, size=n)
        j = (idx + rng.integers(1, 10, size=n)) % 10
        null_idx = rng.integers(10, size=n)
        chosen = choices[rows, idx]
        blank = null[null_idx]
        samples.append(
            (
                all_pairs(chosen),
                float(chosen.diff(dim=1).norm(dim=-1).mean()),
                float((blank[::2] - blank[1::2]).norm(dim=-1).mean()),
                float((chosen - choices[rows, j]).norm(dim=-1).mean()),
                float(chosen.var(1, unbiased=False).mean()),
            )
        )
    return dict(zip(NAMES, np.mean(samples, 0).tolist()))


def archive(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def fit(seed):
    rows, xc, yc = inputs()
    assert [r["split"] for r in rows[:13500]] == ["train"] * 12000 + ["dev"] * 1500
    device = "cuda"
    x = torch.tensor(xc[:12000], device=device)
    y = torch.tensor(yc[:12000], device=device)
    dev = torch.tensor(xc[12000:13500], device=device)
    dx = torch.cat((dev, torch.zeros_like(dev[:1])))
    dy = torch.tensor(yc[12000:13500], device=device)
    with np.load(SOURCE / "data.npz") as z:
        std = torch.tensor(z["std"], device=device)
        mean = torch.tensor(z["mean"], device=device)
    gold = dy * std + mean
    target = dict(
        DoT=all_pairs(gold),
        FgD=float(gold.diff(dim=1).norm(dim=-1).mean()),
        Variation=float(gold.var(1, unbiased=False).mean()),
    )
    model = read_model(seed, device)
    p = predict_batched(model, x)
    dp = predict_batched(model, dx)
    dest = OUT / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    basis = cosine_basis(device)
    subset = np.random.default_rng(9153).choice(len(y), 3072, replace=False)
    alternatives = {"original": dev_metrics(dp, gold, std, mean)}
    # Record baseline teacher and student performance on dev. Only students enter selection.
    teachers = []
    for q in range(10):
        net = TextTrajectory().cuda().eval()
        net.load_state_dict(
            torch.load(
                RESULT / f"seed{seed}" / f"teacher{q}.pt", map_location=device, weights_only=True
            )
        )
        teachers.append(predict_batched(net, dx))
    teacher_scores = dev_metrics(torch.stack(teachers, dim=1), gold, std, mean)
    del teachers
    print(seed, "baseline dev", alternatives["original"], "teachers", teacher_scores, flush=True)
    for version in ("base", "residual"):
        head = fit_head(x, p, y, seed) if version == "residual" else None
        if head:
            archive(dest / "head.pt", {k: v.cpu() for k, v in head.state_dict().items()})
        train = correct_batched(head, x, p)
        val = correct_batched(head, dx, dp)
        for kind in ("identity", "diagonal", "covariance"):
            mat = spectral_transform(train, y, basis, kind)
            gain = train_gains(train[subset], y[subset], std, basis, mat)
            for mode in ("spectrum", "moments"):
                if version == "base" and kind == "identity" and mode == "spectrum":
                    continue
                name = f"{version}_{kind}_{mode}"
                amplitudes = gain if mode == "moments" else torch.ones_like(gain)
                newval = apply_transform(val, basis, mat, amplitudes)
                assert torch.isfinite(newval).all()
                torch.testing.assert_close(newval[:, 0], dp[:, 0], atol=0, rtol=0)
                alternatives[name] = dev_metrics(newval, gold, std, mean)
                archive(
                    dest / (name + ".pt"),
                    dict(transform=mat.cpu(), gains=amplitudes.cpu(), head=version == "residual"),
                )
        print(seed, version, "done", flush=True)
    save_json(
        dest / "dev.json",
        dict(
            seed=seed,
            target=target,
            draws=DEV_DRAWS,
            policy=POLICY,
            teachers=teacher_scores,
            base_sha256=sha(RESULT / f"seed{seed}/centered.pt"),
            candidates=alternatives,
        ),
    )


def refine(seed):
    """Compare residual-head blending and regularized slot mixing, still exclusively on dev."""
    dest = OUT / f"seed{seed}"
    report = json.loads((dest / "dev.json").read_text())
    _, xc, yc = inputs()
    x = torch.tensor(xc[:12000], device="cuda")
    y = torch.tensor(yc[:12000], device="cuda")
    dx = torch.tensor(np.vstack((xc[12000:13500], np.zeros((1, 128), "float32"))), device="cuda")
    dy = torch.tensor(yc[12000:13500], device="cuda")
    with np.load(SOURCE / "data.npz") as data:
        std = torch.tensor(data["std"], device="cuda")
        mean = torch.tensor(data["mean"], device="cuda")
    model = read_model(seed, "cuda")
    train = predict_batched(model, x)
    val = predict_batched(model, dx)
    head = ResidualHead().cuda().eval().requires_grad_(False)
    head.load_state_dict(torch.load(dest / "head.pt", weights_only=True, map_location="cuda"))
    corrected = correct_batched(head, x, train)
    dcorrected = correct_batched(head, dx, val)
    subset = np.random.default_rng(9153).choice(len(x), 3072, replace=False)
    basis = cosine_basis("cuda")
    transform = torch.eye(53, device="cuda").expand(16, -1, -1).contiguous()
    for blend in (0.0, 0.35, 0.65, 1.0):
        bp = train.lerp(corrected, blend)
        dp = val.lerp(dcorrected, blend)
        for strength in (0.0, 0.5, 1.0):
            if strength == 0 and blend in (0.0, 1.0):
                continue
            mixer = fit_slot_mixer(bp, strength)
            train_sample = mix_slots(bp[subset], mixer)
            gains = train_gains(train_sample, y[subset], std, basis, transform)
            newval = apply_transform(mix_slots(dp, mixer), basis, transform, gains)
            torch.testing.assert_close(newval[:, 0], val[:, 0], atol=0, rtol=0)
            key = f"blend{round(blend * 100):02d}_mix{round(strength * 100):02d}"
            report["candidates"][key] = dev_metrics(newval, dy * std + mean, std, mean)
            archive(
                dest / (key + ".pt"),
                dict(
                    head=bool(blend),
                    blend=blend,
                    slot_mixer=mixer.cpu(),
                    transform=transform.cpu(),
                    gains=gains.cpu(),
                ),
            )
    save_json(dest / "dev.json", report)
    print(seed, "dev refinement complete", flush=True)


def select():
    reports = [json.loads((OUT / f"seed{s}/dev.json").read_text()) for s in SEEDS]
    assert all(r["policy"] == POLICY for r in reports)
    rows = {}
    for name in reports[0]["candidates"]:
        means = {k: float(np.mean([r["candidates"][name][k] for r in reports])) for k in NAMES}
        error = max(abs(means[k] / reports[0]["target"][k] - 1) for k in GT_METRICS)
        rows[name] = dict(metrics=means, worst_relative_deviation=error)
    floor = min(r["worst_relative_deviation"] for r in rows.values())
    eligible = [
        n
        for n, r in rows.items()
        if r["worst_relative_deviation"] <= (0.05 if floor <= 0.05 else floor + 0.01)
    ]
    winner = max(
        eligible,
        key=lambda n: (
            np.sqrt(rows[n]["metrics"]["Diversity"] * rows[n]["metrics"]["MModality"]),
            -rows[n]["worst_relative_deviation"],
        ),
    )
    weights = {}
    for s in SEEDS:
        base = RESULT / f"seed{s}/centered.pt"
        dest = OUT / f"seed{s}"
        paths = [base]
        if winner != "original":
            paths.append(dest / f"{winner}.pt")
        if winner != "original" and torch.load(dest / f"{winner}.pt", weights_only=True)["head"]:
            paths.append(dest / "head.pt")
        weights[str(s)] = {p.name: sha(p) for p in paths}
    save_json(
        OUT / "selection.json",
        dict(
            policy=POLICY,
            selected=winner,
            eligible=eligible,
            seeds=SEEDS,
            target=reports[0]["target"],
            weights=weights,
            dev=rows,
        ),
    )
    for n, v in rows.items():
        print(n, {k: round(val, 3) for k, val in v["metrics"].items()}, flush=True)
    print("Selected", winner, "dev GT", reports[0]["target"])


class TunedStudent(torch.nn.Module):
    def __init__(self, seed, device="cpu"):
        super().__init__()
        lock = json.loads((OUT / "selection.json").read_text())
        name = lock["selected"]
        dest = OUT / f"seed{seed}"
        for fn, expected in lock["weights"][str(seed)].items():
            path = (RESULT / f"seed{seed}" if fn == "centered.pt" else dest) / fn
            if sha(path) != expected:
                raise ValueError(f"Checkpoint differs from selected configuration: {path}")
        self.student = read_model(seed, device)
        self.head = None
        self.blend = 1.0
        self.register_buffer("slot_mixer", None)
        self.register_buffer("basis", cosine_basis(device))
        self.enabled = name != "original"
        if self.enabled:
            weights = torch.load(dest / f"{name}.pt", map_location=device, weights_only=True)
            self.register_buffer("transform", weights["transform"])
            self.register_buffer("gains", weights["gains"])
            self.blend = float(weights.get("blend", 1.0))
            self.slot_mixer = weights.get("slot_mixer")
            if weights["head"]:
                self.head = ResidualHead().to(device).eval()
                self.head.load_state_dict(
                    torch.load(dest / "head.pt", map_location=device, weights_only=True)
                )

    def forward(self, x):
        p = self.student(x)
        if self.head is not None:
            p = p.lerp(self.head(x, p), self.blend)
        if self.slot_mixer is not None:
            p = mix_slots(p, self.slot_mixer)
        return apply_transform(p, self.basis, self.transform, self.gains) if self.enabled else p


@torch.inference_mode()
def test():
    lock = json.loads((OUT / "selection.json").read_text())
    from metrics import sample_metrics, verify_splits

    rows, x, _ = inputs()
    verify_splits(rows)
    rng = np.random.default_rng(20261211)
    slots = rng.integers(10, size=1500)
    partner = (slots + rng.integers(1, 10, size=1500)) % 10
    null_slots = rng.integers(10, size=1500)
    with np.load(SOURCE / "data.npz") as z:
        std, mean = z["std"], z["mean"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat = torch.from_numpy(np.concatenate((x[13500:], np.zeros((1, 128), np.float32)))).to(device)
    per_seed = {}
    for s in SEEDS:
        model = TunedStudent(s, device).eval()
        p = predict_batched(model, feat).cpu().numpy() * std + mean
        assert np.isfinite(p).all() and p.shape == (1501, 10, 16, 53)
        out = sample_metrics(
            p[np.arange(1500), slots], p[np.arange(1500), partner], p[-1][null_slots], device
        )
        per_seed[s] = {k: float(np.mean(out[k])) for k in NAMES}
        print(s, per_seed[s], flush=True)
    avg = {k: float(np.mean([p[k] for p in per_seed.values()])) for k in NAMES}
    save_json(
        OUT / "official_test.json",
        dict(
            variant=lock["selected"],
            selection_sha256=sha(OUT / "selection.json"),
            split="official test, 1500 rows, 16 phases",
            Cppl=None,
            per_seed=per_seed,
            mean=avg,
        ),
    )
    print("Mean:", avg, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fit", "refine", "select", "test"])
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.action == "fit":
        if args.seed is None:
            parser.error("fit requires --seed")
        fit(args.seed)
    elif args.action == "refine":
        if args.seed is None:
            parser.error("refine requires --seed")
        refine(args.seed)
    elif args.action == "select":
        select()
    else:
        test()
