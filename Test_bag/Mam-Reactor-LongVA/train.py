from trajectory import trajectory_loss
import argparse
import csv
from pathlib import Path
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
cache = args.cache
D = args.output
D.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
from adjust import head

torch.manual_seed(1)
assert (cache / "complete").exists()
ids = [int(row[0]) for row in csv.reader(open(cache / "train_ids.csv"))]
assert len(set(ids)) == len(ids)
p = torch.nn.Parameter(torch.zeros(6, device="cuda"))
opt = torch.optim.Adam([p], lr=0.003)
print("TRAIN", len(ids))


def loss(x, y, lengths):
    pred = head(x, p)
    a, b = pred.mean(-2, True), y.mean(-2, True)
    u, v = pred - a, y - b
    ccc = (
        2
        * (u * v).mean(-2, True)
        / (
            u.square().mean(-2, True)
            + v.square().mean(-2, True)
            + (a - b).square()
            + 1e-5
        )
    )
    initial = torch.cat([x[..., :15].round(), x[..., 15:]], -1)

    def stat(t, dim):
        return t.var(dim, unbiased=False).mean((-1, -2))

    keep = sum((stat(pred, d) - stat(initial, d)).abs().mean() for d in (-2, -3))

    # Pairwise mean squared distance equals twice the unbiased query variance.
    def div(t):
        return 2 * t.var(-3, unbiased=True).mean((-1, -2))

    dv = div(pred) - div(initial)
    tv = stat(pred, -2) - 1.08 * stat(initial, -2)
    preserve = (dv / 0.15).square().mean() + 0.25 * (tv / 0.06).square().mean()
    return (
        (pred - y).square().mean()
        - ccc.mean()
        + keep
        + preserve
        + trajectory_loss(pred, y, lengths)
    )


data = []
lengths = []
for i in ids:
    x, y, n = torch.load(cache / f"train{i}.pt", weights_only=True)
    lengths.append(n)
    data.append((x, y))
X, Y = (torch.stack(t).cuda() for t in zip(*data))
lengths = torch.tensor(lengths, device="cuda")
print("long", int((lengths > 1500).sum()))
for e in range(1, 7):
    vals = []
    for j in torch.randperm(len(ids)).split(16):
        opt.zero_grad()
        val = loss(X[j], Y[j], lengths[j])
        val.backward()
        opt.step()
        vals.append(val.detach())
    assert torch.isfinite(p).all()
    with torch.no_grad():
        details = []
        for x in X.split(32):
            z = head(x, p)
            details.append(
                torch.stack([2 * z.var(-3).mean((-1, -2)), z.var(-2).mean((-1, -2))], 1)
            )
        print(
            e,
            torch.stack(vals).mean().item(),
            p.tolist(),
            "TRAIN q1-q9 (512 frames)",
            torch.cat(details).mean(0).tolist(),
        )
    if e % 2 == 0:
        torch.save(p.detach().cpu(), D / f"epoch{e}.pt")
