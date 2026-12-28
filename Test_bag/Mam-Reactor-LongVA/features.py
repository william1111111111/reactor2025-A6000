from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import torch
from predict import fuse, fw

parser = argparse.ArgumentParser()
parser.add_argument("--train", type=Path, required=True)
parser.add_argument("--cache", type=Path, required=True)
args = parser.parse_args()
cache = args.cache
cache.mkdir(parents=True, exist_ok=False)
split = args.train
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
paths = fw.sources(split)
assert len(paths) == 3320
net = fw.load_model().eval()


def read(p):
    y = fw._read(
        split
        / "facial-attributes"
        / ("listener" if p.parts[0] == "speaker" else "speaker")
        / p.parts[1]
        / p.name,
        25,
    )
    if len(y) <= 750:
        return None
    x = fw.inputs(split, p, fw.CHECKPOINTS)
    if len(x[0]) <= 750:
        return None
    if len(y) != len(x[0]):
        y = torch.nn.functional.interpolate(
            y.T[None], size=len(x[0]), mode="linear", align_corners=False
        )[0].T
    return x, y


with ThreadPoolExecutor(5) as io, open(cache / "train_ids.csv", "w") as f:
    for i, r in enumerate(io.map(read, paths)):
        if r is None:
            continue
        x, y = r
        pred = fuse(net, x)
        assert torch.isfinite(pred).all()
        ix = torch.linspace(0, len(y) - 1, 512).round().long()
        torch.save((pred[1:, ix], y[None, ix], len(y)), cache / f"train{i}.pt")
        print(i, paths[i], len(y), sep=",", file=f, flush=True)
        if i % 100 == 0:
            print(i)
(cache / "complete").touch()
