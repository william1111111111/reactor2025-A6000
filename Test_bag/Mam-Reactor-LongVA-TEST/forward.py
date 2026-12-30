"""Frozen Mam-Reactor with VAL-selected calibration, offline inference."""

from pathlib import Path
import argparse

import torch

folder = Path(__file__).resolve().parent
import generator as fw

config = "epoch6"


@torch.inference_mode()
def fuse(model, s):
    device = next(model.parameters()).device
    n = len(s[0])
    if n <= 750:
        return fw.predict(model, s)
    starts = list(range(0, n - 749, 375))
    if starts[-1] != n - 750:
        starts.append(n - 750)
    w = 1 - (torch.arange(750) - 374.5).abs() / 375.5
    acc = torch.zeros(10, n, 25)
    den = torch.zeros(n)
    for j in range(0, len(starts), 8):
        a = starts[j : j + 8]
        blocks = [torch.stack([x[t : t + 750] for t in a]).to(device) for x in s]
        raw = model(
            *blocks,
            torch.full((len(a),), 750, device=device, dtype=torch.long),
            residual_scale=0.95,
            style_residual_scale=0.95,
        )
        ys = (
            fw.apply_residual_channel_multipliers(
                model, raw, [1.8] * 15 + [0.4] * 2 + [1.6] * 8
            )
            .float()
            .cpu()
        )
        for t, y in zip(a, ys):
            acc[:, t : t + 750] += y * w[None, :, None]
            den[t : t + 750] += w
    return acc / den[None, :, None]


@torch.inference_mode()
def predict(model, normalized_streams, mode=config):
    from adjust import apply

    return apply(fuse(model, normalized_streams), mode)


load_model = fw.load_model


@torch.inference_mode()
def forward(model, audio, attributes, coefficients):
    streams = [torch.as_tensor(x, dtype=torch.float32, device="cpu") for x in (audio, attributes, coefficients)]
    return predict(model, fw.normalize(*streams, fw.CHECKPOINTS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    mode = str(args.checkpoint.resolve().with_suffix("")) if args.checkpoint else config
    if args.output.exists():
        parser.error("Use a new output path")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = fw.load_model()
    ids, preds = [], []
    for path in fw.sources(args.split)[: args.limit]:
        streams = fw.inputs(args.split, path, fw.CHECKPOINTS)
        y = predict(model, streams, mode)
        assert y.shape == (10, len(streams[0]), 25) and torch.isfinite(y).all()
        preds.append(y)
        ids.append(path.with_suffix("").as_posix())
    assert ids and len(ids) == len(set(ids))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "PRED": preds}, args.output)


if __name__ == "__main__":
    main()
