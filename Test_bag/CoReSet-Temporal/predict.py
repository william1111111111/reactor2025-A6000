"""Source-only temporal inference with the frozen TRAIN parameters."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import forward as fw
from method import adjust, config
from multiscale import branches

D = Path(__file__).resolve().parent
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False


def settings(path):
    record = json.loads(path.read_text())
    params = record['parameters']
    if record['split'] != 'train' or params != {k: config(v) for k, v in record['index'].items()}:
        raise ValueError('Invalid TRAIN calibration')
    return params


@torch.inference_mode()
def predict(student, inputs, cfg):
    if len(inputs[0]) <= 750:
        return adjust({'local': fw.forward(student, *inputs, soft=True)}, cfg)
    out, _ = branches(student, inputs, ['local', 'global'])
    return adjust(out, cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=D / "frozen.json")
    parser.add_argument("--selection", type=Path, default=D / "selection.json")
    args = parser.parse_args()
    if args.output.exists() or (args.limit is not None and args.limit < 1):
        parser.error('Use an unused output path and a positive limit.')
    selected = json.loads(args.selection.read_text())
    if hashlib.sha256(args.config.read_bytes()).hexdigest() != selected['frozen_sha']:
        parser.error('Config differs from the one used for checkpoint selection.')
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != selected['weight_sha']:
        parser.error('Checkpoint does not match selection. Check the epoch and export format.')
    cfg = settings(args.config)
    chosen = selected['epoch']
    student = fw.load_student(args.checkpoint, device=args.device)
    paths = fw.sources(args.split)[:args.limit]
    assert paths
    ids = [path.with_suffix('').as_posix() for path in paths]
    predictions = []
    for path in paths:
        inputs = fw.read_inputs(args.split, path)
        pred = predict(student, inputs, cfg)
        assert torch.isfinite(pred).all() and pred.shape == (10, len(inputs[0]), 25)
        predictions.append(pred)
    with args.output.open('xb') as f:
        torch.save(dict(ids=ids, PRED=predictions, epoch=chosen, parameters=cfg), f)
