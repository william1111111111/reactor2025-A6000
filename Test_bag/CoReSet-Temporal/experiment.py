"""Shared setup for calibration and checkpoint selection."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
from predict import D


def setup(split):
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--official', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    if split == 'val':
        parser.add_argument('--config', type=Path, default=D / 'frozen.json')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    root = args.official.resolve()
    sys.path.insert(0, str(root))
    from framework.modules.post_processor import Processor
    torch.manual_seed(1234)
    processor = Processor(cfg_dir=str(root), ckpt_dir=str(root / 'pretrained_models/post_processor'),
                          clip_len_test=1000, device=torch.device('cuda:0'), num_preds=10)
    return args, processor


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, record):
    with path.open('x') as f:
        json.dump(record, f, indent=2, allow_nan=False)
