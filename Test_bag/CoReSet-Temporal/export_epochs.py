"""Convert trusted local A0 training snapshots to inference-only checkpoints."""
import argparse
from pathlib import Path
import torch
from experiment import digest
from predict import fw

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    template = torch.load(args.template, map_location='cpu', weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, 5):
        # Training snapshots contain NumPy RNG state. Only load your own runs.
        raw = torch.load(args.run / f'student_epoch{epoch:04}.pth', map_location='cpu', weights_only=False)
        assert raw['epoch'] == epoch
        target = args.output / f'epoch{epoch}.pt'
        state = dict(state_dict=raw['state_dict'], normalization=template['normalization'],
                     student_config=template['student_config'], epoch=epoch)
        torch.save(state, target.with_suffix('.tmp'))
        target.with_suffix('.tmp').rename(target)
        fw.load_student(target)
        print(epoch, digest(target))
