import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch


def reference_paths(split, clip_id):
    key = Path(clip_id)
    if key.is_absolute() or ".." in key.parts or len(key.parts) != 3:
        raise ValueError(f"Invalid input ID {key}")
    role, session, name = key.parts
    opposite = {"speaker": "listener", "listener": "speaker"}[role]
    pool = Path(split) / "facial-attributes" / opposite / session
    paired = pool / (name.removesuffix(".npy") + ".npy")
    if not paired.is_file():
        raise FileNotFoundError(paired)
    return [paired] + [p for p in sorted(pool.glob("*.npy")) if p != paired]


def attributes(path):
    x = torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32))
    if not x.numel() or x.shape[-1] != 25 or not torch.isfinite(x).all():
        raise ValueError(f"Invalid attributes in {path}")
    return x.reshape(-1, 25)


@torch.inference_mode()
def all_session_targets(split, clip_id, prediction, processor):
    clip_id = Path(clip_id).as_posix().removesuffix(".npy")
    refs = [attributes(p) for p in reference_paths(split, clip_id)]
    digest = hashlib.sha256(f"target-postprocessor|1234|{clip_id}".encode()).digest()
    seed = int.from_bytes(digest[:8], "big") % (2 ** 31)
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            targets = processor.forward([prediction], [refs])[0].cpu()
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
    if targets.shape != (len(refs), len(prediction[0]), 25) or not torch.isfinite(targets).all():
        raise ValueError(f"Invalid aligned targets for {clip_id}")
    return targets


def score_clip(split, clip_id, prediction, processor):
    from framework.metrics.FRC import _func as frc
    from framework.metrics.FRD import _func as frd
    from framework.metrics.TLCC import _func as tlcc
    from framework.metrics import compute_s_mse, compute_FRVar

    targets = all_session_targets(split, clip_id, prediction, processor)
    src = attributes(Path(split) / "facial-attributes" / (clip_id.removesuffix(".npy") + ".npy"))
    if prediction.shape != (10, len(src), 25) or not torch.isfinite(prediction).all():
        raise ValueError(f"Invalid predictions for {clip_id}")
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(clip_id=clip_id, gt_count=len(targets),
                    FRC=float(frc(targets, prediction)), FRD=float(frd(targets, prediction)),
                    FRDiv=float(compute_s_mse([prediction])), FRVar=float(compute_FRVar([prediction])),
                    FRSyn=float(tlcc(prediction, src)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=Path("result.pt"))
    parser.add_argument("--output", type=Path, default=Path("metrics.json"))
    args = parser.parse_args()
    root = args.official.resolve()
    sys.path.insert(0, str(root))
    from framework.modules.post_processor import Processor

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = torch.load(str(args.predictions), map_location="cpu", weights_only=True, mmap=True)
    ids, preds = data["ids"], data["PRED"]
    if not ids or len(ids) != len(set(ids)) or len(ids) != len(preds):
        raise ValueError("Expected unique IDs paired with predictions")
    processor = Processor(cfg_dir=str(root), ckpt_dir=str(root / "pretrained_models/post_processor"),
                          clip_len_test=1000, device=torch.device("cuda:0"), num_preds=10)
    rows = []
    for clip_id, pred in zip(ids, preds):
        row = score_clip(args.split, clip_id, pred, processor)
        rows.append(row)
        print(f"{len(rows)}/{len(ids)}", row, flush=True)
    summary = {k: float(np.mean([row[k] for row in rows]))
               for k in ("FRC", "FRD", "FRDiv", "FRVar", "FRSyn")}
    summary.update(inputs=len(rows), input_reference_pairs=sum(r["gt_count"] for r in rows))
    args.output.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False))
    print(summary)


if __name__ == "__main__":
    main()
