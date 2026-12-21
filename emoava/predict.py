"""Load a trained EmoAva student and generate ten FLAME trajectories from text."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch

from data import RESULT, SOURCE
from model import TextTrajectory


@torch.inference_mode()
def predict(texts, seed, arm):
    encoder = joblib.load(SOURCE / "text_encoder.joblib")
    feat = encoder.transform(texts).astype("float32")
    feat /= np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-6)
    if arm == "tuned":
        from tuning.experiment import TunedStudent

        net = TunedStudent(seed, "cpu").eval()
    else:
        net = TextTrajectory(student=True).eval()
        net.load_state_dict(
            torch.load(RESULT / f"seed{seed}" / f"{arm}.pt", map_location="cpu", weights_only=True)
        )
    with np.load(SOURCE / "data.npz") as z:
        return net(torch.from_numpy(feat)).numpy() * z["std"] + z["mean"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", nargs="+", required=True)
    parser.add_argument("--seed", type=int, choices=[11, 22, 33], default=11)
    parser.add_argument("--arm", choices=["centered", "trajectory", "tuned"], default="centered")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tracks = predict(args.text, args.seed, args.arm)
    np.savez_compressed(args.out, texts=np.array(args.text), flame=tracks)
    print(args.out, tracks.shape)
