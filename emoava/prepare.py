"""Build a text-only, normalized-time EmoAva benchmark."""

import hashlib
import json
import os
import pickle
from pathlib import Path
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import FeatureUnion, Pipeline

from data import SOURCE as ROOT, prepare

DATA = Path(os.environ.get("EMOAVA_DATA", Path(__file__).resolve().parent / "raw")).expanduser()
STEPS = 16
SPLITS = ("train", "dev", "test")


class ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        return {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }[(module, name)]


def read(split, field):
    with (DATA / f"{split}_stage1_{field}.pkl").open("rb") as stream:
        return ArrayReader(stream).load()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows, arrays = [], []
    for split in SPLITS:
        texts, motions = read(split, "text"), read(split, "exps")
        assert len(texts) == len(motions)
        for idx, (text, motion) in enumerate(zip(texts, motions)):
            digest = hashlib.sha256(motion.tobytes()).hexdigest()
            assert motion.shape[1] == 53 and np.isfinite(motion).all()
            phase = np.linspace(0, len(motion) - 1, STEPS)
            left = np.floor(phase).astype(int)
            blend = (phase - left)[:, None]
            trajectory = (
                motion[left] * (1 - blend) + motion[np.minimum(left + 1, len(motion) - 1)] * blend
            )
            arrays.append(trajectory.astype("float32"))
            rows.append(dict(text=text, split=split, index=idx, frames=len(motion), sha=digest))
    for split, count in zip(SPLITS, (12000, 1500, 1500)):
        assert [r["index"] for r in rows if r["split"] == split] == list(range(count))
    train_ids = [i for i, r in enumerate(rows) if r["split"] == "train"]
    train = [rows[i]["text"] for i in train_ids]
    encoder = Pipeline(
        [
            (
                "tokens",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                analyzer="word",
                                token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                                ngram_range=(1, 2),
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "character",
                            TfidfVectorizer(
                                analyzer="char", ngram_range=(2, 4), min_df=2, sublinear_tf=True
                            ),
                        ),
                    ]
                ),
            ),
            ("svd", TruncatedSVD(n_components=128, random_state=1701, n_iter=5)),
        ]
    )
    encoder.fit(train)
    features = encoder.transform([r["text"] for r in rows]).astype("float32")
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-6)
    trajectories = np.stack(arrays)
    mean = trajectories[train_ids].mean((0, 1))
    std = trajectories[train_ids].std((0, 1)).clip(1e-5)
    np.savez(ROOT / "data.npz", x=features, y=(trajectories - mean) / std, mean=mean, std=std)
    (ROOT / "data_rows.json").write_text(json.dumps(rows))
    joblib.dump(encoder, ROOT / "text_encoder.joblib", compress=3)
    print({s: sum(r["split"] == s for r in rows) for s in SPLITS}, flush=True)


if __name__ == "__main__":
    main()
    prepare()
