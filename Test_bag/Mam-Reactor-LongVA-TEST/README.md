# Mam-Reactor LongVA | REACT 2025 offline inference

The TEST Full model uses the seed 1 generator and epoch6.pt. The calibration acts only on q1–q9 for inputs longer than 750 frames. Long clips use triangular overlap weighting with stride 375 and a final end-aligned window. Run commands from this directory.

## Environment

Linux, Python 3.10, NVIDIA GPU, PyTorch 2.1.0 with CUDA 12.1. Install PyTorch before the Mamba extensions. A matching CUDA toolkit is needed if compiling from source.

```bash
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install packaging ninja wheel
python -m pip install --no-build-isolation -r requirements.txt
```

## Predict

Pass the test split directory containing three feature trees. Use matching relative paths and frame counts across streams.

```text
test/audio-features/<role>/<session>/<clip>.npy      [T,768]
test/facial-attributes/<role>/<session>/<clip>.npy   [T,25]
test/coefficients/<role>/<session>/<clip>.npy        [T,58]
```

Each record is a source. Only its own features are read. Use raw 3DMM coefficients. The script applies normalization internally.

```bash
python forward.py --split /path/to/test --limit 1 --output smoke.pt
python forward.py --split /path/to/test --output result.pt
```

The output contains ids and PRED, with one tensor per source. Use a fresh output path for each run.

## One-to-all evaluation

Use the [REACT 2025 baseline](https://github.com/reactmultimodalchallenge/baseline_react2025/tree/4d26fc1e3cad8c0f85152d48f001e501059bf4dd) with its evaluation dependencies and pretrained_models/post_processor/checkpoint.pth. Only evaluation needs the official checkout. Pass a split containing the complete ground-truth attributes for both roles.

```bash
python evaluate.py --split /path/to/test --predictions result.pt --official /path/to/baseline_react2025 --output metrics.json
```

For every input ID, reference_paths returns its paired recording followed by all other recordings of the opposite role in the same session in sorted order. Both speaker-to-listener and listener-to-speaker inputs are supported. The complete reference pool is used even for a subset of predictions.

To reuse the protocol inside an existing evaluator, replace its sampled target list with the following aligned tensors. Use the official Processor with clip_len_test=1000 on CUDA. The helper seeds its stochastic alignment by input ID and restores the random state afterward.

```python
import torch
from evaluate import all_session_targets

out = torch.load("result.pt", map_location="cpu", weights_only=True)
for clip_id, pred in zip(out["ids"], out["PRED"]):
    gt = all_session_targets(split, clip_id, pred, processor)
```

Each prediction has shape [10,T,25] and the corresponding aligned GT has shape [K,T,25]. Match by ID, since evaluation order may differ. Each candidate independently takes the maximum CCC and minimum weighted DTW over K references. Sum the ten maxima for FRC and the ten minima for FRD, then average each score over inputs. Candidates can share a reference. FRDiv, FRVar and FRSyn use the baseline implementations, including first-candidate TLCC.

The script reports per-input values, reference counts and averages over the supplied IDs. Exact DTW on long sequences can be slow. For an initial check, evaluate smoke.pt first.

## Direct inference

```python
from forward import load_model, forward
model = load_model("cuda")
y = forward(model, audio, attributes, coefficients)
```

Pass three time-major arrays as above, without a batch dimension. The model uses 750-frame windows and returns the unpadded trajectory.

## Reference results

On the 1,250 MARS TEST sources, using all 97,826 source–reference pairs, the full model obtained FRC 1.0610, FRD 148.74, FRDiv 0.1462 and FRVar 0.0553. The companion synchrony analysis in the paper uses VAL. The FRSyn field here follows the official first-candidate routine.
