# Mam-Reactor | REACT 2025 offline inference

The seed 1 checkpoint includes the frozen paired anchor and the generator after 44 epochs of stratified training. All inference assets are under checkpoints/.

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

By default the script processes speaker and then listener, sorted by relative path within each role. To match an evaluator's order or restrict the source set, add --manifest paths.txt with one relative input per line, e.g. speaker/session0/clip_id. The .npy suffix is optional.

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
