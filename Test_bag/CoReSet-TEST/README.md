# CoReSet | REACT 2025 offline inference

The A0 seed 1 checkpoint contains the student network, model configuration and normalization statistics. The model generates ten expert-conditioned trajectories from the source alone.

## Environment

Python 3.10 with PyTorch 2.1 and NumPy 1.26.4. Use a CUDA-enabled PyTorch build for GPU inference and the official evaluation.

```bash
python -m pip install -r requirements.txt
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
from forward import load_student, forward
student = load_student(device="cuda")
y = forward(student, audio, attributes, coefficients)
```

Pass three time-major arrays as above, without a batch dimension. Use soft=True for continuous predictions before postprocessing. The CLI defaults to CUDA when available and supports --device cpu.

## Paper output

The student uses 750-frame windows with stride 375, batches of up to eight windows and a final tail-aligned window. Overlaps use normalized triangular weights raised to the fourth power. The saved PRED tensors use the archived A0 convention. After rounding 15 AU channels, for clips longer than 98 frames where all source facial channels vary, each constant query-0 AU is flipped at one interior source extremum with a 49-frame margin. This step can affect the first-candidate TLCC score. The remaining channels are two VA values and eight expression probabilities.
