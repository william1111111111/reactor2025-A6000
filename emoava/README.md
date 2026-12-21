# CoReSet on EmoAva

CoReSet generates ten candidate FLAME trajectories from one text prompt. Each
trajectory has 16 equally spaced relative time points and 53 coefficients
(50 expression and 3 jaw pose). The calibrated student matches the motion
statistics of the reference trajectories more closely than the original
student on the released test split.

## Official split, 16 relative time points

The table uses all 1,500 test records. CoReSet and Mam-Reactor scores are means
over training seeds 11, 22 and 33. For DoT, FgD and Variation, compare each
value with the ground truth on this grid. Higher Diversity and MModality
indicate greater sample diversity. The CTEG rows use the two maximum generation
lengths indicated in the table. Their trajectories and the ground truth were
resampled to 16 points before scoring. FgD depends on the time grid, so native
frame-rate scores require a separate comparison. The parallel student does
not define an autoregressive Cppl.

| Model | DoT | FgD | Diversity ↑ | MModality ↑ | Variation |
|---|---:|---:|---:|---:|---:|
| Ground truth | 9.129 | 3.096 | — | — | 0.2613 |
| CTEG, max length 64 | 8.880 | 2.419 | 7.77 | 8.55 | 0.3094 |
| CTEG, max length 256 | 9.703 | 5.427 | 8.10 | 9.14 | 0.7273 |
| Mam-Reactor, calibrated | 8.242 | 3.138 | 7.11 | 8.72 | 0.2691 |
| CoReSet, centered distillation | 4.413 | 0.654 | 3.18 | 3.07 | 0.0522 |
| **CoReSet, calibrated** | **9.270** | **3.160** | **9.34** | **9.04** | **0.2626** |

Diversity varied across seeds, with values of 8.18, 7.81 and 12.02. The
evaluation uses a fixed random draw (20261211), with 750 pairs for unconditional
Diversity and 1,500 same-text pairs for MModality. These scores quantify motion
and diversity. Text–emotion alignment and perceptual quality require separate
evaluation.

[Full comparison CSV](published/official_metrics_16.csv) ·
[Per-seed test results](published/official_test.json) ·
[EmoAva paper, Table 2](https://aclanthology.org/2025.emnlp-main.1374.pdf#page=7)

## Training and selection

1. Fit the text encoder and trajectory normalization on 12,000 training
   records. Teacher 0 uses the paired trajectory. Match additional references
   for the same training text to nine global prototypes using a one-to-one
   assignment. Each specialist learns from its assigned references.
2. Distill the frozen teachers into one student. Select the training epoch on
   the 1,500 development records. The centered loss transfers differences
   between the ten teacher predictions.
3. Preserve candidate 0 and decompose the other nine candidates' deviations
   from their framewise mean into average pose, slower motion and faster
   motion. Estimate three gains from 3,072 training records (draw seed 9153).
   The final improvement comes from applying these gains after generation.
4. Compare 22 configurations on the development set using two fixed draws.
   Retain configurations within 5% of the development reference for DoT, FgD
   and Variation, then maximize the geometric mean of Diversity and MModality.
   The shared choice was `base_identity_moments`. The test step checks the
   selected weights against their recorded SHA-256 digests.

[Development results and selected weights' digests](published/selection.json)

### Split overlap and prior test access

The released split has 12 test trajectories identical to training trajectories.
Nine also have identical text. Two further test records match development
records in both text and motion. One of the 3,072 calibration records has
an identical test pair. We counted identical original motion bytes before
resampling. The original student's test scores had already been inspected
when the low motion amplitude motivated this calibration study. The reported
test results therefore include prior test feedback in the research process.
[Overlap counts](published/split_overlap.json)

## Reproduce the CoReSet runs

Use Python 3.10 with PyTorch 2.1.0 (CUDA 12.1), NumPy 1.26.4, SciPy 1.15.3,
scikit-learn 1.7.2 and joblib 1.5.2. Training and calibration use one CUDA
GPU. Prediction and scoring can also run on CPU. The reference assignment
imports the repository's [CoReSet release](../release/).

Obtain the [EmoAva dataset](https://github.com/WalkerMitty/EmoAva) and place
the six Stage 1 files in `emoava/raw/`, or set `EMOAVA_DATA` to their
directory. Each of `train`, `dev` and `test` needs both
`<split>_stage1_text.pkl` and `<split>_stage1_exps.pkl`.

Run the following commands from the repository root in Bash.

```bash
set -e
cd emoava
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python prepare.py
for seed in 11 22 33; do
    python train.py --seed "$seed"
    python tuning/experiment.py fit --seed "$seed"
    python tuning/experiment.py refine --seed "$seed"
done
python tuning/experiment.py select
python tuning/experiment.py test
python predict.py --arm tuned --seed 11 --text 'Okay.' --out results/example.npz
```

The test command writes the newly evaluated CoReSet scores to
`results/official_tuning/official_test.json`. The prediction file contains a
`flame` array with shape `(1, 10, 16, 53)`. The original comparison with
other models is preserved in `published/`. Set `EMOAVA_CORESET_RESULTS` to
a fresh directory to keep multiple runs.
