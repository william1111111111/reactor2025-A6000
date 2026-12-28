# Mam-Reactor · Long-sequence VA and FRD supervision

The selected model combines the frozen [seed 1 generator](../Mam-Reactor-TEST) with the six calibration parameters in [epoch6.pt](epoch6.pt). Keep both directories under Test_bag. Follow the [environment and dataset instructions](../Mam-Reactor-TEST/README.md) for the generator and the [REACT 2025 evaluation code](https://github.com/reactmultimodalchallenge/baseline_react2025/tree/4d26fc1e3cad8c0f85152d48f001e501059bf4dd). Run commands from this directory.

## Inference and all-session evaluation

Set DATA to the directory containing train, val and test. Set OFFICIAL to the baseline checkout containing its pretrained post-processor.

```bash
export DATA=/path/to/data
export OFFICIAL=/path/to/baseline_react2025
python predict.py --split "$DATA/test" --output predictions.pt
python ../Mam-Reactor-TEST/evaluate.py --split "$DATA/test" --official "$OFFICIAL" --predictions predictions.pt --output scores.json
```

For a quick forward check add `--limit 2` and use a new output filename. The output contains ids and PRED, a list of tensors shaped [10, T, 25]. Full evaluation uses both source roles and all opposite-role references in the same session. FRC and FRD select the best reference separately for each candidate, sum over ten candidates and average over inputs. Evaluation uses full-length DTW without length normalization.

| Split | Inputs | Reference pairs | FRC ↑ | FRD ↓ | FRDiv ↑ | FRVar ↑ |
|---|---:|---:|---:|---:|---:|---:|
| VAL | 1,142 | 81,770 | 1.1251 | 132.06 | 0.1480 | 0.0571 |
| TEST | 1,250 | 97,826 | 1.0610 | 148.74 | 0.1462 | 0.0553 |

See [validation checkpoints](val_comparison.csv) and [test comparisons](test_comparison.csv). The selected row is longva_q9. Earlier experiments also reported results on this TEST split. Only the checkpoint selected on VAL was evaluated on TEST for this run.

## Method

For sequences longer than 750 frames, fuse windows of 750 frames with stride 375 and triangular weights. Align the final window with the end of the sequence. Leave the fused q0 unchanged after standard AU rounding. Calibrate q1–q9 using shared AU temporal gain and bias, VA temporal gain and mean adjustment, and expression temporal and cross-query gains. Shorter sequences and sequences of exactly 750 frames use the original forward pass.

The frozen generator supplies 2,750 eligible TRAIN sequences with paired targets. Each training example contains 512 uniformly sampled frames. Training retains the paired MSE and CCC terms and penalties for changes to candidate dispersion and temporal variance. The additional loss combines 0.3 times the grouped paired DTW distance divided by sqrt(512) with 0.5 times the MSE of 32 block-mean VA vectors. Both additional terms receive twice the weight for inputs longer than 1,500 frames. The DTW groups use weights 1/15 for AUs, 1 for VA and 1/8 for expression. No ground truth is read during prediction.

## Reproduce the calibration stage

Use Linux with a CUDA GPU and g++ with OpenMP. The optional distance check needs tslearn. Use new cache and run directories. The cache contains derived data and should stay local.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++ -O3 -fopenmp -fPIC -shared train_dtw.cpp -o train_dtw.so
python check_loss.py
python features.py --train "$DATA/train" --cache cache
python train.py --cache cache --output run
for e in 2 4 6; do
  python predict.py --split "$DATA/val" --checkpoint "run/epoch$e.pt" --output "run/pred$e.pt"
  python ../Mam-Reactor-TEST/evaluate.py --split "$DATA/val" --official "$OFFICIAL" --predictions "run/pred$e.pt" --output "run/val$e.json"
done
selected=$(python select_epoch.py --run run)
python predict.py --split "$DATA/test" --checkpoint "$selected" --output run/test.pt
python ../Mam-Reactor-TEST/evaluate.py --split "$DATA/test" --official "$OFFICIAL" --predictions run/test.pt --output run/test.json
```

Training uses Adam at 0.003 for six epochs. Among epochs 2, 4 and 6 with VAL FRC at least 1.05 and FRDiv in [0.145, 0.155], choose the lowest FRD. If none qualifies, minimize the sum of relative constraint violations before comparing FRD. The original [selection record](selection.json) is included.
