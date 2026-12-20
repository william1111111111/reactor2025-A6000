# Mam-Reactor with stratified reference sampling

[All objective tables (中文)](TABLES.md) · [Table values](paper_values.csv) · [LaTeX rows](paper_rows.tex) · [Paired FRD differences](figure4.pdf) · [Plot script](plot_intervals.py)

This directory reports the stratified sampling experiments separately from the [earlier supplement](../../docs/tmm_supplement/). Table numbers follow manuscript revision 9. We exclude Table XIV because the new predictions have no independent ratings.

## How many different references do ten candidates retrieve?

We kept the pretrained paired anchor, query initialization, training input order, and update budget fixed. The two runs differ in the selection of nine alternative training references. Each predicted reaction retrieves the reference with the smallest FRD. Multiple candidates can retrieve the same record.

| MARS, seed 1 | FRC ↑ | FRD ↓ | FRDiv ↑ | FRVar ↑ | Distinct references ↑ | GT to set ↓ | Peak correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform random | 1.0733 | 141.99 | 0.15441 | 0.05936 | 6.066 | 16.110 | 0.0927 |
| Stratified | 1.0735 | 139.90 | 0.15500 | 0.06068 | 6.532 | 15.798 | 0.0840 |

The number of distinct retrieved records increased in all 20 validation sessions. The mean paired increase was 0.467 records per input (95% session-bootstrap interval [0.331, 0.569]). This count measures reference coverage. Several records may express the same behavior. FRC was similar, and peak correlation decreased. The intervals reflect session variation conditional on one training run per policy.

[Full precision](sampling.csv) · [Paired intervals](sampling_intervals.csv) · [Training stages](sampling_stages.csv) · [Training reference coverage](train_reference_coverage.csv)

## MARS protocol

The first 41 epochs use the complete training pool of 3,320 directional inputs. The last three use the 2,146 inputs in B_fit. The generator starts from the frozen paired anchor with newly initialized queries. The original repository launcher describes an earlier training schedule.

[The sampler](sampling.py) is a standalone extraction of the MARS data selection step. It accepts training descriptors and returns local indices. It does not launch the trainer. Each descriptor concatenates the temporal mean, standard deviation, and mean absolute frame difference of 25 attributes. Compute the split statistics before restricting to the same-session, opposite-role pool. Keep the original dataset order within each pool. Each pool needs at least K records for this implementation.

```python
from sampling import standardize, partition, select

# descriptors has shape (training_records, 75). pool_rows indexes that matrix.
features = standardize(descriptors)
pool = features[pool_rows]
# paired_index is local to this pool. Cache groups for this input across epochs.
groups = partition(pool, paired_index, k=10)
indices = select(paired_index, groups, record, epoch, seed=1)
targets = [pool_rows[i] for i in indices]
```

Use the input record's relative POSIX path and a zero-based epoch that continues across stages. For the control pass `policy="random"` to `select`. Both paths retain the paired reference first. Cluster labels do not prescribe query assignments. With NumPy 1.26.4 and scikit-learn 1.7.2, the selection step reproduced all 142,224 logged draws per policy given the training partitions.

We evaluate all 1,142 directional inputs against **every** opposite-role reference in the same validation session (81,770 input–reference pairs). For each candidate we independently maximize CCC and minimize DTW over the full pool, sum over ten candidates, then average over inputs. The fixed-ten diagnostic is reported separately.

- [MARS runs](mars.csv), [query diagnostics](queries.csv) and [fixed-ten evaluation](fixed10.csv). The main run is `A-balanced_1`. The pretrained control in Table IV is an independent repeat.
- [Matching comparisons](matching.csv) and [10,000 paired session-bootstrap intervals](intervals.csv). Setting A branches at epoch 41. Setting B branches before alignment at epoch 30. Each strategy uses three seeds. Balanced OT had the lowest mean FRD in both settings. Hungarian matching had the lowest GT-to-set distance in B.

## Transfer experiments

- **REACT 2024** uses 3,186 training inputs and 1,124 validation inputs. [Seed results](react24_seeds.csv) and [means with sample standard deviations](react24_means.csv) separate direct outputs from expansion about the candidate mean. The expanded row in Table X uses a factor of 1.5 for all ten candidates. The extra control keeps the anchor fixed.
- **EmoAva** uses 1,500 official test records. Training groups with more than ten reactions for the same text use ten strata. [Calibration results](emoava.csv) cover three training seeds with a fixed temporal decoder. FgD follows the per-sequence frame-difference formula. Table XI reports bootstrap standard errors over 1,000 resamples, with only the mean for DoT.
- **ReactMotionNet** has one to three gold references per training condition, so all fit within the budget. We reused both multi-anchor checkpoints and reran generation and [evaluation](motion.csv) on all 826 test conditions.
