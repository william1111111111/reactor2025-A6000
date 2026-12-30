# REACT 2025 offline test packages

| Model | Code and instructions | Download with checkpoint |
| --- | --- | --- |
| **Mam-Reactor LongVA, TEST Full** | [Inference and evaluation](Mam-Reactor-LongVA-TEST/) | [ZIP](Mam-Reactor-LongVA-TEST.zip?raw=true) |
| Mam-Reactor, seed 1 | [Mam-Reactor-TEST](Mam-Reactor-TEST/) | [ZIP](Mam-Reactor-TEST.zip?raw=true) |
| CoReSet A0, seed 1 | [CoReSet-TEST](CoReSet-TEST/) | [ZIP](CoReSet-TEST.zip?raw=true) |

Extract each archive separately. Run the following commands inside each extracted directory with its own dependencies.

```bash
python forward.py --split /path/to/test --output result.pt
python evaluate.py --split /path/to/test --official /path/to/baseline_react2025 --predictions result.pt --output metrics.json
```

All packages return ten trajectories per input. The evaluator needs the official REACT 2025 post-processor checkpoint and complete ground-truth features. It matches each prediction against all opposite-role references in the same session, with the paired reference first.

## Archived validation results

| Model | FRC ↑ | FRD ↓ | FRDiv ↑ | FRVar ↑ | FRSyn ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mam-Reactor | 1.0735 | 139.8983 | 0.1550 | 0.0607 | 49.00 |
| CoReSet A0 | 1.1014 | 134.2255 | 0.1790 | 0.0571 | 46.04 |

These validation scores cover 1,142 directional inputs and 81,770 input–reference pairs. The official FRSyn function evaluates the first candidate. CoReSet applies its archived query-0 AU transition rule before scoring, as detailed in its [inference notes](CoReSet-TEST/README.md#paper-output).
