# CoReSet 分长度 TRAIN 校准

本轮使用原 A0 seed 1 同一次训练的第 1–4 轮学生快照。没有重新训练学生。只用 TRAIN 校准，锁定一个完整的推理规则后以全量 VAL FRC 选一个权重，最后在新 TEST 上做一次评测。不根据 VAL 或 TEST 换参数。此前多轮实验已经查看过同一测试集，结果按探索性实验报告。

## TRAIN 数据与方法

- [抽样脚本](sample.py) 包含来自 17 个会话的 100 条输入。保留原 64 条，按 seed 2027 给每个有短序列的会话与方向各抽一条，并为有额外长序列的会话再抽一条长序列。共 20 条不超过 750 帧、30 条 751–1500 帧、50 条超过 1500 帧。全部来自训练集，前 64 条用于统计通道偏差，也包含在校准评分中。不是独立的留出集。
- TRAIN 诊断 按上一组预测的最小 DTW 匹配同一条参考，计算各属性组的距离贡献。长序列 AU、VA、EX 平均贡献分别为 45.51、59.30、30.15。预测平均唤醒度 0.188，对应参考为 0.167。若干 AU 激活偏多。由此加入 AU 分通道偏移、VA 均值修正和局部高频残差、EX 的类别先验校准。AU 偏移方向是依据 TRAIN 统计设置的经验向量，EX 类别比例取自 TRAIN。只在训练时使用参考，预测阶段只用当前输入。
- [候选表](method.py) 每组 18 种参数，按属性组合为 5832 个候选。比较每个候选与每条参考的三组 CCC 和 DTW，先合并再按官方定义取最佳参考。按 [预设规则](protocol.json) 分三个长度段校准。中等长度和长序列首先要求 TRAIN FRC 至少 1.22、FRDiv 至少 0.162，短序列至少保留原始 FRC 的 98% 和 FRDiv 的 92%。满足条件后最小化各组 TRAIN FRD，长序列组中超过 3000 帧者按双倍权重计算。阈值与加权仅适用于 TRAIN 搜索，VAL 和 TEST 每条等权。
- [校准结果](frozen.json) 与 [选模记录](selection.json) 分开保存。四个权重使用完全相同的长度规则，VAL 只按 1142 条输入的平均 FRC 选轮次，平分取较早轮次。包括第一条在内的十条候选均统一 AU 取整。推理需完整序列。两组历史对照仅用于报告。
- 沿用双向、完整帧数、同会话全部对侧参考的离线评测口径。VAL 81770 对，TEST 97826 对。使用官方 Processor 对齐参考、向量化 FRC、完整双精度 DTW 及官方 FRDiv、FRVar 和 FRSyn。参考数量不同于抽样 10 条的加载器。FRSyn 对恒定通道可能返回边界值 49，不能据此推断真实延迟。

## REACT 2025 结果

[分长度对照](report.md) · [汇总表](matched.csv)

| 数据 | 输入数 | FRC ↑ | FRDiv ↑ | FRD ↓ | FRVar | FRSyn |
|---|---:|---:|---:|---:|---:|---:|
| VAL | 1142 | 1.197645 | 0.168817 | 120.845559 | 0.061074 | 49 |
| TEST | 1250 | 1.115653 | 0.162206 | 138.474574 | 0.060990 | 49 |
| TEST 超过 1500 帧 | 930 | 1.130331 | 0.158364 | 152.797683 | 0.061357 | 49 |

## 复现

使用 Python 3.10，在当前目录安装 requirements.txt。准备 [数据目录](../../release/DATASET.md)，将 DATA 设为包含 train、val、test 的目录。评测和重新校准还需 CUDA、[官方基线](https://github.com/reactmultimodalchallenge/baseline_react2025/tree/4d26fc1e3cad8c0f85152d48f001e501059bf4dd) 及其评测依赖和 pretrained_models/post_processor/checkpoint.pth。将 OFFICIAL 设为基线根目录。

本目录不发布数据、预测和权重。精确复现需要原 A0 seed 1 的第 3 轮导出权重。仓库中已有的 A0 权重对应第 4 轮，只用于提供模型配置与归一化统计。若已有匹配的 epoch3.pt，可直接运行以下命令。设置 WEIGHTS 为其所在目录。

```bash
python predict.py --split "$DATA/test" --checkpoint "$WEIGHTS/epoch3.pt" --output result.pt
python evaluate.py --split "$DATA/test" --official "$OFFICIAL" --predictions result.pt --output metrics.json
```

推理只读输入特征。可加 --device cpu --limit 1 试跑单条。评测脚本按实际提交的输入计算，报告全量成绩时须覆盖全部输入。预测文件很大，评测完成后可删除。

## 从自己的训练快照重跑

按 [训练说明](../../release/README.md) 准备相同配置的四轮快照，将 RUN 设为其目录。导出脚本会反序列化训练状态，只能加载自己信任的快照。重新训练可能产生不同权重和结果。以下命令使用新文件保存本次校准和选模记录。

```bash
python export_epochs.py --run "$RUN" --template ../../release/checkpoints/coreset_react2025_a0_seed1.pth --output weights
python calibrate.py --data "$DATA" --official "$OFFICIAL" --weights weights --output fitted.json
python select_epoch.py --data "$DATA" --official "$OFFICIAL" --weights weights --config fitted.json --output chosen.json
EPOCH=$(python -c 'import json; print(json.load(open("chosen.json"))["epoch"])')
python predict.py --split "$DATA/test" --checkpoint "weights/epoch$EPOCH.pt" --config fitted.json --selection chosen.json --output new.pt
python evaluate.py --split "$DATA/test" --official "$OFFICIAL" --predictions new.pt --output new_metrics.json
```

公开脚本用 tslearn 逐对计算 DTW，耗时较长。原实验使用并行距离计算和缓存。frozen.json 中 hashes 记录原实验文件的摘要，公开脚本重新整理过路径和计算流程。推理会核对配置和导出权重的 SHA-256。
