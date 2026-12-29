# Mam-Reactor 正文与附录 TEST 补评

Wed Dec 30 00:39:17 2026 更新。MARS 生成器完成 42/42 个配置。每个配置均要求 1,250 条输入和 97,826 组输入参考。REACT2024 完成 3/3 个种子。同步性沿用原稿表中 VAL 数据。

主表沿用已核验的 LongVA Full。生成器消融复现原文每行的检查点及推理设置，采用原始 750 帧非重叠窗口，对照行是 A-balanced_1。其余客观补评使用 TEST。同步性、人工盲评、三模型盲评及定性可视化保留原 VAL 材料。训练、校准和选模沿用原有记录。文献报告值沿用各自来源。

## 已完成的 TEST 结果

仅列出完整配置。MARS 各行使用同一套 all-session GT。REACT2024 分开评测，样本数按单个种子计。

| 配置 | 输入数 | FRC ↑ | FRD ↓ | FRDiv ↑ | FRVar ↑ |
|---|---:|---:|---:|---:|---:|
| MARS LongVA Full | 1,250 | 1.0610 | 148.74 | 0.1462 | 0.0553 |
| REACT2024 三种子均值 | 1,394 | 0.4526 | 105.02 | 0.1841 | 0.0684 |
| MARS A-balanced_1 | 1,250 | 0.9906 | 163.18 | 0.1551 | 0.0601 |
| MARS noVA | 1,250 | 0.9907 | 164.16 | 0.1553 | 0.0601 |
| MARS p2 | 1,250 | 1.0499 | 202.76 | 0.1564 | 0.0689 |
| MARS p1 | 1,250 | 1.2147 | 172.31 | 0.0643 | 0.0783 |
| MARS div | 1,250 | 1.0570 | 228.68 | 0.1547 | 0.0786 |
| MARS align | 1,250 | 1.0340 | 152.05 | 0.1259 | 0.0730 |
| MARS joint | 1,250 | 0.6675 | 148.76 | 0.1534 | 0.0501 |
| MARS pretrained | 1,250 | 0.9953 | 162.95 | 0.1546 | 0.0599 |
| MARS k5 | 1,250 | 0.9954 | 162.19 | 0.1545 | 0.0597 |
| MARS k15 | 1,250 | 0.9876 | 163.31 | 0.1553 | 0.0602 |
| MARS anchor | 1,250 | 1.2652 | 141.14 | 0.0000 | 0.0573 |
| MARS dyn | 1,250 | 1.0807 | 149.74 | 0.1067 | 0.0596 |
| MARS sty | 1,250 | 1.1816 | 158.07 | 0.0716 | 0.0653 |
| MARS scale0.3 | 1,250 | 1.2259 | 143.32 | 0.0558 | 0.0594 |
| MARS scale0.475 | 1,250 | 1.1687 | 147.22 | 0.0857 | 0.0604 |
| MARS scale0.6 | 1,250 | 1.1225 | 150.64 | 0.1060 | 0.0607 |
| MARS A-nearest_1 | 1,250 | 1.0153 | 168.55 | 0.1545 | 0.0608 |
| MARS A-chamfer_1 | 1,250 | 1.0108 | 169.10 | 0.1556 | 0.0617 |
| MARS A-hard_hungarian_1 | 1,250 | 0.9946 | 164.81 | 0.1554 | 0.0606 |
| MARS A-anchor_weighted_1 | 1,250 | 0.9982 | 163.39 | 0.1552 | 0.0604 |
| MARS B-balanced_1 | 1,250 | 1.0124 | 187.26 | 0.1568 | 0.0620 |
| MARS B-nearest_1 | 1,250 | 1.0203 | 188.85 | 0.1556 | 0.0618 |
| MARS B-chamfer_1 | 1,250 | 1.0178 | 189.02 | 0.1569 | 0.0627 |
| MARS B-hard_hungarian_1 | 1,250 | 1.0118 | 187.70 | 0.1571 | 0.0621 |
| MARS A-balanced_2 | 1,250 | 0.9914 | 163.07 | 0.1550 | 0.0602 |
| MARS A-nearest_2 | 1,250 | 1.0163 | 168.52 | 0.1543 | 0.0608 |
| MARS A-chamfer_2 | 1,250 | 1.0111 | 169.06 | 0.1553 | 0.0616 |
| MARS A-hard_hungarian_2 | 1,250 | 0.9948 | 164.68 | 0.1552 | 0.0606 |
| MARS A-anchor_weighted_2 | 1,250 | 0.9995 | 163.41 | 0.1550 | 0.0605 |
| MARS B-balanced_2 | 1,250 | 1.0280 | 187.77 | 0.1549 | 0.0626 |
| MARS B-nearest_2 | 1,250 | 1.0397 | 189.73 | 0.1542 | 0.0632 |
| MARS B-chamfer_2 | 1,250 | 1.0339 | 190.08 | 0.1554 | 0.0636 |
| MARS B-hard_hungarian_2 | 1,250 | 1.0281 | 188.49 | 0.1552 | 0.0628 |
| MARS A-balanced_3 | 1,250 | 0.9916 | 163.10 | 0.1552 | 0.0601 |
| MARS A-nearest_3 | 1,250 | 1.0155 | 168.41 | 0.1546 | 0.0607 |
| MARS A-chamfer_3 | 1,250 | 1.0103 | 169.16 | 0.1559 | 0.0616 |
| MARS A-hard_hungarian_3 | 1,250 | 0.9948 | 164.86 | 0.1559 | 0.0606 |
| MARS A-anchor_weighted_3 | 1,250 | 0.9988 | 163.41 | 0.1552 | 0.0604 |
| MARS B-balanced_3 | 1,250 | 1.0235 | 192.47 | 0.1558 | 0.0634 |
| MARS B-nearest_3 | 1,250 | 1.0335 | 195.88 | 0.1546 | 0.0628 |
| MARS B-chamfer_3 | 1,250 | 1.0297 | 196.86 | 0.1562 | 0.0634 |
| MARS B-hard_hungarian_3 | 1,250 | 1.0244 | 193.09 | 0.1563 | 0.0636 |

## 论文表格索引

| 论文位置 | 数据文件 |
|---|---|
| 正文主表 | [test_test_main](tables/test_test_main.csv) |
| 全候选同步性（原稿 VAL） | [synchrony_val](tables/synchrony_val.csv) |
| 生成器阶段与独立消融 | [progressive](tables/progressive.csv) |
| 锚点初始化 | [initialization](tables/initialization.csv) |
| Mam-Reactor 效率 | [test_efficiency](tables/test_efficiency.csv) |
| 残差分解 | [residual](tables/residual.csv) |
| 匹配机制三种子 | [matching](tables/matching.csv) |
| 附录会话 Bootstrap | [intervals](tables/intervals.csv) |
| 残差缩放 | [scale](tables/scale.csv) |
| 目标数量 | [target_size](tables/target_size.csv) |
| REACT2024 三种子 | [react24_test](tables/react24_test.csv) |
| EmoAva 及校准消融，原 TEST | [emoava](tables/emoava.csv) |
| ReactMotion，原 TEST | [motion](tables/motion.csv) |
| 附录参考赋权 | [weighting](tables/weighting.csv) |
| 附录均匀权重各种子 | [uniform_seeds](tables/uniform_seeds.csv) |
| 附录显式查询 | [test_queries](tables/test_queries.csv) |
| 附录混合查询 | [mixture](tables/mixture.csv) |
| 附录轨迹分析 | [test_trajectory](tables/test_trajectory.csv) |
| 人工盲评、三模型盲评、定性可视化 | 沿用原稿 VAL |

## 协议

- [全部已完成的 MARS 配置](tables/mars_test.csv) 按完整角色、会话、片段 ID 逐输入核对。Q 为 10，每候选在同会话全部对侧 GT 上分别取最大 CCC 和最小全长分组 DTW，十候选求和再跨输入平均。new_dtw_pairs 只计新算的候选与参考距离，复用的缓存不计入。cover 为各 GT 到最近候选的距离平均。A、B 匹配机制分别沿用原检查点，先对每个输入的三个种子求均值，再按 23 个会话做 10,000 次配对 Bootstrap，随机种子 2026。
- 同步性对照表沿用 5.experiment.tex 的 VAL 表（1,142 条），不合并 TEST 部分结果。原稿正文另有 TEST 峰值 0.0786 的叙述，引用 VAL 表时应统一为 0.0840。主表官方 FRSyn 保持原 TEST 记录。
- REACT2024 采用官方 test.csv 的 697 对输入及原始邻接矩阵，NoXI 和 RECOLA 共 1,394 个方向。检查点固定为第 30 轮，按附录 s=3.0、输出扩张 1.5 计算。EmoAva 的 1,500 个 TEST 对和 ReactMotion 的 826 条 TEST 条件沿用已有评测。
- 人工盲评、三模型盲评和定性可视化均沿用 VAL，不重新选片、评分或渲染。此前生成的 TEST 选片计划未执行。

[Paired FRD confidence intervals](tables/paired_frd.pdf)
