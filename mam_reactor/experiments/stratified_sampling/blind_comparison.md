# 表 XIV　配对真实反应辅助的视觉模型盲评

| Evaluator | Mam-Reactor | REGNN | Delta | 95% CI | M/R/Tie/Unsure | Stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL-Plus | 3.450 | 2.750 | +0.700 | [0.225, 1.175] | 28/12/0/0 | 10/20 |
| Doubao Seed 2.0 Pro | 2.900 | 2.025 | +0.875 | [0.350, 1.375] | 26/6/8/0 | 14/20 |
| Kimi K2.5 | 3.325 | 2.425 | +0.900 | [0.500, 1.275] | 29/7/4/0 | 12/20 |

Blinded comparison of one preselected reaction per method on 20 six-second clips. Each judge saw the speaker, the paired reference and both predictions at 4 Hz without audio, in both candidate orders. We averaged ratings (1–5) across orders within each clip. Intervals for the paired difference (Mam-Reactor minus REGNN) use 10,000 bootstrap resamples of clips. Votes count all 40 judgments per model. Stable counts clips with the same preference after swapping candidates.

## 位置敏感性

| Evaluator | M 在 A 位时的分差 | M 在 B 位时的分差 | 选择 A | 选择 B | 稳定 M/R/并列/无法判断/不一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-VL-Plus | +0.500 | +0.900 | 16 | 24 | 9/1/0/0/10 |
| Doubao Seed 2.0 Pro | +0.550 | +1.200 | 13 | 19 | 11/1/2/0/6 |
| Kimi K2.5 | +0.650 | +1.150 | 13 | 23 | 11/1/0/0/8 |

分差均为 Mam-Reactor 减 REGNN。A、B 表示展示位置，交换候选后按方法名称还原偏好。每个位置对应相同的 20 个片段。并列或无法判断也须两次选择相同才计入稳定。独立评分与偏好分别记录，同分时允许选出偏好。

20 个不同会话各选一个片段。两种方法各自的十个候选编号均出现两次。每个片段使用预先选定的单个候选，与 GT 的距离未参与选样。每次用四张无声图展示 24 个同步时刻。所有评审使用相同的提示词和画面。按片段配对重采样，随机种子为 20261109。区间仅描述固定评审和本次模型输出下的片段抽样差异。

该实验衡量单条反应的综合恰当性与自然度，无法评价十条候选的集合多样性。新视频未获得独立人工评分。旧版人工评分不参与本表。
