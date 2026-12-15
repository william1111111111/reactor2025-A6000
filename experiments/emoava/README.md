# EmoAva 官方划分实验手册

本实验把 Mam-Reactor 用于从文本生成说话者的面部表情。每段文本输出 10 条候选轨迹，每条包含 16 个等间隔的相对时间点和 53 维 FLAME 参数（50 维表情、3 维下颌姿态）。结果对应 2026 年 12 月 11 日完成的官方划分实验。

[统一评估表](results/comparison_16.csv) · [论文原值对照](results/table2_native.csv) · [逐种子报告](results/report.json)
 
[三种匹配机制的对照实验与分阶段结果](matched_calibration/README.md)

## 复现

在仓库根目录运行。使用 Python 3.10、PyTorch 2.1.0+cu121、mamba-ssm 1.2.0.post1、causal-conv1d 1.2.0.post2、NumPy 1.26.4、SciPy 1.15.3、scikit-learn 1.7.2、joblib 1.5.2、transformers 4.37.0 和 CUDA GPU。查询模块和带掩码的 Sinkhorn 匹配见 [query_block.py](query_block.py)。

按 [EmoAva 作者说明](https://github.com/WalkerMitty/EmoAva/tree/3b2985f2925ae39652d0a004691a0f010acd43b8) 获取授权数据。将 train、dev、test 的 *_stage1_text.pkl、*_stage1_exps.pkl 和 stage1_mean.npy 放入 datasets/EmoAva。将作者项目 src/data 中的 generic_model.pkl、default_code_trevor_emoca2.pkl、landmark_embedding.npy 及 src/decalib/models/lbs.py 放在该数据目录的 okay77/ 下。也可用 EMOAVA_DATA 指定数据目录的绝对路径。

```bash
set -e
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd experiments/emoava
python official_split/run_official.py prepare
for seed in 11 22 33; do
  python official_split/run_official.py train --seed "$seed"
done
python official_split/compare_official.py summarize
python full_corpus/diversity_exploration/predict.py --text 'Okay.' --mode calibrated --seed 11 --output okay.npz
```

新结果写入 official_split/。预测数组 flame 的形状为 [1, 10, 16, 53]。原始运行的汇总保存在 results/。默认从 results/reference_16.json 载入 GT 和 CTEG 参考值。重新生成基线时，将作者仓库放在 paper_baseline/official，作者检查点放在 paper_baseline/model.chkpt，bert-base-cased 分词器文件放在 paper_baseline/bert/。从 experiments/emoava 运行以下命令，再执行 summarize。两个最大长度设置使用同一组生成序列的对应前缀。

```bash
(cd paper_baseline && sha256sum -c checkpoint.sha256)
python full_corpus/baseline_comparison/sample_full.py 0 1
for shard in 0 1 2 3; do
  python full_corpus/paper_table2/unconditional_cteg.py "$shard"
done
python official_split/compare_official.py reference
python official_split/compare_official.py summarize
```

## 主结果怎么读


下表使用官方全部 1,500 条测试记录。GT 和 CTEG 都按各自整段轨迹线性重采样至 16 个相对时间点，Mam-Reactor 本身输出 16 个点。我们的数值为训练种子 11、22、33 的均值。

| 方法 | DoT → | FgD → | Diversity ↑ | MModality ↑ | Variation → |
|---|---:|---:|---:|---:|---:|
| GT | 9.13 | 3.10 | — | — | 0.261 |
| CTEG，最大长度 64 | 8.88 | 2.42 | 7.77 | 8.55 | 0.309 |
| CTEG，最大长度 256 | 9.70 | 5.43 | 8.10 | 9.14 | 0.727 |
| Mam-Reactor，λ=4 | 3.61 | 0.64 | 2.82 | 3.45 | 0.140 |
| Mam-Reactor，λ=16 | 4.02 | 0.60 | 3.25 | 3.88 | 0.189 |
| **Mam-Reactor，λ=16 加残差修正和频谱校准** | **8.24** | **3.14** | **7.11** | **8.72** | **0.269** |

`→` 表示越接近**同一张表的 GT** 越好。`DoT` 衡量整个测试集生成轨迹间的平均距离，`FgD` 衡量单条轨迹相邻时间点的平均变化，`Variation` 衡量单条轨迹内部的时间方差。`↑` 表示按论文的指标方向，数值越大，多样性越高。`Diversity` 使用 750 对无文本条件的样本，`MModality` 使用 1,500 对同一文本条件的不同候选。每条测试记录的候选抽样固定，抽样种子为 20261211。

最终模型的 FgD 为 3.14，接近同网格 GT 的 3.10。DoT 为 8.24，比 GT 的 9.13 低约 9.7%。模型输出的是相对时间位置，以上 FgD 衡量每一步的变化幅度。论文表 2 原生时间轴的 GT FgD 为 1.26，比较时应保留时间网格标注。LM-Listener 采用论文报告值。原生 Cppl 需要模型给出基于真实历史帧的条件分布，本实验将 Mam-Reactor 的该项记为不适用。[EmoAva 论文表 2](https://aclanthology.org/2025.emnlp-main.1374.pdf#page=7)

## 数据和模型

| 官方划分 | 文本–轨迹记录 | 不同文本 | 用途 |
|---|---:|---:|---|
| train | 12,000 | 10,930 | 拟合文本编码器、标准化统计量、表情原型、模型及校准参数 |
| dev | 1,500 | 1,452 | 选择锚点和基础模型的训练轮次 |
| test | 1,500 | 1,435 | 按原始记录计分；重复文本保留各自的真实反应 |

1. 用配对文本与轨迹训练确定性锚点。模型用训练集的表情原型初始化八个显式查询，加上一个上下文混合查询和一个锚点，共生成十个候选。
2. 用集合匹配训练基础模型，在 λ=4 和 λ=16 两个设置下约束时间变化幅度。主训练每轮覆盖全部 12,000 条记录。
3. 最终设置从 λ=16 出发，为九个生成候选训练八轮残差修正，再用训练集校准频谱及高频几何运动。三个训练种子使用相同的设置。

主比较保留官方划分中的重叠样本。训练、验证、测试的记录顺序、原始文本及完整轨迹 SHA-256 已逐条核对。早期探索曾查看同一测试集，随后固定了这次重训使用的模型配置。

`Okay.` 是单文本案例。在其 64 条官方训练轨迹上拟合四个聚类中心后，10 条测试 GT 对应的计数为 `[1, 5, 4, 0]`。三个种子均覆盖了测试参考实际出现的 **3/3 类**。跨文本的多参考覆盖率使用有多个测试参考的 36 个文本，分母与该案例不同。
