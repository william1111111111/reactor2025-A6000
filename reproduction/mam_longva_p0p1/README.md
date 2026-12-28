# Mam-Reactor LongVA on MARS TEST

[实验报告](REPORT.md)汇总了 E01–E15。推荐从 [TEST 主表](tables/test_main.csv)、[损失消融](tables/test_ablation.csv)和[三种子结果](tables/seeds.csv)开始。各主表附 LaTeX 版本。Figures 中的三个 PDF 展示了预先固定的 q1 和按长度分位选取的示例。

复现脚本使用 A6000 原实验环境、已授权的 MARS 数据和存档检查点。报告中的恢复命令在原实验目录运行。选模配置记录当时的权重路径，inventory.csv 和 tasks.csv 记录数据来源与执行命令。完整逐输入结果、轨迹原始表格、预测、权重和运行日志可在服务器原实验目录查阅。
