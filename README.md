# Wi-Fi 室内房间分类实验

电子信息领域前沿讲座课程研究报告实验附件

## 运行

解压后，在文件所在目录依次运行以下命令。需要 Python 3.8 或更高版本，使用 Python 标准库。
附件已用 Windows 上的 Python 3.12.16 验证。

```shell
python wifi_experiment.py
python wifi_robustness.py
```

Windows 上也可在每条命令中用 `py -3` 代替 `python`。两个程序均可通过 `--data` 指定输入文件，通过 `--output-dir` 指定结果目录。默认从脚本同目录读取 `wifi_localization.txt`，并写入 `results`。

`wifi_experiment.py` 运行基础对照。`wifi_robustness.py` 复用基础程序的数据读取、分层留出和投票规则，运行正负偏移、逐路独立高斯扰动、公共偏移与噪声叠加，以及距离权重对照。两个程序使用同样的五个划分种子 11、23、37、53、71，每次包含 1,400 条训练记录和 600 条测试记录。扰动仅注入测试侧。

扩展程序以 `10000 + 划分种子` 初始化噪声生成器。同一条测试记录在各噪声强度与公共偏移组合下共用七个标准正态样本。`lambda_1_16`、`lambda_1_4` 和 `lambda_1_2` 表示整体强度距离项的三种权重，`mean_only_5nn` 表示只使用扫描均值的一维 5 近邻。

## 实验输出

- `metrics_by_run.csv` 记录随机种子、测试偏移、模型、正确数、测试样本数、准确率和宏平均 F1。
- `metrics_summary.csv` 记录五次划分的准确率与宏平均 F1 的均值（%）和样本标准差（百分点）。
- `confusion_seed_11.csv` 记录种子 11 在 0 dB 和 +9 dB 下的混淆矩阵。每行对应真实房间，`pred_room_1` 至 `pred_room_4` 是被预测为四个房间的样本数。
- `split_checks.csv` 记录每次划分的样本数及测试指纹与训练指纹完全一致的测试样本数。
- `extended_metrics_by_run.csv` 记录扩展工况的逐次划分结果。`noise_sigma_db` 是高斯扰动的标准差，0 表示仅含公共偏移或未加扰动。
- `extended_metrics_summary.csv` 按偏移量、扰动标准差和模型汇总扩展工况的准确率及宏平均 F1，用于报告图 2、图 3 和表 5。
- `room_recall_summary.csv` 记录纯公共偏移为 −9、0、+9 dB 时，原始及中心化 5 近邻在各个房间上的五次平均召回率与样本标准差，用于报告表 3。
- `room_signal_summary.csv` 记录每个房间的扫描均值及其样本标准差、七列原始读数均值和逐样本中心化后的七列均值，用于报告表 1 和图 1。这些描述统计量未输入分类训练。

## 数据来源

Bhatt, R.（2017）. *Wireless Indoor Localization*. UCI Machine Learning Repository. [数据集主页](https://doi.org/10.24432/C51880)

`wifi_localization.txt` 为 UCI 发布的原始文件，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可随源代码提供，文件内容未经修改。[官方数据文件](https://archive.ics.uci.edu/ml/machine-learning-databases/00422/wifi_localization.txt)

SHA-256 `2ae62faa28071e47b875d6bb64175238574a8d1366d1b64ab355bc1c87220294`。

2,000 条记录的七维原始指纹各不相同，四个房间各有 500 条记录。五次划分中，测试集均没有与训练集完全相同的七维原始指纹。
