# CVSR 分阶段训练与重评分

在 `Code/AG_STAR_Final_Paper_Version` 下运行。默认读取 `Experiment_Results/Runs/01_AG_STAR_Baseline_FC` 下的对应实验。没有该数据集的运行目录时，读取[论文权重](../../../README.md#权重文件)和配套元数据。

| 数据集 | 冻结外观骨干 | 冻结 FC 来源 |
| --- | --- | --- |
| MvMHAT | MvMHAT 作者 ViT | 基线模型第 10 轮 FC |
| CVMHT | 3D-LENS | CVMHT 原实验第 10 轮 FC |
| AGPedTrack-Sim | 3D-LENS | AGPedTrack-Sim 原实验第 10 轮 FC |

```bash
python -B -u run.py train --group mvmhat
python -B -u run.py train --group cvmht
python -B -u run.py train --group agpedtrack-sim
```

用 `--group all` 可依次运行三个数据集。若上一组输出位于其他位置，用 `--source` 指定包含三个数据集子目录的父目录。

## 自定义训练轮次

以下示例让 FC 训练 12 轮、基线评分头训练 3 轮、CVSR 基础和纠错阶段分别训练 8 轮和 4 轮、重评分训练 6 轮。

```bash
python run.py baseline --group mvmhat --fc-epochs 12 --head-epochs 3 --output ../../Experiment_Results/Runs/custom/baseline
python run.py train --group mvmhat --base-epochs 8 --cvsr-epochs 4 --source ../../Experiment_Results/Runs/custom/baseline --output ../../Experiment_Results/Runs/custom/train
python run.py recompute --group mvmhat --recompute-epochs 6 --source ../../Experiment_Results/Runs/custom/train --output ../../Experiment_Results/Runs/custom/recompute
```

`--epochs N` 统一设置本条命令内各阶段的轮数，独立参数优先。CVSR 基础、纠错和重评分阶段每轮保存检查点，测试奇数轮和最后一轮。例如训练 4 轮时测试第 1、3、4 轮。纠错阶段从基础阶段最后一轮开始，重评分则按基础阶段实际测试记录选出最佳轮次。修改训练设置时更换输出目录，避免混用已有记录。

## 论文默认流程

1. 基础阶段从零修正初始化开始训练 CVSR，使用基础评分损失和原训练段的双帧、短轨伪标签。
2. 纠错阶段加载基础第 5 轮 CVSR 权重，新建 AdamW，只用 CVSR 损失。冻结一份基础第 5 轮 CVSR 来挑难例，候选干预沿用完整候选表中的冻结 FC 基础分。
3. 两阶段各训练 5 轮，各自在第 1、3、5 轮跑完整测试。保留两阶段全部权重，复用基线（`Baseline`）和基础关联对照（`Association`）的测试结果。从六个已测 CVSR 检查点中按 AIDF1 选出最佳权重，再用修正后的分数评测 `CVSR+Association`。该对照使用测试集选轮，仅作探索性分析，不计入论文表 3 的四组消融。

训练保留原相机组合、数据划分和 `8e-4` 学习率。优先复用原双帧与短轨缓存。原缓存缺失时，使用相同配置在新输出目录重建。

结果写到 `Experiment_Results/Runs/02_CVSR_Staged_Training/<数据集目录>`。总表 `comparison.csv` 中，`phase_epoch` 是阶段内轮次，`cvsr_epoch` 是累计轮次。基础阶段测试累计第 1、3、5 轮，纠错阶段测试累计第 6、8、10 轮。各阶段有独立的 `checkpoints/`、`training/` 和 `test/`。标签统计保存到 `pseudo_label_sources.json`，原 FC 与冻结 CVSR 的难例统计保存到 `cache/cvsr_reference/summary.json`。重新运行同一命令可复用已有检查点和测试结果。

## CVSR 纠错和重评分

分阶段训练结束后，用同一数据集运行下面的命令。此步骤读取默认分阶段训练目录中的基础模型和测试记录。使用自定义训练输出时，传入 `--source` 指定上一步的输出根目录。

```bash
python -B -u run.py recompute --group mvmhat
```

该步骤从基础阶段已测试的轮次中选择基础模型（默认第 1、3、5 轮），重算候选子集的 FC 分数并训练纠错模型。结果写入 `Experiment_Results/Runs/03_CVSR_Recomputed_Evaluation`。直接复现论文评测时，`evaluate` 读取论文权重清单中指定的 CVSR 权重，不会自动改用本次训练产物。
