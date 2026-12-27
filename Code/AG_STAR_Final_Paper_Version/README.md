# AG-STAR

模型包含跨视角分数细化模块（CVSR）和时序跨视角关联验证模块（TCAV）。所有命令均从本目录的 [run.py](run.py) 启动。安装依赖和准备数据请参阅[仓库说明](../../README.md#环境和运行入口)。

## 准备 CVMHT 标注

仅使用 CVMHT 时需要此步骤。按[数据集说明](../../README.md#数据集)下载官方 `GT_txt.zip`，放入 `../../Data/CVMHT_AAAI20/`，然后在本目录执行以下命令。

```bash
python -B run.py prepare-cvmht
```

程序在 `../../Data/CVMHT_AAAI20/annotations/` 生成 30 份 TXT，校验原始和转换后文件的 SHA-256。重复执行会跳过相同文件，遇到不同内容会停止。也可用 `--archive` 指定 ZIP 所在位置。AGPedTrack-Sim 和 MvMHAT 可跳过此步骤。

## 开关 CVSR 和 TCAV

先运行 `python -B run.py check` 在 CPU 上核对论文权重。完整评测需要 CUDA。把 `mvmhat` 换成 `cvmht` 或 `agpedtrack-sim` 可切换数据集。

```bash
# 一次运行四组消融实验，生成 comparison.csv
python -B -u run.py evaluate --group mvmhat --ablation
```

| 模型 | 单独运行 |
| --- | --- |
| Baseline | `python run.py evaluate --group mvmhat --cvsr 0 --tcav 0` |
| Baseline + TCAV | `python run.py evaluate --group mvmhat --cvsr 0 --tcav 1` |
| Baseline + CVSR | `python run.py evaluate --group mvmhat --cvsr 1 --tcav 0` |
| AG-STAR | `python run.py evaluate --group mvmhat --cvsr 1 --tcav 1` |

只指定一个开关时，另一个默认开启。不传开关也不传 `--ablation` 时，保留原命令的两组 TCAV 评测和两行已归档对照。单组命令与消融实验分目录保存，详见[评测说明](docs/evaluation.md)。

## 调整训练轮次

`--epochs N` 让当前命令中的每个阶段各训练 N 轮。指定某个阶段时，该阶段的参数优先。轮次必须为正整数。

| 命令 | 独立参数 | 论文默认值 |
| --- | --- | --- |
| `baseline` | `--fc-epochs`、`--head-epochs` | 复用第 10 轮 FC，评分头 3 轮 |
| `train` | `--base-epochs`、`--cvsr-epochs` | 基础 5 轮，纠错 5 轮 |
| `recompute` | `--recompute-epochs` | 重评分 5 轮 |

```bash
# 基础和纠错各 8 轮
python run.py train --group mvmhat --epochs 8

# 基础 8 轮，纠错 3 轮
python run.py train --group mvmhat --epochs 8 --cvsr-epochs 3
```

以上是两种可选设置。更换轮次时，用 `--output` 指定新目录，后续步骤用 `--source` 读取上一步的输出。详见[自定义训练示例](docs/training.md#自定义训练轮次)。在 `baseline` 中显式设置 `--epochs` 或 `--fc-epochs` 会启动本地 FC 训练或续训。只想改评分头且保留论文 FC 时，单独使用 `--head-epochs`。评测命令默认使用论文权重。

## 训练和检查

| 目的 | 运行命令 |
| --- | --- |
| 运行单元测试 | `python -B run.py test` |
| 只检查数据划分和 FC 来源，读取完整数据集 | `python -B -u run.py baseline --device cpu --preflight` |
| [复用或训练基线 FC，运行对照实验](docs/baseline.md) | `python -B -u run.py baseline --group mvmhat` |
| [分阶段训练 CVSR](docs/training.md) | `python -B -u run.py train --group mvmhat` |
| [重算候选分数并训练纠错模型](docs/training.md#cvsr-纠错和重评分) | `python -B -u run.py recompute --group mvmhat` |
| [评测 TCAV 与完整模型](docs/evaluation.md) | `python -B -u run.py evaluate --group mvmhat` |

`check`、`baseline` 和 `train` 省略数据集时会处理全部三组。重评分依赖同一数据集的分阶段训练产物。论文评测默认加载已归档的权重。训练和评测沿用论文的数据划分及参数。

## 从哪里读代码

| 位置 | 内容 |
| --- | --- |
| [ag_star/models](ag_star/models) | [外观骨干](ag_star/models/backbone.py)、[评分头](ag_star/models/heads.py)、[CVSR](ag_star/models/cvsr.py)、[TCAV](ag_star/models/tcav.py) 和[时序证据](ag_star/models/evidence.py) |
| [ag_star/training](ag_star/training) | [基线](ag_star/training/baseline.py)、[分阶段训练](ag_star/training/staged.py)、[重评分](ag_star/training/recompute.py) 及伪标签生成 |
| [ag_star/evaluation](ag_star/evaluation) | [论文评测流程](ag_star/evaluation/paper.py)、[跟踪](ag_star/evaluation/tracking.py) 和[指标汇总](ag_star/evaluation/results.py) |
| [configs](configs) | 数据划分清单和论文评测记录。实验常量见 [protocol.py](ag_star/protocol.py) |
| [ag_star/inputs.py](ag_star/inputs.py) | 加载冻结模型，核对数据划分。帧和标注读取见 [data.py](ag_star/data.py) |
| [tests](tests) | CVSR、TCAV、命令行和路径测试 |
| [vendor](vendor) | 上游模型、跟踪器及指标计算依赖 |

## 文件位置

[paths.py](ag_star/paths.py) 统一解析路径。默认从仓库根目录的 `Data/` 和 `Weights/` 读取输入。AGPedTrack-Sim 支持解压后多一层同名目录的结构，优先读取外层的第 1 组。

- [论文权重](../../README.md#权重文件) 由 `Weights/manifest.json` 索引，配套设置位于 `Weights/Metadata/`。
- 本地的 `Experiment_Results/AG_STAR_Paper_Results/` 存放按论文命名的结果包和校验清单。
- 新实验写入 `../../Experiment_Results/Runs/<阶段>/<数据集与骨干>`。输出目录沿用原阶段名。代码摘要变化时，已有运行的设置校验可能拒绝续跑。
