# AG-STAR · 空地多视角行人跟踪

[数据集与权重](https://huggingface.co/datasets/yutiangu/AGPedTrack-Sim) · [文件列表](https://huggingface.co/datasets/yutiangu/AGPedTrack-Sim/tree/main) · [代码说明](Code/AG_STAR_Final_Paper_Version/README.md) · [训练](Code/AG_STAR_Final_Paper_Version/docs/training.md) · [消融评测](Code/AG_STAR_Final_Paper_Version/docs/evaluation.md)

AG-STAR 在空中和地面相机之间关联同一名行人。**CVSR**（跨视角分数细化）利用行人的局部外观修正候选配对分数。**TCAV**（时序跨视角关联验证）结合历史轨迹和其他视角的观测，判断是否保留、替换或解除配对。两个模块可以独立开关。

## 下载数据和权重

GitHub 提供 [Code](Code/AG_STAR_Final_Paper_Version) 和运行说明。`Data/` 与 `Weights/` 各含一个空的 `.gitkeep` 占位文件。模型、图像和实验输出保存在本地。

**Hugging Face 地址**　[https://huggingface.co/datasets/yutiangu/AGPedTrack-Sim](https://huggingface.co/datasets/yutiangu/AGPedTrack-Sim)

| 资源 | Hugging Face 中的位置 | 本地位置 |
| --- | --- | --- |
| AGPedTrack-Sim 图像与标注 | `Data/AGPedTrack-Sim-01.zip` 至 `AGPedTrack-Sim-24.zip` | `Data/AGPedTrack-Sim/1/` 至 `24/` |
| 采集元数据 | `Data/AGPedTrack-Sim-metadata.zip` | `Data/AGPedTrack-Sim/.collection/` |
| 8 个论文权重、校验清单和评测设置 | `Weights/` | `Weights/`，保留子目录结构 |

文件上传完成后，可在 Hugging Face 的[文件列表](https://huggingface.co/datasets/yutiangu/AGPedTrack-Sim/tree/main)中下载。也可以用下列命令克隆代码并下载资源。已有仓库的用户可直接在仓库根目录执行最后三条命令。

```bash
git clone https://github.com/OpenHUTB/air_ground.git
cd air_ground
python -m pip install -U huggingface_hub
hf download yutiangu/AGPedTrack-Sim --repo-type dataset --include "Weights/*" --local-dir .
hf download yutiangu/AGPedTrack-Sim --repo-type dataset --include "Data/*.zip" --local-dir .
```

将 25 个 ZIP **全部解压到同一个 `Data/` 目录**。每个 ZIP 已带 `AGPedTrack-Sim/` 这一层目录。只做权重检查时可以跳过数据下载和解压。

```text
air_ground/
├── Code/AG_STAR_Final_Paper_Version/
│   ├── run.py
│   ├── ag_star/
│   ├── configs/
│   └── tests/
├── Data/
│   └── AGPedTrack-Sim/
│       ├── 1/1/images/0001.jpg
│       ├── 1/1/gt_det/anno.txt
│       └── ...
└── Weights/
    ├── manifest.json
    ├── Metadata/
    ├── Backbones/
    ├── Baseline_FC/
    └── CVSR/
```

## 环境和运行入口

本地测试环境为 Python 3.10、PyTorch 1.13.1、torchvision 0.14.1 和 CUDA 11.7。完整评测需要 CUDA。下列命令以 NVIDIA CUDA 11.7 为例。如果已有匹配的 PyTorch 与 torchvision，可跳过第一条安装命令。

```bash
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --index-url https://download.pytorch.org/whl/cu117
python -m pip install numpy==1.26.4 scipy==1.11.4 scikit-learn==1.3.2 opencv-python==4.8.1.78 Pillow==11.1.0 timm==0.9.16 tqdm==4.66.1
```

从仓库根目录进入代码目录。后续所有 `run.py` 命令都在这里执行。

```bash
cd Code/AG_STAR_Final_Paper_Version

# 单元测试，无需下载数据和权重
python -B run.py test

# 用 CPU 加载论文权重，无需图片
python -B run.py check --group agpedtrack-sim

# 检查 AGPedTrack-Sim 的完整性、数据划分和 FC 来源，不启动训练
python -B run.py baseline --group agpedtrack-sim --device cpu --preflight
```

## 复现论文表 3

一次运行四组消融实验。

```bash
python -B -u run.py evaluate --group agpedtrack-sim --ablation
```

只运行其中一组时，用下表中的两个开关替换 `--ablation`。`1` 表示开启，`0` 表示关闭。

| 方法 | CVSR | TCAV | 命令参数 |
| --- | :---: | :---: | --- |
| Baseline | 关 | 关 | `--cvsr 0 --tcav 0` |
| Baseline + TCAV | 关 | 开 | `--cvsr 0 --tcav 1` |
| Baseline + CVSR | 开 | 关 | `--cvsr 1 --tcav 0` |
| AG-STAR（CVSR + TCAV） | 开 | 开 | `--cvsr 1 --tcav 1` |

例如，单独运行完整模型。

```bash
python -B -u run.py evaluate --group agpedtrack-sim --cvsr 1 --tcav 1
```

四组结果汇总到 `Experiment_Results/Runs/04_TCAV_Final_Evaluation/agpedtrack-sim_3d-lens/Ablation/comparison.csv`。单组结果保存到同级的 `Single/`。若省略所有开关，程序只运行两组含 TCAV 的评测，另外两行读取归档指标。详见[评测说明](Code/AG_STAR_Final_Paper_Version/docs/evaluation.md)。

## 数据集

使用 `--group` 切换数据集。只运行 AGPedTrack-Sim 时，无需准备另外两套数据。MvMHAT 和 CVMHT 图像需另行获取。

| 数据集 | 参数 | 本地路径 |
| --- | --- | --- |
| AGPedTrack-Sim | `agpedtrack-sim` | `Data/AGPedTrack-Sim/` |
| MvMHAT | `mvmhat` | `Data/MvMHAT/` |
| CVMHT | `cvmht` | `Data/CVMHT_AAAI20/` |

AGPedTrack-Sim 包含 24 组同步序列和 111 路相机图像序列。每组取第 1–544 帧训练，第 545–800 帧测试。各数据集的划分和校验信息见[数据清单](Code/AG_STAR_Final_Paper_Version/configs/manifests)。

CVMHT 的图像和真实标注分别发布。图像请参阅 [CVMHT 原作者项目](https://github.com/RuizeHan/CVMHT)，标注见 [CVMHAT 官方标注目录](https://github.com/RuizeHan/CVMHAT/tree/main/CVMHAT_dataset-anno)。请遵守原作者的学术研究用途说明。

将原作者的 [GT_txt.zip](https://raw.githubusercontent.com/RuizeHan/CVMHAT/5ea0e356373b6bf3d3eb7d7395673ae61e389fc3/CVMHAT_dataset-anno/GT_txt.zip) 存到 `Data/CVMHT_AAAI20/GT_txt.zip`，保留 ZIP 格式。在代码目录运行一次以下命令。

```bash
python -B run.py prepare-cvmht
```

命令将 15 组场景的 30 份标注生成到 `Data/CVMHT_AAAI20/annotations/`，同时核对原文件和转换结果的 SHA-256。两个视角的行人 ID 均加 1，帧号和框坐标保持不变。已有相同文件会跳过，出现冲突则停止。训练时只读取框，真实 ID 用于评测。图像使用 `Data/CVMHT_AAAI20/<场景>/frame_sel/` 下的 `top/` 和 `hor/` 目录。

## 权重文件

表中路径均相对于仓库根目录。请保留 `Weights/manifest.json` 和整个 `Weights/Metadata/`，程序会用它们核对模型、数据划分及 CVSR 选轮记录。TCAV 使用时序证据进行关联验证，无需单独的权重文件。

| 用途 | 数据集 | 相对路径 |
| --- | --- | --- |
| 外观骨干 | MvMHAT | `Weights/Backbones/MvMHAT_Author_ViT_Epoch_05.pth` |
| 外观骨干 | CVMHT、AGPedTrack-Sim | `Weights/Backbones/3D-LENS_AGReID_V2_CCTV.pth` |
| 基线 FC | MvMHAT | `Weights/Baseline_FC/MvMHAT_Baseline_FC_Epoch_10.pt` |
| 基线 FC | CVMHT | `Weights/Baseline_FC/CVMHT_Baseline_FC_Epoch_10.pt` |
| 基线 FC | AGPedTrack-Sim | `Weights/Baseline_FC/AGPedTrack-Sim_Baseline_FC_Epoch_10.pt` |
| CVSR | MvMHAT | `Weights/CVSR/MvMHAT_CVSR_Epoch_03.pt` |
| CVSR | CVMHT | `Weights/CVSR/CVMHT_CVSR_Epoch_05.pt` |
| CVSR | AGPedTrack-Sim | `Weights/CVSR/AGPedTrack-Sim_CVSR_Epoch_03.pt` |

## 训练轮次

`baseline` 默认复用第 10 轮 FC 并训练评分头 3 轮。`train` 的基础和纠错阶段各训练 5 轮，`recompute` 重评分 5 轮。显式指定 `--fc-epochs` 或在 `baseline` 中使用 `--epochs` 会启动 FC 训练或续训。

```bash
# 按阶段单独设置训练轮次
python -B -u run.py baseline --group agpedtrack-sim --fc-epochs 10 --head-epochs 3
python -B -u run.py train --group agpedtrack-sim --base-epochs 5 --cvsr-epochs 5
python -B -u run.py recompute --group agpedtrack-sim --recompute-epochs 5
```

`--epochs N` 可统一设置当前命令内各阶段的轮次，单独指定的参数优先。修改设置时请用 `--output` 指定新目录，后续阶段用 `--source` 读取上一步的输出。`evaluate` 默认读取论文权重。详见[基线训练](Code/AG_STAR_Final_Paper_Version/docs/baseline.md)和[分阶段训练](Code/AG_STAR_Final_Paper_Version/docs/training.md)。
