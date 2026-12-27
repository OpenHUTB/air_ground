# AG-STAR 基线 FC 与训练对照

在 `Code/AG_STAR_Final_Paper_Version` 下运行。默认复用[论文权重](../../../README.md#权重文件)中的骨干和第 10 轮 FC。

```bash
python -B -u run.py baseline
```

省略 `--group` 时依次运行 MvMHAT、CVMHT 和 AGPedTrack-Sim。可用 `--group mvmhat`、`--group cvmht` 或 `--group agpedtrack-sim` 单独运行。

| 组 | 冻结骨干 | 第 10 轮 FC |
|---|---|---|
| MvMHAT | `Backbones/MvMHAT_Author_ViT_Epoch_05.pth` | `Baseline_FC/MvMHAT_Baseline_FC_Epoch_10.pt` |
| CVMHT | `Backbones/3D-LENS_AGReID_V2_CCTV.pth` | `Baseline_FC/CVMHT_Baseline_FC_Epoch_10.pt` |
| AGPedTrack-Sim | `Backbones/3D-LENS_AGReID_V2_CCTV.pth` | `Baseline_FC/AGPedTrack-Sim_Baseline_FC_Epoch_10.pt` |

单独运行一个数据集时，可用 `--appearance` 或 `--fc-checkpoint` 指定已有文件。复用的 FC 必须与骨干、原训练划分和指定的训练轮次匹配。MvMHAT 的完整基线模型 按已知文件哈希和骨干参数核对。

默认使用论文第 10 轮 FC。只更改评分头时使用 `--head-epochs N`。显式传入 `--fc-epochs N` 或 `--epochs N` 时，在本地训练 FC 或从相同配置的本地检查点继续。若同时提供 `--fc-checkpoint`，优先核对并复用指定文件。可用 `--preflight` 预览 FC 来源。

三组均沿用以前的训练和测试清单。MvMHAT 使用正式划分，CVMHT 使用现有 `frame_sel` 时间划分，AGPedTrack-Sim 使用 24 段序列各自的 1–544 帧训练和 545–800 帧测试。训练覆盖满足双帧条件的所有相机对，训练损失使用自动身份伪标签。

1. 加载或训完指定轮次的 FC 后，固定骨干和 FC，关闭 CVSR 和 TCAV，评测基线（`Baseline`）。
2. 使用双帧伪标签和短轨补充标签，默认训练 CVSR 3 轮。FC 始终冻结，并作为 CVSR 的难例参照。候选干预从完整候选表取出被选候选的 FC 基础分。每轮用更新后的 CVSR 和原 FC 进行完整测试。
3. 使用同一份冻结的骨干和 FC，在单相机 DeepSORT 轨迹上评测一次基础关联（`Association`）。这是早期对照实验，未启用 TCAV。

输出根目录为 `Experiment_Results/Runs/01_AG_STAR_Baseline_FC/`，实验组分别写到 `mvmhat_author/`、`cvmht_3d-lens/` 和 `agpedtrack-sim_3d-lens/`。默认每份 `comparison.csv` 有 5 行，分别为 `Baseline`、`CVSR` 第 1–3 轮和 `Association`。`fc_source.json` 记录实际 FC 的轮次、来源与参数指纹，`pseudo_label_sources.json` 记录两类伪标签数量，`training/` 保存每轮损失与梯度，`test/` 保存评测和轨迹。匹配设置的同一命令可从完整检查点继续。
