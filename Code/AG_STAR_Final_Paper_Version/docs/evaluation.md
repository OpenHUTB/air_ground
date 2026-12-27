# CVSR 和 TCAV 消融评测

在 `Code/AG_STAR_Final_Paper_Version` 中运行。评测使用[论文权重](../../../README.md#权重文件)，需要 CUDA 和完整测试数据。数据集可选 `mvmhat`、`cvmht`、`agpedtrack-sim`。

```bash
python -B -u run.py evaluate --group mvmhat --ablation
```

首次运行按论文表 3 的顺序评测 `Baseline`、`Baseline+TCAV`、`Baseline+CVSR`、`CVSR+TCAV`（AG-STAR）。四组共用一次加载的骨干和 FC，各自初始化跟踪器、输出预测和计算指标。关闭 CVSR 后跳过评分头，关闭 TCAV 后使用原基线跟踪器。

单独评测时，将 `--ablation` 换成 `--cvsr 0 --tcav 1` 等开关组合。0 为关，1 为开，只指定一个时另一个默认开启。单组命令可加 `--check-weights` 仅在 CPU 核对所需权重。`--ablation` 不能与单组开关或 `--check-weights` 同用。

兼容原有命令 `python run.py evaluate --group mvmhat`，它只运行两组 TCAV 推理，Baseline 和 CVSR 的指标来自原始训练记录。论文 CVSR 按纠错第 1、3、5 轮的测试 AIDF1 选出，适合作探索性消融对照。

| 数据集 | 骨干 | CVSR 纠错轮次 | 每种方法的同步时刻数 |
|---|---|---:|---:|
| MvMHAT | 作者 ViT | 3 | 8200 |
| CVMHT | 3D-LENS | 5 | 4416 |
| AGPedTrack-Sim | 3D-LENS | 3 | 6144 |

## TCAV 如何处理已确认配对

- TCAV 会复核身份替换，并保护稳定配对。普通配对连续 5 帧、稳定配对连续 8 帧同时满足观测权重 ≥ 0.55、关联分数 < 0.55、单帧证据 < 0、累计证据 ≤ −0.75，才进入主动解绑判定。连续 6 帧可靠的配对视为稳定。正在确认替代者时，优先等候替换结果。
- 对每个已确认配对，保留最近 80 帧内最多 6 次可靠观测。使用当前和历史观测，不读取未来帧。没有可靠第三视角时，至少需要 3 次历史参考。在同一相机内比较当前位置、匀速预测和历史外观。一端近期出现超过 0.87 倍框高的位置跳变，且外观相似度中位数连续 2 次低于 0.65，另一端连续且相似度至少 0.85，才支持主动解绑。单纯分数下降时暂缓解绑。
- 多相机时，额外检查直接关联到任一端的可靠第三视角。第三视角同时支持旧配对两端，或多个视角互相冲突时，保护旧配对。同一第三视角轨迹连续 2 帧支持同一端并否定另一端，才可作为主动解绑的依据。第三视角缺失时按双相机规则处理。
- 若两端在各自相机均连续，且缺少第三视角反证或对替代者的第三视角支持，替换确认由 3 次增加到 5 次。主动解绑后保留最长 30 帧的身份恢复机会，沿用 4 帧冷却及 2 次恢复确认。长期缺观测的过期处理仍按原规则执行。
- 两组只在同帧关联分数来源上有区别。Baseline+TCAV 用 STAN-FC 分数，CVSR+TCAV 用 CVSR 修正的分数。上述参数是三个数据集统一的首版设置。保护过强可能让错误身份保留更久，需结合 AIDF1、IDF1、IDSW 和事件日志检查。

## 查看结果

以 `Experiment_Results/Runs/04_TCAV_Final_Evaluation/mvmhat_author/` 为例。

- `Ablation/comparison.csv` 含四行指标，列 `CVSR`、`TCAV` 记录各模块开关。`Ablation/ablation.json` 记录完整模型相对两个单模块的 AIDF1 百分点差异。
- `Single/<方法名>/comparison.csv` 记录单独运行的那一组。
- 不带开关的旧命令仍在数据集目录生成 `comparison.csv` 和 `comparison_with_history.csv`。后者另列早期关联复核对照，核对论文表 3 时使用前者。

每组保存 `predictions/`、`settings.json` 和 `metrics.json`。启用 TCAV 时另有逐场景事件、`event_counts.json` 和 `telemetry.json`。重复运行相同配置时复用完整的同组结果，状态见 `complete.json` 中的 `cached`。代码或配置与已保存记录不同会停止，避免混入其他实验的结果。
