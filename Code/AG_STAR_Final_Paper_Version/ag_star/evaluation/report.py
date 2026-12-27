"""Create image-backed gain cases and a report from the completed experiment."""
import cv2
import numpy as np

from ag_star.data import training_pair
from ag_star.evaluation.scoring import matrix_picture, region_picture
from ag_star.runtime import json_save, read, torch_read


def visualize_gain(fitting, output):
    cache = output / "cache"
    examples = read(cache / "gain" / "index.json")["examples"]
    scenes = {data.scene: data for data in fitting}
    target = output / "gain_examples"
    target.mkdir(exist_ok=True)
    for name, sample in examples.items():
        window = sample["window"]
        scene, frame = window.rsplit("-", 1)
        seq = scenes[scene]
        raw_index = seq.frames.index(int(frame))
        _, groups = training_pair(seq, raw_index)
        block = sample["block"]
        blocks = torch_read(cache / "identity" / f"{window}.pt")
        _, left, right, *_ = blocks[block]
        timing = 2 * sample["time_index"]
        side, other = sample["direction"], 1 - sample["direction"]
        source, destination = (left, right) if side == 0 else (right, left)
        row, col = sample["row"], sample["positive"]
        patches = groups[timing + side][2][row]
        other_patches = groups[timing + other][2][col]
        trees, peers = source[1], destination[1]
        source_tree, peer_tree = trees[0][row], peers[0][col]
        peer_cut = sample["other_cuts"][0]
        reference = peers[-1][col, peer_cut].float()
        panels = []
        for label in ("merge", "split"):
            nodes = sample[label]
            sim = (trees[-1][row, nodes].float() @ reference.T).numpy()
            panels.append(np.hstack((region_picture(patches, source_tree, nodes),
                                     region_picture(other_patches, peer_tree, peer_cut),
                                     matrix_picture(sim))))
        ok, encoded = cv2.imencode(".png", np.vstack(panels))
        if not ok:
            raise RuntimeError("Could not encode merge/split example")
        encoded.tofile(target / f"{name}.png")
        json_save(target / f"{name}.json", sample)


def report(output, signature, validation, best, final, gain):
    lines = [
        f'# {signature["dataset"]} 评分头对照实验',
        "",
        f'评估协议为 `{signature["evaluation_protocol"]}`，输入为 GT 行人框。'
        f'验证集按 AIDF1 选轮次。同分取较早轮次。',
        "",
        "| 方法 | 最佳轮 | 验证 AIDF1 | 最佳测试 AIDF1 | 末轮测试 AIDF1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, epoch in best.items():
        val = validation[epoch][name]["combined"]["AIDF1"]
        first, last = final[name]
        lines.append(f"| {name} | {epoch} | {val:.2%} | {first:.2%} | {last:.2%} |")
    lines.extend(["", "## 训练轨迹", "",
                  "| 方法 | 各轮总损失 | 各轮验证 AIDF1 | 末轮区域网络梯度非零步数 |",
                  "|---|---|---|---:|"])
    for name in best:
        logs = [read(output / "models" / name / f"epoch_{epoch:02}.json") for epoch in validation]
        losses = ", ".join(f'{log["loss"]:.5f}' for log in logs)
        metrics = ", ".join(f'{log["validation"]["AIDF1"]:.2%}' for log in logs)
        lines.append(f'| {name} | {losses} | {metrics} | {logs[-1]["selector_nonzero_steps"]} |')
    if len(validation) > 1:
        lines.extend(["", "## 预算末段的变化", "",
                      "| 方法 | 末轮相对上一轮的身份分类损失变化 | 验证 AIDF1 变化（百分点） |",
                      "|---|---:|---:|"])
        final_epoch = max(validation)
        for name in best:
            previous, latest = (read(output / "models" / name / f"epoch_{epoch:02}.json")
                                for epoch in (final_epoch - 1, final_epoch))
            delta_loss = latest["classification"] - previous["classification"]
            delta_val = (latest["validation"]["AIDF1"] - previous["validation"]["AIDF1"]) * 100
            lines.append(f"| {name} | {delta_loss:+.6f} | {delta_val:+.3f} |")
    totals = gain["totals"]
    lines.extend(["", "## 冻结收益标签", "",
                  f"候选 {totals.get('candidates', 0):,} 个，"
                  f"纳入监督 {totals.get('accepted', 0):,} 个，"
                  f"其中偏好合并 {totals.get('prefer_merge', 0):,} 个，"
                  f"偏好分裂 {totals.get('prefer_split', 0):,} 个。",
                  "",
                  "分数与区域数量、面积和树深度的分组统计见 `cache/gain/index.json`。"
                  "评测入口按场景和相机输出跟踪指标，逐候选对输出过阈值变化和示例。",
                  "",
                  "五轮内的训练损失和验证曲线用于观察收敛迹象。只有训练轨迹稳定时才据此判断收敛。"])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
