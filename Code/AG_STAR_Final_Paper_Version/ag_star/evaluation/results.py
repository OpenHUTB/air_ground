"""Evaluate a checkpoint and write comparable metrics across stages."""

import csv

from ag_star.evaluation.association import evaluate_association
from ag_star.evaluation.scoring import evaluate
from ag_star.protocol import METRICS
from ag_star.runtime import json_save, read


def score_stage(stage, epoch, model, sequences, norms, device, out, *, fc_epoch, head=None):
    output = out / "test" / stage / f"epoch_{epoch:02}"
    marker = output / "metrics.json"
    if marker.is_file():
        value = read(marker)
    elif stage == "Association":
        value = evaluate_association(model, sequences, norms, device, output)
        json_save(marker, value)
    else:
        value = evaluate(model, sequences, {stage: head}, norms, device, output)[stage]
        json_save(marker, value)
    if value["frames"] != sum(map(len, sequences)):
        raise ValueError(f"Evaluation did not cover the full test partition: {marker}")
    metrics = value["combined"]
    print(f"{stage}, epoch {epoch}: AIDF1={metrics['AIDF1']:.2%} IDF1={metrics['IDF1']:.2%}", flush=True)
    return dict(method=stage, fc_epoch=fc_epoch, cvsr_epoch=epoch if stage == "CVSR" else 0,
                test_timepoints=value["frames"],
                **{key: metrics[key] for key in METRICS})


def write_comparison(out, rows):
    path = out / "comparison.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("method", "fc_epoch", "cvsr_epoch", "test_timepoints", *METRICS))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def original_baselines(source, count, fc_epoch):
    with (source / "comparison.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    baselines = []
    for name in ("Baseline", "Association"):
        selected = [row for row in rows if row["method"] == name]
        if len(selected) != 1:
            raise ValueError(f"Expected one original {name} result in {source / 'comparison.csv'}")
        row = selected[0]
        if int(row["fc_epoch"]) != fc_epoch or int(row["test_timepoints"]) != count:
            raise ValueError(f"Original {name} result uses a different FC or test coverage")
        baselines.append(dict(row, phase="baseline", phase_epoch=0))
    return baselines


def save_comparison(output, rows, *, columns=None):
    destination = output / "comparison.csv"
    temporary = output / "comparison.csv.tmp"
    columns = columns or ("method", "phase", "phase_epoch", "fc_epoch", "cvsr_epoch", "test_timepoints", *METRICS)
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)
