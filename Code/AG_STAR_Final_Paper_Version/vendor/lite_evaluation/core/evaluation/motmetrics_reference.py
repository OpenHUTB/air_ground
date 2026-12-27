"""Supplementary 2D evaluator used in the author's local MMP reproduction scripts."""
import argparse
from collections import defaultdict
import json
import math
import time

import motmetrics as mm
import numpy as np

from combined import PROJECT, LITE
from pipeline import json_save
ROOT = PROJECT / 'outputs/formal'
BASE = LITE / 'outputs/formal_author_vit/Lite'
from datasets.windows import read_rows
from evaluation.metrics import mask_ambiguous_gt, mot_input


SCORES = ["idf1", "idp", "idr", "recall", "precision", "mota", "motp"]
FIELDS = [*mm.metrics.motchallenge_metrics, "num_frames", "num_matches", "num_detections",
          "num_objects", "num_predictions", "idtp", "idfp", "idfn"]


def scalar_fields(result):
    return {f"py-mm/{key}": (float(result[key]) if key in SCORES else int(result[key]))
            if math.isfinite(result[key]) else None for key in FIELDS}


def evaluate(data_sets, prediction_root):
    host = mm.metrics.create()
    by_camera, by_scene, partials = {}, {}, []
    masked = []
    for data in data_sets:
        predictions = {c: read_rows(prediction_root / f"{data.scene}_{c}.txt") for c in data.paths}
        gt, pred, excluded = mask_ambiguous_gt(data.frames, data.gt, predictions)
        masked.extend(dict(scene=data.scene, **row) for row in excluded)
        camera_partials, camera_values = [], {}
        for camera in data.paths:
            inputs = mot_input(data.frames, gt[camera], pred[camera])
            acc = mm.MOTAccumulator(auto_id=True)
            for true, candidate, similarity in zip(inputs["gt_ids"], inputs["tracker_ids"], inputs["similarity_scores"]):
                distance = 1 - similarity
                distance[similarity < 0.5] = np.nan
                acc.update(true, candidate, distance)
            raw = host.compute(acc, metrics=FIELDS, return_dataframe=False, return_cached=True)
            camera_partials.append(raw)
            camera_values[camera] = scalar_fields(raw)
        partials.extend(camera_partials)
        by_camera[data.scene] = camera_values
        by_scene[data.scene] = scalar_fields(host.compute_overall(camera_partials, metrics=FIELDS, return_dataframe=False))
    combined = scalar_fields(host.compute_overall(partials, metrics=FIELDS, return_dataframe=False))
    return dict(combined=combined, by_scene=by_scene, by_camera=by_camera, excluded_gt=masked,
                evaluator=f"py-motmetrics {mm.__version__}", iou_threshold=0.5, solver=mm.lap.default_solver)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["test", "calibration"])
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    from combined import MANIFEST
    from datasets.manifest import Manifest
    from run import data_sets
    manifest = Manifest(MANIFEST)
    root = ROOT / "results" / f"{args.split}_motmetrics"
    root.mkdir(exist_ok=True)
    if args.split != 'test':
        raise ValueError('This inference-only experiment evaluates the test split')
    scenes = list(data_sets(manifest))
    for method in args.methods:
        output = root / f"{method}.json"
        if output.exists():
            continue
        reference = ROOT / 'results' / f'{method}.json'
        deadline = time.monotonic() + 1800
        while not reference.exists() and args.wait and time.monotonic() < deadline:
            time.sleep(4)
        if not reference.exists():
            raise FileNotFoundError(reference)
        start = time.perf_counter()
        predictions = BASE / 'test_gt' if method == 'B0' else ROOT / 'predictions' / method
        result = evaluate(scenes, predictions)
        result.update(method=method, split=args.split, predictions=str(predictions))
        original = json.loads(reference.read_text(encoding="utf-8"))
        if result["excluded_gt"] != original["excluded_gt"]:
            raise ValueError("The scoring mask differs from the primary evaluation")
        json_save(output, result)
        print(args.split, method, f"{time.perf_counter()-start:.1f}s",
              {key: result["combined"][f"py-mm/{key}"] for key in SCORES}, flush=True)


if __name__ == "__main__":
    main()

