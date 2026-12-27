"""Run the existing OCSA level 6 on frozen FC and per-camera DeepSORT tracklets."""

from dataclasses import replace

import cv2
import numpy as np
import torch

from ag_star.training.fc import global_descriptors
from ag_star.runtime import json_save, tracker_api
from vendor.ocsa_evaluation.bridge import FrameReader
from vendor.ocsa_evaluation.ocsa_associator import OCSAAssociator, OCSAConfig


def image_dimensions(sequence):
    dimensions = {}
    for camera, entry in sequence.paths.items():
        if isinstance(entry, dict):
            path = next(iter(entry.values()))
        else:
            path = entry / f"{sequence.frames[0]:04d}.jpg"
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable association reference image: {path}")
        dimensions[camera] = (image.shape[1], image.shape[0])
    return dimensions


@torch.inference_mode()
def evaluate_association(model, sequences, norms, device, output, *, report_name="association"):
    directory = output / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    metrics = tracker_api.FullMetrics()
    count = 0
    for sequence in sequences:
        cameras = list(sequence.paths)
        overhead = "top" if "top" in cameras else "overhead" if "overhead" in cameras else cameras[0]
        config = replace(OCSAConfig(), preferred_view=overhead)
        engine = OCSAAssociator(6, config)
        dimensions = image_dimensions(sequence)
        tracker = FrameReader(sequence, model, device, native=False)
        predictions = {camera: [] for camera in cameras}
        try:
            for frame, items in sequence:
                groups = [item for item in items if len(item[1])]
                boxes = {camera: rows for camera, rows, _ in groups}
                features = global_descriptors(model, groups, norms, device).numpy()
                display, groups, blocks = tracker.read(frame, boxes, features)
                visible = {(view, int(row[1])) for view, rows in display.items() for row in rows}
                global_ids, _ = engine.step(frame, groups, blocks, dimensions, visible)
                for view, rows in display.items():
                    for _, identity, *box in rows:
                        global_id = global_ids[view, int(identity)]
                        coordinates = ",".join(f"{x:.4f}" for x in box)
                        predictions[view].append(f"{frame},{global_id},{coordinates},-1,-1,-1,-1\n")
                count += 1
                if count % 100 == 0:
                    print(f"Evaluation {report_name}: {count} frames, {sequence.scene}", flush=True)
        finally:
            tracker.hook.remove()
        for view, rows in predictions.items():
            (directory / f"{sequence.scene}_{view}.txt").write_text("".join(rows), encoding="utf-8")
        json_save(output / f"{sequence.scene}_{report_name}.json",
                  {"preferred_view": overhead, "events": engine.events, "telemetry": dict(engine.telemetry)})
        metrics.add_predictions(sequence, directory)
    return dict(**metrics.finish(), frames=count)
