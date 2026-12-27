"""Expose every field from the same Lite scoring kernels."""
from collections import defaultdict

import numpy as np

from datasets.windows import read_rows
from evaluation.metrics import Metrics, cross_scores, mask_ambiguous_gt


def flatten(kernels, raw):
    values = {}
    for kernel, result in zip(kernels, raw):
        for name, value in result.items():
            if name in getattr(kernel, "integer_fields", ()):
                values[name] = int(value)
            elif isinstance(value, np.ndarray):
                if name in kernel.float_array_fields:
                    values[name] = float(value.mean())
                for alpha, point in zip(kernel.array_labels, value):
                    values[f"{name}@{alpha:.2f}"] = (
                        int(point) if name in kernel.integer_array_fields else float(point))
            else:
                values[name] = float(value)
    values.update(TP=values["CLR_TP"], FP=values["CLR_FP"], FN=values["CLR_FN"],
                  GT=values["MT"] + values["PT"] + values["ML"],
                  GT_Dets=values["CLR_TP"] + values["CLR_FN"],
                  Pred_Dets=values["CLR_TP"] + values["CLR_FP"],
                  Precision=values["CLR_Pr"], Recall=values["CLR_Re"],
                  Rcll=values["CLR_Re"], Prcn=values["CLR_Pr"], FAR=values["FP_per_frame"],
                  IDs=values["IDSW"], FM=values["Frag"])
    return values


def cross_details(raw):
    precision, recall, missed, fp, mismatch, boxes = raw
    return {**cross_scores(raw), "MVIDP": float(precision), "MVIDR": float(recall),
            "MVIDF1": cross_scores(raw)["AIDF1"], "MVMA": cross_scores(raw)["MHAA"],
            "MVMISSED": int(missed), "MVFP": int(fp), "MVMME": int(mismatch), "ALLBOX": int(boxes)}


class FullMetrics(Metrics):
    def __init__(self):
        super().__init__()
        self.masked = []
        self.switches = defaultdict(dict)
        self.sequence_counts = {}

    def add_predictions(self, data, path):
        predictions = {camera: read_rows(path / f"{data.scene}_{camera}.txt") for camera in data.paths}
        gt, pred, excluded = mask_ambiguous_gt(data.frames, data.gt, predictions)
        self.masked.extend(dict(scene=data.scene, **item) for item in excluded)
        # The diagnostic callback consumes the same matched rows used by CLEAR.
        frames = data.frames
        clear = self.kernels[1]
        for camera in gt:
            g = sorted({int(row[0]) for f in frames for row in gt[camera].get(f, ())})
            p = sorted({int(row[0]) for f in frames for row in pred[camera].get(f, ())})
            self.sequence_counts[data.scene, camera] = (len(g), len(p), len(frames))
            last = {}
            events = []
            if not hasattr(clear, "camera_traces"):
                clear.camera_traces = []
            clear.camera_traces.append(trace_for_camera(gt[camera], camera, g, p, events, frames, self.switches[data.scene]))
        try:
            super().add(data.scene, frames, gt, pred)
        finally:
            clear.camera_traces = []

    def combined(self, scene=None):
        results = [kernel.combine_sequences({key: value for key, value in run.items()
                                              if scene is None or key[0] == scene})
                   for kernel, run in zip(self.kernels, self.runs)]
        return flatten(self.kernels, results)

    def finish(self):
        paper = super().finish()
        by_scene = paper.pop("by_scene")
        cross = np.asarray(list(self.cross.values()))
        per_camera = defaultdict(dict)
        for scene, camera in self.runs[0]:
            result = flatten(self.kernels, [run[scene, camera] for run in self.runs])
            g, p, n = self.sequence_counts[scene, camera]
            per_camera[scene][camera] = {**result, "GT": g, "Pred_IDs": p, "Input_Frames": n}
        combined = {**self.combined(), **paper,
                    **cross_details(np.r_[cross[:, :2].mean(axis=0), cross[:, 2:].sum(axis=0)])}
        for key, metric in by_scene.items():
            by_scene[key] = {**self.combined(key), **metric, **cross_details(self.cross[key])}
        for scores, scene in [(combined, None), *((v, k) for k, v in by_scene.items())]:
            counts = [v for k, v in self.sequence_counts.items() if scene is None or k[0] == scene]
            scores["GT"] = sum(v[0] for v in counts)
            scores["Pred_IDs"] = sum(v[1] for v in counts)
            scores["Input_Frames"] = sum(v[2] for v in counts)
        count = sum(len(events) for cameras in self.switches.values() for events in cameras.values())
        if count != combined["IDSW"]:
            raise RuntimeError(f"CLEAR IDSW trace mismatch: {count} != {combined['IDSW']}")
        return dict(combined=combined, by_scene=by_scene, by_camera=per_camera,
                    excluded_gt=self.masked, identity_switches=self.switches,
                    hota_alphas=self.kernels[-1].array_labels.tolist())


def trace_for_camera(gt, camera, gt_ids, pred_ids, events, frames, scene_events):
    last = {}
    scene_events[camera] = events

    def trace(t, g, p, switches):
        for gid, pid, switched in zip(g, p, switches):
            frame = frames[t]
            person, track = gt_ids[gid], pred_ids[pid]
            if switched:
                last_frame, previous = last[person]
                visible = sum(any(int(row[0]) == person for row in gt.get(f, ()))
                              for f in range(last_frame + 1, frame))
                events.append(dict(frame=frame, gt_id=person, previous_id=previous, track_id=track,
                                   gap=frame - last_frame - 1, visible_in_gap=visible))
            last[person] = frame, track

    return trace

