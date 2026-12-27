"""MvMHAT++ metrics with MATLAB MHA semantics and official STMA windows."""
from collections import Counter
import math

import numpy as np

from evaluation.mha import cross_frame
from evaluation.official_stma import get_pred_gt_match
from vendor.trackeval_core.metrics.clear import CLEAR
from vendor.trackeval_core.metrics.hota import HOTA
from vendor.trackeval_core.metrics.identity import Identity


PAPER_COLUMNS = ("IDP", "IDR", "IDF1", "MOTA", "HOTA", "AIDP", "AIDR", "AIDF1",
                 "MHAA", "A", "F", "S@5", "S@10", "S@30")


def iou(gt, pred):
    a, b = [np.asarray([row[1:5] for row in rows]).reshape(-1, 4) for rows in (gt, pred)]
    overlap = np.minimum(a[:, None, :2] + a[:, None, 2:], b[:, :2] + b[:, 2:])
    overlap -= np.maximum(a[:, None, :2], b[:, :2])
    intersection = np.maximum(overlap, 0).prod(axis=2)
    return intersection / np.maximum(a[:, 2:].prod(axis=1)[:, None] + b[:, 2:].prod(axis=1) - intersection, 1e-12)


def stma(frames, correspondences, length):
    scores = []
    for start in range(frames[0], frames[-1] + 1, length // 2):
        true, predicted, joint = Counter(), Counter(), Counter()
        for per_view in correspondences.values():
            for frame in range(start, min(start + length, frames[-1] + 1)):
                pairs = per_view[frame]
                if len(pairs):
                    for pid, gid in zip(*pairs):
                        if gid != -1:
                            true[gid] += 1
                        if pid != -1:
                            predicted[pid] += 1
                        if gid != -1 and pid != -1:
                            joint[pid, gid] += 1
        tp = sum(count * count for count in joint.values())
        p = tp / (sum(count * count for count in predicted.values()) + 1e-7)
        r = tp / (sum(count * count for count in true.values()) + 1e-7)
        scores.append(2 * p * r / (p + r + 1e-7))
    return float(np.mean(scores))


def mask_ambiguous_gt(frames, gt, predictions):
    """Mask a camera/frame if two annotation rows claim the same identity."""
    clean_gt = {camera: dict(rows) for camera, rows in gt.items()}
    clean_pred = {camera: dict(rows) for camera, rows in predictions.items()}
    masked = []
    for camera in gt:
        for frame in frames:
            counts = Counter(int(row[0]) for row in gt[camera].get(frame, ()))
            duplicate = sorted(identity for identity, count in counts.items() if count > 1)
            if duplicate:
                clean_gt[camera].pop(frame, None)
                clean_pred[camera].pop(frame, None)
                masked.append({"camera": camera, "frame": frame, "duplicate_gt_ids": duplicate})
    return clean_gt, clean_pred, masked


def mot_input(frames, gt, pred):
    g = [gt.get(frame, []) for frame in frames]
    p = [pred.get(frame, []) for frame in frames]
    indices = [{key: i for i, key in enumerate(sorted({int(row[0]) for rows in seq for row in rows}))}
               for seq in (g, p)]
    arrays = []
    for seq, index in zip((g, p), indices):
        rows = [np.array([index[int(row[0])] for row in current], dtype=int) for current in seq]
        if any(len(np.unique(row)) != len(row) for row in rows):
            raise ValueError("Duplicate identity in a camera/frame")
        arrays.append(rows)
    return dict(num_timesteps=len(frames), num_gt_ids=len(indices[0]), num_tracker_ids=len(indices[1]),
                num_gt_dets=sum(map(len, g)), num_tracker_dets=sum(map(len, p)),
                gt_ids=arrays[0], tracker_ids=arrays[1], similarity_scores=[iou(a, b) for a, b in zip(g, p)])


def mot_scores(combined):
    identity, clear, hota = combined
    return {**{k: float(identity[k]) for k in ("IDP", "IDR", "IDF1")},
            "MOTA": float(clear["MOTA"]), "HOTA": float(np.mean(hota["HOTA"])),
            "IDSW": int(clear["IDSW"]), "FP": int(clear["CLR_FP"]), "FN": int(clear["CLR_FN"])}


def cross_scores(cross):
    ap, ar, miss, fp, mismatch, boxes = cross
    return {"AIDP": float(ap), "AIDR": float(ar), "AIDF1": float(2 * ap * ar / (ap + ar)) if ap + ar else 0.,
            "MHAA": float(1 - (miss + fp + 2 * mismatch) / boxes) if boxes else None}


def overall(scores):
    return {**scores, "A": (scores["MOTA"] + scores["MHAA"]) / 2 if scores["MHAA"] is not None else None,
            "F": (scores["IDF1"] + scores["AIDF1"]) / 2}


def matlab_rows(frame, rows):
    return np.array([[frame, *row[:5]] for row in rows], dtype=float).reshape(-1, 6)


class Metrics:
    def __init__(self):
        self.kernels = (Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False}), HOTA())
        self.runs = [{} for _ in self.kernels]
        self.cross = {}
        self.scenes = {}

    def add(self, scene, frames, gt, pred):
        frames = list(frames)
        if not frames or frames != list(range(frames[0], frames[-1] + 1)):
            raise ValueError("Metrics require a nonempty, consecutive scene time range")
        local = [{} for _ in self.kernels]
        for camera in gt:
            data = mot_input(frames, gt[camera], pred[camera])
            for kernel, result, per_scene in zip(self.kernels, self.runs, local):
                result[scene, camera] = per_scene[camera] = kernel.eval_sequence(data)
        rows = np.asarray([cross_frame([(matlab_rows(frame, gt[c].get(frame, [])),
                                        matlab_rows(frame, pred[c].get(frame, []))) for c in gt]) for frame in frames])
        cross = np.r_[rows[:, :2].mean(axis=0), rows[:, 2:].sum(axis=0)]
        self.cross[scene] = cross
        aligned = get_pred_gt_match(pred, gt, frames=frames)
        stma_scores = {f"S@{length}": stma(frames, aligned, length) for length in (5, 10, 30)}
        scene_mot = mot_scores([kernel.combine_sequences(result) for kernel, result in zip(self.kernels, local)])
        self.scenes[scene] = overall({**scene_mot, **cross_scores(cross), **stma_scores})

    def finish(self):
        mot = mot_scores([kernel.combine_sequences(result) for kernel, result in zip(self.kernels, self.runs)])
        values = np.asarray(list(self.cross.values()))
        cross = cross_scores(np.r_[values[:, :2].mean(axis=0), values[:, 2:].sum(axis=0)])
        combined = {key: float(np.mean([scene[key] for scene in self.scenes.values()]))
                    for key in ("S@5", "S@10", "S@30")}
        return {**overall({**mot, **cross, **combined}), "by_scene": self.scenes}
