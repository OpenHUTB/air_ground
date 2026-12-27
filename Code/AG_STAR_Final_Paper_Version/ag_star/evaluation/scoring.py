"""Run original STAN/DeepSORT and collect full tracking and candidate diagnostics."""
from collections import Counter
from itertools import combinations
import time

import cv2
import numpy as np
import torch

from ag_star.data import pack, subsets
from ag_star.models.heads import encode, globals_of
from ag_star.models.regions import support
from ag_star.runtime import json_save, tracker_api
from cseac_metrics import PairedCandidateMetrics


def diagnostic_labels(sequence, frame, groups):
    result = {}
    for camera, boxes, _ in groups:
        rows = sequence.gt[camera].get(frame, ())
        by_box = {tuple(row[1:5]): int(row[0]) for row in rows}
        if len(by_box) == len(rows) == len(set(by_box.values())):
            result[camera] = (camera, boxes, None, [by_box[tuple(box)] for box in boxes])
    return result


def region_picture(crop, children, nodes):
    grid = np.empty(196, dtype=np.int32)
    for i, node in enumerate(nodes):
        grid[support(children, node)] = i
    colors = np.array(((225, 118, 70), (72, 213, 163), (150, 104, 226), (72, 158, 226),
                       (196, 205, 65), (230, 95, 165), (224, 175, 88), (116, 214, 80),
                       (153, 121, 90), (97, 223, 228), (196, 146, 224), (86, 141, 108)), dtype=np.uint8)
    overlay = colors[grid.reshape(14, 14)].repeat(16, 0).repeat(16, 1)
    original = np.ascontiguousarray(crop[::-1].transpose(1, 2, 0))
    if original.shape[:2] != (224, 224):
        original = cv2.resize(original, (224, 224))
    mixed = cv2.addWeighted(original, .62, overlay, .38, 0)
    cv2.rectangle(mixed, (64, 64), (159, 159), (245, 245, 245), 1)
    for x0 in (16, 96):
        for y0 in (16, 96):
            cv2.rectangle(mixed, (x0, y0), (x0 + 111, y0 + 111), (180, 180, 180), 1)
    return mixed


def matrix_picture(sim):
    values = np.clip((sim + 1) * 127.5, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(cv2.resize(values, (224, 224), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS)


class ScoreHook:
    def __init__(self, tracker, stan, head, diagnostic, case_dir):
        self.tracker, self.stan, self.head = tracker, stan, head
        self.diagnostic, self.case_dir = diagnostic, case_dir
        self.by_pair = {}
        self.saved = set()

    def __call__(self, matrix):
        updater = self.tracker.updater
        raw = self.stan(matrix)
        result = raw.clone()
        blocks, orders, offset = {}, {}, 0
        for camera in updater.view_ls:
            local = updater.tracker.mvtrack_dict[camera]
            offset += len(local.last_frame_trackid)
            orders[camera] = [int(det.id) for det in local.detections]
            size = max(1, len(orders[camera]))
            blocks[camera] = slice(offset, offset + size)
            offset += size
        if offset != raw.shape[-1]:
            raise RuntimeError("Current and history blocks do not cover the tracker matrix")
        for left, right in combinations(updater.view_ls, 2):
            i, j = orders[left], orders[right]
            if not i or not j:
                continue
            a, b = blocks[left], blocks[right]
            base = (raw[0, a, b] + raw[0, b, a].T) / 2
            prepared = ()
            if self.head is not None:
                prepared = (self.prepared[left].subset(i), self.prepared[right].subset(j))
                scores = self.head(base, *prepared)[0]
            else:
                scores = base
            result[0, a, b], result[0, b, a] = scores, scores.T
            if left in self.labels and right in self.labels:
                labels = [self.labels[left], self.labels[right]]
                updated, original = ([i, j], scores.cpu().numpy(), None), base.cpu().numpy()
                self.diagnostic.update(updated, original, labels)
                key = f"{self.scene}/{left}-{right}"
                if key not in self.by_pair:
                    self.by_pair[key] = PairedCandidateMetrics(tracker_api.config.inference_global_threshold)
                self.by_pair[key].update(updated, original, labels)
                if self.case_dir is not None and self.head is not None and self.head.adaptive:
                    self.save_cases(left, right, i, j, base, scores, labels, prepared)
        return result

    def save_cases(self, left, right, i, j, base, scores, labels, prepared):
        truth = np.asarray(labels[0][3])[i, None] == np.asarray(labels[1][3])[None, j]
        scores, base = scores.cpu().numpy(), base.cpu().numpy()
        threshold = tracker_api.config.inference_global_threshold
        candidates = {
            "correct": truth & (scores >= threshold),
            "wrong_promoted": ~truth & (base < threshold) & (scores >= threshold),
            "correct_recovered": truth & (base < threshold) & (scores >= threshold),
            "true_lost": truth & (base >= threshold) & (scores < threshold),
            "wrong_survives": ~truth & (scores >= threshold),
        }
        for name, mask in candidates.items():
            if name in self.saved or not mask.any():
                continue
            p, q = map(int, np.argwhere(mask)[0])
            left_regions, right_regions = prepared
            m, n = len(left_regions.cuts[p]), len(right_regions.cuts[q])
            similarity = (left_regions.regions[p, :m] @ right_regions.regions[q, :n].T).cpu().numpy()
            panels = [region_picture(self.pixels[c][idx], self.inputs[c][1][0][idx], side.cuts[row])
                      for c, idx, side, row in ((left, i[p], left_regions, p), (right, j[q], right_regions, q))]
            canvas = np.hstack((*panels, matrix_picture(similarity)))
            self.case_dir.mkdir(parents=True, exist_ok=True)
            encoded, png = cv2.imencode(".png", canvas)
            if not encoded:
                raise RuntimeError("Could not encode region visualization")
            png.tofile(self.case_dir / f"{name}.png")
            json_save(self.case_dir / f"{name}.json",
                      dict(scene=self.scene, frame=self.frame, cameras=[left, right], indices=[i[p], j[q]],
                           original=float(base[p, q]), corrected=float(scores[p, q]),
                           truth=bool(truth[p, q]), selected_regions=[left_regions.cuts[p], right_regions.cuts[q]],
                           similarity=similarity.tolist()))
            self.saved.add(name)


def add_regions(counts, crop, prepared):
    if not crop[1]:
        counts.update(map(len, prepared.cuts))
        return 0, 0
    crossed, total = 0, 0
    # Vectorized support test. Count selected regions crossing the old central square.
    for children, nodes in zip(crop[1][0].numpy(), prepared.cuts):
        for node in nodes:
            patch = np.asarray(support(children, node))
            r, c = np.divmod(patch, 14)
            center = (r >= 4) & (r < 10) & (c >= 4) & (c < 10)
            crossed += int(center.any() and not center.all())
        total += len(nodes)
        counts[len(nodes)] += 1
    return crossed, total


def frame_features(model, groups, norms, device, *, trees):
    if not groups:
        return {}, np.empty((0, model.width), dtype=np.float32)
    rgb, xywh, sizes = pack(groups, device)
    fixed, regions = encode(model, rgb, xywh[:, 3], norms, trees=trees)
    cls = globals_of(fixed).numpy()
    return dict(zip((camera for camera, *_ in groups), subsets((fixed, regions), sizes))), cls


@torch.inference_mode()
def evaluate(model, sequences, heads, norms, device, output, *, stan=None, cases=False, fixed_counts=None):
    fixed_counts = fixed_counts or {}
    metrics = {name: tracker_api.FullMetrics() for name in heads}
    candidate = {name: PairedCandidateMetrics(tracker_api.config.inference_global_threshold) for name in heads}
    distributions = {name: Counter() for name in heads}
    central_crossed, region_total = Counter(), Counter()
    prep_seconds = Counter()
    pair_metrics = {name: {} for name in heads}
    total_crops = count = 0
    stan = model.stan if stan is None else stan.eval()
    adaptive = any(head is not None and head.adaptive for head in heads.values())
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for data in sequences:
        trackers = {name: tracker_api.MultiCameraTracker(data.paths, stan, model.width, device) for name in heads}
        callbacks = {}
        for name, tracker in trackers.items():
            hook = ScoreHook(tracker, stan, heads[name], candidate[name], output / name / "cases" if cases else None)
            tracker.updater.model = callbacks[name] = hook
        predictions = {name: {camera: [] for camera in data.paths} for name in heads}
        for index in range(len(data)):
            frame, raw_groups = data[index]
            groups = [item for item in raw_groups if len(item[1])]
            boxes = {camera: b for camera, b, _ in groups}
            pixels = {camera: rgb for camera, _, rgb in groups}
            labels = diagnostic_labels(data, frame, groups)
            inputs, cls = frame_features(model, groups, norms, device, trees=adaptive)
            total_crops += len(cls)
            for name, tracker in trackers.items():
                callback, head = callbacks[name], heads[name]
                started = time.perf_counter()
                prepared = ({c: head.prepare(z, fixed_count=fixed_counts.get(name)) for c, z in inputs.items()}
                            if head is not None else {})
                prep_seconds[name] += time.perf_counter() - started
                for c, z in prepared.items():
                    crossed, total = add_regions(distributions[name], inputs[c] if head.adaptive else (None, ()), z)
                    central_crossed[name] += crossed
                    region_total[name] += total
                callback.prepared, callback.labels = prepared, labels
                callback.scene, callback.frame = data.scene, frame
                callback.inputs, callback.pixels = inputs, pixels
                for camera, rows in tracker.step(frame, boxes, cls).items():
                    predictions[name][camera].extend(rows)
            count += 1
            if count % 100 == 0:
                print(f"Evaluation {output.name}: {count} frames, {data.scene}", flush=True)
        for name, rows_by_camera in predictions.items():
            pair_metrics[name].update({k: v.result() for k, v in callbacks[name].by_pair.items()})
            directory = output / name / "predictions"
            directory.mkdir(parents=True, exist_ok=True)
            for camera, rows in rows_by_camera.items():
                with (directory / f"{data.scene}_{camera}.txt").open("w", encoding="utf-8") as stream:
                    for f, identity, x, y, w, h in rows:
                        stream.write(f"{f},{identity},{x:.4f},{y:.4f},{w:.4f},{h:.4f},-1,-1,-1,-1\n")
            metrics[name].add_predictions(data, directory)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return {name: dict(**metric.finish(), frames=count, candidate=candidate[name].result(),
                      candidate_by_scene_camera_pair=pair_metrics[name],
                      region_counts=dict(distributions[name]), crossing_center=central_crossed[name],
                      selected_adaptive_regions=region_total[name],
                      trainable_parameters=sum(p.numel() for p in heads[name].parameters()) if heads[name] else 0,
                      region_preparation_ms_per_crop=1000 * prep_seconds[name] / max(1, total_crops),
                      shared_pipeline_fps=count / elapsed, shared_peak_gpu_mib=peak)
            for name, metric in metrics.items()}

