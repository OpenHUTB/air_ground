"""Read STAN's current/current blocks and join NMS rows to actual DeepSORT matches."""
from collections import deque
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from tracking.multicamera import MultiCameraTracker
from .ocsa_associator import axis_margin, pair


class FrameReader:
    def __init__(self, scene, model, device, native):
        self.tracker = MultiCameraTracker(scene.paths, model.stan, model.width, device)
        self.locals = self.tracker.updater.tracker.mvtrack_dict
        self.blocks = {}
        self.hook = model.stan.register_forward_hook(self.capture)
        if not native:
            self.tracker.updater.frame_callback = self.local_callback

    def capture(self, module, inputs, output):
        matrix = output[0]
        current = {}
        start = 0
        for camera, local in self.locals.items():
            start += len(local.last_frame_trackid)
            count = len(local.detections)
            current[camera] = slice(start, start + count)
            start += max(count, 1)
        if start != matrix.shape[0]:
            raise RuntimeError("Unexpected STAN block layout")
        matrix = (matrix + matrix.T) / 2
        self.blocks = {
            (a, b): matrix[current[a], current[b]].detach().cpu().numpy()
            for a, b in combinations(current, 2)
        }

    def local_callback(self, frame):
        for local in self.locals.values():
            local.predict()
            local.pre_update(False)
            local.possible_matches = []
            local.update()
            local.last_update()

    def read(self, frame, boxes, features):
        display = self.tracker.step(frame, boxes, features)
        groups = {}
        for view, local in self.locals.items():
            by_det = {idx: (view, int(track)) for track, idx in local.matches}
            if set(by_det) != set(range(len(local.detections))):
                raise RuntimeError("Unmapped post-NMS detection")
            groups[view] = [
                (by_det[i], det.tlwh, det.confidence) for i, det in enumerate(local.detections)
            ]
        return display, groups, self.blocks

    def matched_features(self, groups):
        return {
            row[0]: np.asarray(det.feature, dtype=np.float32)
            for view, rows in groups.items()
            for row, det in zip(rows, self.locals[view].detections)
        }


def margins(groups, blocks):
    result = {}
    for (u, v), s in blocks.items():
        if not s.size:
            continue
        m = (axis_margin(s) + axis_margin(s.T).T) / 2
        row_gap = axis_margin(s).max(axis=1)
        col_gap = axis_margin(s.T).max(axis=1)
        for i, ra in enumerate(groups[u]):
            for j, rb in enumerate(groups[v]):
                result[ra[0], rb[0]] = (
                    float(m[i, j]),
                    float(row_gap[i]) if s.shape[1] > 1 else None,
                    float(col_gap[j]) if s.shape[0] > 1 else None,
                )
    return result


class WindowAverage:
    """Average the last W physical frames with persistent, camera-exclusive components."""

    def __init__(self, config):
        self.window = deque(maxlen=config.average_window)
        self.threshold = config.midpoint
        self.bindings = {}
        self.frame = 0

    def step(self, groups, blocks, nodes):
        order = {view: i for i, view in enumerate(groups)}
        tracks = {view: [r[0] for r in group] for view, group in groups.items()}
        current = {
            pair(a, b): float(scores[i, j])
            for (u, v), scores in blocks.items()
            for i, a in enumerate(tracks[u])
            for j, b in enumerate(tracks[v])
        }
        self.frame += 1
        self.window.append(current)

        def smoothed(key):
            return sum(h[key] for h in self.window if key in h) / sum(key in h for h in self.window)

        for key, supported_at in list(self.bindings.items()):
            if current.get(key, 0) >= self.threshold and smoothed(key) >= self.threshold:
                self.bindings[key] = self.frame
            elif self.frame - supported_at >= self.window.maxlen:
                del self.bindings[key]

        groups_by_node = {}
        views_by_node = {}

        def merge(a, b):
            left = groups_by_node.get(a, {a})
            right = groups_by_node.get(b, {b})
            left_views = views_by_node.get(a, {a[0]})
            right_views = views_by_node.get(b, {b[0]})
            if left_views & right_views:
                return False
            merged = left | right
            views = left_views | right_views
            for node in merged:
                groups_by_node[node] = merged
                views_by_node[node] = views
            return True

        for a, b in self.bindings:
            merge(a, b)

        proposals = []
        for u, v in blocks:
            a = [node for node in tracks[u] if v not in views_by_node.get(node, ())]
            b = [node for node in tracks[v] if u not in views_by_node.get(node, ())]
            if not a or not b:
                continue
            scores = np.zeros((len(a), len(b)))
            for i, left in enumerate(a):
                for j, right in enumerate(b):
                    if views_by_node.get(left, {u}) & views_by_node.get(right, {v}):
                        continue
                    key = pair(left, right)
                    if current[key] >= self.threshold:
                        average = smoothed(key)
                        if average >= self.threshold:
                            scores[i, j] = average
            for i, j in zip(*linear_sum_assignment(-scores)):
                if scores[i, j] > 0:
                    proposals.append((scores[i, j], a[i], b[j]))

        for _, a, b in sorted(proposals, key=lambda row: -row[0]):
            if merge(a, b):
                self.bindings[pair(a, b)] = self.frame

        ids = {}
        for n in nodes:
            group = groups_by_node.get(n, {n})
            ids[n] = min(group, key=lambda t: order[t[0]])[1]
        return ids
