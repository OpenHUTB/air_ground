"""Use same-camera observations to check whether two local IDs can be stitched."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .diagnostics import overlaps


@dataclass
class TrackletEnds:
    first: list = field(default_factory=list)
    last: deque = field(default_factory=lambda: deque(maxlen=3))

    def add(self, sample):
        if len(self.first) < self.last.maxlen:
            self.first.append(sample)
        self.last.append(sample)


class TrackletContinuity:
    def __init__(self, config):
        self.c = config
        self.ends = {}

    def observe(self, frame, groups, features):
        for rows in groups.values():
            if not rows:
                continue
            boxes = [row[1] for row in rows]
            overlap = overlaps(boxes, boxes)
            np.fill_diagonal(overlap, 0)
            for (node, box, confidence), occlusion in zip(rows, overlap.max(axis=1)):
                feature = features.get(node)
                quality = (1.0 if confidence is None else confidence) * (1 - self.c.occ_penalty * occlusion)
                if feature is None or not quality >= self.c.w_high:
                    continue
                x, y, width, height = box
                if not np.isfinite(box).all() or width <= 0 or height < self.c.min_height:
                    continue
                feature = np.asarray(feature, dtype=np.float32)
                norm = np.linalg.norm(feature)
                if not np.isfinite(norm) or norm <= 0:
                    continue
                center = np.array([x + width / 2, y + height / 2])
                if node not in self.ends:
                    self.ends[node] = TrackletEnds()
                self.ends[node].add((frame, center, height, feature / norm))

    def check(self, left, right, last_observed):
        def recent_by_view(nodes):
            recent = {}
            for node in sorted(nodes):
                view = node[0]
                if view not in recent or last_observed[node] > last_observed[recent[view]]:
                    recent[view] = node
            return recent

        a, b = recent_by_view(left), recent_by_view(right)
        supported = False
        for view in a.keys() & b.keys():
            first, second = self.ends.get(a[view]), self.ends.get(b[view])
            if first is None or second is None:
                continue
            if first.first[0][0] > second.first[0][0]:
                first, second = second, first
            tail, head = first.last, second.first
            gap = head[0][0] - tail[-1][0]
            if min(len(tail), len(head)) < 2 or not 0 < gap <= self.c.fragment_gap:
                continue
            similarity = np.median([x[3] @ y[3] for x in tail for y in head])
            velocity = (tail[-1][1] - tail[0][1]) / (tail[-1][0] - tail[0][0])
            projected = tail[-1][1] + velocity * min(gap, 3)
            displacement = min(
                np.linalg.norm(tail[-1][1] - head[0][1]), np.linalg.norm(projected - head[0][1])
            ) / max(tail[-1][2], head[0][2])
            close = displacement <= 0.75 + 0.12 * gap
            if not close and similarity < self.c.continuity_reject:
                return "contradicted"
            supported |= close and similarity >= self.c.continuity_support
        return "supported" if supported else "unknown"
