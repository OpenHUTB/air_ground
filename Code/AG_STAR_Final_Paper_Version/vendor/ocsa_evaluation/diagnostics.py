"""Offline analysis only. No ground-truth identity is passed to the tracker."""
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment


def overlaps(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    extent = np.minimum(a[:, None, :2] + a[:, None, 2:], b[:, :2] + b[:, 2:])
    extent -= np.maximum(a[:, None, :2], b[:, :2])
    inter = np.maximum(0, extent).prod(axis=2)
    return inter / np.maximum(1e-12, a[:, None, 2:].prod(axis=2) + b[:, 2:].prod(axis=1) - inter)


class Diagnostics:
    def __init__(self, config):
        self.cfg = config
        self.count = Counter()
        self.previous = set()
        self.first = {}
        self.confirmed = set()
        self.last = {}
        self.pre_occlusion = {}
        self.events = []

    def frame(self, t, truth, rows, observations, scores, actions=()):
        # Match each view independently. Exclude ambiguous GT camera/frames as in FullMetrics.
        mapped = {}
        for view, gt in truth.items():
            if len({g[0] for g in gt}) != len(gt):
                continue
            pred = rows[view]  # (global ID, bbox, observation node or None)
            matrix = overlaps([g[1:5] for g in gt], [p[1] for p in pred])
            occupied = overlaps([g[1:5] for g in gt], [g[1:5] for g in gt])
            np.fill_diagonal(occupied, 0)
            matches = {}
            for i, j in zip(
                *linear_sum_assignment(-(matrix + (matrix >= 0.5) * (1 + min(matrix.shape))))
            ):
                if matrix[i, j] >= 0.5:
                    matches[i] = pred[j]
            mapped[view] = {}
            for i, g in enumerate(gt):
                person = int(g[0])
                occ = bool(occupied[i].max() >= self.cfg.occ_report)
                pid, _, node = matches.get(i, (None, None, None))
                mapped[view][person] = (pid, node, occ)
                key = view, person
                if key in self.last:
                    prev_t, prev_pid, prev_occ = self.last[key]
                    if occ and not prev_occ and t == prev_t + 1:
                        self.pre_occlusion[key] = prev_pid
                    reference = None
                    if 1 < t - prev_t <= self.cfg.short_gap + 1:
                        reference = prev_pid
                    if prev_occ and not occ and t == prev_t + 1:
                        reference = self.pre_occlusion.get(key)
                    if reference is not None:
                        self.count["returns"] += 1
                        self.count["retained"] += int(reference == pid)
                    if not occ or t != prev_t + 1:
                        self.pre_occlusion.pop(key, None)
                self.last[key] = t, pid, occ
        now = set()
        for u, v in combinations(mapped, 2):
            for a, (pa, na, oa) in mapped[u].items():
                for b, (pb, nb, ob) in mapped[v].items():
                    key = (u, v, a, b)
                    same = pa is not None and pa == pb
                    if a == b:
                        self.first.setdefault(key, t)
                        self.count["covisible_frames"] += 1
                        self.count["correct_assoc_frames"] += int(same)
                        if same and key not in self.confirmed:
                            self.confirmed.add(key)
                            self.count["delay_sum"] += t - self.first[key]
                            self.count["confirmed"] += 1
                    kind = "false_merge" if same and a != b else "split" if a == b and not same else None
                    if not kind:
                        continue
                    error = (kind, key)
                    now.add(error)
                    self.count[f"{kind}_frames"] += 1
                    if error in self.previous:
                        continue
                    self.count[kind] += 1
                    uk = (na, nb)
                    margin, row_gap, col_gap = scores.get(uk, scores.get(uk[::-1], (None, None, None)))
                    self.events.append(
                        dict(
                            frame=t,
                            kind=kind,
                            views=[u, v],
                            gt=[a, b],
                            occluded=oa or ob,
                            missing=na not in observations or nb not in observations,
                            margin=margin,
                            row_top1_top2=row_gap,
                            col_top1_top2=col_gap,
                        )
                    )
        self.previous = now
        if actions:
            self.annotate_actions(actions, {
                node: person
                for people in mapped.values()
                for person, (_, node, _) in people.items()
                if node is not None
            })

    def annotate_actions(self, actions, identities):
        def same_identity(edge):
            a, b = edge
            if a not in identities or b not in identities:
                return None
            return identities[a] == identities[b]

        for action in actions:
            kind = action["kind"]
            if kind in ("correction_proposal", "joint_correction"):
                def relation_outcomes(edges):
                    outcomes = Counter()
                    for edge in edges:
                        same = same_identity(edge)
                        outcomes["unknown" if same is None else "right" if same else "wrong"] += 1
                    return dict(outcomes)

                for change in ("removed", "added"):
                    action[f"gt_{change}_edges"] = relation_outcomes(action[f"{change}_edges"])
                    if f"{change}_relations" in action:
                        outcomes = relation_outcomes(action[f"{change}_relations"])
                        action[f"gt_{change}_relations"] = outcomes
                        if kind == "joint_correction":
                            for outcome, count in outcomes.items():
                                self.count[f"joint_correction_gt_{outcome}_{change}"] += count
                continue
            if kind in ("reassociation", "recovery"):
                correct = same_identity(action["pair"])
                outcome = "unknown" if correct is None else "correct_pair" if correct else "wrong_pair"
                if kind == "recovery":
                    self.count["recovery_delay_frames"] += action["recovery_delay"]
            elif kind == "override":
                old = same_identity(action["pair"])
                new = same_identity(action["replacement"])
                outcome = {
                    (False, True): "fixed",
                    (True, False): "broke_correct",
                    (False, False): "wrong_to_wrong",
                    (True, True): "correct_to_correct",
                }.get((old, new), "unknown")
            else:
                continue
            action["gt_pair_outcome"] = outcome
            self.count[f"{kind}_gt_{outcome}"] += 1
