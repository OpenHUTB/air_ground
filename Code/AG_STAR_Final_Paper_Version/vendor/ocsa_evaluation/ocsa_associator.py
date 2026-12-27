"""Online association. Nodes are (camera name, persistent local track ID)."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product

import cv2
import numpy as np
from scipy.special import expit, softmax

from .continuity import TrackletContinuity
from .correction import ReleasedIdentity, layout_errors
from .diagnostics import overlaps
from .joint_correction import DirectEvidence, Edit, audit_edit, correct


@dataclass(frozen=True)
class OCSAConfig:
    # STAN-FC sigmoid score scale; all evidence thresholds are ledger units.
    temperature: float = 0.15
    midpoint: float = 0.5
    p_mid: float = 0.35
    alpha_s: float = 1.0
    alpha_m: float = 0.6
    alpha_p: float = 0.35
    gamma: float = 4.0
    beta: float = 0.1  # competition cost = magnitude of negative bidirectional margin
    e_max: float = 8.0
    decay: float = 0.93
    expire: float = 0.85
    expiry_floor: float = 0.01
    reliable: float = 2.0
    freeze_conf: int = 30
    freeze_pend: int = 8
    w_freeze: float = 0.50
    w_high: float = 0.55
    occ_penalty: float = 0.65
    min_height: float = 24.0  # pixel height scale for unscored detections
    unknown: float = 0.8
    anchor_count: int = 6
    anchor_e: float = 2.0
    anchor_area: float = 0.025
    inlier_ratio: float = 0.7
    reproj_px: float = 5.0
    border_width: float = 0.06  # fraction of image width/height
    raw_smoothing: float = 0.25
    raw_confirm: float = 0.55
    raw_reassoc: float = 0.65
    confirm: float = 1.2
    gap: float = 0.35
    obs: float = 2.0
    reassoc: float = 1.1
    reassoc_obs: float = 3.0
    fragment_gap: int = 15
    mature: int = 6
    active_window: int = 80
    unlink: float = -0.75
    k_unlink: int = 3
    rebind_delay: int = 4
    override_min: float = 1.6
    preferred_view: str = "top"
    override: float = 1.25
    decline_frames: int = 3
    override_old_raw_threshold: float = 0.55
    override_old_raw_frames: int = 3
    override_confirmation_frames: int = 3
    average_window: int = 5
    short_gap: int = 30
    occ_report: float = 0.3
    continuity_support: float = 0.85
    continuity_reject: float = 0.65
    review_raw_gap: float = 0.15
    recovery_window: int = 30
    recovery_confirmation_frames: int = 2
    direct_window: int = 8
    direct_min_observations: int = 3
    direct_old_max: float = 0.48
    direct_new_min: float = 0.60
    joint_min_gain: float = 0.05
    joint_id_change_cost: float = 0.12
    joint_layout_bonus: float = 0.04


@dataclass
class Pair:
    born: int
    last_seen: int
    E: float = 0.0
    t_obs: float = 0.0
    t_phy_age: int = 0
    freeze_frames: int = 0
    state: str = "UNMATCHED"
    cannot_link: bool = False
    neg_streak: int = 0
    decline: int = 0
    raw_negative_streak: int = 0
    raw_history: float | None = None
    rebind_at: int = 0
    support: float = 0.0  # positive weighted evidence accumulated while jointly observed
    last_reliable: int | None = None


def pair(a, b):
    return tuple(sorted((a, b)))


def axis_margin(s):
    if s.shape[1] == 1:
        return np.zeros_like(s)
    best = s.argmax(1)
    second = np.partition(s, -2, axis=1)[:, -2]
    out = s - s.max(1)[:, None]
    out[np.arange(len(s)), best] = s[np.arange(len(s)), best] - second
    return out


def competition(s, c):
    margin = (axis_margin(s) + axis_margin(s.T).T) / 2
    p = np.sqrt(softmax(s / c.temperature, axis=0) * softmax(s / c.temperature, axis=1))
    bonus = p - c.p_mid if s.size > 1 else np.zeros_like(s)
    bonus = np.where(s >= c.midpoint, bonus, np.minimum(0, bonus))
    return (
        c.alpha_s * (s - c.midpoint) + c.alpha_m * np.tanh(c.gamma * margin) + c.alpha_p * bonus,
        margin,
    )


def foot(box):
    x, y, w, h = box
    return (x + w / 2, y + h)


def _visibility(src, dst, anchors, dimensions, c):
    shape = len(src), len(dst)
    fallback = np.full(shape, c.unknown)
    if len(anchors) < max(4, c.anchor_count):
        return fallback, "insufficient_anchors"
    points = [
        np.float32([foot(group[i]) for i in indices])
        for group, indices in zip((src, dst), zip(*anchors))
    ]
    for pts, (w, h) in zip(points, dimensions):
        if cv2.contourArea(cv2.convexHull(pts)) / (w * h) < c.anchor_area:
            return fallback, "spatial_coverage"
    try:
        H, mask = cv2.findHomography(*points, cv2.RANSAC, c.reproj_px)
        if H is None or mask is None or mask.mean() < c.inlier_ratio:
            return fallback, "inlier_gate"

        def project(pts, mat):
            xyz = np.column_stack((pts, np.ones(len(pts)))) @ mat.T
            if np.any(abs(xyz[:, 2]) < 1e-9):
                raise ValueError("point at infinity")
            return xyz[:, :2] / xyz[:, 2, None]

        err = np.linalg.norm(project(points[0], H) - points[1], axis=1)[mask.ravel().astype(bool)]
        median = np.median(err)
        if not np.isfinite(median) or median > c.reproj_px:
            return fallback, "reprojection_gate"
        r = mask.mean() * np.exp(-median / c.reproj_px)

        def inside(boxes, mat, dim):
            xy = project([foot(b) for b in boxes], mat) / dim
            return expit(np.minimum(xy, 1 - xy).min(1) / c.border_width)

        vis = np.sqrt(
            inside(src, H, dimensions[1])[:, None] * inside(dst, np.linalg.inv(H), dimensions[0])
        )
        if np.isfinite(vis).all():
            return r * vis + (1 - r) * fallback, "pass"
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        pass
    return fallback, "projection_failed"


def visibility(src, dst, anchors, dimensions, c):
    return _visibility(src, dst, anchors, dimensions, c)[0]


class OCSAAssociator:
    def __init__(
        self, level=7, config=None, *, geometry="dynamic", corrections=None,
        override_policy="immediate", tracklet_review=False, identity_recovery=False,
        correction_policy="legacy",
    ):
        if level not in range(2, 8):
            raise ValueError("ledger levels must be between 2 and 7")
        self.level = level
        self.c = config or OCSAConfig()
        self.geometry = geometry
        self.corrections = (
            frozenset(("unlink", "hard_conflict", "override") if level == 7 else ())
            if corrections is None
            else frozenset(corrections)
        )
        if override_policy not in ("immediate", "old-evidence", "delayed", "review", "window"):
            raise ValueError(f"Unknown override policy: {override_policy}")
        if override_policy != "immediate" and "override" not in self.corrections:
            raise ValueError("An override policy requires the override correction")
        if override_policy != "immediate" and (
            self.c.override_old_raw_frames < 1 or not 0 <= self.c.override_old_raw_threshold <= 1
        ):
            raise ValueError(
                "Override old evidence requires a valid raw score and a positive frame count"
            )
        if override_policy in ("delayed", "review", "window") and self.c.override_confirmation_frames < 1:
            raise ValueError("Delayed override requires a positive confirmation frame count")
        if (tracklet_review or identity_recovery) and not 0 <= self.c.continuity_reject < self.c.continuity_support <= 1:
            raise ValueError("Invalid tracklet continuity thresholds")
        if override_policy in ("review", "window") and not 0 <= self.c.review_raw_gap <= 1:
            raise ValueError("Invalid override review raw score gap")
        if identity_recovery and (
            "unlink" not in self.corrections
            or self.c.recovery_confirmation_frames < 2
            or self.c.recovery_window < self.c.rebind_delay + self.c.recovery_confirmation_frames - 1
        ):
            raise ValueError("Identity recovery requires unlink and enough time for fresh confirmations")
        if correction_policy not in ("legacy", "direct", "joint"):
            raise ValueError(f"Unknown correction policy: {correction_policy}")
        if correction_policy != "legacy" and (
            not self.corrections.intersection(("unlink", "override"))
            or override_policy != "immediate" or identity_recovery
            or not 1 <= self.c.direct_min_observations <= self.c.direct_window
            or not 0 <= self.c.direct_old_max < self.c.midpoint < self.c.direct_new_min <= 1
        ):
            raise ValueError("Direct correction requires ordered thresholds, a valid window and a correction action")
        if correction_policy == "joint" and (
            self.c.active_window <= 0 or not np.isfinite(
                [self.c.joint_min_gain, self.c.joint_id_change_cost, self.c.joint_layout_bonus]
            ).all() or min(self.c.joint_min_gain, self.c.joint_id_change_cost, self.c.joint_layout_bonus) < 0
        ):
            raise ValueError("Joint correction requires finite nonnegative gains and costs")
        self.override_policy = override_policy
        self.correction_policy = correction_policy
        self.direct_evidence = None if correction_policy == "legacy" else DirectEvidence(self.c)
        self.correction_audit = []
        self.tracklet_review = tracklet_review
        self.tracklet_history = TrackletContinuity(self.c) if tracklet_review or identity_recovery else None
        self.released_identities = {} if identity_recovery else None
        self.recovery_votes = {}
        self.pending_overrides = {}  # old pair -> (challenger pair, consecutive qualifying frames)
        self.telemetry = Counter()
        self.current_nodes = set()
        self.last_observed = {}
        self.observed_streak = {}
        self.ledger = {}
        self.graph = defaultdict(set)  # confirmed edges form a forest
        self.gid = {}
        self.history = defaultdict(int)  # exact per-node co-presence bitset
        self.isolated = {}  # Basic association quarantines a conflicting component without changing its bindings
        self.coast_id = {}
        self.next_id = 1
        self.frame = None
        self.events = []

    def component(self, root):
        seen, todo = {root}, [root]
        while todo:
            for node in self.graph[todo.pop()] - seen:
                seen.add(node)
                todo.append(node)
        return seen

    def fresh_id(self):
        gid = self.next_id
        self.next_id += 1
        return gid

    def compatible(self, left, right):
        if self.isolated.keys() & (left | right):
            return False
        for a, b in product(left, right):
            if a[0] == b[0] and (self.level < 6 or self.history[a] & self.history[b]):
                return False
            p = self.ledger.get(pair(a, b))
            if p and p.cannot_link:
                return False
        return True

    def fragments_are_recent(self, left, right):
        def latest_by_view(nodes):
            seen = {}
            for n in nodes:
                view = n[0]
                seen[view] = max(seen.get(view, 0), self.last_observed[n])
            return seen

        a, b = latest_by_view(left), latest_by_view(right)
        return all(self.frame - min(a[v], b[v]) <= self.c.fragment_gap for v in a.keys() & b.keys())

    def replacement_evidence(self, anchor, previous, other, retained, samples):
        """Evaluate direct negative evidence or corroboration in a third camera."""
        c = self.c
        old_key, new_key = pair(anchor, previous), pair(anchor, other)
        old_sample = samples.get(old_key)
        score, _, _, _, weight, _ = samples[new_key]
        if (
            old_sample is None or min(weight, old_sample[4]) < c.w_high
            or min(score, self.ledger[new_key].raw_history) < c.raw_reassoc
        ):
            return None
        old = self.ledger[old_key]
        if (
            old.raw_negative_streak >= c.override_old_raw_frames
            and score - old_sample[0] >= c.review_raw_gap
            and self.ledger[new_key].E - old.E >= c.override
        ):
            return "weak_incumbent"
        if self.third_view_support(anchor, previous, other, retained, samples):
            return "third_view"
        return None

    def third_view_support(self, anchor, previous, other, retained, samples):
        c = self.c
        for witness in sorted(retained):
            if witness[0] in (anchor[0], previous[0]):
                continue
            reference = samples.get(pair(anchor, witness))
            weak = samples.get(pair(witness, previous))
            strong = samples.get(pair(witness, other))
            if (
                reference is not None and weak is not None and strong is not None
                and min(reference[4], weak[4], strong[4]) >= c.w_high
                and reference[0] >= c.raw_reassoc
                and weak[0] < c.override_old_raw_threshold
                and strong[0] >= c.raw_reassoc
                and strong[0] - weak[0] >= c.review_raw_gap
            ):
                return True
        return False

    def window_decision(self, anchor, previous, other, retained, samples, points):
        """Compare the old, new and unmatched hypotheses using independent anchors."""
        c = self.c
        if self.third_view_support(anchor, previous, other, retained, samples):
            return "third_view"
        excluded = self.component(anchor) | self.component(other) | self.isolated.keys()
        source, target = [], []
        for (a, b), (score, _, _, _, weight, _) in samples.items():
            if a[0] == other[0]:
                a, b = b, a
            if a[0] != anchor[0] or b[0] != other[0] or a in excluded or b in excluded:
                continue
            if b in self.graph[a] and self.ledger[pair(a, b)].E >= c.reliable and (
                score >= c.raw_reassoc and weight >= c.w_high
            ):
                source.append(points[a])
                target.append(points[b])
        check = layout_errors(source, target, points[anchor], (points[previous], points[other]))
        if check is None:
            return "unknown"
        (old_error, new_error), tolerance = check
        if old_error <= tolerance:
            return "keep"
        if old_error > 2 * tolerance and new_error <= tolerance:
            return "layout"
        old = self.ledger[pair(anchor, previous)]
        if min(old_error, new_error) > 2 * tolerance and old.raw_negative_streak >= c.override_old_raw_frames:
            return "unmatched"
        return "unknown"

    def restore_identity(self, key, weight, rivals):
        c = self.c
        p = self.ledger[key]
        if weight < c.w_high or p.E < c.reassoc or p.raw_history < c.raw_reassoc or (
            rivals and p.E - max(rivals) < c.gap
        ):
            return False
        for keep, other in (key, key[::-1]):
            slot = keep, other[0]
            saved = self.released_identities.get(slot)
            if (
                saved is None or self.frame < saved.frame + c.rebind_delay
                or self.gid[keep] != saved.retained_id
                or self.gid[saved.detached] != saved.detached_id
            ):
                continue
            if saved.detached != other and (
                p.born < saved.frame or saved.detached in self.current_nodes
                or self.history[saved.detached] & self.history[other]
                or self.tracklet_history.check({saved.detached}, {other}, self.last_observed) != "supported"
            ):
                continue
            last, count = self.recovery_votes.get((slot, key), (None, 0))
            count = count + 1 if last == self.frame - 1 else 1
            self.recovery_votes[slot, key] = self.frame, count
            if count < c.recovery_confirmation_frames:
                self.telemetry["recovery_deferred"] += 1
                return True
            self.bind(key, "recovery", keep=keep)
            self.events[-1].update(
                retained_id=saved.retained_id,
                released_frame=saved.frame,
                previous_node=saved.detached,
                recovery_delay=self.frame - saved.frame,
            )
            del self.released_identities[slot]
            return True
        return False

    def cut(self, key, kind, keep):
        a, b = key
        self.graph[a].remove(b)
        self.graph[b].remove(a)
        detached = b if keep == a else a
        new_id = self.fresh_id()
        for node in self.component(detached):
            self.gid[node] = new_id
        p = self.ledger[key]
        if self.released_identities is not None and kind == "unlink":
            if p.last_reliable is not None and self.frame - p.last_reliable <= self.c.recovery_window:
                self.released_identities[keep, detached[0]] = ReleasedIdentity(
                    detached, self.gid[keep], new_id, self.frame
                )
                self.telemetry["recovery_remembered"] += 1
        p.state = "PENDING"
        p.last_reliable = None
        p.neg_streak = p.decline = p.raw_negative_streak = 0
        if kind == "hard_conflict":
            p.cannot_link = True
            p.state, p.E = "BLOCKED", -self.c.e_max
        self.events.append(
            dict(
                frame=self.frame,
                kind=kind,
                pair=key,
                kept_node=keep,
                kept_id=self.gid[keep],
                detached_id=new_id,
                E=p.E,
                t_obs=p.t_obs,
            )
        )
        if kind in ("unlink", "override"):
            self.reset_for_rebind(p)
            if self.direct_evidence is not None:
                self.direct_evidence.forget(key)

    def reset_for_rebind(self, p):
        p.E = p.t_obs = p.support = 0.0
        p.raw_history = None
        p.born = self.frame
        p.rebind_at = self.frame + self.c.rebind_delay

    def direct_allows(self, edit):
        reason = self.direct_evidence.supports(edit.removed, edit.added)
        audit_edit(self, edit, reason or "committed_direct")
        return reason is None

    def continuity(self, nodes):
        return max(
            (
                n in self.current_nodes,
                self.observed_streak[n],
                n[0] == self.c.preferred_view,
                self.last_observed[n],
            )
            for n in nodes
        )

    def preserve_side(self, key):
        a, b = key
        # The graph is a forest. Evaluate continuity on each side of the cut.
        left = self.side(a, b)
        right = self.side(b, a)
        return max((a, b), key=lambda n: self.continuity(left if n == a else right))

    def side(self, root, excluded):
        seen = {root, excluded}
        pending = [root]
        while pending:
            for node in self.graph[pending.pop()] - seen:
                seen.add(node)
                pending.append(node)
        seen.remove(excluded)
        return seen

    def bind(self, key, kind, *, keep=None):
        a, b = key
        if keep is None:
            keep = max(key, key=lambda n: (self.continuity(self.component(n)), -self.gid[n]))
        for n in self.component(b if keep == a else a):
            self.gid[n] = self.gid[keep]
        self.graph[a].add(b)
        self.graph[b].add(a)
        ledger = self.ledger[key]
        ledger.state = "CONFIRMED"
        ledger.neg_streak = ledger.decline = ledger.raw_negative_streak = 0
        if kind:
            self.events.append(dict(frame=self.frame, kind=kind, pair=key))

    def hard_guard(self, nodes):
        # Keep the stronger historical links along the unique conflicting path.
        by_view = defaultdict(list)
        for n in sorted(nodes):
            by_view[n[0]].append(n)
        for group in by_view.values():
            for a, b in combinations(group, 2):
                if self.isolated.get(a, self.gid[a]) != self.isolated.get(b, self.gid[b]):
                    continue
                if "hard_conflict" not in self.corrections:

                    def support(n):
                        return sum(self.ledger[pair(n, m)].support for m in self.graph[n])

                    weaker = min((a, b), key=lambda n: (support(n), n))
                    self.isolated[weaker] = self.fresh_id()
                    self.events.append(dict(frame=self.frame, kind="cannot_link_guard", isolated=weaker))
                    continue
                parents = {a: None}
                todo = [a]
                while b not in parents:
                    n = todo.pop()
                    for m in self.graph[n] - parents.keys():
                        parents[m] = n
                        todo.append(m)
                path = []
                cur = b
                while parents[cur] is not None:
                    path.append((cur, parents[cur]))
                    cur = parents[cur]
                cut = min(path, key=lambda edge: self.ledger[pair(*edge)].support)
                # Retain the published ID on the side with greater surviving support.
                x, y = cut

                def strength(root, skip):
                    stack = [(root, skip)]
                    total = 0.0
                    while stack:
                        n, prev = stack.pop()
                        for m in self.graph[n] - {prev}:
                            total += self.ledger[pair(n, m)].support
                            stack.append((m, n))
                    return total

                left, right = strength(x, y), strength(y, x)
                keep = self.preserve_side((x, y)) if left == right else x if left > right else y
                self.cut(pair(x, y), "hard_conflict", keep)

    def samples(self, groups, blocks, dimensions):
        c = self.c
        observations = {}
        for (u, v), s in blocks.items():
            gu, gv = groups[u], groups[v]  # (node, tlwh, confidence), in NMS order
            if np.shape(s) != (len(gu), len(gv)):
                raise ValueError("STAN block / detection index mismatch")
            if not gu or not gv:
                continue
            boxes = [[row[1] for row in g] for g in (gu, gv)]
            qualities = []
            for g, b in zip((gu, gv), boxes):
                occ = overlaps(b, b)
                np.fill_diagonal(occ, 0)
                conf = [row[2] if row[2] is not None else row[1][3] / c.min_height for row in g]
                qualities.append(np.clip(conf, 0, 1) * (1 - c.occ_penalty * occ.max(1)))
            q = np.sqrt(qualities[0][:, None] * qualities[1])
            L, margin = competition(s, c)
            vis = np.ones_like(s)
            if self.level >= 5 and self.geometry == "fixed":
                vis = np.full(s.shape, c.unknown)
                self.telemetry["geometry_fixed"] += 1
            elif self.level >= 5:
                anchors = [
                    (i, j)
                    for i, ra in enumerate(gu)
                    for j, rb in enumerate(gv)
                    if ra[0] not in self.isolated
                    and rb[0] in self.graph[ra[0]]
                    and self.ledger[pair(ra[0], rb[0])].E >= c.anchor_e
                ]
                vis, reason = _visibility(*boxes, anchors, [dimensions[u], dimensions[v]], c)
                self.telemetry["geometry_evaluated"] += 1
                self.telemetry[f"geometry_{reason}"] += 1
            for i, j in product(range(len(gu)), range(len(gv))):
                key = pair(gu[i][0], gv[j][0])
                w = q[i, j] * vis[i, j] if self.level >= 4 else 1.0
                evidence = L[i, j] if self.level >= 3 else s[i, j] - c.midpoint
                cost = max(0.0, -margin[i, j]) if self.level >= 3 else 0.0
                observations[key] = (
                    float(s[i, j]),
                    float(evidence),
                    float(q[i, j]),
                    float(vis[i, j]),
                    float(w),
                    float(cost),
                )
        return observations

    def step(self, frame, groups, blocks, dimensions, display=(), trace=(), *, features=None):
        if self.frame is not None and frame != self.frame + 1:
            raise ValueError("Supply every physical frame, including empty frames")
        self.frame = frame
        if self.tracklet_history is not None and features is not None:
            self.tracklet_history.observe(frame, groups, features)
        observed = {row[0] for group in groups.values() for row in group}
        nodes = set(display) | observed
        self.current_nodes = observed
        for n in sorted(nodes):
            if n in observed:
                self.history[n] |= 1 << frame
                previous = self.last_observed.get(n)
                self.observed_streak[n] = (
                    self.observed_streak.get(n, 0) + 1 if previous == frame - 1 else 1
                )
                self.last_observed[n] = frame
            if n not in self.gid:
                self.gid[n] = self.fresh_id()
        self.hard_guard(observed)
        c = self.c
        if self.released_identities is not None:
            self.released_identities = {
                slot: saved for slot, saved in self.released_identities.items()
                if frame - saved.frame <= c.recovery_window
                and self.gid[slot[0]] == saved.retained_id
                and self.gid[saved.detached] == saved.detached_id
            }
            self.recovery_votes = {
                vote: item for vote, item in self.recovery_votes.items()
                if item[0] == frame - 1 and vote[0] in self.released_identities
            }
        samples = self.samples(groups, blocks, dimensions)
        if self.direct_evidence is not None:
            self.direct_evidence.update(frame, {
                key: sample for key, sample in samples.items()
                if key not in self.ledger or frame >= self.ledger[key].rebind_at
            })
        for key in samples:
            if key not in self.ledger:
                self.ledger[key] = Pair(frame, frame)
        eligible = {}
        released = set()
        negative_unlinks = []
        for key, p in list(self.ledger.items()):
            p.t_phy_age = frame - p.born + 1
            if p.cannot_link:
                continue
            score, L, _, _, w, cost = samples.get(key, (None, 0.0, 0.0, 0.0, 0.0, 0.0))
            old = p.E
            if frame >= p.rebind_at:
                p.t_obs += w
            if key in samples:
                p.last_seen = frame
            frozen = key not in samples or w < c.w_freeze
            p.freeze_frames = p.freeze_frames + 1 if frozen else 0
            if self.level >= 4 and frozen:
                self.telemetry["freeze_missing" if score is None else "freeze_low_quality"] += 1
                limit = c.freeze_conf if p.state == "CONFIRMED" or old >= c.reliable else c.freeze_pend
                if p.freeze_frames > limit:
                    p.E *= c.expire
                    self.telemetry["freeze_timeout_decay"] += 1
            elif frame >= p.rebind_at:
                if not frozen:
                    p.raw_history = (
                        score
                        if p.raw_history is None
                        else p.raw_history + c.raw_smoothing * w * (score - p.raw_history)
                    )
                decay = 1 - (1 - c.decay) * w if self.level >= 4 else c.decay
                p.E = float(np.clip(decay * old + w * L - c.beta * cost, -c.e_max, c.e_max))
                p.support += max(0.0, w * L)
            p.decline = p.decline + 1 if w >= c.w_high and L < 0 and p.E < old else 0
            p.neg_streak = p.neg_streak + 1 if w >= c.w_high and p.E <= c.unlink and L < 0 else 0
            if p.state == "CONFIRMED":
                if self.released_identities is not None and w >= c.w_high and L > 0 and (
                    score >= c.raw_reassoc and p.E >= c.reliable
                ):
                    p.last_reliable = frame
                if self.override_policy != "immediate":
                    # Only the incumbent's own raw score can supply this evidence.
                    weak = (
                        score is not None
                        and not frozen
                        and w >= c.w_high
                        and score < c.override_old_raw_threshold
                    )
                    p.raw_negative_streak = p.raw_negative_streak + 1 if weak else 0
                if "unlink" in self.corrections and p.neg_streak >= c.k_unlink:
                    negative_unlinks.append(key)
                elif (
                    p.freeze_frames > (c.freeze_conf if self.level >= 4 else c.active_window)
                    and abs(p.E) < c.expiry_floor
                ):
                    survivor = next((n for n in key if n in observed), key[0])
                    self.cut(key, "expired", survivor)
            elif frame - p.last_seen > c.active_window:
                del self.ledger[key]
                continue
            elif key in samples:
                p.state = "PENDING"
            if not frozen and frame >= p.rebind_at:
                eligible[key] = p.E

        ranking = defaultdict(list)
        for (a, b), score in eligible.items():
            ranking[a, b[0]].append((score, (a, b)))
            ranking[b, a[0]].append((score, (a, b)))
        for values in ranking.values():
            values.sort(reverse=True)

        def rivals_for(key, excluded=()):
            a, b = key
            return [
                score for index in ((a, b[0]), (b, a[0]))
                for score, rival in ranking[index][:2 + len(excluded)]
                if rival != key and rival not in excluded
            ]

        review = self.override_policy == "review"
        window = self.override_policy == "window"
        joint = self.correction_policy == "joint"
        waits_for_confirmation = self.override_policy in ("delayed", "review", "window")
        points = {
            node: np.asarray(foot(box)) / dimensions[view]
            for view, rows in groups.items()
            for node, box, _ in rows
        } if window or joint else None
        edited = correct(self, eligible, samples, points, negative_unlinks) if joint else set()
        deferred = {}
        for key in sorted(eligible, key=eligible.get, reverse=True):
            p = self.ledger[key]
            a, b = key
            if p.state != "PENDING" or key in released or self.gid[a] == self.gid[b]:
                continue
            if p.t_obs < c.obs and self.released_identities is None:
                continue
            left, right = self.component(a), self.component(b)
            if edited & (left | right):
                continue
            score, L, *_ = samples[key]
            raw_ok = L > 0 and score >= c.raw_confirm and p.raw_history >= c.raw_confirm
            if not raw_ok:
                if p.t_obs >= c.obs:
                    self.telemetry["raw_gate_rejected"] += 1
                continue
            if not joint and "override" in self.corrections and p.E >= c.override_min and p.t_obs >= c.obs:
                handled = False
                for anchor, other in ((a, b), (b, a)):
                    for prev in sorted(self.graph[anchor]):
                        if prev[0] != other[0]:
                            continue
                        old_key = pair(anchor, prev)
                        old = self.ledger[old_key]
                        if not review and (
                            old.decline < c.decline_frames or samples[key][4] < c.w_high
                            or p.E - old.E < c.override
                        ):
                            continue
                        retained = self.side(anchor, prev)
                        if not self.compatible(retained, self.component(other)):
                            continue
                        if self.correction_policy == "direct" and not self.direct_allows(Edit((old_key,), (key,))):
                            continue
                        basis = None
                        if review:
                            rivals = rivals_for(key, (old_key,))
                            basis = self.replacement_evidence(anchor, prev, other, retained, samples)
                            if basis is None or (rivals and p.E - max(rivals) < c.gap):
                                self.telemetry["override_review_rejected"] += 1
                                continue
                        elif window:
                            basis = self.window_decision(anchor, prev, other, retained, samples, points)
                            self.telemetry[f"override_window_{basis}_votes"] += 1
                            if basis in ("keep", "unknown"):
                                continue
                        elif (
                            self.override_policy != "immediate"
                            and old.raw_negative_streak < c.override_old_raw_frames
                        ):
                            self.telemetry["override_old_evidence_rejected"] += 1
                            continue
                        confirmations = 1
                        if waits_for_confirmation:
                            # The highest-evidence feasible challenger gets this binding's vote.
                            if old_key in deferred:
                                continue
                            decision = (key, basis) if window else key
                            previous_key, previous_count = self.pending_overrides.get(old_key, (None, 0))
                            if previous_key == decision:
                                confirmations += previous_count
                            elif previous_key is not None:
                                self.telemetry["override_confirmation_reset"] += 1
                            if confirmations < c.override_confirmation_frames:
                                deferred[old_key] = (decision, confirmations)
                                self.telemetry["override_deferred"] += 1
                                handled = True
                                break
                        old_raw_frames = old.raw_negative_streak
                        if basis == "unmatched":
                            self.cut(old_key, "unlink", self.preserve_side(old_key))
                            released.add(old_key)
                            self.reset_for_rebind(p)
                            self.events[-1]["review_basis"] = "window_unmatched"
                            self.telemetry["override_window_unmatched"] += 1
                            handled = True
                            break
                        self.cut(old_key, "override", anchor if review else self.preserve_side(old_key))
                        released.add(old_key)
                        self.bind(key, None, keep=anchor if review else None)
                        self.events[-1].update(
                            replacement=key,
                            replacement_E=p.E,
                            replacement_S=score,
                            replacement_obs=p.t_obs,
                        )
                        if self.override_policy != "immediate":
                            self.events[-1].update(
                                old_S=samples[old_key][0],
                                old_raw_negative_frames=old_raw_frames,
                                replacement_confirmation_frames=confirmations,
                            )
                        if basis is not None:
                            self.events[-1]["review_basis"] = basis
                            policy = "window" if window else "review"
                            self.telemetry[f"override_{policy}_{basis}"] += 1
                        handled = True
                        break
                    if handled:
                        break
                if handled:
                    continue
            if not self.compatible(left, right):
                continue
            rivals = rivals_for(key)
            if self.released_identities and self.restore_identity(key, samples[key][4], rivals):
                continue
            if p.t_obs < c.obs:
                continue
            if rivals and p.E - max(rivals) < c.gap:
                continue
            fragment = bool({n[0] for n in left} & {n[0] for n in right})
            if p.E >= c.confirm and not fragment:
                self.bind(key, "confirm")
            elif self.level >= 6 and p.E >= c.reassoc:
                raw = min(score, p.raw_history)
                ordinary = p.t_phy_age >= c.mature and p.t_obs >= c.reassoc_obs and raw >= c.raw_reassoc
                can_use_continuity = (
                    fragment and self.tracklet_review and p.t_phy_age >= max(2, c.mature - 2)
                    and raw >= max(c.raw_confirm, c.raw_reassoc - 0.05)
                )
                if not (ordinary or can_use_continuity) or not self.fragments_are_recent(left, right):
                    continue
                continuity = (
                    self.tracklet_history.check(left, right, self.last_observed)
                    if can_use_continuity else "unknown"
                )
                if continuity == "contradicted":
                    self.telemetry["reassociation_continuity_rejected"] += 1
                    continue
                if ordinary or continuity == "supported":
                    self.bind(key, "reassociation")
                    if continuity == "supported":
                        self.events[-1]["continuity_supported"] = True
                        self.telemetry["reassociation_continuity_supported"] += 1
        # Prefer an atomic replacement if both tests became true on this frame.
        for key in (() if joint else negative_unlinks):
            if self.ledger[key].state == "CONFIRMED" and not (window and key in deferred):
                if self.correction_policy == "direct" and not self.direct_allows(Edit((key,), ())):
                    continue
                self.cut(key, "unlink", self.preserve_side(key))
        if waits_for_confirmation:
            # Missing, invalid or interrupted proposals have to qualify anew.
            deferred = {
                old_key: (new_key, count)
                for old_key, (new_key, count) in deferred.items()
                if self.ledger[old_key].state == "CONFIRMED"
                and self.ledger[new_key[0] if window else new_key].state == "PENDING"
            }
            self.telemetry["override_confirmation_reset"] += sum(
                old_key not in deferred and old_key not in released for old_key in self.pending_overrides
            )
            self.pending_overrides = deferred
        records = []
        for key in trace:
            if key in self.ledger:
                p = self.ledger[key]
                s, L, q, v, w, _ = samples.get(key, (None, None, None, None, 0.0, 0.0))
                records.append(
                    dict(
                        frame=frame,
                        pair=key,
                        S=s,
                        L=L,
                        q=q,
                        v=v,
                        w=w,
                        E=p.E,
                        t_obs=p.t_obs,
                        state=p.state,
                        freeze_frames=p.freeze_frames,
                        raw_history=p.raw_history,
                        rebind_at=p.rebind_at,
                    )
                )
        output = {n: self.isolated.get(n, self.gid[n]) for n in nodes}
        used = {(n[0], output[n]) for n in observed}
        for n in sorted(nodes - observed):
            if (n[0], output[n]) in used:
                if n not in self.coast_id:
                    self.coast_id[n] = self.fresh_id()
                output[n] = self.coast_id[n]
            used.add((n[0], output[n]))
        return output, records
