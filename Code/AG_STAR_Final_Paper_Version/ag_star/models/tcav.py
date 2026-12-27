"""TCAV online association. Specializes the archived OCSA review step for guarded unlink."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from vendor.ocsa_evaluation.ocsa_associator import OCSAAssociator, OCSAConfig, Pair, pair
from vendor.ocsa_evaluation.correction import ReleasedIdentity
from ag_star.models.evidence import Memory, observe_link, unlink_decision


@dataclass(frozen=True)
class TCAVConfig(OCSAConfig):
    k_unlink: int = 5
    protected_unlink: int = 8
    reliable_frames: int = 6
    recovery_window: int = 30
    reference_min: int = 3
    reference_max: int = 6
    jump_heights: float = 0.87
    corroborate: int = 2


@dataclass
class TCAVPair(Pair):
    # Allocate appearance history only for confirmed edges, not every candidate.
    memory: Memory | None = None
    reliable_streak: int = 0
    stable: bool = False
    strong_negative: int = 0


class TCAVAssociator(OCSAAssociator):
    def __init__(self, config):
        super().__init__(7, config, corrections=("override", "unlink"),
                         override_policy="review", tracklet_review=True, identity_recovery=True)

    def bind(self, key, kind, *, keep=None):
        super().bind(key, kind, keep=keep)
        p = self.ledger[key]
        p.reliable_streak = p.strong_negative = 0
        p.stable = False
        p.last_reliable = None
        p.memory = Memory()

    def cut(self, key, kind, keep):
        p = self.ledger[key]
        review = p.memory.review
        super().cut(key, kind, keep)
        self.events[-1]["review"] = review
        p.memory = None

    def replacement_votes(self, old, basis):
        # A credible challenger can still replace a long-standing wrong association.
        review = old.memory.review
        if review.get("third") in ("support", "conflict"):
            self.telemetry["replacement_protected_by_third"] += 1
            return None
        if (review.get("temporal") == "support" and review.get("third") != "contradict"
                and basis != "third_view"):
            self.telemetry["replacement_extended_by_history"] += 1
            return self.c.override_confirmation_frames + self.c.corroborate
        return self.c.override_confirmation_frames

    def observe_confirmed(self, p, score, L, w):
        c = self.c
        good = (score is not None and w >= c.w_high and L > 0
                and score >= c.raw_reassoc and p.E >= c.reliable)
        p.reliable_streak = p.reliable_streak + 1 if good else 0
        if good:
            p.last_reliable = self.frame
        if not p.stable and p.reliable_streak >= c.reliable_frames:
            p.stable = True
            self.telemetry["stable_bindings"] += 1

        # Count only uninterrupted, well-observed frames. Competition alone cannot cut a link.
        weak = score is not None and w >= c.w_high and score < c.override_old_raw_threshold
        p.raw_negative_streak = p.raw_negative_streak + 1 if weak else 0
        strong = weak and L < 0 and p.E <= c.unlink
        p.strong_negative = p.strong_negative + 1 if strong else 0

    def review_unlink(self, key, sample, deferred):
        p = self.ledger[key]
        if p.state != "CONFIRMED":
            return  # replacement already committed in this frame
        score, L, _, _, w, _ = sample
        required = self.c.protected_unlink if p.stable else self.c.k_unlink
        allow, evidence = unlink_decision(p.memory.review)
        detail = dict(S=score, L=L, w=w, stable=p.stable, negative_frames=p.neg_streak,
                      strong_frames=p.strong_negative, required_frames=required)
        if key in deferred:
            reason = "replacement_pending"
        elif p.strong_negative < required:
            reason = "raw_score" if p.strong_negative == 0 else "stable_history" if p.stable else "wait"
        elif not allow:
            reason = evidence
        else:
            keep = self.preserve_side(key)
            other = key[1] if keep == key[0] else key[0]
            self.cut(key, "unlink", keep)
            # Remember every released identity, including a short-lived binding.
            # Inherited recovery requires fresh score, margin, compatibility and two votes.
            slot = keep, other[0]
            self.released_identities[slot] = ReleasedIdentity(other, self.gid[keep],
                                                              self.gid[other], self.frame)
            self.recovery_votes = {k: v for k, v in self.recovery_votes.items() if k[0] != slot}
            self.telemetry["tcav_recovery_slots_opened"] += 1
            self.telemetry["unlink_" + evidence] += 1
            self.events[-1].update(detail, basis=evidence, recover_until=self.frame + self.c.recovery_window)
            return
        self.telemetry["defer_" + reason] += 1
        self.events.append(dict(frame=self.frame, kind="unlink_deferred", pair=key,
                                reason=reason, E=p.E, review=p.memory.review, **detail))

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
        for key in samples:
            if key not in self.ledger:
                self.ledger[key] = TCAVPair(frame, frame)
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
                self.observe_confirmed(p, score, L, w)
                # Trace from the original TCAV trigger so deferred cuts can be audited.
                if p.neg_streak >= OCSAConfig.k_unlink:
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

        # Third-view checks use the same pre-edit graph and updated scores for all cameras.
        for key, p in self.ledger.items():
            if p.state == "CONFIRMED":
                observe_link(self, key, samples)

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

        deferred = {}
        for key in sorted(eligible, key=eligible.get, reverse=True):
            p = self.ledger[key]
            a, b = key
            if p.state != "PENDING" or key in released or self.gid[a] == self.gid[b]:
                continue
            left, right = self.component(a), self.component(b)
            score, L, *_ = samples[key]
            raw_ok = L > 0 and score >= c.raw_confirm and p.raw_history >= c.raw_confirm
            if not raw_ok:
                if p.t_obs >= c.obs:
                    self.telemetry["raw_gate_rejected"] += 1
                continue
            if p.E >= c.override_min and p.t_obs >= c.obs:
                handled = False
                for anchor, other in ((a, b), (b, a)):
                    for prev in sorted(self.graph[anchor]):
                        if prev[0] != other[0]:
                            continue
                        old_key = pair(anchor, prev)
                        old = self.ledger[old_key]
                        retained = self.side(anchor, prev)
                        if not self.compatible(retained, self.component(other)):
                            continue
                        rivals = rivals_for(key, (old_key,))
                        basis = self.replacement_evidence(anchor, prev, other, retained, samples)
                        if basis is None or (rivals and p.E - max(rivals) < c.gap):
                            self.telemetry["override_review_rejected"] += 1
                            continue
                        required_votes = self.replacement_votes(old, basis)
                        if required_votes is None:
                            continue
                        confirmations = 1
                        # The highest-evidence feasible challenger gets this binding's vote.
                        if old_key in deferred:
                            continue
                        decision = key
                        previous_key, previous_count = self.pending_overrides.get(old_key, (None, 0))
                        if previous_key == decision:
                            confirmations += previous_count
                        elif previous_key is not None:
                            self.telemetry["override_confirmation_reset"] += 1
                        if confirmations < required_votes:
                            deferred[old_key] = (decision, confirmations)
                            self.telemetry["override_deferred"] += 1
                            handled = True
                            break
                        old_raw_frames = old.raw_negative_streak
                        self.cut(old_key, "override", anchor)
                        released.add(old_key)
                        self.bind(key, None, keep=anchor)
                        self.events[-1].update(
                            replacement=key,
                            replacement_E=p.E,
                            replacement_S=score,
                            replacement_obs=p.t_obs,
                            old_S=samples[old_key][0],
                            old_raw_negative_frames=old_raw_frames,
                            replacement_confirmation_frames=confirmations,
                            required_confirmation_frames=required_votes,
                        )
                        self.events[-1]["review_basis"] = basis
                        self.telemetry[f"override_review_{basis}"] += 1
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

        # Give a feasible challenger its full confirmation window before a standalone cut.
        # Missing, invalid or interrupted proposals have to qualify anew.
        deferred = {
            old_key: (new_key, count)
            for old_key, (new_key, count) in deferred.items()
            if self.ledger[old_key].state == "CONFIRMED"
            and self.ledger[new_key].state == "PENDING"
        }

        for key in negative_unlinks:
            self.review_unlink(key, samples[key], deferred)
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
