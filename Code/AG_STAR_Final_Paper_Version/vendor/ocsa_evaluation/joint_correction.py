"""Evaluate local graph edits before changing published cross-camera identities."""
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .correction import layout_errors


class DirectEvidence:
    """Recent raw STAN scores, weighted by visibility, with no ranking term."""

    def __init__(self, config):
        self.config = config
        self.history = {}
        self.summary = {}

    def update(self, frame, samples):
        self.summary.clear()
        first = frame - self.config.direct_window + 1
        for key, history in list(self.history.items()):
            while history and history[0][0] < first:
                history.popleft()
            if not history:
                del self.history[key]
        for key, (score, _, _, _, weight, _) in samples.items():
            if weight >= self.config.w_high and np.isfinite(score):
                self.history.setdefault(key, deque()).append((frame, score, weight))

    def score(self, key):
        if key not in self.summary:
            history = self.history.get(key, ())
            if len(history) < self.config.direct_min_observations:
                self.summary[key] = None
            else:
                weight = sum(row[2] for row in history)
                self.summary[key] = sum(row[1] * row[2] for row in history) / weight
        return self.summary[key]

    def supports(self, removed, added):
        old, new = ([self.score(edge) for edge in edges] for edges in (removed, added))
        if any(score is None for score in old + new):
            return "insufficient_direct_observations"
        if any(score > self.config.direct_old_max for score in old):
            return "old_edge_supported"
        if any(score < self.config.direct_new_min for score in new):
            return "new_edge_weak"
        return None

    def forget(self, key):
        self.history.pop(key, None)
        self.summary.pop(key, None)


@dataclass(frozen=True)
class Edit:
    removed: tuple
    added: tuple

    @property
    def kind(self):
        if len(self.added) == 2:
            return "exchange"
        return "replace" if self.added else "unlink"


@dataclass
class Plan:
    edit: Edit
    assignments: dict
    affected: set
    removed_relations: list
    added_relations: list
    evidence_gain: float
    id_cost: float
    spatial_bonus: float
    changed_live_ids: int
    supported_relations: int

    @property
    def gain(self):
        return self.evidence_gain + self.spatial_bonus - self.id_cost


def trial_graph(engine, edit):
    """Return new components of the affected forest, or reject the whole edit."""
    nodes = {n for edge in edit.removed + edit.added for n in edge}
    affected = set().union(*(engine.component(node) for node in nodes))
    graph = {node: engine.graph[node].copy() for node in affected}
    for a, b in edit.removed:
        graph[a].remove(b)
        graph[b].remove(a)
    for a, b in edit.added:
        if b in graph[a]:
            return None
        graph[a].add(b)
        graph[b].add(a)

    components, unseen = [], affected.copy()
    while unseen:
        root = min(unseen)
        component, pending = {root}, [root]
        while pending:
            for node in graph[pending.pop()] - component:
                component.add(node)
                pending.append(node)
        if sum(len(graph[node]) for node in component) != 2 * (len(component) - 1):
            return None
        if len(component) > 1 and component & engine.isolated.keys():
            return None
        for a, b in combinations(sorted(component), 2):
            p = engine.ledger.get((a, b))
            if (a[0] == b[0] and engine.history[a] & engine.history[b]) or (p and p.cannot_link):
                return None
        components.append(component)
        unseen -= component
    return affected, components


def assign_ids(engine, components):
    """Assign each published ID at most once, maximizing continuity of live tracks."""
    old_ids = sorted({engine.gid[n] for component in components for n in component})
    id_index = {gid: index for index, gid in enumerate(old_ids)}
    retained = np.zeros((len(components), len(old_ids) + len(components)))
    weights = {}
    for i, component in enumerate(components):
        for n in sorted(component):
            live = n in engine.current_nodes
            weight = 1 + min(engine.observed_streak[n], engine.c.active_window) / engine.c.active_window if live else 0
            weights[n] = weight
            j = id_index[engine.gid[n]]
            # Historical membership breaks ties without outweighing live continuity.
            retained[i, j] += weight + (1e-6 if n[0] == engine.c.preferred_view else 1e-7)
    rows, cols = linear_sum_assignment(retained, maximize=True)
    assignments = {}
    for i, j in zip(rows, cols):
        gid = old_ids[j] if j < len(old_ids) and retained[i, j] > 0 else -1 - int(i)
        assignments.update(dict.fromkeys(components[i], gid))
    return assignments, weights


def evaluate_edit(engine, edit, direct, spatial_bonus):
    trial = trial_graph(engine, edit)
    if trial is None:
        return None
    affected, components = trial
    assignments, weights = assign_ids(engine, components)
    partition = {node: index for index, component in enumerate(components) for node in component}
    removed, added = [], []
    evidence_gain = 0.0
    supported = 0
    for a, b in combinations(sorted(affected), 2):
        if a[0] == b[0]:
            continue
        before = engine.gid[a] == engine.gid[b]
        after = partition[a] == partition[b]
        if before == after:
            continue
        edge = a, b
        (added if after else removed).append(edge)
        score = direct.score(edge)
        if score is not None:
            evidence_gain += (score - engine.c.midpoint) * (1 if after else -1)
            supported += 1
    changed = [n for n in sorted(affected & engine.current_nodes) if assignments[n] != engine.gid[n]]
    id_cost = engine.c.joint_id_change_cost * sum(weights[n] for n in changed)
    return Plan(edit, assignments, affected, removed, added, evidence_gain, id_cost, spatial_bonus, len(changed), supported)


def propose_edits(engine, eligible, samples, negative_unlinks):
    proposals = {Edit((key,), ()) for key in negative_unlinks}
    if "override" not in engine.corrections:
        return proposals
    c = engine.c

    def candidate(key):
        if key not in eligible:
            return False
        current, evidence, _, _, weight, _ = samples[key]
        p = engine.ledger[key]
        return (
            p.state == "PENDING" and p.E >= c.override_min and p.t_obs >= c.obs
            and evidence > 0 and weight >= c.w_high
            and min(current, p.raw_history) >= c.raw_confirm
        )

    def declines(old, new):
        p = engine.ledger[old]
        if old not in samples or samples[old][4] < c.w_high or eligible[new] - p.E < c.override:
            return False
        direct = engine.direct_evidence.score(old)
        return p.decline >= c.decline_frames or p.neg_streak >= c.k_unlink or (
            direct is not None and direct <= c.direct_old_max
        )

    for a, b in eligible:
        key = a, b
        if engine.gid[a] == engine.gid[b] or not candidate(key):
            continue
        incumbents = [
            tuple(sorted((node, old)))
            for node, other in ((a, b), (b, a))
            for old in sorted(engine.graph[node])
            if old[0] == other[0] and old in engine.current_nodes
        ]
        if not incumbents or not all(declines(old, key) for old in incumbents):
            continue
        removed = tuple(sorted(incumbents))
        proposals.add(Edit(removed, (key,)))
        if "unlink" in engine.corrections:
            proposals.add(Edit(removed, ()))
        if len(removed) == 2:
            counterpart = tuple(sorted({n for edge in removed for n in edge} - {a, b}))
            if len(counterpart) == 2 and candidate(counterpart) and all(
                declines(old, counterpart) for old in removed
            ):
                proposals.add(Edit(removed, tuple(sorted((key, counterpart)))))
    return proposals


def spatial_support(engine, edit, samples, points):
    """Use only other confirmed identities to fit a pose-local layout."""
    excluded = set().union(*(engine.component(n) for edge in edit.removed + edit.added for n in edge))
    excluded |= engine.isolated.keys()
    bonus, available = 0.0, 0
    for edges, direction in ((edit.added, 1), (edit.removed, -1)):
        for a, b in edges:
            if a not in points or b not in points:
                continue
            source, target = [], []
            for (left, right), (score, _, _, _, weight, _) in samples.items():
                if (left[0], right[0]) != (a[0], b[0]) or left in excluded or right in excluded:
                    continue
                if (
                    right in engine.graph[left] and engine.ledger[left, right].E >= engine.c.reliable
                    and score >= engine.c.raw_reassoc and weight >= engine.c.w_high
                ):
                    source.append(points[left])
                    target.append(points[right])
            result = layout_errors(source, target, points[a], (points[b],))
            if result is not None:
                (error,), tolerance = result
                vote = 1 if error <= tolerance else -1 if error > 2 * tolerance else 0
                bonus += direction * engine.c.joint_layout_bonus * vote
                available += 1
    return bonus, available


def audit_edit(engine, edit, status, plan=None, layout_observed=0):
    """Retain failed candidates as well as accepted decisions for offline diagnosis."""
    direct = engine.direct_evidence
    result = dict(
        frame=engine.frame, kind="correction_proposal", action=edit.kind, status=status,
        removed_edges=edit.removed, added_edges=edit.added,
        direct_old=[direct.score(edge) for edge in edit.removed],
        direct_new=[direct.score(edge) for edge in edit.added],
        competition_old=[engine.ledger[edge].E for edge in edit.removed],
        competition_new=[engine.ledger[edge].E for edge in edit.added],
        layout_observed=layout_observed,
    )
    if plan is not None:
        result.update(
            gain=plan.gain, evidence_gain=plan.evidence_gain,
            id_change_cost=plan.id_cost, spatial_bonus=plan.spatial_bonus,
            changed_live_ids=plan.changed_live_ids,
            supported_relations=plan.supported_relations,
            removed_relations=plan.removed_relations, added_relations=plan.added_relations,
        )
    engine.correction_audit.append(result)
    engine.telemetry[f"correction_{status}"] += 1
    return result


def apply_edit(engine, plan):
    # The complete plan was validated against the current, disjoint graph.
    for a, b in plan.edit.removed:
        engine.graph[a].remove(b)
        engine.graph[b].remove(a)
        evidence = engine.ledger[a, b]
        evidence.state = "PENDING"
        evidence.neg_streak = evidence.decline = evidence.raw_negative_streak = 0
        evidence.last_reliable = None
        engine.reset_for_rebind(evidence)
        engine.direct_evidence.forget((a, b))
    for a, b in plan.edit.added:
        engine.graph[a].add(b)
        engine.graph[b].add(a)
        evidence = engine.ledger[a, b]
        evidence.state = "CONFIRMED"
        evidence.neg_streak = evidence.decline = evidence.raw_negative_streak = 0
    provisional = {
        gid: engine.fresh_id() for gid in sorted(set(plan.assignments.values())) if gid < 0
    }
    for node, gid in plan.assignments.items():
        engine.gid[node] = provisional.get(gid, gid)


def select_nonconflicting(candidates):
    """Maximize total gain exactly over disjoint affected identities."""
    # A local edit changes one or two old identity components. Collapse alternatives
    # touching the same identities, then solve each independent conflict group.
    best = {}
    for index, (ids, gain) in enumerate(candidates):
        if ids not in best or gain > candidates[best[ids]][1]:
            best[ids] = index
    by_id = defaultdict(list)
    neighbors = defaultdict(set)
    for ids, index in best.items():
        for gid in ids:
            by_id[gid].append(index)
            neighbors[gid].update(ids - {gid})

    @lru_cache(maxsize=None)
    def choose(remaining):
        if not remaining:
            return 0.0, ()
        pivot = min(remaining, key=lambda gid: (len(neighbors[gid] & remaining), gid))
        gain, selected = choose(remaining - {pivot})
        for index in by_id[pivot]:
            ids, value = candidates[index]
            if ids <= remaining:
                tail_gain, tail = choose(remaining - ids)
                if value + tail_gain > gain:
                    gain, selected = value + tail_gain, (index, *tail)
        return gain, selected

    unseen, selected = set(by_id), set()
    while unseen:
        root = min(unseen)
        component, pending = {root}, [root]
        while pending:
            for gid in neighbors[pending.pop()] - component:
                component.add(gid)
                pending.append(gid)
        selected.update(choose(frozenset(component))[1])
        unseen -= component
    return selected


def correct(engine, eligible, samples, points, negative_unlinks):
    plans = []
    for edit in sorted(propose_edits(engine, eligible, samples, negative_unlinks), key=lambda e: (e.removed, e.added)):
        failure = engine.direct_evidence.supports(edit.removed, edit.added)
        if failure:
            audit_edit(engine, edit, failure)
            continue
        bonus, available = spatial_support(engine, edit, samples, points)
        plan = evaluate_edit(engine, edit, engine.direct_evidence, bonus)
        if plan is None:
            audit_edit(engine, edit, "graph_conflict", layout_observed=available)
        elif plan.gain <= engine.c.joint_min_gain:
            audit_edit(engine, edit, "keep_has_better_score", plan, available)
        else:
            plans.append((plan, available))
    selected = select_nonconflicting(
        [(frozenset(engine.gid[node] for node in plan.affected), plan.gain) for plan, _ in plans]
    )
    commits = []
    for index, (plan, available) in enumerate(plans):
        if index not in selected:
            audit_edit(engine, plan.edit, "overlapping_edit", plan, available)
            continue
        commits.append((plan, audit_edit(engine, plan.edit, "committed", plan, available)))
    edited = set()
    for plan, record in commits:
        apply_edit(engine, plan)
        engine.events.append({**record, "kind": "joint_correction"})
        engine.telemetry[f"joint_commit_{plan.edit.kind}"] += 1
        engine.telemetry["joint_changed_live_ids"] += record["changed_live_ids"]
        edited |= plan.affected
    return edited
