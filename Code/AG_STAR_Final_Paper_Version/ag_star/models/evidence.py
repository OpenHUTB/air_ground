"""Past-only per-binding references and current evidence from other cameras."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np

from vendor.ocsa_evaluation.ocsa_associator import pair


@dataclass
class Memory:
    references: deque = field(default_factory=deque)
    last_jump: dict = field(default_factory=dict)
    drift: dict = field(default_factory=dict)
    witnesses: dict = field(default_factory=dict)
    review: dict = field(default_factory=dict)


def _current(engine, node):
    # TrackletContinuity has already filtered poor observations and normalized features.
    track = engine.tracklet_history.ends.get(node)
    if track and track.last and track.last[-1][0] == engine.frame:
        return track.last
    return ()


def _local(engine, memory, node, index):
    """A low cosine alone cannot establish an ID switch."""
    f, c = engine.frame, engine.c
    tail = _current(engine, node)
    result = dict(state="unknown", similarity=None, displacement=None)
    if len(tail) < 2 or tail[-2][0] != f - 1:
        memory.drift[node] = 0
        memory.last_jump.pop(node, None)
        return result
    _, center, height, feature = tail[-1]
    _, prev, prev_height, _ = tail[-2]
    dist = np.linalg.norm(center - prev)
    if len(tail) >= 3 and tail[-3][0] == f - 2:
        dist = min(dist, np.linalg.norm(center - (2 * prev - tail[-3][1])))
    dist = float(dist / max(height, prev_height, 1))
    result["displacement"] = dist
    if dist > c.jump_heights:
        memory.last_jump[node] = f
    if len(memory.references) < c.reference_min:
        memory.drift[node] = 0
        return result
    similarity = float(np.median([feature @ row[index] for row in memory.references]))
    result["similarity"] = similarity
    memory.drift[node] = memory.drift.get(node, 0) + 1 if similarity < c.continuity_reject else 0
    jumped = node in memory.last_jump and f - memory.last_jump[node] <= c.fragment_gap
    if jumped and memory.drift[node] >= c.corroborate:
        result["state"] = "changed"
    elif not jumped and similarity >= c.continuity_support:
        result["state"] = "continuous"
    return result


def _witnesses(engine, key, samples, memory):
    """Each third camera casts at most one vote. Disagreement cannot authorize a cut."""
    a, b = key
    c = engine.c
    previous = memory.witnesses
    memory.witnesses = {}
    votes = {}
    # A direct, already-confirmed reliable link to at least one endpoint is required.
    for node in sorted(engine.graph[a] | engine.graph[b]):
        if node[0] in (a[0], b[0]) or node in engine.isolated:
            continue
        keys = pair(node, a), pair(node, b)
        left, right = (samples.get(k) for k in keys)
        if left is None or right is None or min(left[4], right[4]) < c.w_high:
            continue
        x, y = left[0], right[0]
        strong = []
        for k, val in zip(keys, (x, y)):
            p = engine.ledger[k]
            strong.append(p.state == "CONFIRMED" and p.E >= c.reliable and val >= c.raw_reassoc)
        if not any(strong):
            continue
        if min(x, y) >= c.raw_reassoc:
            choice = "support"
        elif min(x, y) < c.override_old_raw_threshold and abs(x - y) >= c.review_raw_gap:
            choice = "against_b" if strong[0] else "against_a"
        else:
            continue
        identity = node, choice
        n = previous.get(identity, 0) + 1
        memory.witnesses[identity] = n
        if node[0] in votes:
            votes[node[0]] = dict(vote="ambiguous", count=0)
        else:
            votes[node[0]] = dict(node=node, vote=choice, count=n, left=x, right=y)
    kinds = {v["vote"] for v in votes.values()}
    if not kinds:
        return "unknown", votes
    if len(kinds) > 1 or "ambiguous" in kinds:
        return "conflict", votes
    if "support" in kinds:
        return "support", votes
    if max(v["count"] for v in votes.values()) >= c.corroborate:
        return "contradict", votes
    return "pending", votes


def observe_link(engine, key, samples):
    """Called once per confirmed edge, after ledger update, before any replacements."""
    p, c, f = engine.ledger[key], engine.c, engine.frame
    m = p.memory
    while m.references and f - m.references[0][0] > c.active_window:
        m.references.popleft()
    sample = samples.get(key)
    if sample is None or sample[4] < c.w_high:
        m.witnesses.clear()
        m.drift.clear()
        m.review = dict(temporal="unknown", third="unknown", reason="missing_or_low_quality")
        return
    # No expensive history comparisons until the incumbent is contested.
    if p.neg_streak or p.raw_negative_streak or sample[1] < 0:
        local = [_local(engine, m, node, i) for i, node in enumerate(key, 1)]
        states = [r["state"] for r in local]
        if states.count("continuous") == 2:
            temporal = "support"
        elif "changed" in states and "continuous" in states:
            temporal = "contradict"
        else:
            temporal = "unknown"
        third, votes = _witnesses(engine, key, samples, m)
        m.review = dict(temporal=temporal, third=third, local=local, votes=votes,
                        reference_count=len(m.references))
        engine.telemetry["temporal_" + temporal] += 1
        engine.telemetry["third_" + third] += 1
    else:
        m.drift.clear()
        m.witnesses.clear()
        m.review = dict(temporal="unknown", third="unknown", reason="uncontested")
    # Write only after the review. A contested frame never becomes its own reference.
    if p.last_reliable == f and sample[1] > 0:
        left, right = (_current(engine, node) for node in key)
        if left and right:
            m.references.append((f, left[-1][3], right[-1][3]))
            while len(m.references) > c.reference_max:
                m.references.popleft()
            engine.telemetry["history_writes"] += 1


def unlink_decision(review):
    third, temporal = review["third"], review["temporal"]
    if third in ("support", "conflict", "pending"):
        return False, "third_" + third
    if third == "contradict":
        return True, "third_contradiction"
    if temporal == "contradict":
        return True, "temporal_contradiction"
    if temporal == "support":
        return False, "history_support"
    return False, "insufficient_evidence"
