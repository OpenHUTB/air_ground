"""Synthetic checks for the online association rules. No data or weights required."""
import json
import unittest

import numpy as np

from ag_star.models.tcav import TCAVAssociator, TCAVConfig, pair

A, B, C, W = ("top", 1), ("hor", 2), ("hor", 3), ("side", 4)
AB, AC, AW, BW = pair(A, B), pair(A, C), pair(A, W), pair(B, W)
GOOD = (.95, 1., 1., 1., 1., 0.)
BAD = (.1, -1., 1., 1., 1., 0.)


class TestTCAV(unittest.TestCase):
    def setUp(self):
        self.engine = TCAVAssociator(TCAVConfig())
        self.f = 0

    def feed(self, sample, frames=1, *, changed=False, jump=False, witness=None, challenger=False):
        e = self.engine
        nodes = [A, B]
        values = {AB: sample} if sample else {}
        if challenger:
            nodes.append(C)
            values[AC] = GOOD
        if witness:
            nodes.append(W)
            values[AW] = GOOD
            if witness != "init":
                values[BW] = witness
        groups, features = {}, {}
        for n in nodes:
            x = 300 if n == C else 120 if n == B and jump else 0
            groups.setdefault(n[0], []).append((n, [x, 0, 20, 50], 1.))
            features[n] = [0., 1.] if changed and n == B else [1., 0.]
        e.samples = lambda *_: values
        for _ in range(frames):
            self.f += 1
            self.ids, _ = e.step(self.f, groups, {}, {}, features=features)
        json.dumps(e.events, allow_nan=False)

    def init(self, frames=5, third=False):
        self.feed(GOOD, frames, witness="init" if third else None)
        p = self.engine.ledger[AB]
        self.assertEqual(p.state, "CONFIRMED")
        self.assertEqual(len(p.memory.references), min(frames-2, 6))
        self.assertEqual(p.stable, frames >= 8)
        p.E = -1.

    def split(self, needed):
        self.init(8 if needed == 8 else 5)
        self.feed(BAD, needed-1, jump=True, changed=True)
        self.assertEqual(self.ids[A], self.ids[B])
        self.feed(BAD, jump=True, changed=True)
        self.assertNotEqual(self.ids[A], self.ids[B])
        event = self.engine.events[-1]
        self.assertEqual(event["kind"], "unlink")
        self.assertEqual(event["basis"], "temporal_contradiction")
        self.assertEqual(event["strong_frames"], needed)

    def test_temporal_and_recovery(self):
        self.split(5)
        keep = self.ids[A]
        self.feed(GOOD, 5)
        self.assertNotEqual(self.ids[A], self.ids[B])
        self.feed(GOOD)
        self.assertEqual(self.engine.events[-1]["kind"], "recovery")
        self.assertEqual(self.ids[A], self.ids[B])
        self.assertEqual(self.ids[A], keep)

    def test_stable_and_expiry(self):
        self.split(8)
        self.feed(None, 30)
        self.assertTrue(self.engine.released_identities)
        self.feed(None)
        self.assertFalse(self.engine.released_identities)

    def test_no_cut_on_low_scores_or_appearance_alone(self):
        self.init()
        self.feed(BAD, 10)
        self.assertEqual(self.ids[A], self.ids[B])
        self.assertEqual(self.engine.events[-1]["reason"], "history_support")
        self.feed(BAD, 8, changed=True)
        self.assertEqual(self.ids[A], self.ids[B])
        self.assertEqual(self.engine.events[-1]["reason"], "insufficient_evidence")

    def test_gap_resets(self):
        self.init()
        self.feed(BAD, 4)
        self.feed(None)
        self.feed(BAD, 4, changed=True, jump=True)
        self.assertEqual(self.ids[A], self.ids[B])
        self.feed(BAD, changed=True, jump=True)
        self.assertNotEqual(self.ids[A], self.ids[B])

    def test_witness_protects(self):
        self.init(third=True)
        self.feed(BAD, 7, changed=True, jump=True, witness=GOOD)
        self.assertEqual(self.ids[A], self.ids[B])
        self.assertEqual(self.engine.events[-1]["reason"], "third_support")

    def test_witness_contradicts_twice(self):
        self.init(third=True)
        self.feed(BAD, 4, witness="init")
        self.feed(BAD, witness=BAD)
        self.assertEqual(self.ids[A], self.ids[B])
        self.assertEqual(self.engine.events[-1]["reason"], "third_pending")
        self.feed(BAD, witness=BAD)
        self.assertNotEqual(self.ids[A], self.ids[B])
        self.assertEqual(self.engine.events[-1]["basis"], "third_contradiction")

    def test_third_view_vetoes_replacement(self):
        self.init(third=True)
        self.feed(BAD, 10, challenger=True, witness=GOOD)
        self.assertEqual(self.ids[A], self.ids[B])
        self.assertNotEqual(self.ids[A], self.ids[C])
        self.assertGreater(self.engine.telemetry["replacement_protected_by_third"], 0)

    def test_conflicting_views(self):
        from ag_star.models.evidence import unlink_decision
        self.assertEqual(unlink_decision(dict(third="conflict", temporal="contradict")),
                         (False, "third_conflict"))

    def test_missing_witness_uses_temporal(self):
        self.init(third=True)
        self.feed(BAD, 5, jump=True, changed=True)
        self.assertEqual(self.engine.events[-1]["basis"], "temporal_contradiction")

    def test_pending_replacement_precedes_cut(self):
        self.init(2)
        self.feed(BAD, 3)
        self.feed(BAD, 2, challenger=True)
        self.assertEqual(self.ids[A], self.ids[B])
        self.assertEqual(self.engine.events[-1]["reason"], "replacement_pending")
        self.feed(BAD, 2, challenger=True)
        self.assertEqual(self.ids[A], self.ids[C])
        self.assertEqual(self.engine.events[-1]["kind"], "override")
        self.assertFalse(any(x['kind']=='unlink' for x in self.engine.events))

    def test_continuous_trajectories_require_more_votes(self):
        self.init()
        self.feed(BAD, 3)
        self.feed(BAD, 5, challenger=True)
        self.assertEqual(self.ids[A], self.ids[B])
        self.feed(BAD, 1, challenger=True)
        self.assertEqual(self.ids[A], self.ids[C])
        self.assertEqual(self.engine.events[-1]["required_confirmation_frames"], 5)

    def test_score_block(self):
        e = self.engine
        groups = {n[0]: [(n, [0, 0, 20, 50], 1.)] for n in (A, B)}
        for t in range(1, 15):
            ids, _ = e.step(t, groups, {("top", "hor"): np.array([[.99]])},
                            {"top": (100, 100), "hor": (100, 100)},
                            features={n: [1., 0.] for n in (A, B)})
        self.assertEqual(ids[A], ids[B])
        self.assertTrue(e.ledger[AB].stable)
        self.assertEqual(len(e.ledger[AB].memory.references), 6)


if __name__ == "__main__":
    unittest.main()
