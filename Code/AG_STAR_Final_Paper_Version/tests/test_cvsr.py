"""Small deterministic checks for the CVSR training targets."""

import unittest

import torch

from ag_star.models.cvsr import local_agreement, rankings


class CVSRTests(unittest.TestCase):
    def test_local_agreement_requires_both_views(self):
        scores = torch.tensor([[1.0, 0.9], [0.2, 0.3]])
        expected = torch.tensor([[True, True], [False, False]])
        self.assertTrue(torch.equal(local_agreement(scores), expected))

    def test_best_rival_excludes_unlabelled_candidates(self):
        scores = torch.tensor([[0.1, 0.3, 0.9, 0.5], [0.9, 0.1, 0.2, 0.8]])
        positive = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]])
        negative = torch.tensor([[0., 1., 0., 1.], [0., 0., 0., 0.]])
        rows, matches, rivals = rankings(scores, positive, negative)
        self.assertEqual((rows.tolist(), matches.tolist(), rivals.tolist()), ([0], [0], [3]))
