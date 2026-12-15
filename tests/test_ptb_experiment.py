"""
Self-checks of the Penn Treebank experiment (experiments/ptb): the batched inside pass and the exact tree DP against
rbnet (no PTB data needed).
"""
import os
import sys
from unittest import TestCase

import torch

PTB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "ptb")


class TestPTBExperiment(TestCase):

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, PTB_DIR)
        cls.old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)

    @classmethod
    def tearDownClass(cls):
        torch.set_default_dtype(cls.old_dtype)
        sys.path.remove(PTB_DIR)

    def test_fast_inside_matches_rbnet(self):
        from fast_inside import check_against_rbnet
        for kwargs in [dict(), dict(dim=1, n_components=1, n=5)]:
            with self.subTest(**kwargs):
                max_diff, same_trees, grad_diff = check_against_rbnet(B=2, **kwargs)
                self.assertLess(max_diff, 1e-8)
                self.assertLess(grad_diff, 1e-8)
                self.assertEqual(same_trees, 2)

    def test_exact_dp_matches_masked_inside(self):
        from exact import check
        self.assertLess(check(n=5, B=2), 1e-8)
