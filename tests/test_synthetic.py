from unittest import TestCase

import numpy as np
import torch

from rbnet.gaussian import GaussianRBN
from rbnet.synthetic import (sample_sequence, hierarchical_clustering, cpd_hc_tree, tree_scores, PRETRAINED_PARAMS,
                             NOISE_LEVELS)


def is_valid_tree(tree, n):
    """Binary tree over [0, n] whose leaves partition the sequence."""
    leaves = sorted(node for node, children in tree.items() if not children)
    if leaves[0][0] != 0 or leaves[-1][1] != n or any(a[1] != b[0] for a, b in zip(leaves[:-1], leaves[1:])):
        return False
    for (start, end), children in tree.items():
        if children:
            (ls, le), (rs, re) = children
            if (ls, le, re) != (start, rs, end) or (ls, le) not in tree or (rs, re) not in tree:
                return False
    return (0, n) in tree


class TestSynthetic(TestCase):

    def test_sample_sequence(self):
        rng = np.random.default_rng(0)
        for noise in NOISE_LEVELS:
            data, tree = sample_sequence(noise, rng=rng)
            self.assertEqual(data.shape[1], 3)
            self.assertTrue(50 <= len(data) <= 55)
            self.assertTrue(is_valid_tree(tree, len(data)))
            # the root always splits
            self.assertEqual(len(tree[(0, len(data))]), 2)
            # observations within a segment only differ by noise
            for (start, end), children in tree.items():
                if not children:
                    self.assertLess(np.abs(data[start:end] - data[start:end].mean(axis=0)).max(), 6 * noise)

    def test_hierarchical_clustering(self):
        data = np.array([[0.], [0.1], [5.], [5.2], [1.]])
        tree = hierarchical_clustering(data)
        self.assertTrue(is_valid_tree(tree, 5))
        self.assertEqual(tree[(0, 2)], [(0, 1), (1, 2)])
        self.assertEqual(tree[(2, 4)], [(2, 3), (3, 4)])
        tree = hierarchical_clustering(data, change_points=[2, 4])
        self.assertEqual(set(tree), {(0, 2), (2, 4), (4, 5), (0, 5), (2, 5)})

    def test_tree_scores(self):
        actual = {(0, 4): [(0, 2), (2, 4)], (0, 2): [], (2, 4): []}
        self.assertEqual(tree_scores(actual, actual), (1., 1., 1.))
        estimated = {(0, 4): [(0, 1), (1, 4)], (0, 1): [], (1, 4): []}
        np.testing.assert_allclose(tree_scores(actual, estimated), (1 / 3, 1 / 3, 1 / 3))
        probs = np.zeros((5, 5))
        probs[0, 4] = probs[0, 2] = 1
        probs[2, 4] = probs[1, 3] = 0.5
        np.testing.assert_allclose(tree_scores(actual, probs), (2.5 / 3, 2.5 / 3, 2.5 / 3))

    def test_tree_induction(self):
        """RBN with the paper's parameters recovers most of a low-noise tree and beats the baseline on average."""
        rng = np.random.default_rng(1)
        rbn_f1, hc_f1 = [], []
        for _ in range(2):
            # shorter sequences than in the paper (50-55) to keep the test fast
            data, tree = sample_sequence(0.01, rng=rng, min_length=20, max_length=25)
            rbn = GaussianRBN(dim=3, **PRETRAINED_PARAMS[0.01])
            with torch.no_grad():
                rbn.inside(torch.as_tensor(data, dtype=torch.get_default_dtype()))
            rbn_tree, _ = rbn.max_tree()
            self.assertTrue(is_valid_tree(rbn_tree, len(data)))
            rbn_f1.append(tree_scores(tree, rbn_tree)[2])
            hc_f1.append(tree_scores(tree, cpd_hc_tree(data, 0.01)[0])[2])
        self.assertGreater(np.mean(rbn_f1), 0.7)
        self.assertGreaterEqual(np.mean(rbn_f1), np.mean(hc_f1))
