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

    def test_training_subsample_reproducible(self):
        """analysis scripts reproduce the --max-train subsample (and hence the PCA projection) of a training run"""
        import pickle
        import tempfile
        import numpy as np
        from common import training_sentences, training_sentences_of_run, TRAIN_SECTIONS
        data = {sec: [dict(words=[f"w{i}"] * (2 + i % 5)) for i in range(30)] for sec in TRAIN_SECTIONS}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ptb.pkl")
            with open(path, "wb") as f:
                pickle.dump(data, f)
            # as in train.py: the subsample is the first use of the run's rng
            rng = np.random.default_rng(7)
            train = training_sentences(path, 2, 5, max_train=50, rng=rng)
            again = training_sentences_of_run(path, dict(min_len=2, max_len=5, max_train=50, seed=7))
            self.assertEqual(len(train), 50)
            self.assertEqual(train, again)
            self.assertNotEqual(train, training_sentences_of_run(path, dict(min_len=2, max_len=5, max_train=50,
                                                                             seed=8)))

    def test_sentence_f1_kim_convention(self):
        """sentence F1 as in Kim et al. (2019)'s eval.py, re-implemented here as the reference"""
        import numpy as np
        from common import BracketScore, right_branching, left_branching, random_tree

        def kim(gold, pred, n):
            # eval.py of harvardnlp/compound-pcfg: spans without the sentence span (and without single words, which
            # are not in its span lists)
            gold = {(s, e) for s, e in gold if e - s > 1 and (s, e) != (0, n)}
            pred = {(s, e) for s, e in pred if e - s > 1 and (s, e) != (0, n)}
            overlap = pred & gold
            prec = len(overlap) / (len(pred) + 1e-8)
            reca = len(overlap) / (len(gold) + 1e-8)
            if len(gold) == 0:
                reca = 1.
                if len(pred) == 0:
                    prec = 1.
            return 2 * prec * reca / (prec + reca + 1e-8)

        rng = np.random.default_rng(0)
        cases = [({(0, 2)}, right_branching(2), 2),                       # n=2: F1 = 1
                 ({(0, 4)}, right_branching(4), 4),                       # flat gold, n >= 3: F1 = 0
                 ({(0, 4), (1, 4)}, right_branching(4), 4),
                 ({(0, 5), (0, 2), (2, 5)}, left_branching(5), 5)]
        cases += [(random_tree(n, rng), random_tree(n, rng), n) for n in rng.integers(2, 12, 20)]
        sc = BracketScore()
        for gold, pred, n in cases:
            sc.add(gold, pred, n)
        ref = np.mean([kim(g, p, n) for g, p, n in cases])
        self.assertAlmostEqual(sc.result()["sentence_f1_kim"], ref, places=6)
        self.assertEqual(sc.result()["n_sentences_kim"], len(cases))
        # the other sentence F1 skips sentences without non-trivial gold spans (e.g. the first two cases)
        self.assertEqual(sc.result()["n_sentences"],
                         sum(any(e - s > 1 and (s, e) != (0, n) for s, e in g) for g, _, n in cases))

    def test_binarize(self):
        """binarized gold trees are binary and contain all gold spans"""
        import numpy as np
        from common import binarize, random_tree
        rng = np.random.default_rng(1)
        for n in range(1, 12):
            for _ in range(10):
                # n-ary tree: drop random internal spans of a random binary tree
                tree = {s for s in random_tree(n, rng) if s[1] - s[0] == 1 or s == (0, n) or rng.random() < 0.5}
                b = binarize(tree, n)
                self.assertTrue(tree <= b)
                self.assertEqual(len(b), 2 * n - 1)  # binary tree: n leaves, n - 1 internal nodes

    def test_neural_span_marginals(self):
        """span marginals from the particle ancestry = posterior-weighted average over the traced trees of all root
        particles"""
        from train_neural import span_marginals
        from rbnet.neural import ParticleRBN, batched_inside
        torch.manual_seed(0)
        model = ParticleRBN.neural(dim=3, obs_dim=2, hidden=(8,), n_particles=6)
        B, n = 3, 5
        _, charts = batched_inside(model, torch.randn(B, n, 2), return_charts=True)
        marg = span_marginals(model, charts)
        root = charts[-1]
        w = (root.log_w[:, 0] + model.prior.distribution().log_prob(root.x[:, 0])).softmax(-1)
        for b in range(B):
            ref = torch.zeros(n + 1, n + 1)

            def trace(start, end, i, weight):
                ref[start, end] += weight
                c = charts[end - start - 1]
                j = int(c.split[b, start, i])
                if j >= 0:
                    trace(start, j, int(c.left[b, start, i]), weight)
                    trace(j, end, int(c.right[b, start, i]), weight)
            for i in range(w.shape[1]):
                trace(0, n, i, float(w[b, i]))
            self.assertTrue(torch.allclose(marg[b], ref, atol=1e-10))
            # every root particle explains each word exactly once
            self.assertTrue(torch.allclose(marg[b].diagonal(1), torch.ones(n, dtype=marg.dtype)))
