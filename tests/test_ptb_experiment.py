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
        """sentence/corpus F1 as computed by Kim et al. (2019)'s eval.py (compound-pcfg), re-implemented here from
        the raw trees: post-order list of all non-unit constituent spans (with duplicates from unary chains), of which
        only the last element (a copy of the sentence span) is dropped"""
        import numpy as np
        from common import BracketScore, right_branching, left_branching, random_tree
        from prepare_data import parse_trees, extract, PUNCT_TAGS

        def kim_gold(tree):
            spans, pos = [], 0

            def visit(node):
                nonlocal pos
                label, children = node[0], node[1:]
                if len(children) == 1 and isinstance(children[0], str):
                    if label != "-NONE-" and label not in PUNCT_TAGS:
                        pos += 1
                    return
                start = pos
                for c in children:
                    visit(c)
                if pos - start > 1:
                    spans.append((start, pos))
            visit(tree if tree[0] else tree[1])
            return set(spans[:-1])

        def kim_f1(gold, pred, n):
            pred = {(s, e) for s, e in pred if e - s > 1 and (s, e) != (0, n)}
            overlap = pred & gold
            prec = len(overlap) / (len(pred) + 1e-8)
            reca = len(overlap) / (len(gold) + 1e-8)
            if len(gold) == 0:
                reca = 1.
                if len(pred) == 0:
                    prec = 1.
            return 2 * prec * reca / (prec + reca + 1e-8), len(overlap), len(pred), len(gold)

        def random_ptb(n, rng):
            """random n-ary tree over n words with unary chains, punctuation and empty elements"""
            def rec(s, e):
                if e - s == 1:
                    leaf = f"(NN w{s})"
                    if rng.random() < 0.2:
                        leaf = f"(X {leaf} (. .))"
                    return leaf
                k = int(rng.integers(s + 1, e))
                kids = [rec(s, k), rec(k, e)]
                if rng.random() < 0.2:
                    kids.insert(0, "(-NONE- *T*)")
                node = f"(A {' '.join(kids)})"
                return f"(U {node})" if rng.random() < 0.3 else node
            return f"( {rec(0, n)} )"

        rng = np.random.default_rng(0)
        texts = ["( (S (NP (DT the) (NN dog))) )",                        # unary root, n=2: Kim F1 = 0
                 "( (S (NP-SBJ (-NONE- *)) (VP (VB go) (NP (DT the) (NN way)))) )",  # unary root after -NONE-
                 "( (S (NP (DT the) (NN dog)) (VP (VBZ barks)) (. .)) )",
                 "( (NP (DT the) (NN dog)) )",                            # n=2, no unary: F1 = 1
                 "( (S (NN a) (NN b) (NN c)) )"]                         # flat, n=3: F1 = 0
        texts += [random_ptb(int(n), rng) for n in rng.integers(1, 10, 40)]
        sc = BracketScore()
        ref, tp, n_pred, n_gold = [], 0, 0, 0
        for text in texts:
            tree = parse_trees(text)[0]
            words, _, spans, root_unary = extract(tree)
            n = len(words)
            for pred in (right_branching(n), left_branching(n), random_tree(n, rng)):
                sc.add(spans, pred, n, root_unary=root_unary)
                if n > 1:
                    f, o, p_, g = kim_f1(kim_gold(tree), pred, n)
                    ref.append(f)
                    tp, n_pred, n_gold = tp + o, n_pred + p_, n_gold + g
        res = sc.result()
        self.assertAlmostEqual(res["sentence_f1_kim"], np.mean(ref), places=6)
        p, r = tp / n_pred, tp / n_gold
        self.assertAlmostEqual(res["corpus_f1_kim"], 2 * p * r / (p + r), places=9)
        self.assertEqual(res["n_sentences_kim"], len(ref))
        # the unary-root example with n=2 scores 0, the plain one 1
        s1 = BracketScore()
        s1.add(*extract(parse_trees(texts[0])[0])[2:3], {(0, 2)}, 2, root_unary=True)
        self.assertEqual(s1.result()["sentence_f1_kim"], 0.)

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

    def test_corruptions(self):
        """corruptions differ from the original; same-length kinds keep the length; span transforms are as specified"""
        import numpy as np
        from corrupt import KINDS, SAME_LENGTH_KINDS, corrupt, span_transforms, move
        rng = np.random.default_rng(0)
        pool = [[f"p{k}_{i}" for i in range(int(rng.integers(1, 12)))] for k in range(20)]
        for n in range(1, 12):
            seq = [f"w{i}" for i in range(n)]
            for kind in KINDS:
                for _ in range(20):
                    c = corrupt(seq, rng, kind, pool, same_length=kind in SAME_LENGTH_KINDS)
                    if c is None:
                        self.assertTrue(n < 2)
                        continue
                    self.assertNotEqual(c, seq)
                    if kind in SAME_LENGTH_KINDS:
                        self.assertEqual(len(c), n)
                    if kind in ("swap", "move", "word_swap"):
                        self.assertEqual(sorted(c), sorted(seq))
                    if kind == "drop":
                        self.assertTrue(0 < len(c) < n)
                    if kind == "substitute":  # part of the original always remains
                        self.assertTrue(any(w in seq for w in c))
        seq = list("abcdef")
        self.assertEqual(move(seq, 2, 4, 0), list("cdabef"))
        self.assertEqual(move(seq, 2, 4, 4), list("abefcd"))
        self.assertEqual(span_transforms(seq, 2, 4, rng, pool=None),
                         dict(front=[list("cdabef")], end=[list("abefcd")], drop=[list("abef")], swap=[list("abdcef")]))
        # spans at the edges: no identity moves
        self.assertEqual(span_transforms(seq, 0, 3, rng, pool=None),
                         dict(end=[list("defabc")], drop=[list("def")], swap=[list("bcadef"), list("cabdef")]))
        subs = span_transforms(seq, 1, 3, rng, pool=[list("xyz")], n_substitutes=3)["substitute"]
        self.assertEqual(len(subs), 3)
        self.assertTrue(all(len(t) == 6 and t[0] == "a" and t[3:] == list("def") for t in subs))
        # embedding vectors work as items too
        vecs = [np.full(3, float(i)) for i in range(5)]
        c = corrupt(vecs, rng, "move", None)
        self.assertEqual(len(c), 5)

    def test_max_score_tree(self):
        """CKY over span scores finds the best binary tree (brute force over all trees)"""
        import numpy as np
        from common import max_score_tree
        from rbnet.neural import enumerate_trees, tree_spans
        rng = np.random.default_rng(0)
        for n in range(1, 7):
            S = rng.normal(size=(n + 1, n + 1))
            best = max(sum(S[s] for s in tree_spans(t) | {(0, n)} if s[1] - s[0] > 1) for t in enumerate_trees(0, n))
            tree = max_score_tree(S, n)
            self.assertEqual(len(tree), 2 * n - 1)
            self.assertAlmostEqual(sum(S[s] for s in tree if s[1] - s[0] > 1), best)
