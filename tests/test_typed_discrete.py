from functools import lru_cache
from unittest import TestCase

import torch

from experiments.neural_rbn.typed_discrete import DiscreteTypedRBN, combine, inside, mbr_trees, span_marginals


def random_grammar(n_nt, n_t, vocab, seed, independent=False, batch=None):
    gen = torch.Generator().manual_seed(seed)
    shape = () if batch is None else (batch,)
    s = n_nt + n_t

    def rand(*size):
        return torch.randn(*shape, *size, generator=gen, dtype=torch.double)

    emit = torch.randn(n_t, vocab, generator=gen, dtype=torch.double).log_softmax(-1)
    root = rand(n_nt).log_softmax(-1)
    if independent:
        rules = (rand(n_nt, s).log_softmax(-1), rand(n_nt, s).log_softmax(-1))
    else:
        rules = rand(n_nt, s * s).log_softmax(-1).view(*shape, n_nt, s, s)
    return emit, rules, root


def naive(term, rules, root, maximise=False, required=()):
    """Sum (or max) over all trees of one sentence by recursion in linear space; ``required`` spans must occur."""
    n, n_t = term.shape
    n_nt = rules.shape[0]
    rules, required = rules.exp(), set(required)
    agg = max if maximise else sum

    def crossing(i, j):
        return any(a < i < b < j or i < a < j < b for a, b in required)

    @lru_cache(None)
    def beta(i, j, a):
        if j - i == 1:
            return term[i, a - n_nt].exp().item() if a >= n_nt else 0.
        if a >= n_nt or crossing(i, j):
            return 0.
        return agg(rules[a, b, c].item() * beta(i, k, b) * beta(k, j, c)
                   for k in range(i + 1, j) for b in range(n_nt + n_t) for c in range(n_nt + n_t))

    return agg(root[a].exp().item() * beta(0, n, a) for a in range(n_nt))


class TestTypedDiscrete(TestCase):

    def setUp(self):
        self.words = torch.tensor([[0, 3, 1, 4, 2, 2], [4, 4, 0, 1, 3, 0]])

    def test_inside_matches_enumeration(self):
        emit, rules, root = random_grammar(3, 4, 5, seed=0)
        for n in range(2, 7):
            words = self.words[:, :n]
            term = emit.T[words]
            for maximise in (False, True):
                z = inside(term, rules, root, maximise=maximise)
                for b in range(2):
                    self.assertAlmostEqual(z[b].exp().item() / naive(term[b], rules, root, maximise), 1, places=9)

    def test_independent_children(self):
        emit, (left, right), root = random_grammar(3, 4, 5, seed=1, independent=True)
        full = left.unsqueeze(-1) + right.unsqueeze(-2)
        for n in range(2, 7):
            term = emit.T[self.words[:, :n]]
            for maximise in (False, True):
                self.assertTrue(torch.allclose(inside(term, (left, right), root, maximise=maximise),
                                               inside(term, full, root, maximise=maximise)))

    def test_batched_rules(self):
        for independent in (False, True):
            emit, rules, root = random_grammar(3, 4, 5, seed=2, independent=independent, batch=2)
            term = emit.T[self.words]
            for maximise in (False, True):
                z = inside(term, rules, root, maximise=maximise)
                for b in range(2):
                    single = tuple(r[b] for r in rules) if independent else rules[b]
                    self.assertTrue(torch.allclose(z[b], inside(term[b:b + 1], single, root[b], maximise=maximise)[0]))

    def test_chunked_maximum(self):
        gen = torch.Generator().manual_seed(0)
        x, w = torch.randn(2, 5, 7, generator=gen), torch.randn(4, 7, generator=gen)
        expected = (x.unsqueeze(-2) + w).max(-1).values
        for chunk in (1, 150, 10 ** 6):
            self.assertTrue(torch.equal(combine(x, w, maximise=True, chunk=chunk), expected))

    def test_marginals(self):
        emit, rules, root = random_grammar(3, 4, 5, seed=3)
        term = emit.T[self.words]
        z, marg = span_marginals(term, rules, root)
        n = term.shape[1]
        self.assertTrue(torch.allclose(marg[:, 0, n], torch.ones(2, dtype=torch.double)))
        self.assertTrue(torch.allclose(marg.sum((1, 2)), torch.full((2,), n - 1., dtype=torch.double)))
        for b in range(2):
            total = naive(term[b], rules, root)
            for i, j in ((0, 2), (1, 4), (2, 6), (3, 5)):
                with_span = naive(term[b], rules, root, required=[(i, j)])
                self.assertAlmostEqual(marg[b, i, j].item(), with_span / total, places=9)

    def test_best_tree(self):
        emit, rules, root = random_grammar(3, 4, 5, seed=4)
        term = emit.T[self.words]
        z, best = span_marginals(term, rules, root, maximise=True)
        n = term.shape[1]
        for b in range(2):
            spans = [tuple(s) for s in (best[b] > 0.5).nonzero().tolist()]
            self.assertEqual(len(spans), n - 1)
            self.assertAlmostEqual(naive(term[b], rules, root, maximise=True, required=spans) / z[b].exp().item(), 1,
                                   places=9)
            self.assertAlmostEqual(naive(term[b], rules, root, maximise=True) / z[b].exp().item(), 1, places=9)

    def test_mbr_tree(self):
        marg = torch.zeros(1, 4, 5)
        for i, j, p in ((0, 4, 1.), (0, 2, .6), (2, 4, .55), (1, 4, .4), (0, 3, .3)):
            marg[0, i, j] = p
        self.assertEqual(mbr_trees(marg), [{(0, 4), (0, 2), (2, 4)}])

    def test_model(self):
        torch.manual_seed(0)
        for rules in ("full", "independent"):
            model = DiscreteTypedRBN(5, n_phrasal=3, n_lexical=4, dim=8, rules=rules)
            emit, r, root = model.grammar()
            self.assertTrue(torch.allclose(emit.exp().sum(-1), torch.ones(4), atol=1e-5))
            self.assertTrue(torch.allclose(root.exp().sum(), torch.ones(()), atol=1e-5))
            if rules == "full":
                self.assertTrue(torch.allclose(r.exp().sum((1, 2)), torch.ones(3), atol=1e-5))
            else:
                for side in r:
                    self.assertEqual(side.shape, (3, 7))
                    self.assertTrue(torch.allclose(side.exp().sum(-1), torch.ones(3), atol=1e-5))
            ll = model(self.words)
            self.assertEqual(ll.shape, (2,))
            ll.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            for method in ("viterbi", "mbr"):
                z, trees = model.parse(self.words, method)
                self.assertTrue(torch.allclose(z, ll, atol=1e-5))
                for tree in trees:
                    self.assertEqual(len(tree), 5)
                    self.assertIn((0, 6), tree)

    def test_total_probability(self):
        # the likelihoods of all sentences of length 2 sum to the probability of a root with two lexical children
        emit, rules, root = random_grammar(2, 2, 3, seed=5)
        n_nt = 2
        p_tt = (root.exp()[:, None, None] * rules.exp())[:, n_nt:, n_nt:].sum().item()
        words = torch.cartesian_prod(torch.arange(3), torch.arange(3))
        self.assertAlmostEqual(inside(emit.T[words], rules, root).exp().sum().item(), p_tt, places=9)

    def test_single_precision(self):
        # peaked grammars: the shifted matrix product alone loses parents far below the best child pair
        for independent, scale, n_nt, n_t, n in ((False, 20., 6, 8, 12), (False, 60., 6, 8, 12),
                                                 (True, 80., 30, 60, 30)):
            gen = torch.Generator().manual_seed(6)
            s = n_nt + n_t
            emit = (scale * torch.randn(n_t, 10, generator=gen, dtype=torch.double)).log_softmax(-1)
            root = torch.randn(n_nt, generator=gen, dtype=torch.double).log_softmax(-1)
            if independent:
                rules = tuple((scale * torch.randn(n_nt, s, generator=gen, dtype=torch.double)).log_softmax(-1)
                              for _ in range(2))
            else:
                rules = (scale * torch.randn(n_nt, s * s, generator=gen, dtype=torch.double)
                         ).log_softmax(-1).view(n_nt, s, s)
            term = emit.T[torch.randint(10, (3, n), generator=gen)]
            single = tuple(r.float() for r in rules) if independent else rules.float()
            z, marg = span_marginals(term, rules, root)
            z32, marg32 = span_marginals(term.float(), single, root.float())
            self.assertTrue(torch.allclose(z32.double(), z, rtol=1e-4))
            self.assertTrue(torch.allclose(marg32.double(), marg, atol=1e-3))

    def test_flushed_subnormals(self):
        torch.set_flush_denormal(True)
        try:
            self.test_single_precision()
        finally:
            torch.set_flush_denormal(False)

    def test_independent_marginals(self):
        emit, (left, right), root = random_grammar(3, 4, 5, seed=7, independent=True)
        term = emit.T[self.words]
        full = left.unsqueeze(-1) + right.unsqueeze(-2)
        for maximise in (False, True):
            for a, b in zip(span_marginals(term, (left, right), root, maximise), span_marginals(term, full, root, maximise)):
                self.assertTrue(torch.allclose(a, b))


class TestInduce(TestCase):

    def test_f1(self):
        from experiments.neural_rbn.induce import branching, gold_spans, sentence_f1
        sentence = dict(ids=[0] * 5, spans={(0, 5), (0, 1), (1, 5), (3, 5)}, root_unary=False)
        self.assertEqual(gold_spans(sentence), {(1, 5), (3, 5)})
        self.assertEqual(gold_spans(dict(sentence, root_unary=True)), {(0, 5), (1, 5), (3, 5)})
        self.assertEqual(branching(5, True), {(1, 5), (2, 5), (3, 5)})
        self.assertEqual(branching(5, False), {(0, 2), (0, 3), (0, 4)})
        self.assertAlmostEqual(sentence_f1(branching(5, True), {(1, 5), (3, 5)}), 2 * (2 / 3) / (2 / 3 + 1))
        self.assertEqual(sentence_f1(set(), set()), 1.)  # length 2
        self.assertEqual(sentence_f1({(0, 2)}, set()), 0.)  # flat gold tree
        self.assertEqual(sentence_f1(set(), {(0, 2)}), 0.)

    def test_normalise(self):
        from experiments.neural_rbn.induce import normalise
        self.assertEqual([normalise(w) for w in ("The", "1,234.5", "mid-1990s", "3rd")], ["the", "N", "mid-Ns", "Nrd"])

    def test_sampler(self):
        from experiments.neural_rbn.induce import batches, sample_synthetic
        data, _, vocab = sample_synthetic(50, seed=0)
        for s in data:
            n = len(s["ids"])
            self.assertTrue(2 <= n <= 25 and max(s["ids"]) < len(vocab))
            self.assertEqual(len(s["spans"]), n - 1)
            self.assertIn((0, n), s["spans"])
        seen = 0
        for ids, batch in batches(data, 4, max_len=10, generator=torch.Generator().manual_seed(0)):
            self.assertEqual(ids.shape, (len(batch), len(batch[0]["ids"])))
            self.assertLessEqual(ids.shape[1], 10)
            seen += len(batch)
        self.assertEqual(seen, sum(len(s["ids"]) <= 10 for s in data))


class TestCombine(TestCase):

    def test_exact_recomputation(self):
        gen = torch.Generator().manual_seed(0)
        for shape in ((2, 5, 7), (2, 3, 5, 7)):
            for batched in (False, True):
                for chunk in (2 ** 26, 7):
                    x = (60 * torch.randn(*shape, generator=gen)).requires_grad_()
                    w = (60 * torch.randn(*((2,) if batched else ()), 4, 7, generator=gen)).log_softmax(-1)
                    w.requires_grad_()
                    ref_w = w.reshape(2, *([1] * (len(shape) - 2)), 4, 7) if batched else w
                    expected = torch.logsumexp(x.unsqueeze(-2) + ref_w, -1)
                    out = combine(x, w, chunk=chunk)
                    self.assertTrue(torch.allclose(out, expected, rtol=1e-5, atol=1e-4))
                    for a, b in zip(torch.autograd.grad(out.sum(), (x, w)),
                                    torch.autograd.grad(expected.sum(), (x, w))):
                        self.assertTrue(torch.allclose(a, b, atol=1e-4))


class TestSentenceLatent(TestCase):

    def test_model(self):
        torch.manual_seed(0)
        words = torch.tensor([[0, 3, 1, 4, 2, 2], [4, 4, 0, 1, 3, 0]])
        with self.assertRaises(ValueError):
            DiscreteTypedRBN(5, rules="independent", latent_dim=2)
        for rules in ("full",):
            model = DiscreteTypedRBN(5, n_phrasal=3, n_lexical=4, dim=8, rules=rules, latent_dim=2, encoder_dim=6)
            with torch.no_grad():
                model.posterior.bias.add_(torch.tensor([.5, -.3, -1., .4]))
            with self.assertRaises(ValueError):
                model.grammar()
            # normalised distributions that depend on the latent
            first, second = model.grammar(torch.randn(2, 2)), model.grammar(torch.randn(2, 2))
            emit, r, root = first
            self.assertEqual(emit.shape, (2, 4, 5))
            self.assertEqual(root.shape, (2, 3))
            self.assertTrue(torch.allclose(emit.exp().sum(-1), torch.ones(2, 4), atol=1e-5))
            self.assertTrue(torch.allclose(root.exp().sum(-1), torch.ones(2), atol=1e-5))
            for side in (r if rules == "independent" else (r.flatten(-2),)):
                self.assertTrue(torch.allclose(side.exp().sum(-1), torch.ones(2, 3), atol=1e-5))
            flat = [lambda g: g[0], lambda g: g[2], lambda g: g[1][0] if rules == "independent" else g[1],
                    lambda g: g[1][-1]]
            for part in flat:
                self.assertFalse(torch.allclose(part(first), part(second), atol=1e-4))
            # posterior, KL and word scores
            mean, log_var = model.infer(words)
            std = (.5 * log_var).exp()
            term, r, root, kl = model.charts(words)
            normal = torch.distributions.Normal
            expected = torch.distributions.kl_divergence(normal(mean, std), normal(0., 1.)).sum(-1)
            self.assertTrue(torch.allclose(kl, expected, atol=1e-6))
            for b in range(2):  # each sentence has its own grammar
                own = model.grammar(mean)[0][b]
                self.assertTrue(torch.allclose(term[b], own.T[words[b]], atol=1e-6))
                alone = model.charts(words[b:b + 1])
                self.assertTrue(torch.allclose(inside(term, r, root)[b], inside(*alone[:3])[0], atol=1e-5))
            # training mode: a sampled bound
            model.train()
            torch.manual_seed(1)
            bound = model(words)
            torch.manual_seed(1)
            z = mean + std * torch.randn_like(mean)
            emit, r_z, root_z = model.grammar(z)
            term_z = torch.stack([emit[b].T[words[b]] for b in range(2)])
            self.assertTrue(torch.allclose(bound, inside(term_z, r_z, root_z) - kl, atol=1e-5))
            self.assertFalse(torch.allclose(bound, model(words), atol=1e-6))
            bound.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            # parsing uses the mean in either mode; evaluation mode scores at the mean
            at_mean = inside(term, r, root) - kl
            for method in ("viterbi", "mbr"):
                value, trees = model.parse(words, method)
                self.assertTrue(torch.allclose(value, at_mean, atol=1e-5))
                self.assertTrue(all(len(tree) == 5 for tree in trees))
            model.eval()
            self.assertTrue(torch.allclose(model(words), at_mean, atol=1e-5))
            self.assertTrue(torch.allclose(model.parse(words)[0], at_mean, atol=1e-5))
