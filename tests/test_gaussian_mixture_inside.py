import math
import os
import sys
from unittest import TestCase

import numpy as np
import torch
from torch.distributions import Independent, Normal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "neural_rbn"))
from ambiguity_testbeds import make_spec, sample, exact, LinearMixtureDecoder
from gaussian_mixture_inside import (gaussian_mixture_inside, batched_gaussian_mixture_inside, span_marginals,
                                     span_marginals_autograd, guided_importance_sampling)


class Term(torch.nn.Module):
    def __init__(self, std):
        super().__init__()
        self.std = std

    def forward(self, x):
        return Independent(Normal(x, torch.full_like(x, self.std)), 1)


class TestGaussianMixtureInside(TestCase):

    def test_exact_for_linear_models(self):
        rng = np.random.default_rng(0)
        for regime in ["unambiguous", "meaning", "structure", "both"]:
            spec = make_spec(regime, dim=2, noise=0.2)
            dec = LinearMixtureDecoder(spec).double()
            for _ in range(2):
                y, _ = sample(spec, 3, 4, rng)
                y = y.double()
                ref = exact(spec, y)
                ll, chart = gaussian_mixture_inside(y, Term(spec.term_std), dec, spec.terminal_prob,
                                                    n_components=None, iterations=0, return_chart=True)
                self.assertAlmostEqual(ll.item(), ref["log_likelihood"], places=5, msg=regime)
                marg = span_marginals(chart, len(y))
                marg_ad = span_marginals_autograd(y, Term(spec.term_std), dec, spec.terminal_prob, n_components=None,
                                                  iterations=0)
                for span, p in ref["span_marginals"].items():
                    self.assertAlmostEqual(marg.get(span, 0.), p, places=5, msg=(regime, span))
                    self.assertAlmostEqual(marg_ad[span], p, places=5, msg=(regime, span))

    def test_nonlinear_gradients(self):
        from rbnet.neural import ConditionalDiagGaussian, ConditionalMixtureDiagGaussian
        torch.manual_seed(0)
        term = ConditionalDiagGaussian(4, 3, hidden=(8,))
        binary = ConditionalMixtureDiagGaussian(4, 8, 2, hidden=(8,), residual=True)
        ll = gaussian_mixture_inside(torch.randn(4, 3), term, binary, 0.5, n_components=3, iterations=1)
        self.assertTrue(math.isfinite(ll.item()))
        ll.backward()
        for p in list(term.parameters()) + list(binary.parameters()):
            self.assertIsNotNone(p.grad)

    def test_merging_keeps_mass(self):
        rng = np.random.default_rng(1)
        spec = make_spec("structure", dim=2, noise=0.1)
        dec = LinearMixtureDecoder(spec).double()
        y, _ = sample(spec, 6, 6, rng)
        y = y.double()
        ref = exact(spec, y)["log_likelihood"]
        pruned = gaussian_mixture_inside(y, Term(spec.term_std), dec, spec.terminal_prob, n_components=4,
                                         iterations=0).item()
        merged = gaussian_mixture_inside(y, Term(spec.term_std), dec, spec.terminal_prob, n_components=4,
                                         iterations=0, merge_threshold=1.).item()
        self.assertLess(abs(merged - ref), abs(pruned - ref))
        self.assertLess(abs(merged - ref), 0.2)

    def test_merging_edge_cases(self):
        rng = np.random.default_rng(0)
        spec = make_spec("structure", dim=2, noise=0.1)
        dec = LinearMixtureDecoder(spec).double()
        y, _ = sample(spec, 4, 4, rng)
        y = y.double()
        ll = gaussian_mixture_inside(y, Term(spec.term_std), dec, 1.0, n_components=2, iterations=0,
                                     merge_threshold=1.)
        self.assertEqual(ll.item(), -math.inf)
        with self.assertRaises(ValueError):
            span_marginals_autograd(y, Term(spec.term_std), dec, 0.5, return_chart=True)

    def test_unobserved_leaf(self):
        rng = np.random.default_rng(3)
        for regime in ["meaning", "both"]:
            spec = make_spec(regime, dim=2)
            dec = LinearMixtureDecoder(spec).double()
            y, _ = sample(spec, 4, 4, rng)
            y = y.double()
            ref = exact(spec, y, unobserved=(3,))
            ll = gaussian_mixture_inside(y, Term(spec.term_std), dec, spec.terminal_prob, n_components=None,
                                         iterations=0, unobserved=(3,))
            self.assertAlmostEqual(ll.item(), ref["log_likelihood"], places=5)
            marg = span_marginals_autograd(y, Term(spec.term_std), dec, spec.terminal_prob, n_components=None,
                                           iterations=0, unobserved=(3,))
            for span, p in ref["span_marginals"].items():
                self.assertAlmostEqual(marg[span], p, places=5)

    def test_ambiguity_selection(self):
        from ambiguity_testbeds import select, ambiguity_stats
        rng = np.random.default_rng(0)
        spec = make_spec("both", dim=2)
        for y, _, st in select(spec, 2, 4, 5, rng, "pun"):
            self.assertGreaterEqual(min(st["p1"], st["p2"]), 0.3)
            self.assertEqual(st, ambiguity_stats(spec, y))

    def test_batched_matches_loop(self):
        from rbnet.neural import ConditionalDiagGaussian, ConditionalMixtureDiagGaussian
        rng = np.random.default_rng(0)
        spec = make_spec("both", dim=4)
        dec = LinearMixtureDecoder(spec).double()
        Y = torch.stack([sample(spec, 5, 5, rng)[0] for _ in range(3)]).double()
        for K in [2, 4]:
            a = torch.stack([gaussian_mixture_inside(y, Term(0.1), dec, 0.5, n_components=K, iterations=0) for y in Y])
            b = batched_gaussian_mixture_inside(Y, Term(0.1), dec, 0.5, n_components=K, iterations=0)
            torch.testing.assert_close(a, b)
        torch.manual_seed(0)
        t = ConditionalDiagGaussian(4, 3, hidden=(8,)).double()
        bd = ConditionalMixtureDiagGaussian(4, 8, 2, hidden=(8,), residual=True).double()
        Y = torch.randn(2, 4, 3, dtype=torch.float64)
        a = torch.stack([gaussian_mixture_inside(y, t, bd, 0.6, n_components=3, iterations=1) for y in Y])
        for checkpoint in [False, True]:
            b = batched_gaussian_mixture_inside(Y, t, bd, 0.6, n_components=3, iterations=1, checkpoint=checkpoint)
            torch.testing.assert_close(a, b)
            grads = torch.autograd.grad(b.sum(), list(bd.parameters()))
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_guided_importance_sampling(self):
        from rbnet.neural import ConditionalDiagGaussian, ConditionalMixtureDiagGaussian
        rng = np.random.default_rng(1)
        spec = make_spec("both", dim=2)
        dec = LinearMixtureDecoder(spec).double()
        gen = torch.Generator().manual_seed(0)
        for _ in range(2):
            y = sample(spec, 4, 4, rng)[0].double()
            ex = exact(spec, y)["log_likelihood"]
            # pruned chart: the mixture value is off, the unbiased estimate is not
            z, lw = guided_importance_sampling(y, Term(spec.term_std), dec, spec.terminal_prob, n_samples=4000,
                                               n_components=2, iterations=0, generator=gen)
            self.assertEqual(lw.shape, (4000,))
            self.assertAlmostEqual(z.item(), float(ex), delta=0.05)
        # span marginals (self-normalised) against the exact ones
        ref = exact(spec, y)["span_marginals"]
        _, _, marg = guided_importance_sampling(y, Term(spec.term_std), dec, spec.terminal_prob, n_samples=4000,
                                                n_components=4, generator=gen, return_span_marginals=True)
        for span in set(ref) | set(marg):
            self.assertAlmostEqual(marg.get(span, 0.), ref.get(span, 0.), delta=0.05)
        # nonlinear model: finite weights, and averages over independent runs agree
        torch.manual_seed(0)
        t = ConditionalDiagGaussian(3, 2, hidden=(8,)).double()
        bd = ConditionalMixtureDiagGaussian(3, 6, 2, hidden=(8,), residual=True).double()
        y = torch.randn(4, 2, dtype=torch.float64)
        z1, lw = guided_importance_sampling(y, t, bd, 0.5, n_samples=3000, n_components=3, generator=gen)
        z2, _ = guided_importance_sampling(y, t, bd, 0.5, n_samples=3000, n_components=3, generator=gen)
        self.assertTrue(torch.isfinite(lw).all())
        self.assertAlmostEqual(z1.item(), z2.item(), delta=0.2)


class TestPPTestbed(TestCase):

    def setUp(self):
        self._dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)

    def tearDown(self):
        torch.set_default_dtype(self._dtype)

    def test_exact_single_analysis(self):
        # "N V N" has one analysis: S -> NP VP, VP -> V NP; compare with the directly computed Gaussian
        from pp_testbed import make_pp_spec, exact_pp
        spec = make_pp_spec(dim=3, noise=0.3, term_std=0.1)
        D = 3
        A0L, A0R = spec.maps[0]
        A1L, A1R = spec.maps[1]
        s0, s1 = spec.noise[0][0], spec.noise[1][0]
        # y = G_x x + sum_e G_e e + h, with independent standard-normal x and noise terms
        I, Z = torch.eye(D), torch.zeros(D, D)
        blocks = [torch.cat([A0L, A1L @ A0R, A1R @ A0R]),                       # root latent
                  torch.cat([s0 * I, Z, Z]), torch.cat([Z, s0 * A1L, s0 * A1R]),  # S -> NP VP noise
                  torch.cat([Z, s1 * I, Z]), torch.cat([Z, Z, s1 * I]),           # VP -> V NP noise
                  spec.term_std * torch.eye(3 * D)]                               # word noise
        G = torch.cat(blocks, 1)
        h = torch.cat([spec.offsets["NP"], spec.offsets["V"], spec.offsets["NP"]])
        y = torch.randn(3, D) + h.reshape(3, D)
        lp = (2 * math.log(spec.term_prob["NP"]) + spec.rule_logp[1]
              + torch.distributions.MultivariateNormal(h, G @ G.T).log_prob(y.reshape(-1)).item())
        res = exact_pp(spec, y)
        self.assertAlmostEqual(res["log_likelihood"], lp, places=6)
        self.assertEqual(len(res["tree_log_posterior"]), 1)

    def test_calibrated(self):
        # the sampler and the exact posterior agree: E[p(true tree)] = E[sum_t p(t)^2]
        from pp_testbed import make_pp_spec, sample_pp, exact_pp
        spec = make_pp_spec(dim=4, pp_coupling=0.4)
        rng = np.random.default_rng(0)

        def strip(t):
            return t if isinstance(t[0], int) else (t[0], strip(t[1]), strip(t[2]))
        a, b = [], []
        for _ in range(60):
            y, tree = sample_pp(spec, 5, 5, rng)
            post = exact_pp(spec, y)["tree_log_posterior"]
            a.append(math.exp(post[strip(tree)]))
            b.append(sum(math.exp(2 * v) for v in post.values()))
        self.assertAlmostEqual(np.mean(a), np.mean(b), delta=0.1)


class TestTypedInside(TestCase):

    def setUp(self):
        self._dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)

    def tearDown(self):
        torch.set_default_dtype(self._dtype)

    def test_pp_exact(self):
        # with the true (linear) PP decoders and no pruning the typed pass is exact
        from pp_testbed import make_pp_spec, sample_pp, exact_pp
        from typed_gm import pp_typed_model, typed_gaussian_mixture_inside
        spec = make_pp_spec(dim=3, pp_coupling=0.5)._replace(prior_std=1.5)
        grammar, term, binary, D, P = pp_typed_model(spec)
        rng = np.random.default_rng(0)
        for length in (3, 5):
            y, _ = sample_pp(spec, length, length, rng)
            ll = typed_gaussian_mixture_inside(y, grammar, term, binary, D, P, n_components=None, iterations=1)
            self.assertAlmostEqual(ll.item(), exact_pp(spec, y)["log_likelihood"], places=6)
            for nc in (None, 2):
                # the batched pass gives the same chart as the loop
                ll, ch = typed_gaussian_mixture_inside(y, grammar, term, binary, D, P, n_components=nc,
                                                       return_chart=True)
                llb, chb = typed_gaussian_mixture_inside(y, grammar, term, binary, D, P, n_components=nc,
                                                         return_chart=True, batched=True)
                self.assertAlmostEqual(ll.item(), llb.item(), places=10)
                for span, cell in ch.items():
                    self.assertEqual(set(cell), set(chb[span]))
                    for t, m in cell.items():
                        torch.testing.assert_close(m.c.sort().values, chb[span][t].c.sort().values)

    def test_allowed_spans(self):
        # constraining the bracketing splits the likelihood exactly into the two attachments of "N V N P N"
        from pp_testbed import make_pp_spec, sample_pp, exact_pp
        from typed_gm import pp_typed_model, typed_gaussian_mixture_inside
        spec = make_pp_spec(dim=3, pp_coupling=0.5)
        grammar, term, binary, D, P = pp_typed_model(spec)
        y, _ = sample_pp(spec, 5, 5, np.random.default_rng(1))
        verb = {(1, 3), (3, 5), (1, 5), (0, 5)}         # [N [[V N] [P N]]]
        noun = {(2, 5), (3, 5), (1, 5), (0, 5)}         # [N [V [N [P N]]]]
        for batched in (False, True):
            ll = typed_gaussian_mixture_inside(y, grammar, term, binary, D, P, n_components=None, batched=batched)
            lv, ln = (typed_gaussian_mixture_inside(y, grammar, term, binary, D, P, n_components=None,
                                                    batched=batched, allowed_spans=a) for a in (verb, noun))
            self.assertAlmostEqual(torch.logaddexp(lv, ln).item(), ll.item(), places=8)
            ref = exact_pp(spec, y)["span_marginals"].get((2, 5), 0.)
            self.assertAlmostEqual(torch.sigmoid(ln - lv).item(), ref, places=6)

    def test_pcfg_limit(self):
        # emissions that ignore the latent: the typed pass is a plain PCFG inside pass
        from torch.distributions import Independent, Normal
        from pp_testbed import make_pp_spec
        from typed_gm import pp_typed_model, typed_gaussian_mixture_inside
        spec = make_pp_spec(dim=3)
        grammar, _, binary, D, _ = pp_typed_model(spec)
        K = grammar.n_types
        h = torch.randn(K, D)

        def term(x, t):
            return Independent(Normal(h[t].expand_as(x), torch.ones_like(x)), 1)
        y = torch.randn(5, D)
        ll = typed_gaussian_mixture_inside(y, grammar, term, binary, D, n_components=None, iterations=0)
        # plain CYK in log space
        n = y.shape[0]
        emit = Independent(Normal(h[None], torch.ones(1, K, D)), 1).log_prob(y[:, None])       # (n, K)
        beta = {(i, i + 1): grammar.term_logp + emit[i] for i in range(n)}
        bin_logp = torch.log1p(-grammar.term_logp.exp())      # -inf for always-terminal types (as the pass, up to 1e-12)
        for length in range(2, n + 1):
            for i in range(n - length + 1):
                k = i + length
                acc = torch.full((K,), -math.inf)
                for r, (t, tl, tr) in enumerate(grammar.rules):
                    for j in range(i + 1, k):
                        v = bin_logp[t] + grammar.rule_logp[r] + beta[(i, j)][tl] + beta[(j, k)][tr]
                        acc[t] = torch.logaddexp(acc[t], v)
                beta[(i, k)] = acc
        self.assertAlmostEqual(ll.item(), torch.logsumexp(grammar.root_logp + beta[(0, n)], 0).item(), places=6)

    def test_typed_importance_sampling(self):
        from pp_testbed import make_pp_spec, sample_pp, exact_pp
        from typed_gm import pp_typed_model, typed_guided_importance_sampling
        spec = make_pp_spec(dim=3, pp_coupling=0.5)._replace(prior_std=1.2)
        grammar, term, binary, D, P = pp_typed_model(spec)
        y, _ = sample_pp(spec, 5, 5, np.random.default_rng(0))
        ex = exact_pp(spec, y)
        gen = torch.Generator().manual_seed(0)
        z, lw, spans, typed = typed_guided_importance_sampling(y, grammar, term, binary, D, P, n_samples=4000,
                                                               generator=gen, n_components=4, iterations=1,
                                                               return_marginals=True)
        self.assertAlmostEqual(z.item(), ex["log_likelihood"], delta=0.05)
        for span in set(spans) | set(ex["span_marginals"]):
            self.assertAlmostEqual(spans.get(span, 0.), ex["span_marginals"].get(span, 0.), delta=0.05)
        # typed marginals: each span's types sum to its span marginal
        for span, p in spans.items():
            if span[1] - span[0] > 1:
                self.assertAlmostEqual(sum(v for (s, _), v in typed.items() if s == span), p, delta=1e-9)
        # tree posterior: same samples (same seed), sums to one, close to the exact posterior, and consistent with the
        # span marginals
        gen = torch.Generator().manual_seed(0)
        z2, _, spans2, _, trees = typed_guided_importance_sampling(y, grammar, term, binary, D, P, n_samples=4000,
                                                                   generator=gen, n_components=4, iterations=1,
                                                                   return_marginals=True, return_trees=True)
        self.assertEqual(z2.item(), z.item())
        self.assertAlmostEqual(sum(trees.values()), 1., delta=1e-9)
        for span, p in spans2.items():
            if span[1] - span[0] > 1:
                self.assertAlmostEqual(sum(q for tr, q in trees.items() if span in tr), p, delta=1e-9)
        from typed_train import tree_posterior_metrics
        tv, hit, cov = tree_posterior_metrics(trees, ex["tree_log_posterior"])
        self.assertLess(tv, 0.05)
        self.assertEqual(hit, 1.)
        self.assertGreater(cov, 0.99)
