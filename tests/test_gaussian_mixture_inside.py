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
