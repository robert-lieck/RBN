import math
import os
import sys
from unittest import TestCase

import numpy as np
import torch
from torch.distributions import Independent, Normal

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "neural_rbn"))
from ambiguity_testbeds import make_spec, sample, exact, LinearMixtureDecoder
from gaussian_mixture_inside import gaussian_mixture_inside, span_marginals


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
                for span, p in ref["span_marginals"].items():
                    self.assertAlmostEqual(marg.get(span, 0.), p, places=5, msg=(regime, span))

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
