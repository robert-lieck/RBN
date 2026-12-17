from unittest import TestCase

import math
import numpy as np
import torch
from numpy.testing import assert_array_equal

from rbnet.util import normalize_non_zero as rbn_normalize_non_zero, TupleTMap
from pyulib import normalize_non_zero as pyulib_normalize_non_zero


class TestUtil(TestCase):
    def test_normalize_non_zero(self):
        # test code equality against https://github.com/robert-lieck/pyulib
        self.assertEqual(rbn_normalize_non_zero.__code__.co_code,
                         pyulib_normalize_non_zero.__code__.co_code)

    def test_tuple_map(self):
        s = TupleTMap.size_from_n(3)
        ttmap = TupleTMap((np.zeros((s, 2)), np.zeros((s, 3))))
        ttmap[0, 2] = [1, 2], [3, 4, 5]
        assert_array_equal(ttmap.arr[0], [[0, 0], [1, 2], [0, 0], [0, 0], [0, 0], [0, 0]])
        assert_array_equal(ttmap.arr[1], [[0, 0, 0], [3, 4, 5], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])

        ttmap = TupleTMap(([0, 1, 2], [3, 4, 5]))
        # for p in ttmap.pretty():
        #     print(p)
        self.assertEqual(ttmap.pretty(), ("""   ╱╲   \n"""
                                          """  ╱ 0╲  \n"""
                                          """ ╱╲  ╱╲ \n"""
                                          """╱ 1╲╱ 2╲""",
                                          """   ╱╲   \n"""
                                          """  ╱ 3╲  \n"""
                                          """ ╱╲  ╱╲ \n"""
                                          """╱ 4╲╱ 5╲"""))

class TestProbability(TestCase):

    def test_values_and_normalisation(self):
        import torch
        from rbnet.util import Probability, Prob, LogProb
        w = torch.tensor([[1., 2.], [3., 0.], [4., 6.]])
        for cls in [Prob, LogProb]:
            for dim, norm in [(None, w.sum()), (0, w.sum(dim=0, keepdim=True)), ((1,), w.sum(dim=1, keepdim=True))]:
                prob = cls(p=w, dim=dim)
                torch.testing.assert_close(prob.p, w / norm)
                torch.testing.assert_close(prob.log_p.exp(), w / norm)
                # init from log_p gives the same
                torch.testing.assert_close(cls(log_p=torch.log(w), dim=dim).p, w / norm)
        # exactly one of p and log_p
        with self.assertRaises(ValueError):
            Probability()
        with self.assertRaises(ValueError):
            Probability(p=[0.5, 0.5], log_p=[0., 0.])
        with self.assertRaises(ValueError):
            Probability(p=[-0.5, 1.5])
        with self.assertRaises(RuntimeError):
            Probability(p=[[0., 0.], [1., 1.]], dim=1)

    def test_gradient_vanishes_at_mle(self):
        """
        For log-likelihood sum_i c_i log p_i, the maximum is at p = c / sum(c); the gradient w.r.t. the underlying
        parameter has to vanish there (this failed for the old LogProb, whose probabilities therefore drifted).
        """
        import torch
        from rbnet.util import Prob, LogProb
        counts = torch.tensor([5., 4., 1.])
        for cls in [Prob, LogProb]:
            prob = cls(p=counts / counts.sum())
            (counts * prob.log_p).sum().backward()
            torch.testing.assert_close(prob.parameter.grad, torch.zeros(3), atol=1e-5, rtol=0)

    def test_gradient_descent_converges_to_mle(self):
        import torch
        from rbnet.util import Prob, LogProb
        counts = torch.tensor([[5., 4., 1.], [1., 1., 8.]])
        target = counts / counts.sum(dim=1, keepdim=True)
        for cls in [Prob, LogProb]:
            prob = cls(p=torch.ones(2, 3), dim=1)
            opt = torch.optim.Adam(prob.parameters(), lr=0.05)
            for _ in range(500):
                opt.zero_grad()
                (-(counts * prob.log_p).sum()).backward()
                opt.step()
                prob.enforce_constraints()
            torch.testing.assert_close(prob.p.detach(), target, atol=1e-3, rtol=0)

    def test_zeros(self):
        import torch
        from rbnet.util import Prob, LogProb
        p = torch.tensor([0.5, 0., 0.5])
        for cls in [Prob, LogProb]:
            prob = cls(p=p)
            opt = torch.optim.SGD(prob.parameters(), lr=0.1)
            for _ in range(10):
                opt.zero_grad()
                (-prob.p[1] - prob.p[0]).backward()
                opt.step()
                prob.enforce_constraints()
            self.assertTrue(torch.all(torch.isfinite(prob.p)))
            self.assertAlmostEqual(float(prob.p.sum()), 1., places=6)
        # in log space, an initial zero stays zero
        self.assertEqual(float(prob.p[1]), 0.)
        # in linear space, clipping can make probabilities exactly zero
        prob = Prob(p=[0.5, 0.5])
        opt = torch.optim.SGD(prob.parameters(), lr=1.)
        opt.zero_grad()
        (-prob.p[0]).backward()
        opt.step()
        prob.enforce_constraints()
        self.assertEqual(float(prob.p[1]), 0.)
        self.assertEqual(float(prob.p[0]), 1.)

    def test_log_space_converges_without_projection(self):
        """LogProb needs no enforce_constraints: plain Adam converges to the MLE and the gradient vanishes there"""
        import torch
        from rbnet.util import LogProb
        counts = torch.tensor([[5., 4., 1.], [1., 1., 8.]], dtype=torch.float64)
        target = counts / counts.sum(dim=1, keepdim=True)
        prob = LogProb(p=torch.ones(2, 3, dtype=torch.float64), dim=1)
        opt = torch.optim.Adam(prob.parameters(), lr=0.05)
        for _ in range(1000):
            opt.zero_grad()
            (-(counts * prob.log_p).sum()).backward()
            opt.step()
        torch.testing.assert_close(prob.p.detach(), target, atol=1e-4, rtol=0)
        opt.zero_grad()
        (-(counts * prob.log_p).sum()).backward()
        self.assertLess(prob.parameter.grad.abs().max().item(), 1e-3)

    def test_zero_probability_gradients(self):
        """log_p of a zero probability is -inf with zero (not NaN) gradient, also behind logsumexp"""
        import torch
        from rbnet.util import Prob, LogProb
        x = torch.tensor([0.3, -1., 2.])
        for cls in [Prob, LogProb]:
            prob = cls(p=[0.5, 0., 0.5])
            torch.logsumexp(prob.log_p + x, dim=0).backward()
            self.assertTrue(torch.all(torch.isfinite(prob.parameter.grad)), msg=cls.__name__)
            self.assertTrue(torch.isneginf(prob.log_p[1]))

    def test_all_zero_distribution(self):
        """with raise_zero_norms=False, an all-zero distribution stays zero instead of becoming NaN"""
        import torch
        from rbnet.util import Prob, LogProb
        for cls in [Prob, LogProb]:
            prob = cls(p=[[0., 0.], [1., 1.]], dim=1, raise_zero_norms=False)
            self.assertFalse(torch.any(torch.isnan(prob.p)), msg=cls.__name__)
            self.assertFalse(torch.any(torch.isnan(prob.log_p)), msg=cls.__name__)
            torch.testing.assert_close(prob.p[0], torch.zeros(2))
            torch.testing.assert_close(prob.p[1], torch.full((2,), 0.5))
            # gradients stay finite, and an optimiser step keeps the zero row zero
            opt = torch.optim.Adam(prob.parameters(), lr=0.1)
            opt.zero_grad()
            (-prob.log_p[1, 0]).backward()
            self.assertTrue(torch.all(torch.isfinite(prob.parameter.grad)), msg=cls.__name__)
            opt.step()
            prob.enforce_constraints()
            torch.testing.assert_close(prob.p[0].detach(), torch.zeros(2))

    def test_linear_space_needs_clipping(self):
        """Prob: normalisation is in-graph, non-negativity is enforced by enforce_constraints"""
        import torch
        from rbnet.util import Prob
        prob = Prob(p=[0.5, 0.5])
        opt = torch.optim.SGD(prob.parameters(), lr=3.)
        opt.zero_grad()
        (-prob.p[0]).backward()
        opt.step()
        self.assertAlmostEqual(float(prob.p.sum()), 1., places=6)
        prob.enforce_constraints()
        self.assertTrue(torch.all(prob.p >= 0))

    def test_legacy_state_dict_and_signature(self):
        """state dicts with the old parameter names load; Prob keeps its old positional signature"""
        import torch
        from rbnet.util import Prob, LogProb
        p = torch.tensor([[0.2, 0.8], [0.6, 0.4]])
        prob = Prob(p, 1)
        self.assertEqual(prob.dim, (1,))
        prob.load_state_dict({"p": p.flip(1)})
        torch.testing.assert_close(prob.p.detach(), p.flip(1))
        log_prob = LogProb(p=p, dim=1)
        log_prob.load_state_dict({"log_p": p.flip(1).log()})
        torch.testing.assert_close(log_prob.p.detach(), p.flip(1))


class TestLogHelpers(TestCase):

    def test_log_sum_exp(self):
        from rbnet.util import log_sum_exp
        t = torch.tensor([[-math.inf, -math.inf], [0., -1.]], requires_grad=True)
        out = log_sum_exp(t, dim=1)
        self.assertTrue(torch.isneginf(out[0]))
        torch.testing.assert_close(out[1], torch.logsumexp(t[1], dim=0))
        out.sum().backward()
        self.assertFalse(torch.any(torch.isnan(t.grad)))
        torch.testing.assert_close(t.grad[0], torch.zeros(2))
        x = torch.randn(2, 3, 4)
        for dim in [0, -1, (0, 2), (1, -1)]:
            torch.testing.assert_close(log_sum_exp(x, dim), torch.logsumexp(x, dim))

    def test_log1mexp(self):
        from rbnet.util import log1mexp
        p = torch.tensor([0., 1e-30, 0.3, 0.9, 1 - 1e-12, 1.], dtype=torch.float64)
        torch.testing.assert_close(log1mexp(p.log()), torch.log1p(-p))
        # finite gradients on both sides of the branch point, also close to p = 1
        log_p = torch.tensor([-1e-12, -0.5, -0.8, -50.], dtype=torch.float64, requires_grad=True)
        log1mexp(log_p).sum().backward()
        torch.testing.assert_close(log_p.grad, -1 / torch.expm1(-log_p.detach()))
