from unittest import TestCase
import math

import torch

from rbnet.neural import (ParticleSet, resample, ParticleRBN, exact_linear_gaussian_log_likelihood, enumerate_trees,
                          tree_spans)
from rbnet.gaussian import GaussianRBN


class TestResample(TestCase):

    def test_unbiased(self):
        torch.manual_seed(0)
        N, n = 50, 10
        x = torch.randn(N, 1)
        log_w = 3 * torch.randn(N)
        groups = torch.randint(4, (N,))
        z = torch.zeros(N, dtype=torch.long)
        ps = ParticleSet(x, log_w, z, z, z)
        f = lambda p: (p.log_w.exp() * p.x[:, 0] ** 2).sum()
        target = f(ps)
        for alpha, mpg in [(1., 1), (0.5, 2), (0., 1)]:
            est = torch.stack([f(resample(ps, n, groups=groups, alpha=alpha, min_per_group=mpg))
                               for _ in range(4000)]).mean()
            self.assertAlmostEqual(est.item() / target.item(), 1., delta=0.05)

    def test_sizes(self):
        z = torch.zeros(30, dtype=torch.long)
        ps = ParticleSet(torch.randn(30, 2), torch.randn(30), z, z, z)
        self.assertEqual(resample(ps, 7, groups=torch.arange(30) % 5, min_per_group=1).size, 7)
        self.assertEqual(resample(ps, 50).size, 30)
        # more groups than budget -> no stratification
        self.assertEqual(resample(ps, 7, groups=torch.arange(30)).size, 7)


class TestLinearGaussian(TestCase):

    def setUp(self):
        self.stds = dict(term_std=0.3, left_std=0.5, right_std=0.4)

    def test_exact_matches_gaussian_rbn(self):
        # for n <= 2 the moment-matching Gaussian RBN is exact
        torch.manual_seed(0)
        for n in [1, 2]:
            y = torch.randn(n, 2)
            g = GaussianRBN(dim=2, term_trans_sqrt_cov=0.3, left_non_term_sqrt_cov=0.5,
                            right_non_term_sqrt_cov=0.4, prior_sqrt_cov=1., reg=0.)
            self.assertAlmostEqual(exact_linear_gaussian_log_likelihood(y, **self.stds).item(),
                                   g.inside(y).item(), places=4)

    def test_enumerate_trees(self):
        for n, c in zip(range(1, 7), [1, 1, 2, 5, 14, 42]):
            self.assertEqual(len(enumerate_trees(0, n)), c)

    def test_particle_estimate(self):
        torch.manual_seed(1)
        model = ParticleRBN.linear_gaussian(2, n_particles=128, **self.stds)
        for _ in range(2):
            y = model.sample(min_len=3, max_len=5)[0]
            exact = exact_linear_gaussian_log_likelihood(y, **self.stds)
            with torch.no_grad():
                est = torch.stack([model.inside(y) for _ in range(20)])
            self.assertAlmostEqual((torch.logsumexp(est, 0) - math.log(20)).item(), exact.item(), delta=0.15)


class TestNeural(TestCase):

    def test_gradients_and_trees(self):
        torch.manual_seed(0)
        model = ParticleRBN.neural(dim=2, hidden=(16,), n_particles=8)
        y = torch.randn(5, 2)
        ll = model.inside(y)
        self.assertTrue(torch.isfinite(ll))
        ll.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        tree = model.sample_tree()
        self.assertEqual(tree[0], (0, 5))
        self.assertEqual(len(tree_spans(tree)), 4)  # binary tree over 5 leaves has 4 internal nodes
        self.assertAlmostEqual(model.split_posterior().sum().item(), 1., places=5)
