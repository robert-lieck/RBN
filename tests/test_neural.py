from unittest import TestCase
import math

import numpy as np
import torch

from rbnet.neural import (ParticleSet, resample, ParticleRBN, exact_linear_gaussian_log_likelihood, enumerate_trees,
                          tree_spans, SignFlipGaussian, ConditionalMixtureDiagGaussian)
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


class TestSignFlipAndSleep(TestCase):

    def test_flip_exact(self):
        torch.manual_seed(0)
        y = torch.randn(4, 2)
        stds = dict(term_std=0.3, left_std=0.5, right_std=0.4)
        self.assertAlmostEqual(exact_linear_gaussian_log_likelihood(y, **stds).item(),
                               exact_linear_gaussian_log_likelihood(y, flip_prob=1e-12, **stds).item(), places=4)
        # particle estimate with the exact local proposal matches the exact likelihood
        model = ParticleRBN.linear_gaussian(2, n_particles=128, **stds)
        term = model._cells[0].terminal_transition
        term.decoder = SignFlipGaussian(2, 0.3, 0.3)
        term.encoder = SignFlipGaussian(2, 0.3, 0.3)
        y = model.sample(4, 4)[0]
        exact = exact_linear_gaussian_log_likelihood(y, flip_prob=0.3, **stds)
        with torch.no_grad():
            est = torch.stack([model.inside(y) for _ in range(20)])
        self.assertAlmostEqual((torch.logsumexp(est, 0) - math.log(20)).item(), exact.item(), delta=0.15)

    def test_sleep_loss(self):
        torch.manual_seed(0)
        model = ParticleRBN.neural(dim=2, hidden=(16,), n_particles=8)
        model._cells[0].terminal_transition.encoder = ConditionalMixtureDiagGaussian(2, 2, 3, hidden=(16,))
        loss = model.sleep_loss(n_samples=3, max_len=6)
        loss.backward()
        cell = model._cells[0]
        for enc in (cell.terminal_transition.encoder, cell.binary_transition.encoder):
            self.assertTrue(all(p.grad is not None for p in enc.parameters()))
        for dec in (cell.terminal_transition.decoder, cell.binary_transition.decoder):
            self.assertTrue(all(p.grad is None for p in dec.parameters()))
        # mixture encoder works as a proposal
        self.assertTrue(torch.isfinite(model.inside(torch.randn(4, 2))))


class TestReviewFixes(TestCase):

    def test_resample_rejects_nan(self):
        z = torch.zeros(5, dtype=torch.long)
        for bad in [math.nan, math.inf]:
            log_w = torch.tensor([0., 1., bad, -1., 0.5])
            with self.assertRaises(RuntimeError):
                resample(ParticleSet(torch.randn(5, 1), log_w, z, z, z), 2)
        # -inf (zero weight) is fine and dropped
        log_w = torch.tensor([0., 1., -math.inf, -1., 0.5])
        self.assertEqual(resample(ParticleSet(torch.randn(5, 1), log_w, z, z, z), 2).size, 2)

    def test_pairing_variants_unbiased(self):
        """the likelihood estimate is unbiased for all pairing variants (pairs_factor, all_pairs)"""
        torch.manual_seed(0)
        stds = dict(term_std=0.3, left_std=0.5, right_std=0.4)
        y = torch.randn(3, 2)
        exact = exact_linear_gaussian_log_likelihood(y, **stds).item()
        for kwargs in [dict(pairs_factor=3), dict(all_pairs=True)]:
            with self.subTest(**kwargs):
                model = ParticleRBN.linear_gaussian(2, n_particles=16, **stds)
                model._cells[0].binary_transition.pairs_factor = kwargs.get("pairs_factor", 1)
                model._cells[0].binary_transition.all_pairs = kwargs.get("all_pairs", False)
                with torch.no_grad():
                    est = torch.stack([model.inside(y) for _ in range(200)])
                self.assertAlmostEqual((torch.logsumexp(est, 0) - math.log(len(est))).item(), exact, delta=0.15)

    def test_analytic_reference_is_fixed(self):
        model = ParticleRBN.linear_gaussian(2, term_std=0.3, left_std=0.5, right_std=0.4)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_mixture_encoder_gets_no_iwae_gradient(self):
        """mixture samples are not reparameterised: the bound gives no (wrong) gradient to such encoders"""
        torch.manual_seed(0)
        model = ParticleRBN.neural(dim=2, hidden=(16,), n_particles=8)
        cell = model._cells[0]
        cell.terminal_transition.encoder = ConditionalMixtureDiagGaussian(2, 2, 2, hidden=(16,))
        model.inside(torch.randn(4, 2)).backward()
        for p in cell.terminal_transition.encoder.parameters():
            self.assertTrue(p.grad is None or torch.all(p.grad == 0))
        self.assertTrue(any(p.grad is not None and torch.any(p.grad != 0)
                            for p in cell.terminal_transition.decoder.parameters()))

    def test_float64(self):
        torch.manual_seed(0)
        model = ParticleRBN.neural(dim=2, hidden=(16,), n_particles=8).double()
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            ll = model.inside(torch.randn(4, 2))
        finally:
            torch.set_default_dtype(old)
        self.assertEqual(ll.dtype, torch.float64)
        self.assertEqual(model.split_posterior().dtype, torch.float64)


class TestBatched(TestCase):

    def test_batched_resample_unbiased(self):
        from rbnet.neural import BatchedChart, batched_resample
        torch.manual_seed(0)
        B, C, G, P, K = 2, 3, 3, 8, 6
        x = torch.randn(B, C, G * P, 1)
        log_w = 2 * torch.randn(B, C, G * P)
        z = torch.zeros(B, C, G * P, dtype=torch.long)
        pool = BatchedChart(x, log_w, z, z, z)
        target = (log_w.exp() * x[..., 0] ** 2).sum(-1)
        for alpha, mpg in [(1., 1), (0.5, 2), (1., 3)]:
            est = torch.stack([(lambda p: (p.log_w.exp() * p.x[..., 0] ** 2).sum(-1))(
                batched_resample(pool, K, alpha, mpg, n_groups=G)) for _ in range(4000)]).mean(0)
            self.assertTrue(torch.allclose(est / target, torch.ones_like(target), atol=0.06), (alpha, mpg, est / target))
            self.assertEqual(batched_resample(pool, K, alpha, mpg, n_groups=G).log_w.shape, (B, C, K))

    def test_batched_inside(self):
        from rbnet.neural import batched_inside, batched_sample_trees
        torch.manual_seed(1)
        stds = dict(term_std=0.3, left_std=0.5, right_std=0.4)
        model = ParticleRBN.linear_gaussian(2, n_particles=64, **stds)
        Y = torch.stack([model.sample(5, 5)[0] for _ in range(4)])
        exact = torch.stack([exact_linear_gaussian_log_likelihood(y, **stds) for y in Y])
        with torch.no_grad():
            est = torch.stack([batched_inside(model, Y) for _ in range(20)])
        self.assertTrue(torch.allclose(torch.logsumexp(est, 0) - math.log(20), exact, atol=0.15))
        ll, charts = batched_inside(model, Y, return_charts=True)
        trees = batched_sample_trees(model, charts)
        self.assertTrue(all(t[0] == (0, 5) and len(tree_spans(t)) == 4 for t in trees))
        # gradients for a neural model
        neural = ParticleRBN.neural(dim=2, hidden=(8,), n_particles=8, learn_structure=True)
        batched_inside(neural, torch.randn(3, 4, 2)).sum().backward()
        for name, p in neural.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, name)

    def test_batched_edge_cases(self):
        from rbnet.neural import BatchedChart, batched_resample, batched_inside
        torch.manual_seed(2)
        # groups with only zero weights give zero (not NaN) weights
        z = torch.zeros(1, 1, 12, dtype=torch.long)
        for log_w in [torch.cat([torch.randn(1, 1, 4), torch.full((1, 1, 8), -math.inf)], -1),
                      torch.full((1, 1, 12), -math.inf)]:
            for K, G, alpha in [(6, 3, 1.), (6, 1, 1.), (10, 2, 1.), (5, 3, 1.), (6, 3, 0.), (6, 1, 0.)]:
                out = batched_resample(BatchedChart(torch.randn(1, 1, 12, 1), log_w, z, z, z), K, alpha, 1, n_groups=G)
                self.assertFalse(torch.isnan(out.log_w).any())
                self.assertEqual(out.log_w.shape[-1], K)
        # input follows model dtype; 1D observations as (B, n)
        model = ParticleRBN.neural(dim=1, hidden=(8,), n_particles=8).double()
        self.assertEqual(batched_inside(model, torch.randn(2, 3)).dtype, torch.float64)
        # mismatched particle numbers are refused
        model._cells[0].terminal_transition.n_particles = 4  # fewer than the 8 per cell
        with self.assertRaises(ValueError):
            batched_inside(model, torch.randn(2, 3))

    def test_batched_checkpoint_matches(self):
        from rbnet.neural import ParticleRBN, batched_inside
        torch.manual_seed(0)
        model = ParticleRBN.neural(dim=3, obs_dim=2, hidden=(8,), n_particles=8, learn_structure=True).double()
        Y = torch.randn(3, 6, 2, dtype=torch.float64)
        results = []
        for checkpoint in (False, True):
            model.zero_grad()
            torch.manual_seed(1)
            ll = batched_inside(model, Y, checkpoint=checkpoint)
            ll.sum().backward()
            results.append((ll.detach(), {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}))
        (ll0, g0), (ll1, g1) = results
        self.assertTrue(torch.equal(ll0, ll1))
        self.assertEqual(g0.keys(), g1.keys())
        for k in g0:
            self.assertTrue(torch.equal(g0[k], g1[k]), k)

    def test_batched_checkpoint_detects_different_recomputation(self):
        from unittest import mock
        from rbnet.neural import ParticleRBN, batched_inside
        torch.manual_seed(0)
        model = ParticleRBN.neural(dim=3, obs_dim=2, hidden=(8,), n_particles=8).double()
        Y = torch.randn(3, 6, 2, dtype=torch.float64)
        ll = batched_inside(model, Y, checkpoint=True)
        rand = torch.rand
        # different random numbers in the recomputation -> different selection of particles -> must raise
        with mock.patch("torch.rand", lambda *a, **k: rand(*a, **k).flip(-1)):
            with self.assertRaises(RuntimeError):
                ll.sum().backward()

    def test_tree_log_likelihood(self):
        from rbnet.neural import tree_log_likelihood
        torch.manual_seed(2)
        stds = dict(term_std=0.3, left_std=0.5, right_std=0.4)
        model = ParticleRBN.linear_gaussian(2, n_particles=128, **stds)
        model._cells[0].binary_transition.pairs_factor = 2
        Y = model.sample(4, 4)[0]
        _, per_tree = exact_linear_gaussian_log_likelihood(Y, **stds, return_tree_log_probs=True)
        with torch.no_grad():
            est = torch.stack([torch.logsumexp(torch.stack([tree_log_likelihood(model, Y, tree) for _ in range(50)]), 0)
                               - math.log(50) for tree in per_tree])
        exact = torch.stack(list(per_tree.values())).to(est)
        self.assertTrue(torch.allclose(est, exact, atol=0.2))
        # differences between trees are recovered (not just the overall level)
        self.assertTrue(torch.allclose(est - est.mean(), exact - exact.mean(), atol=0.15))
        for bad in [((0, 3), (0, 1), ((1, 3), (1, 2), (2, 3))),  # wrong length
                    ((0, 4), (0, 1), (3, 4)),  # gap
                    ((0, 4), ((0, 2), (0, 1), (1, 2)), ((5, 9), (2, 3), (3, 4))),  # wrong label
                    ((0, 4), (0, 1), ((1, 4), (-1, 0), (1, 2))),  # wrong position
                    ((0, 4), 0, (1, 4)),  # child not a tree
                    ((0.0, 4.5), (0, 2), (2, 4)),  # float label
                    ((0, 4), ((0, 2), (False, True), (1, 2)), ((2, 4), (2, 3), (3, 4)))]:  # bool
            with self.assertRaises(ValueError):
                tree_log_likelihood(model, Y, bad)
        # numpy and torch integer indices
        tree = ((np.int64(0), torch.tensor(4)), (np.int64(0), np.int64(1)), ((1, 4), (1, 2), ((2, 4), (2, 3), (3, 4))))
        self.assertTrue(torch.isfinite(tree_log_likelihood(model, Y, tree)))

    def test_batched_wake_loss(self):
        from rbnet.neural import batched_inside, batched_wake_loss, ConditionalMixtureDiagGaussian
        torch.manual_seed(3)
        model = ParticleRBN.neural(dim=2, hidden=(8,), n_particles=6)
        cell = model._cells[0]
        cell.binary_transition.encoder = ConditionalMixtureDiagGaussian(4, 2, 2, hidden=(8,), residual=True)
        Y = torch.randn(2, 5, 2)
        ll, charts = batched_inside(model, Y, return_charts=True)
        loss = batched_wake_loss(model, Y, charts)
        # brute force: loop over all cells and particles, gather children by tracing split/left/right
        terms = []
        for length in range(1, 6):
            c = charts[length - 1]
            for b in range(2):
                for start in range(6 - length):
                    log_w = c.log_w[b, start]
                    if length == 5:  # root: includes the prior
                        log_w = log_w + model.prior.distribution().log_prob(c.x[b, start])
                    w = log_w.softmax(-1)
                    for k in range(c.x.shape[2]):
                        if length == 1:
                            q = cell.terminal_transition.encoder(Y[b, start])
                        else:
                            j = int(c.split[b, start, k])
                            xl = charts[j - start - 1].x[b, start, c.left[b, start, k]]
                            xr = charts[start + length - j - 1].x[b, j, c.right[b, start, k]]
                            q = cell.binary_transition.encoder(torch.cat([xl, xr]))
                        terms.append(-w[k] * q.log_prob(c.x[b, start, k]))
        n_cells = 2 * sum(6 - length for length in range(1, 6))
        self.assertTrue(torch.allclose(loss, torch.stack(terms).sum() / n_cells, rtol=1e-4, atol=1e-5))
        loss.backward()
        self.assertIsNone(cell.binary_transition.decoder.net[0].weight.grad)
        self.assertIsNotNone(cell.binary_transition.encoder.net[0].weight.grad)
        # a cell without any finite weight contributes nothing and gives no NaN gradients
        model.zero_grad()
        charts[2].log_w[0, 1] = -float("inf")
        loss2 = batched_wake_loss(model, Y, charts)
        loss2.backward()
        self.assertTrue(torch.isfinite(loss2))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in cell.binary_transition.encoder.parameters()))


class TestSpanGuide(TestCase):

    def test_guided_inside_unbiased(self):
        from rbnet.neural import SpanGuide, batched_inside
        torch.manual_seed(1)
        stds = dict(term_std=0.3, left_std=0.5, right_std=0.4)
        model = ParticleRBN.linear_gaussian(2, n_particles=128, **stds)
        Y = torch.stack([model.sample(5, 5)[0] for _ in range(4)])
        exact = torch.stack([exact_linear_gaussian_log_likelihood(y, **stds) for y in Y])
        model.guide = SpanGuide(2, 2, rnn_hidden=8, hidden=(8,))
        model.guide_prob = 0.3
        with torch.no_grad():
            est = torch.stack([batched_inside(model, Y) for _ in range(40)])
        self.assertTrue(torch.allclose(torch.logsumexp(est, 0) - math.log(40), exact, atol=0.2),
                        torch.logsumexp(est, 0) - math.log(40) - exact)
        model.guide_prob = 0.
        self.assertRaises(ValueError, batched_inside, model, Y)

    def test_guide_sleep_loss(self):
        from rbnet.neural import SpanGuide
        torch.manual_seed(0)
        model = ParticleRBN.neural(dim=2, hidden=(8,), n_particles=8)
        model.guide = SpanGuide(2, 2, rnn_hidden=4, hidden=(4,))
        model.sleep_loss(n_samples=3, max_len=5).backward()
        for name, p in model.guide.named_parameters():
            self.assertIsNotNone(p.grad, name)

    def test_guide_context_encoder(self):
        from rbnet.neural import SpanGuide, ConditionalMixtureDiagGaussian, batched_inside
        torch.manual_seed(3)
        stds = dict(term_std=0.3, left_std=0.5, right_std=0.4)
        model = ParticleRBN.linear_gaussian(2, n_particles=128, **stds)
        Y = torch.stack([model.sample(4, 4)[0] for _ in range(3)])
        exact = torch.stack([exact_linear_gaussian_log_likelihood(y, **stds) for y in Y])
        model.guide = SpanGuide(2, 2, rnn_hidden=4, hidden=(8,))
        model.guide_prob, model.guide_context = 0., True
        enc = ConditionalMixtureDiagGaussian(4 + 16, 2, 2, hidden=(8,))
        enc.skip = torch.cat([torch.tensor([[0.5, 0., 0.5, 0.], [0., 0.5, 0., 0.5]]), torch.zeros(2, 16)], 1)
        model._cells[0].binary_transition.encoder = enc
        with torch.no_grad():
            est = torch.stack([batched_inside(model, Y) for _ in range(40)])
        self.assertTrue(torch.allclose(torch.logsumexp(est, 0) - math.log(40), exact, atol=0.25),
                        torch.logsumexp(est, 0) - math.log(40) - exact)
        model.sleep_loss(n_samples=3, min_len=3, max_len=5).backward()
        self.assertIsNotNone(enc.net[0].weight.grad)
        self.assertIsNotNone(model.guide.rnn.weight_ih_l0.grad)
