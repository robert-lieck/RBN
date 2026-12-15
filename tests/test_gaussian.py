from unittest import TestCase
import math

import numpy as np
import torch
from torch.distributions import MultivariateNormal

from rbnet.gaussian import GaussianRBN, GaussianNonTermVar, ScaledGaussian, Covariance, roll_matrices

# parameter sets used to compare against the original paper code (RBNBase on the NeurIPS_2021_* branches)
PAPER_CASES = [
    dict(scale=1., terminal_log_prob=-0.7),
    dict(scale=0.7, terminal_log_prob=-0.5, multi_terminal_lambda=3.),
    dict(terminal_log_prob=-0.63, prior_mean=0.3, prior_sqrt_cov=0.9, term_trans_sqrt_cov=0.2, non_term_sqrt_cov=0.1,
         multi_terminal_lambda=5., log_mixture_weights=[0.05, -0.05],
         left_transpositions=(0, 1), right_transpositions=(0, 0)),
    dict(terminal_log_prob=-0.9, prior_sqrt_cov=1.2, term_trans_sqrt_cov=0.3,
         left_non_term_sqrt_cov=0.4, right_non_term_sqrt_cov=0.6,
         log_mixture_weights=[0., 1., -1.], left_transpositions=(0, 1, 2), right_transpositions=(2, 0, 1)),
]

# marginal log-likelihoods computed with the paper code (RBNBase.compute_inside, float32) for the cases above
PAPER_REFERENCE = {
    1: [-17.41080093383789, -20.270723342895508, -122.51272583007812, -20.261123657226562],
    3: [-45.817527770996094, -59.1517333984375, -293.6272277832031, -56.46609878540039],
}


def paper_observations(dim):
    return torch.sin(torch.arange(7 * dim, dtype=torch.float).reshape(7, dim) * 1.3) * 2


class TestGaussianRBN(TestCase):

    def test_paper_reference(self):
        """Marginal log-likelihoods agree with the original paper implementation."""
        for dim, references in PAPER_REFERENCE.items():
            obs = paper_observations(dim)
            for kwargs, ref in zip(PAPER_CASES, references):
                rbn = GaussianRBN(dim=dim, **kwargs)
                ll = rbn.inside(obs)
                np.testing.assert_allclose(ll.item(), ref, rtol=1e-5, err_msg=f"dim={dim}, kwargs={kwargs}")

    def _joint_gaussian_ll(self, obs, p_term, prior_cov, term_cov, nt_cov):
        """Exact marginal log-likelihood for sequences of length 1 and 2 (no approximation involved)."""
        n = len(obs)
        if n == 1:
            return math.log(p_term) + MultivariateNormal(torch.zeros(1), torch.tensor([[prior_cov + term_cov]])
                                                         ).log_prob(obs[0]).item()
        assert n == 2
        # x -> (x_l, x_r) -> (y_1, y_2); y_i = x + e_nt_i + e_t_i
        var = prior_cov + nt_cov + term_cov
        cov = torch.tensor([[var, prior_cov], [prior_cov, var]])
        return (math.log(1 - p_term) + 2 * math.log(p_term) +
                MultivariateNormal(torch.zeros(2), cov).log_prob(obs[:, 0]).item())

    def test_exact_small(self):
        """For sequences of length 1 and 2, the result is exact and can be computed in closed form."""
        p_term, prior_std, term_std, nt_std = 0.4, 1.3, 0.5, 0.7
        rbn = GaussianRBN(dim=1, terminal_log_prob=math.log(p_term), reg=0.,
                          prior_sqrt_cov=prior_std, term_trans_sqrt_cov=term_std, non_term_sqrt_cov=nt_std)
        for obs in [torch.tensor([[0.3]]), torch.tensor([[0.3], [-1.2]])]:
            ref = self._joint_gaussian_ll(obs, p_term, prior_std ** 2, term_std ** 2, nt_std ** 2)
            np.testing.assert_allclose(rbn.inside(obs).item(), ref, rtol=1e-5)

    def test_gradients(self):
        """Marginal log-likelihood is differentiable w.r.t. all parameters."""
        rbn = GaussianRBN(dim=2, multi_terminal_lambda=2., log_mixture_weights=[0., 0.],
                          left_transpositions=(0, 1), right_transpositions=(0, 0))
        ll = rbn.inside(torch.randn(5, 2))
        (-ll).backward()
        for name, param in rbn.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.all(torch.isfinite(param.grad)), name)

    def test_training_step(self):
        """A few optimisation steps increase the likelihood."""
        torch.manual_seed(0)
        data = torch.randn(6, 1) * 0.1 + 2
        rbn = GaussianRBN(dim=1)
        opt = torch.optim.Adam(rbn.parameters(), lr=0.05)
        lls = []
        for _ in range(10):
            opt.zero_grad()
            ll = rbn.inside(data)
            (-ll).backward()
            opt.step()
            rbn.enforce_constraints()
            lls.append(ll.item())
        self.assertGreater(lls[-1], lls[0])

    def test_general_linear_maps(self):
        """Explicit (permutation) maps give the same result as the equivalent transpositions."""
        obs = paper_observations(3)
        kwargs = dict(log_mixture_weights=[0.3, -0.3])
        rbn1 = GaussianRBN(dim=3, left_transpositions=(0, 1), right_transpositions=(2, 0), **kwargs)
        rbn2 = GaussianRBN(dim=3, left_maps=roll_matrices(3, (0, 1)), right_maps=roll_matrices(3, (2, 0)), **kwargs)
        np.testing.assert_allclose(rbn1.inside(obs).item(), rbn2.inside(obs).item(), rtol=1e-6)

    def test_mixture(self):
        var = GaussianNonTermVar(dim=2)
        # empty mixture
        empty = var.mixture([])
        self.assertTrue(torch.isneginf(empty.log_coef))
        # single component is returned unchanged
        comp = ScaledGaussian(torch.tensor([0.5]), torch.tensor([[1., 2.]]), torch.eye(2)[None] * 3)
        mix = var.mixture(comp)
        np.testing.assert_allclose(mix.log_coef, 0.5, rtol=1e-6)
        np.testing.assert_allclose(mix.mean, [1., 2.])
        np.testing.assert_allclose(mix.cov, torch.eye(2) * 3)
        # two components: weights add up, moments are matched
        comps = [comp, ScaledGaussian(torch.tensor([0.5]), torch.tensor([[-1., 2.]]), torch.eye(2)[None] * 3)]
        mix = var.mixture(comps)
        np.testing.assert_allclose(mix.log_coef, 0.5 + math.log(2), rtol=1e-6)
        np.testing.assert_allclose(mix.mean, [0., 2.], atol=1e-6)
        np.testing.assert_allclose(mix.cov, [[4., 0.], [0., 3.]], atol=1e-6)

    def test_covariance(self):
        np.testing.assert_allclose(Covariance(2, 2., 0.)().detach(), torch.eye(2) * 4)
        np.testing.assert_allclose(Covariance(2, [1., 2.], 1.)().detach(), torch.diag(torch.tensor([2., 5.])))
        sqrt = torch.tensor([[1., 0.], [1., 1.]])
        np.testing.assert_allclose(Covariance(2, sqrt, 0.)().detach(), sqrt @ sqrt.T)

    def test_paper_appendix_example(self):
        """Worked example from Appendix B of Lieck & Rohrmeier (2021): inside values and marginal likelihood."""
        rbn = GaussianRBN(dim=1, terminal_log_prob=math.log(0.5), reg=0., prior_mean=0.,
                          prior_sqrt_cov=1., term_trans_sqrt_cov=1., non_term_sqrt_cov=1.)        # Eq. (110)
        Y = torch.tensor([[0.], [1.], [2.], [0.]])                                                   # Eq. (111)
        p_Y = rbn.inside(Y).exp().item()
        chart = rbn.inside_chart[0]

        def check(start, end, c, mu, sigma, rtol):
            log_c, mean, cov = chart[start, end]
            np.testing.assert_allclose(log_c.exp().item(), c, rtol=rtol, err_msg=f"c_{start}:{end}")
            np.testing.assert_allclose(mean.item(), mu, rtol=rtol, atol=1e-6, err_msg=f"mu_{start}:{end}")
            np.testing.assert_allclose(cov.item(), sigma, rtol=rtol, err_msg=f"Sigma_{start}:{end}")

        # bottom level, Eqs. (128-129): exact
        for i, y in enumerate([0., 1., 2., 0.]):
            check(i, i + 1, 0.5, y, 1., rtol=1e-6)
        # first level, Eqs. (131-133): exact closed form
        check(0, 2, 1 / (2 ** 4 * math.exp(1 / 8) * math.sqrt(2 * math.pi)), 0.5, 1., rtol=1e-5)
        check(1, 3, 1 / (2 ** 4 * math.exp(1 / 8) * math.sqrt(2 * math.pi)), 1.5, 1., rtol=1e-5)
        check(2, 4, 1 / (2 ** 4 * math.exp(1 / 2) * math.sqrt(2 * math.pi)), 1.0, 1., rtol=1e-5)
        # second level, Eqs. (135-136, 140): mixture of two equally weighted splits with c = 1 / (2^7 pi e^(13/32))
        check(0, 3, 1 / (2 ** 7 * math.pi * math.exp(13 / 32)), 1., 17 / 16, rtol=1e-5)
        # Eq. (141): values as reported (rounded) in the paper
        check(1, 4, 1.58e-3, 0.869, 1.016, rtol=5e-3)
        # root, Eq. (149), and marginal likelihood, Eq. (150): values as reported (rounded) in the paper
        check(0, 4, 1.76e-4, 0.515, 1.021, rtol=5e-3)
        np.testing.assert_allclose(p_Y, 4.63e-5, rtol=5e-3)
        # tree estimate, Eqs. (139, 148): root splits at j=3, x_{1:3} at j=2, x_{0:3} is a tie (first split is taken)
        tree, _ = rbn.max_tree()
        self.assertEqual(tree[(0, 4)], [(0, 3), (3, 4)])
        self.assertEqual(tree[(0, 3)], [(0, 1), (1, 3)])
        self.assertEqual(tree[(1, 3)], [(1, 2), (2, 3)])

    def test_outside(self):
        """Marginal node probabilities are exact for sequences of length 2 and sensible for longer sequences."""
        # length 2 without transpositions (no approximations involved)
        rbn = GaussianRBN(dim=2, multi_terminal_lambda=2.)
        # length 2: root splits or generates both observations (multi-terminal)
        with torch.no_grad():
            obs = torch.tensor([[0.3, -0.2], [1.1, 0.4]])
            ll = rbn.inside(obs)
            probs = rbn.outside(method="explicit").exp()
        np.testing.assert_allclose(probs[0, 2], 1, rtol=1e-5)
        # leaves exist iff the root splits: compute exact probability of splitting (mixture over components)
        log_p_term, log_p_split = rbn._cell.structural_distribution.log_p
        split = list(rbn._cell.transitions())[1].inside_marginals((0, 2), rbn.inside_chart, rbn.terminal_chart)
        prior_mean, prior_cov = rbn.prior.means[0], rbn.prior.covs[0]()
        p_split = torch.logsumexp(log_p_split + split.log_coef + MultivariateNormal(
            split.mean, split.cov + prior_cov).log_prob(prior_mean) - ll, dim=0).exp()
        np.testing.assert_allclose(probs[0, 1], p_split.detach(), rtol=1e-4)
        np.testing.assert_allclose(probs[1, 2], p_split.detach(), rtol=1e-4)
        self.assertTrue(0 < probs[0, 1] < 1)
        # with transpositions
        rbn = GaussianRBN(dim=2, multi_terminal_lambda=2., log_mixture_weights=[0., 0.],
                          left_transpositions=(0, 1), right_transpositions=(0, 0))
        # longer sequence: root has probability one, all probabilities in [0, 1] (up to approximations)
        with torch.no_grad():
            rbn.inside(paper_observations(2))
            probs = rbn.outside(method="explicit").exp()
        np.testing.assert_allclose(probs[0, 7], 1, rtol=1e-5)
        self.assertTrue(torch.all(probs <= 1 + 1e-3))
        self.assertTrue(torch.all(probs[np.triu_indices(8, 1)] > 0))
        # max tree is a valid binary tree covering the sequence
        tree, labels = rbn.max_tree()
        for (start, end), children in tree.items():
            if children:
                (ls, le), (rs, re) = children
                self.assertEqual((ls, le, re), (start, rs, end))
                self.assertIn(labels[(start, end)], (0, 1))
        self.assertEqual(sum(e - s for (s, e), c in tree.items() if not c), 7)
