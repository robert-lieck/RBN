from unittest import TestCase
import itertools

import numpy as np
import torch

from rbnet.pcfg import AbstractedPCFG
from rbnet.gaussian import GaussianRBN
from rbnet.util import Prob

from tests.test_gaussian import paper_observations


def random_pcfg(seed=0):
    """A fully ambiguous PCFG over non-terminals SAB and terminals ab with random rule weights."""
    rng = np.random.default_rng(seed)
    nts, ts = "SAB", "ab"
    rules = []
    for lhs in nts:
        for l, r in itertools.product(nts, nts):
            rules.append((f"{lhs} --> {l} {r}", rng.uniform(0.1, 1)))
        for t in ts:
            rules.append((f"{lhs} --> {t}", rng.uniform(0.1, 1)))
    return AbstractedPCFG(non_terminals=nts, terminals=ts, start="S", rules=rules, prob_rep=Prob)


def brute_force_marginals(pcfg, sequence):
    """Enumerate all derivations to compute p(Y) and p(x_{i:k} = a | Y) for all spans (i, k) and symbols a."""
    cell = pcfg._cells[0]
    term_trans, non_term_trans = list(cell.transitions())
    p_struc = cell.transition_probabilities.p.detach()          # (2, K): [terminal, non-terminal]
    p_term = term_trans.transition_probabilities.p.detach()     # (L, K)
    p_non_term = non_term_trans.transition_probabilities.p.detach()  # (K, K, K): left, right, parent
    p_prior = pcfg.prior.prior_distributions[0].p.detach()      # (K,)
    tokens = [pcfg.terminal_indices[s] for s in sequence]
    K = p_prior.shape[0]

    def derivations(start, end, sym):
        """List of (probability, nodes) for all derivations of span (start, end) from symbol ``sym``."""
        node = (start, end, sym)
        if end - start == 1:
            return [(float(p_struc[0, sym] * p_term[tokens[start], sym]), {node})]
        out = []
        for split in range(start + 1, end):
            for l, r in itertools.product(range(K), range(K)):
                w = float(p_struc[1, sym] * p_non_term[l, r, sym])
                if w == 0:
                    continue
                for pl, nl in derivations(start, split, l):
                    for pr, nr in derivations(split, end, r):
                        out.append((w * pl * pr, nl | nr | {node}))
        return out

    n = len(tokens)
    marginals = np.zeros((n + 1, n + 1, K))
    Z = 0
    for root in range(K):
        for p, nodes in derivations(0, n, root):
            p = p * float(p_prior[root])
            Z += p
            for s, e, a in nodes:
                marginals[s, e, a] += p
    return Z, marginals / Z


class TestMarginals(TestCase):

    def test_pcfg_brute_force(self):
        """Gradient marginals of a PCFG are exact: compare to enumeration of all derivations."""
        for seed, sequence in [(0, "abab"), (1, "aab"), (2, "babba")]:
            pcfg = random_pcfg(seed)
            Z, expected = brute_force_marginals(pcfg, sequence)
            log_likelihood, marginals = pcfg.marginals(sequence=sequence)
            np.testing.assert_allclose(log_likelihood.exp(), Z, rtol=1e-6)
            chart = pcfg.marginal_chart(marginals).detach().numpy()
            np.testing.assert_allclose(chart, expected, rtol=1e-6, atol=1e-12)
            # every binary tree has 2n-1 nodes
            np.testing.assert_allclose(chart.sum(), 2 * len(sequence) - 1, rtol=1e-6)
            # marginals do not leave gradients or the scaling active
            self.assertIsNone(pcfg._marginal_log_scales)
            self.assertFalse(any(p.grad is not None for p in pcfg.parameters()))

    def test_pcfg_create_graph(self):
        """Marginals can be differentiated (e.g. to train on posterior expectations)."""
        pcfg = random_pcfg(0)
        _, marginals = pcfg.marginals(sequence="abab", create_graph=True)
        loss = pcfg.marginal_chart(marginals)[0, 2].sum()
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.any(p.grad != 0) for p in pcfg.parameters()))

    def test_gaussian_exact_case(self):
        """
        Length 2 with a multi-terminal transition: the explicit marginals are exact here (see
        ``test_gaussian.TestGaussianRBN.test_outside``), whereas the gradient marginals are derivatives of the
        approximate log-likelihood, which moment-matches the root mixture (split vs. multi-terminal) before
        integrating against the prior, so they are close but not identical.
        """
        rbn = GaussianRBN(dim=2, multi_terminal_lambda=2.)
        obs = torch.tensor([[0.3, -0.2], [1.1, 0.4]])
        with torch.no_grad():
            rbn.inside(obs)
            explicit = rbn.outside(method="explicit").exp()
        gradient = rbn.outside(method="gradient").exp()
        np.testing.assert_allclose(gradient[0, 2].detach(), 1, rtol=1e-5)
        np.testing.assert_allclose(gradient.detach(), explicit.detach(), rtol=0.1, atol=1e-12)
        self.assertTrue(0 < gradient[0, 1] < 1)
        # without the multi-terminal transition no approximation is involved, and all nodes exist
        rbn = GaussianRBN(dim=2)
        with torch.no_grad():
            rbn.inside(obs)
        gradient = rbn.outside(method="gradient").exp()
        np.testing.assert_allclose(gradient[np.triu_indices(3, 1)], 1, rtol=1e-5)

    def test_gaussian_approximate_case(self):
        """With moment matching, gradient marginals are close to explicit ones and the root has probability one."""
        torch.manual_seed(0)
        rbn = GaussianRBN(dim=2, log_mixture_weights=[0., 0.], left_transpositions=(0, 1), right_transpositions=(0, 0))
        obs = paper_observations(2)
        n = obs.shape[0]
        with torch.no_grad():
            rbn.inside(obs)
            explicit = rbn.outside(method="explicit").exp()
        ll, marginals = rbn.marginals(obs)
        gradient = rbn.marginal_chart(marginals)
        np.testing.assert_allclose(gradient[0, n], 1, rtol=1e-5)
        # without multi-terminal transitions every tree has exactly 2n-1 nodes; since scaling all nodes by the same
        # factor commutes with moment matching, this also holds exactly for the approximate model
        np.testing.assert_allclose(gradient.sum(), 2 * n - 1, rtol=1e-5)
        # leaves always exist (only approximately, as scaling a leaf changes the moment-matching weights)
        np.testing.assert_allclose(torch.diagonal(gradient, offset=1), 1, atol=0.1)
        iu = np.triu_indices(n + 1, 1)
        np.testing.assert_allclose(gradient.numpy()[iu], explicit.numpy()[iu], atol=0.1)
        # stored node probabilities
        rbn.outside(method="gradient")
        np.testing.assert_allclose(rbn.node_probs, gradient)
        with self.assertRaises(ValueError):
            rbn.outside(method="unknown")
