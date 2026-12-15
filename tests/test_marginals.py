from unittest import TestCase
import itertools

import numpy as np
import torch

from rbnet.pcfg import (AbstractedPCFG, DiscreteNonTermVar, DiscretePrior, DiscreteBinaryNonTerminalTransition,
                        DiscreteTerminalTransition, StaticCell)
from rbnet.sequential import SequentialRBN
from rbnet.autoencoder import AutoencoderCell, AutoencoderTransition, AutoencoderNonTermVar, AutoencoderPrior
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
            # marginals do not accumulate gradients in the parameters
            self.assertFalse(any(p.grad is not None for p in pcfg.parameters()))

    def test_pcfg_create_graph(self):
        """Marginals can be differentiated (e.g. to train on posterior expectations)."""
        pcfg = random_pcfg(0)
        _, marginals = pcfg.marginals(sequence="abab", create_graph=True)
        loss = pcfg.marginal_chart(marginals)[0, 2].sum()
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.any(p.grad != 0) for p in pcfg.parameters()))

    def test_reuse_inside(self):
        """Without arguments, marginals reuse the preceding inside pass if it was run with gradients."""
        pcfg = random_pcfg(0)
        _, expected = pcfg.marginals(sequence="abab")
        calls = []
        init_inside = pcfg.init_inside

        def counting_init_inside(*args, **kwargs):
            calls.append(1)
            return init_inside(*args, **kwargs)

        pcfg.init_inside = counting_init_inside
        # with gradients (e.g. training): no new inside pass, and the loss can still be backpropagated
        log_likelihood = torch.log(pcfg.inside(sequence="abab"))
        _, marginals = pcfg.marginals()
        self.assertEqual(len(calls), 1)
        for k in expected:
            np.testing.assert_allclose(marginals[k], expected[k], rtol=1e-6)
        (-log_likelihood).backward()
        self.assertTrue(any(p.grad is not None for p in pcfg.parameters()))
        # without gradients: inside is repeated once with the same inputs
        with torch.no_grad():
            pcfg.inside(sequence="abab")
        _, marginals = pcfg.marginals()
        self.assertEqual(len(calls), 3)
        for k in expected:
            np.testing.assert_allclose(marginals[k], expected[k], rtol=1e-6)
        # no preceding inside pass
        with self.assertRaises(RuntimeError):
            random_pcfg(1).marginals()

    def test_reuse_after_backward_and_update(self):
        """marginals() after backward() or an optimiser step repeats the inside pass (with the current parameters)"""
        sequence = "abab"
        for prob_rep_name in ["after backward", "after optimiser step"]:
            with self.subTest(prob_rep_name):
                pcfg = random_pcfg(0)
                opt = torch.optim.SGD(pcfg.parameters(), lr=0.1)
                loss = -torch.log(pcfg.inside(sequence=sequence))
                loss.backward()
                if prob_rep_name == "after optimiser step":
                    opt.step()
                calls = []
                init_inside = pcfg.init_inside
                pcfg.init_inside = lambda *args, **kwargs: calls.append(1) or init_inside(*args, **kwargs)
                _, marginals = pcfg.marginals()
                self.assertEqual(len(calls), 1)
                # same as a fresh pass with the current parameters
                _, expected = pcfg.marginals(sequence=sequence)
                for k in expected:
                    np.testing.assert_allclose(marginals[k], expected[k], rtol=1e-6)

    def test_reuse_after_in_place_update(self):
        """parameters changed in place after inside() (graph still alive): marginals use the current parameters"""
        torch.manual_seed(0)
        sequence = paper_observations(2)
        model = GaussianRBN(dim=2, left_transpositions=[0, 1], right_transpositions=[0, 0],
                            log_mixture_weights=[0., 0.], multi_terminal_lambda=1.)
        model.inside(sequence)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.3 * torch.randn_like(p).clamp(-1, 1).abs())
        _, marginals = model.marginals()
        _, expected = model.marginals(sequence)
        for k in expected:
            np.testing.assert_allclose(marginals[k].detach(), expected[k].detach(), rtol=1e-5, atol=1e-6)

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


def random_expanded_rbn(seed=0):
    """A discrete RBN with two non-terminal variables of different cardinality and random weights."""
    rng = np.random.default_rng(seed)

    def u(*shape):
        return rng.uniform(0.1, 1, shape)

    var_a, var_b = DiscreteNonTermVar(cardinality=2), DiscreteNonTermVar(cardinality=3)
    prior = DiscretePrior(struc_weights=u(2), prior_weights=[u(2), u(3)])
    cell_a = StaticCell(variable=var_a, weights=u(3), transitions=[
        DiscreteBinaryNonTerminalTransition(weights=u(2, 3, 2), left_idx=0, right_idx=1),
        DiscreteBinaryNonTerminalTransition(weights=u(3, 3, 2), left_idx=1, right_idx=1),
        DiscreteTerminalTransition(weights=u(2, 2), term_idx=0)])
    cell_b = StaticCell(variable=var_b, weights=u(2), transitions=[
        DiscreteBinaryNonTerminalTransition(weights=u(2, 2, 3), left_idx=0, right_idx=0),
        DiscreteTerminalTransition(weights=u(2, 3), term_idx=0)])
    return SequentialRBN(cells=[cell_a, cell_b], prior=prior)


class TestMarginalBounds(TestCase):
    """
    Wherever the inside pass computes the likelihood exactly, the gradient marginals are posterior expectations of
    0/1 indicators and therefore lie in [0, 1]. Moreover, a span is covered by at most one node, so the marginals of
    all variables and values at one span sum to at most one, the root span and all leaves have probability one, and
    the marginals sum to 2n-1 (the number of nodes in a binary tree with n leaves).

    This holds for discrete RBNs (PCFGs) of any length and for Gaussian RBNs as long as no mixture is collapsed by
    moment matching (single transition component, no multi-terminal transition, n <= 2). It does *not* hold in
    general for approximate inside passes: moment-matched Gaussian RBNs and autoencoder RBNs (whose mixtures are
    collapsed to point estimates) can give marginals outside [0, 1].
    """

    tol = 1e-6

    def check_chart(self, chart, n):
        """``chart`` has shape (n + 1, n + 1, values) with the marginals of all variables and values."""
        tol = self.tol
        iu = np.triu_indices(n + 1, 1)
        self.assertTrue(np.all(chart >= -tol), chart.min())
        self.assertTrue(np.all(chart <= 1 + tol), chart.max())
        per_span = chart.sum(axis=-1)
        self.assertTrue(np.all(per_span[iu] <= 1 + tol), per_span.max())
        np.testing.assert_allclose(per_span[0, n], 1, rtol=tol)
        np.testing.assert_allclose(np.diagonal(per_span, offset=1), 1, rtol=tol)
        np.testing.assert_allclose(per_span.sum(), 2 * n - 1, rtol=tol)

    def test_pcfg(self):
        rng = np.random.default_rng(0)
        for seed in range(5):
            pcfg = random_pcfg(seed)
            for n in range(1, 8):
                sequence = "".join(rng.choice(list("ab"), n))
                _, marginals = pcfg.marginals(sequence=sequence)
                self.check_chart(pcfg.marginal_chart(marginals).detach().numpy(), n)

    def test_multiple_variables(self):
        rng = np.random.default_rng(1)
        for seed in range(5):
            rbn = random_expanded_rbn(seed)
            for n in range(1, 8):
                sequence = [[int(t)] for t in rng.integers(0, 2, n)]
                _, marginals = rbn.marginals(sequence=sequence)
                chart = np.concatenate([rbn.marginal_chart(marginals, var_idx=i).detach().numpy()
                                        for i in range(2)], axis=-1)
                self.check_chart(chart, n)

    def test_gaussian_exact(self):
        """Single transition component, no multi-terminal transition, n <= 2: no moment matching is involved."""
        for seed in range(5):
            torch.manual_seed(seed)
            rbn = GaussianRBN(dim=2)
            for n in (1, 2):
                obs = torch.randn(n, 2) * 2
                _, marginals = rbn.marginals(obs)
                self.check_chart(rbn.marginal_chart(marginals).detach().numpy()[..., None], n)

    def test_autoencoder_runs(self):
        """
        Autoencoder marginals are well defined (root has probability one) but, being derivatives of an approximate
        likelihood, not bounded (this is not a bug; the values are only checked to be finite).
        """
        torch.manual_seed(0)
        w = torch.randn(2, 1)

        def similarity(z, *xs):
            return torch.exp(-sum((z - x).pow(2).sum(-1, keepdim=True) for x in xs))

        cell = AutoencoderCell(
            transition=AutoencoderTransition(terminal_encoder=lambda x: x,
                                             terminal_decoder=similarity,
                                             non_terminal_encoder=lambda a, b: torch.tanh(torch.cat([a, b]) @ w),
                                             non_terminal_decoder=similarity),
            variable=AutoencoderNonTermVar(dim=1))
        rbn = SequentialRBN(cells=[cell], prior=AutoencoderPrior())
        n = 6
        _, marginals = rbn.marginals(torch.randn(n, 1) * 2)
        chart = rbn.marginal_chart(marginals)
        self.assertTrue(torch.all(torch.isfinite(chart)))
        np.testing.assert_allclose(chart[0, n].detach(), 1, rtol=1e-5)

