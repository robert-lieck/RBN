"""
Gaussian RBN with *learnable* linear maps for the binary transition.

:class:`rbnet.gaussian.GaussianBinaryNonTerminalTransition` keeps its maps fixed (transpositions in the paper). For
language we want the model to learn how a parent relates to its left and right child, so here the ``M`` left and right
maps are parameters (initialised near the identity), and each mixture component acts like a "rule".
"""
import math

import torch

from rbnet.gaussian import GaussianRBN, GaussianBinaryNonTerminalTransition


class LearnableMapsTransition(GaussianBinaryNonTerminalTransition):
    """Binary linear-Gaussian transition whose maps are parameters (inverses and log-determinants are recomputed)."""

    _derived = ("left_inv_maps", "right_inv_maps", "log_det")

    def __init__(self, dim, left_cov, right_cov, n_components, init_noise=0.1, init_scale=1., **kwargs):
        eye = torch.eye(dim).expand(n_components, dim, dim)
        super().__init__(dim=dim, left_cov=left_cov, right_cov=right_cov, left_maps=eye.clone(), right_maps=eye.clone(),
                         **kwargs)
        for name in self._derived:
            del self._buffers[name]
        self.left_maps = torch.nn.Parameter(init_scale * eye + init_noise * torch.randn(n_components, dim, dim))
        self.right_maps = torch.nn.Parameter(init_scale * eye + init_noise * torch.randn(n_components, dim, dim))

    def __getattr__(self, name):
        if name == "left_inv_maps":
            return torch.linalg.inv(self.left_maps)
        if name == "right_inv_maps":
            return torch.linalg.inv(self.right_maps)
        if name == "log_det":
            return torch.linalg.slogdet(self.left_maps)[1] + torch.linalg.slogdet(self.right_maps)[1]
        return super().__getattr__(name)


def make_rbn(dim, n_components=1, learn_maps=True, diag_cov=True, prior_sqrt_cov=1., non_term_sqrt_cov=0.5,
             term_trans_sqrt_cov=0.5, reg=1e-2, init_noise=0.1, init_scale=1., seed=0):
    """
    A :class:`~rbnet.gaussian.GaussianRBN` with single-word terminals (no multi-terminal transitions), ``M =
    n_components`` mixture components in the binary transition (separate left/right covariances), and, if
    ``learn_maps``, learnable linear maps.
    """
    torch.manual_seed(seed)

    def sq(v):
        return torch.full((dim,), float(v)) if diag_cov else float(v)

    rbn = GaussianRBN(dim=dim, reg=reg, prior_sqrt_cov=sq(prior_sqrt_cov), term_trans_sqrt_cov=sq(term_trans_sqrt_cov),
                      left_non_term_sqrt_cov=sq(non_term_sqrt_cov), right_non_term_sqrt_cov=sq(non_term_sqrt_cov),
                      log_mixture_weights=[0.] * n_components, left_transpositions=[0] * n_components,
                      right_transpositions=[0] * n_components)
    cell = rbn._cell
    if learn_maps:
        old = cell._transitions[1]
        assert isinstance(old, GaussianBinaryNonTerminalTransition)
        new = LearnableMapsTransition(dim=dim, left_cov=old.left_cov, right_cov=old.right_cov,
                                      n_components=n_components, init_noise=init_noise, init_scale=init_scale,
                                      mixture_weights=torch.ones(n_components) / n_components)
        cell._transitions[1] = new
    elif n_components > 1:
        # fixed but distinct (random) maps, so that the components are not identical
        old = cell._transitions[1]
        eye = torch.eye(dim).expand(n_components, dim, dim)
        new = GaussianBinaryNonTerminalTransition(
            dim=dim, left_cov=old.left_cov, right_cov=old.right_cov,
            left_maps=eye + init_noise * torch.randn(n_components, dim, dim),
            right_maps=eye + init_noise * torch.randn(n_components, dim, dim))
        cell._transitions[1] = new
    return rbn


def binary_transition(rbn):
    return rbn._cell._transitions[1]
