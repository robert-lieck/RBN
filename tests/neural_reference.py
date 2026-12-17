"""
Reference implementations for testing :mod:`rbnet.neural`: exact likelihoods of linear-Gaussian RBNs by enumerating
all trees, and an observation model with a discrete (sign-flip) ambiguity.
"""
import math

import torch
from torch.distributions import Independent, Normal

from rbnet.neural import enumerate_trees, _MixtureWithSample


class SignFlipGaussian(torch.nn.Module):
    r"""
    Observation model (or proposal) with a discrete ambiguity: with probability ``1 - flip_prob`` the output is
    :math:`\mathcal{N}(c, \sigma^2)`, otherwise :math:`\mathcal{N}(F c, \sigma^2)` where :math:`F` flips the sign of
    ``flip_dims``. As an observation model this makes the latent value behind an observation bimodal; which mode is
    correct can only be decided from context (e.g. a sibling). Used to test whether particle inference keeps
    locally unlikely modes alive. Sampling is not reparameterised.
    """

    def __init__(self, dim, std, flip_prob, flip_dims=(0,)):
        super().__init__()
        self.std, self.flip_prob = std, flip_prob
        sign = torch.ones(dim)
        sign[list(flip_dims)] = -1.
        self.register_buffer("sign", sign)

    def forward(self, c):
        means = torch.stack([c, c * self.sign], dim=-2)  # (..., 2, D)
        mix = torch.distributions.Categorical(
            probs=torch.tensor([1 - self.flip_prob, self.flip_prob]).expand(*c.shape[:-1], 2))
        comp = Independent(Normal(means, torch.full_like(means, self.std)), 1)
        return _MixtureWithSample(mix, comp)


# ----------------------------------------------------------------------------------------------------------------------
# Exact reference for linear-Gaussian models (brute-force enumeration of trees)
# ----------------------------------------------------------------------------------------------------------------------


def exact_linear_gaussian_log_likelihood(y, term_std, left_std, right_std, prior_std=1., terminal_prob=0.5,
                                         return_tree_log_probs=False, flip_prob=0., flip_dims=(0,)):
    r"""
    Exact marginal log-likelihood of a linear-Gaussian RBN with identity maps (see
    :meth:`ParticleRBN.linear_gaussian`) by enumerating all trees. For a given tree, observations are jointly
    Gaussian with zero mean and covariance :math:`\sigma_P^2 + \sum_{e \in \mbox{shared path}} \sigma_e^2`
    (plus :math:`\sigma_T^2` on the diagonal), independently for each dimension.

    With ``flip_prob > 0``, each observation is independently generated from :math:`F x` instead of :math:`x` with
    probability ``flip_prob``, where :math:`F` flips the sign of ``flip_dims`` (see :class:`SignFlipGaussian`); the
    likelihood then also sums over all :math:`2^n` flip patterns.

    :param y: observations of shape ``(n, D)``
    :return: log-likelihood (and optionally a dict mapping trees to their joint log-probability with ``y``)
    """
    y = torch.as_tensor(y, dtype=torch.get_default_dtype())
    if y.dim() == 1:
        y = y[:, None]
    n, D = y.shape
    t, l, r = (torch.as_tensor(s, dtype=y.dtype).expand(D) ** 2 for s in (term_std, left_std, right_std))
    p = torch.as_tensor(prior_std, dtype=y.dtype).expand(D) ** 2
    log_struct = n * math.log(terminal_prob) + (n - 1) * math.log(1 - terminal_prob)
    results = {}
    for tree in enumerate_trees(0, n):
        # paths: list of (edge id, variance) from root to each leaf
        paths = [None] * n

        def walk(node, path):
            if isinstance(node[0], int):
                paths[node[0]] = path
                return
            walk(node[1], path + [((node[1][0] if not isinstance(node[1][0], int) else node[1]), 'l')])
            walk(node[2], path + [((node[2][0] if not isinstance(node[2][0], int) else node[2]), 'r')])

        walk(tree, [])
        cov = p[None, None, :].expand(n, n, D).clone()
        for a in range(n):
            for b in range(n):
                for e in set(paths[a]) & set(paths[b]):
                    cov[a, b] += l if e[1] == 'l' else r
            cov[a, a] += t
        cov = cov.permute(2, 0, 1)  # (D, n, n)
        if flip_prob > 0:
            flip = torch.zeros(D, dtype=torch.bool)
            flip[list(flip_dims)] = True
            ll = torch.distributions.MultivariateNormal(torch.zeros(n), covariance_matrix=cov[~flip]).log_prob(
                y.T[~flip]).sum()
            # all sign patterns: (2^n, n)
            signs = 1 - 2 * ((torch.arange(2 ** n)[:, None] >> torch.arange(n)[None]) & 1).to(y.dtype)
            n_flips = (signs < 0).sum(-1)
            log_flip = n_flips * math.log(flip_prob) + (n - n_flips) * math.log(1 - flip_prob)
            ll_f = torch.distributions.MultivariateNormal(torch.zeros(n), covariance_matrix=cov[flip][:, None]).log_prob(
                y.T[flip][:, None, :] * signs[None]).sum(0)  # (2^n,)
            ll = ll + torch.logsumexp(ll_f + log_flip, 0)
        else:
            ll = torch.distributions.MultivariateNormal(torch.zeros(D, n), covariance_matrix=cov).log_prob(y.T).sum()
        results[tree] = ll + log_struct
    total = torch.logsumexp(torch.stack(list(results.values())), 0)
    if return_tree_log_probs:
        return total, results
    return total
