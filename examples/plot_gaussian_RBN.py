"""
Gaussian RBN
============

This example defines the Gaussian RBN from the paper (`Lieck & Rohrmeier, 2021
<https://arxiv.org/abs/2111.01853>`_), computes the marginal likelihood of a sequence, and fits the model parameters
by gradient descent. See :doc:`/gaussian_rbn` for how this implementation relates to the general RBN formulation and
to the original paper code.
"""

# %%
# Data
# ----
# We generate a simple piecewise-constant sequence with some observation noise. Each segment would ideally be
# explained by one latent variable that generates multiple observations.

import math

import torch
import matplotlib.pyplot as plt

from rbnet.gaussian import GaussianRBN

torch.manual_seed(0)
data = torch.cat([torch.full((5,), -1.), torch.full((4,), 0.5), torch.full((6,), 2.)])[:, None]
data = data + 0.1 * torch.randn_like(data)

plt.plot(data, 'o')
plt.xlabel("position")
plt.ylabel("observation")
plt.show()

# %%
# Defining the RBN
# ----------------
# :class:`~rbnet.gaussian.GaussianRBN` assembles a Gaussian RBN from the generic building blocks in
# :mod:`rbnet.gaussian`. Its parameters mirror those of the paper code: a Gaussian prior, binary non-terminal
# transitions with Gaussian noise (which may also be a mixture, e.g. over transpositions), and terminal transitions that may generate
# multiple observations at once (the number being Poisson distributed).

rbn = GaussianRBN(dim=1,
                  terminal_log_prob=math.log(0.5),
                  prior_sqrt_cov=2.,
                  non_term_sqrt_cov=0.5,
                  term_trans_sqrt_cov=0.5,
                  multi_terminal_lambda=3.)

# %%
# The :meth:`~rbnet.base.RBN.inside` method returns the marginal log-likelihood of the sequence
print(rbn.inside(data))

# %%
# The inside chart stores a scaled Gaussian (log-coefficient, mean, covariance) for every span of the sequence.
# The root node at the top of the chart summarises the whole sequence:
log_coef, mean, cov = rbn.inside_chart[0][0, len(data)]
print(f"root: log-coef={log_coef.item():.2f}, mean={mean.item():.2f}, var={cov.item():.2f}")

# %%
# Learning
# --------
# All parameters are PyTorch parameters, so we can optimise the marginal likelihood with gradient descent.
# Constrained parameters (probabilities) are projected back after each step via ``enforce_constraints``.

optimizer = torch.optim.Adam(rbn.parameters(), lr=0.05)
log_likelihoods = []
for _ in range(30):
    optimizer.zero_grad()
    ll = rbn.inside(data)
    (-ll).backward()
    optimizer.step()
    rbn.enforce_constraints()
    log_likelihoods.append(ll.item())

plt.plot(log_likelihoods)
plt.xlabel("iteration")
plt.ylabel("marginal log-likelihood")
plt.show()
