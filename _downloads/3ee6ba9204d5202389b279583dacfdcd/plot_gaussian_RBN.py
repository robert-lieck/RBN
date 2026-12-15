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
# Worked example from the paper
# -----------------------------
# Appendix B of the paper works through all inside computations by hand for a minimal Gaussian RBN (no
# transpositions or multi-terminal transitions) with
#
# .. math::
#    \mu_P = 0, \quad \Sigma_P = \Sigma_{N_L} = \Sigma_{N_R} = \Sigma_T = 1, \quad p_\mathrm{term} = 1/2
#
# and the sequence :math:`Y = (0, 1, 2, 0)`. We set up the same model (``reg=0`` switches off the small
# regularisation that is otherwise added to covariances) and print the inside chart next to the values reported in
# the paper (Eqs. 128-150). The same comparison is part of the unit tests (``test_paper_appendix_example``).

paper_rbn = GaussianRBN(dim=1, terminal_log_prob=math.log(0.5), reg=0., prior_mean=0.,
                        prior_sqrt_cov=1., term_trans_sqrt_cov=1., non_term_sqrt_cov=1.)
Y = torch.tensor([[0.], [1.], [2.], [0.]])
p_Y = paper_rbn.inside(Y).exp()

# (start, end): (c, mu, Sigma) as reported in Appendix B
paper_values = {
    (0, 2): (2.20e-2, 0.5, 1.), (1, 3): (2.20e-2, 1.5, 1.), (2, 4): (1.51e-2, 1.0, 1.),        # Eqs. (131-133)
    (0, 3): (1.66e-3, 1.0, 17 / 16), (1, 4): (1.58e-3, 0.869, 1.016),                           # Eqs. (140-141)
    (0, 4): (1.76e-4, 0.515, 1.021),                                                            # Eq. (149)
}
print(f"{'span':>6} | {'c (ours)':>9} {'c (paper)':>9} | {'mu (ours)':>9} {'mu (paper)':>10} | "
      f"{'Sigma (ours)':>12} {'Sigma (paper)':>13}")
for (start, end), (c, mu, sigma) in paper_values.items():
    log_c, mean, cov = paper_rbn.inside_chart[0][start, end]
    print(f"{start}:{end:<4} | {log_c.exp().item():9.3g} {c:9.3g} | {mean.item():9.3f} {mu:10.3f} | "
          f"{cov.item():12.3f} {sigma:13.3f}")
print(f"p(Y) = {p_Y.item():.3g} (paper, Eq. 150: 4.63e-5)")

# %%
# Learning
# --------
# All parameters are PyTorch parameters, so we can optimise the marginal likelihood with gradient descent.
# Probabilities are normalised inside the computational graph, so ordinary optimisers work directly;
# ``enforce_constraints`` only keeps the parameters in a canonical range (and is required for probabilities
# in linear space, :class:`~rbnet.util.Prob`, to clip negative weights).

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
