r"""
Particle-based (importance sampling) inside algorithm for RBNs with continuous non-terminal variables and arbitrary,
e.g. neural, transition densities (*neural RBNs*).

Overview
--------

For non-linear transitions, inside probabilities :math:`\beta(x_{i:k})` cannot be computed in closed form. Instead,
each chart cell holds a set of :math:`K` weighted particles

.. math::
    \beta(x_{i:k}) \, dx_{i:k} \;\approx\; \sum_{m=1}^K w^{(m)}_{i:k} \, \delta\big(x_{i:k} - x^{(m)}_{i:k}\big) \, dx_{i:k}

that represent the inside probability as a (non-normalised) measure. Particles are drawn *bottom-up* from an
amortised proposal (an *encoder* or inverse model) and weighted by the forward model (the *decoder*), i.e. we do
backward importance sampling:

- **terminal transitions** (span 1): :math:`x \sim q_T(x \mid y_{i+1})` with weight
  :math:`p_S(\mbox{term}) \, p_T(y_{i+1} \mid x) / (K \, q_T(x \mid y_{i+1}))`
- **binary non-terminal transitions** (span > 1), for each split point :math:`j`: pairs of child particles
  :math:`(x_{i:j}^{(a)}, x_{j:k}^{(b)})` are combined, a parent is proposed as
  :math:`x \sim q_N(x \mid x_{i:j}^{(a)}, x_{j:k}^{(b)})` and weighted by

  .. math::
    w = p_S(\mbox{non-term}) \,
    \frac{p_N(x_{i:j}^{(a)}, x_{j:k}^{(b)} \mid x)}{q_N(x \mid x_{i:j}^{(a)}, x_{j:k}^{(b)})} \,
    w_{i:j}^{(a)} \, w_{j:k}^{(b)} \, \frac{K_{i:j} K_{j:k}}{P}

  where :math:`P` pairs are drawn out of the :math:`K_{i:j} K_{j:k}` possible ones (via random matchings, so that each
  pair is equally likely to be selected); this is an unbiased estimate of the sum over all pairs.
- the **sum over split points** (and transitions) is the union of all particles (the weighted particle sets just add
  up as measures, which corresponds to stratified multiple importance sampling over split points)
- the resulting pool is **reduced** to :math:`K` particles (see :func:`resample`) in an unbiased way
- at the root, the marginal likelihood is :math:`\hat{p}(Y) = \sum_m w^{(m)}_{0:n} \, p_P(x^{(m)}_{0:n})`

The structure (tree) is still marginalised exactly via the CYK-style inside recursion; only the continuous variables
are sampled. :math:`\hat{p}(Y)` is an unbiased estimate of the marginal likelihood, so
:math:`\mathbb{E}[\log\hat{p}(Y)] \le \log p(Y)` is an IWAE-style lower bound that can be maximised end-to-end
(proposals are reparameterised; resampling indices are treated as constants, so the gradient is a *biased* estimate of
the gradient of this bound, as usual for differentiable particle methods: the score-function terms of the discrete
resampling and pairing choices are dropped).

Keeping coverage when reducing particles
----------------------------------------

Exact dynamic programming never loses a sub-solution that looks bad locally but turns out to be the only good
explanation further up. Sampling may. :func:`resample` counteracts this in two unbiased ways:

- **stratification over split points:** every split point (and the terminal transition) keeps at least
  ``min_per_group`` particles; the remaining budget is allocated proportional to the (tempered) mass of each group
- **tempering:** within a group, particles are selected with probability :math:`\pi_m \propto w_m^\alpha` and get the
  weight :math:`w_m / (K_g \pi_m)`; :math:`\alpha < 1` keeps more low-weight particles alive (at the cost of more
  variance), :math:`\alpha = 1` is standard importance resampling, :math:`\alpha = 0` is uniform subsampling

Both keep the particle approximation unbiased, because only the *selection* probabilities change, which is corrected
for by the weights.
"""
import math
import operator
from typing import NamedTuple

import numpy as np
import torch
import torch.utils.checkpoint
from torch.distributions import Normal, Independent

from rbnet.base import NonTermVar, Transition, Cell, Prior
from rbnet.sequential import SequentialRBN


# ----------------------------------------------------------------------------------------------------------------------
# Particle sets and resampling
# ----------------------------------------------------------------------------------------------------------------------

class ParticleSet(NamedTuple):
    r"""
    A weighted particle approximation :math:`\sum_m \exp(\mbox{log\_w}_m) \, \delta(x - x_m)` of an inside
    probability. The remaining fields record the ancestry of each particle, which allows tracing back trees: ``split``
    is the split point (``-1`` for terminal transitions), ``left`` and ``right`` the indices of the child particles in
    the respective child cells.
    """
    x: torch.Tensor        # (N, D)
    log_w: torch.Tensor    # (N,)
    split: torch.Tensor    # (N,) long
    left: torch.Tensor     # (N,) long
    right: torch.Tensor    # (N,) long

    @property
    def size(self):
        return self.x.shape[0]

    @classmethod
    def cat(cls, sets):
        return cls(*(torch.cat(t, dim=0) for t in zip(*sets)))

    def index(self, idx):
        return ParticleSet(*(t[idx] for t in self))


def _systematic(probs, n, generator=None):
    """Systematic resampling: ``n`` indices drawn with expected counts ``n * probs``."""
    u = (torch.rand(1, generator=generator, dtype=probs.dtype).to(probs.device)
         + torch.arange(n, dtype=probs.dtype, device=probs.device)) / n
    cdf = torch.cumsum(probs, dim=0)
    cdf[-1] = 1.
    return torch.searchsorted(cdf, u.clamp(max=1. - 1e-12)).clamp(max=len(probs) - 1)


def _allocate(log_mass, sizes, budget, min_per_group):
    """
    Allocate ``budget`` slots to groups with given (tempered) log-masses, at least ``min_per_group`` per group (unless a
    group is smaller), at most ``sizes[g]`` per group, the rest proportional to mass (largest remainder).
    """
    alloc = torch.minimum(sizes, torch.full_like(sizes, min_per_group))
    if alloc.sum() > budget:
        # not enough budget for minimum allocation: fall back to proportional allocation (at least one each, if possible)
        alloc = torch.minimum(sizes, torch.ones_like(sizes))
        if alloc.sum() > budget:
            raise ValueError("budget smaller than number of groups")
    remaining = budget - int(alloc.sum())
    while remaining > 0:
        free = alloc < sizes
        if not free.any():
            break
        p = torch.where(free, log_mass, torch.full_like(log_mass, -math.inf)).softmax(0)
        ideal = p * remaining
        add = torch.minimum(ideal.floor().long(), sizes - alloc)
        if add.sum() == 0:
            # hand out one slot to the group with largest remainder
            rem = torch.where(free, ideal - ideal.floor(), torch.full_like(ideal, -1.))
            add = torch.zeros_like(alloc)
            add[rem.argmax()] = 1
        alloc = alloc + add
        remaining = budget - int(alloc.sum())
    return alloc


def resample(particles: ParticleSet, n, groups=None, alpha=1., min_per_group=1, generator=None) -> ParticleSet:
    r"""
    Reduce a weighted particle set to (at most) ``n`` particles in an unbiased way, i.e., such that
    :math:`\mathbb{E}[\sum_m \tilde{w}_m f(\tilde{x}_m)] = \sum_m w_m f(x_m)` for any :math:`f`.

    Particles are stratified by ``groups`` (e.g. split points); each group :math:`g` gets :math:`K_g` slots (at least
    ``min_per_group``, the rest proportional to the tempered group mass :math:`(\sum_{m\in g} w_m)^\alpha`). Within a
    group, :math:`K_g` particles are selected via systematic resampling with probabilities
    :math:`\pi_m \propto w_m^\alpha` and get weights :math:`w_m / (K_g \pi_m)`. Selection probabilities are computed
    from detached weights, so gradients flow through the weights of the selected particles.

    :param particles: :class:`ParticleSet` to reduce
    :param n: maximum number of particles to keep
    :param groups: [optional] integer tensor with a group label for each particle
    :param alpha: tempering exponent for selection probabilities (and group allocation)
    :param min_per_group: minimum number of slots per group
    :return: reduced :class:`ParticleSet`

    Stratification is only guaranteed if there are at most ``n`` groups (otherwise it is switched off) and
    ``min_per_group`` times the number of groups fits into ``n`` (otherwise each group gets at least one slot).
    """
    N = particles.size
    if N <= n:
        return particles
    log_w = particles.log_w.detach()
    if torch.any(torch.isnan(log_w) | torch.isposinf(log_w)):
        # numerical blow-up; dropping these particles silently would bias the estimate
        raise RuntimeError("Particle log-weights contain NaN or +inf")
    finite = torch.isfinite(log_w)
    if not finite.any():
        return particles.index(torch.arange(n, device=log_w.device))
    if groups is None:
        groups = torch.zeros(N, dtype=torch.long, device=log_w.device)
    # drop zero-weight particles
    particles, log_w, groups = particles.index(finite), log_w[finite], groups[finite]
    if particles.size <= n:
        return particles
    labels, groups = torch.unique(groups, return_inverse=True)
    G = len(labels)
    if G > n:
        # too many groups: no stratification
        groups = torch.zeros_like(groups)
        G = 1
    sizes = torch.bincount(groups, minlength=G)
    group_log_mass = torch.stack([torch.logsumexp(log_w[groups == g], 0) for g in range(G)])
    alloc = _allocate(alpha * group_log_mass, sizes, n, min_per_group)
    keep_idx, keep_log_w = [], []
    for g in range(G):
        idx = torch.nonzero(groups == g).flatten()
        k = int(alloc[g])
        if k == 0:
            continue
        if k >= len(idx):
            keep_idx.append(idx)
            keep_log_w.append(particles.log_w[idx])
            continue
        log_pi = (alpha * log_w[idx]).log_softmax(0)
        sel = _systematic(log_pi.exp(), k, generator=generator)
        keep_idx.append(idx[sel])
        keep_log_w.append(particles.log_w[idx[sel]] - log_pi[sel] - math.log(k))
    keep_idx = torch.cat(keep_idx)
    out = particles.index(keep_idx)
    return out._replace(log_w=torch.cat(keep_log_w))


# ----------------------------------------------------------------------------------------------------------------------
# Conditional densities (decoders and encoders)
# ----------------------------------------------------------------------------------------------------------------------

class ConditionalDiagGaussian(torch.nn.Module):
    r"""
    A conditional diagonal Gaussian :math:`\mathcal{N}(z; \mu(c), \mbox{diag}(\sigma(c))^2)` where :math:`\mu` is an
    MLP (or a linear/affine map if ``hidden=()``) and :math:`\sigma` is either a learned constant or also predicted by
    the network (``state_dependent_std=True``, bounded to ``[min_std, max_std]``).

    Used both as decoder (forward model, e.g. :math:`p_N(x_{i:j}, x_{j:k} \mid x_{i:k})` with ``in_dim=D``,
    ``out_dim=2D``) and as encoder (proposal, e.g. :math:`q_N(x_{i:k} \mid x_{i:j}, x_{j:k})` with ``in_dim=2D``,
    ``out_dim=D``).
    """

    def __init__(self, in_dim, out_dim, hidden=(64, 64), activation=torch.nn.Tanh, init_std=1.,
                 state_dependent_std=False, min_std=1e-3, max_std=10., residual=True):
        """
        :param in_dim: dimensionality of the conditioning variable
        :param out_dim: dimensionality of the generated variable
        :param hidden: sizes of hidden layers (empty for an affine map)
        :param activation: activation function
        :param init_std: initial standard deviation
        :param state_dependent_std: whether the standard deviation is predicted by the network
        :param min_std: lower bound for the standard deviation
        :param max_std: upper bound for state-dependent standard deviations
        :param residual: add a fixed linear "skip" path that tiles/averages the input to the output (so the network
         starts close to the identity-like map used by the Gaussian RBN)
        """
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim
        self.state_dependent_std = state_dependent_std
        self.min_std, self.max_std = min_std, max_std
        layers, d = [], in_dim
        for h in hidden:
            layers += [torch.nn.Linear(d, h), activation()]
            d = h
        n_out = 2 * out_dim if state_dependent_std else out_dim
        last = torch.nn.Linear(d, n_out)
        if hidden:
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = torch.nn.Sequential(*layers)
        self.register_buffer("skip", self._skip_matrix(in_dim, out_dim) if residual else None)
        raw = math.log(math.expm1(max(init_std - min_std, 1e-6)))
        if state_dependent_std:
            with torch.no_grad():
                last.bias[out_dim:] = raw
            self.raw_std = None
        else:
            self.raw_std = torch.nn.Parameter(torch.full((out_dim,), raw))

    @staticmethod
    def _skip_matrix(in_dim, out_dim):
        """Map that copies the input to each output block (out > in) or averages input blocks (in > out)."""
        if in_dim == out_dim:
            return torch.eye(in_dim)
        if out_dim % in_dim == 0:
            return torch.eye(in_dim).repeat(out_dim // in_dim, 1)
        if in_dim % out_dim == 0:
            return torch.eye(out_dim).repeat(1, in_dim // out_dim) / (in_dim // out_dim)
        return torch.zeros(out_dim, in_dim)

    def set_affine(self, weight, bias=None, std=None):
        """Set parameters of an affine model (``hidden=()``), e.g. to reproduce a known linear-Gaussian model."""
        lin = self.net[-1]
        with torch.no_grad():
            w = torch.as_tensor(weight, dtype=lin.weight.dtype)
            if self.skip is not None:
                w = w - self.skip
            lin.weight[:self.out_dim] = w
            lin.bias[:self.out_dim] = 0. if bias is None else torch.as_tensor(bias, dtype=lin.bias.dtype)
            if std is not None:
                raw = torch.log(torch.expm1((torch.as_tensor(std, dtype=lin.bias.dtype) - self.min_std).clamp(min=1e-6)))
                if self.state_dependent_std:
                    lin.weight[self.out_dim:] = 0.
                    lin.bias[self.out_dim:] = raw
                else:
                    self.raw_std[:] = raw

    def forward(self, c):
        out = self.net(c)
        mean = out[..., :self.out_dim]
        if self.skip is not None:
            mean = mean + c @ self.skip.T
        if self.state_dependent_std:
            std = self.min_std + torch.nn.functional.softplus(out[..., self.out_dim:]).clamp(max=self.max_std)
        else:
            std = (self.min_std + torch.nn.functional.softplus(self.raw_std)).expand_as(mean)
        return Independent(Normal(mean, std), 1)


class ConditionalMixtureDiagGaussian(torch.nn.Module):
    r"""
    A conditional mixture of ``n_components`` diagonal Gaussians (mixture density network) for multi-modal
    proposals. Sampling is *not* reparameterised (component choice is discrete), so this is meant for encoders trained
    with :meth:`ParticleRBN.sleep_loss` (only ``log_prob`` needs gradients).
    """

    def __init__(self, in_dim, out_dim, n_components=2, hidden=(64, 64), activation=torch.nn.Tanh, min_std=1e-3,
                 residual=False):
        """
        :param residual: add the fixed linear skip path of :class:`ConditionalDiagGaussian` to all component means
         (e.g. the average of the children for a binary encoder), so that means extrapolate linearly beyond the range
         seen in training instead of saturating with the network
        """
        super().__init__()
        self.in_dim, self.out_dim, self.n_components, self.min_std = in_dim, out_dim, n_components, min_std
        layers, d = [], in_dim
        for h in hidden:
            layers += [torch.nn.Linear(d, h), activation()]
            d = h
        layers.append(torch.nn.Linear(d, n_components * (1 + 2 * out_dim)))
        self.net = torch.nn.Sequential(*layers)
        skip = ConditionalDiagGaussian._skip_matrix(in_dim, out_dim) if residual else None
        if skip is not None and not skip.any():
            raise ValueError(f"residual=True needs out_dim and in_dim to be multiples of each other (got {in_dim}, {out_dim})")
        self.register_buffer("skip", skip)

    def forward(self, c):
        out = self.net(c)
        M, D = self.n_components, self.out_dim
        logits = out[..., :M]
        means = out[..., M:M + M * D].unflatten(-1, (M, D))
        if self.skip is not None:
            means = means + (c @ self.skip.T)[..., None, :]
        std = self.min_std + torch.nn.functional.softplus(out[..., M + M * D:].unflatten(-1, (M, D)))
        return _MixtureWithSample(torch.distributions.Categorical(logits=logits), Independent(Normal(means, std), 1))


class _MixtureWithSample(torch.distributions.MixtureSameFamily):
    r"""
    Mixture whose ``rsample`` falls back to ``sample`` (no reparameterisation). Samples carry no gradient, so the
    importance weights cannot provide a correct gradient for the encoder; the inside pass therefore detaches
    :math:`\log q` for such encoders (see :func:`_proposal_log_prob`), and they have to be trained otherwise (e.g. with
    :meth:`ParticleRBN.sleep_loss`).
    """
    has_rsample = True
    reparameterised = False

    def rsample(self, sample_shape=torch.Size()):
        return self.sample(sample_shape)


def _proposal_log_prob(q, x):
    r"""
    :math:`\log q(x)` for importance weights; detached for proposals whose samples are not reparameterised (their
    gradient w.r.t. the encoder would lack the score-function term and not be the gradient of the bound)
    """
    log_q = q.log_prob(x)
    return log_q if getattr(q, "reparameterised", True) else log_q.detach()


class SpanGuide(torch.nn.Module):
    r"""
    Amortised per-span posterior guide :math:`q(x_{i:j} \mid Y)`, used as an additional proposal in
    :func:`batched_inside` (attach it as ``model.guide``). Unlike the encoders, which propose a node from its children
    only, the guide sees the whole sequence: a bidirectional LSTM reads :math:`Y`, a span :math:`i{:}j` is represented
    by the differences of the forward and backward states at its boundaries (its content) together with the states at
    the boundaries themselves (its context), and a mixture density network maps this representation to a distribution
    over the span's latent value. It is trained with :meth:`ParticleRBN.sleep_loss` (on spans of trees sampled from
    the model), so it approximates the posterior marginal of each node under the model.

    With ``model.guide_context = True``, the span representation is also appended to the input of the binary encoder,
    which then proposes :math:`q(x_{i:k} \mid x_{i:j}, x_{j:k}, Y)` (its ``in_dim`` must be ``2 * dim + 4 * rnn_hidden``).
    """

    def __init__(self, obs_dim, dim, rnn_hidden=64, n_components=2, hidden=(64, 64), num_layers=1):
        super().__init__()
        self.rnn_hidden = rnn_hidden
        self.rnn = torch.nn.LSTM(obs_dim, rnn_hidden, num_layers=num_layers, batch_first=True, bidirectional=True)
        self.head = ConditionalMixtureDiagGaussian(4 * rnn_hidden, dim, n_components, hidden=hidden)

    def encode(self, Y):
        """
        :param Y: observations of shape ``(B, n, obs_dim)``
        :return: context ``(f, b)``: forward states ``f[:, k]`` after the first ``k`` observations and backward states
         ``b[:, k]`` of observations ``k, ..., n - 1`` (both of shape ``(B, n + 1, rnn_hidden)``, zero at the ends)
        """
        h, _ = self.rnn(Y)
        H = self.rnn_hidden
        zeros = h.new_zeros(h.shape[0], 1, H)
        return torch.cat([zeros, h[..., :H]], 1), torch.cat([h[..., H:], zeros], 1)

    def span_distribution(self, context, start, end):
        """
        :param context: as returned by :meth:`encode`
        :param start: start indices (long tensor of shape ``(C,)``)
        :param end: end indices (shape ``(C,)``)
        :return: distribution with batch shape ``(B, C)``
        """
        return self.head(self.span_features(context, start, end))

    @staticmethod
    def span_features(context, start, end):
        """Span representations of shape ``(B, C, 4 * rnn_hidden)`` (content and context, see class description)."""
        f, b = context
        return torch.cat([f[:, end] - f[:, start], b[:, start] - b[:, end], f[:, start], b[:, end]], -1)

    def level(self, context, length):
        """Distributions for all spans of one length, batch shape ``(B, n - length + 1)``."""
        n = context[0].shape[1] - 1
        start = torch.arange(n - length + 1, device=context[0].device)
        return self.span_distribution(context, start, start + length)


# ----------------------------------------------------------------------------------------------------------------------
# RBN components
# ----------------------------------------------------------------------------------------------------------------------

class ParticleNonTermVar(NonTermVar):
    """
    A real-valued non-terminal variable whose inside probabilities are represented by :class:`ParticleSet`\\ s.
    Mixtures are unions of particle sets, reduced to ``n_particles`` via :func:`resample`.
    """

    def __init__(self, dim, n_particles=64, alpha=1., min_per_group=1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dim = dim
        self.n_particles = n_particles
        self.alpha = alpha
        self.min_per_group = min_per_group

    def get_chart(self, n, *args, **kwargs):  # noqa: ARG002 (interface; dict chart for any n)
        return {}

    def mixture(self, components, groups=None):
        """
        :param components: iterable of :class:`ParticleSet` objects (e.g. one per split point and transition)
        :param groups: [optional] group label for each component (defaults to one group per component)
        :return: reduced :class:`ParticleSet`
        """
        components = list(components)
        if groups is None:
            groups = range(len(components))
        labels = torch.cat([torch.full((c.size,), g, dtype=torch.long, device=c.log_w.device)
                            for c, g in zip(components, groups)])
        pool = ParticleSet.cat(components)
        return resample(pool, self.n_particles, groups=labels, alpha=self.alpha, min_per_group=self.min_per_group)


class ParticleTerminalTransition(Transition):
    r"""
    Terminal transition :math:`p_T(y_{i+1} \mid x_{i:i+1})` (decoder) with proposal :math:`q_T(x_{i:i+1} \mid y_{i+1})`
    (encoder). Only applies to spans of length one. Returns a list with one :class:`ParticleSet` of
    ``n_particles`` proposals.
    """

    def __init__(self, decoder, encoder, n_particles=64):
        super().__init__()
        self.decoder = decoder
        self.encoder = encoder
        self.n_particles = n_particles

    def inside_marginals(self, location, inside_chart, terminal_chart, **kwargs):  # noqa: ARG002 (interface)
        start, end = location
        if end - start != 1:
            return []
        y = terminal_chart[start]
        q = self.encoder(y[None])
        x = q.rsample((self.n_particles,))[:, 0]                      # (K, D)
        log_w = (self.decoder(x).log_prob(y.expand(self.n_particles, -1)) - _proposal_log_prob(q, x[:, None])[:, 0]
                 - math.log(self.n_particles))
        minus_one = torch.full((self.n_particles,), -1, dtype=torch.long, device=x.device)
        return [ParticleSet(x, log_w, minus_one, minus_one, minus_one)]


class ParticleBinaryTransition(Transition):
    r"""
    Binary non-terminal transition :math:`p_N(x_{i:j}, x_{j:k} \mid x_{i:k})` (decoder, a density over the
    concatenated children) with proposal :math:`q_N(x_{i:k} \mid x_{i:j}, x_{j:k})` (encoder). For each split point,
    ``pairs_factor * K`` child pairs are selected via random matchings and one parent is proposed for each pair. All
    split points are processed in one batch. Returns one :class:`ParticleSet` per split point.
    """

    def __init__(self, decoder, encoder, pairs_factor=1, all_pairs=False, left_idx=0, right_idx=0):
        """
        :param decoder: conditional density over concatenated children given parent
        :param encoder: conditional density over parent given concatenated children
        :param pairs_factor: number of random matchings per split point (each matching uses every left and every right
         particle once, if they have the same number of particles)
        :param all_pairs: use all combinations of child particles instead (quadratic cost)
        """
        super().__init__()
        self.decoder = decoder
        self.encoder = encoder
        self.pairs_factor = pairs_factor
        self.all_pairs = all_pairs
        self.left_idx, self.right_idx = left_idx, right_idx

    def _pairs(self, n_l, n_r, device=None):
        """
        Indices of child pairs. Each of the ``n_l * n_r`` pairs has the same marginal probability of being selected,
        so reweighting by ``n_l * n_r / n_pairs`` gives an unbiased estimate of the sum over all pairs.
        """
        if self.all_pairs:
            a, b = torch.meshgrid(torch.arange(n_l, device=device), torch.arange(n_r, device=device), indexing="ij")
            return a.flatten(), b.flatten()
        if n_l == n_r:
            # random matchings (each particle is used exactly once per matching)
            a = torch.cat([torch.randperm(n_l, device=device) for _ in range(self.pairs_factor)])
            b = torch.cat([torch.randperm(n_r, device=device) for _ in range(self.pairs_factor)])
            return a, b
        n = self.pairs_factor * max(n_l, n_r)
        return torch.randint(n_l, (n,), device=device), torch.randint(n_r, (n,), device=device)

    def inside_marginals(self, location, inside_chart, terminal_chart, **kwargs):  # noqa: ARG002 (interface)
        start, end = location
        if end - start < 2:
            return []
        xl, xr, lw, js, ia, ib = [], [], [], [], [], []
        for split in range(start + 1, end):
            left = inside_chart[self.left_idx][start, split]
            right = inside_chart[self.right_idx][split, end]
            a, b = self._pairs(left.size, right.size, device=left.x.device)
            xl.append(left.x[a])
            xr.append(right.x[b])
            lw.append(left.log_w[a] + right.log_w[b] + math.log(left.size * right.size / len(a)))
            js.append(torch.full((len(a),), split, dtype=torch.long, device=a.device))
            ia.append(a)
            ib.append(b)
        children = torch.cat([torch.cat(xl), torch.cat(xr)], dim=-1)  # (P, 2D)
        q = self.encoder(children)
        x = q.rsample()                                                # (P, D)
        log_w = self.decoder(x).log_prob(children) - _proposal_log_prob(q, x) + torch.cat(lw)
        js, ia, ib = torch.cat(js), torch.cat(ia), torch.cat(ib)
        sizes = [len(t) for t in xl]
        return [ParticleSet(*t) for t in zip(*(s.split(sizes) for s in (x, log_w, js, ia, ib)))]


class ParticleCell(Cell):
    """
    Cell with a terminal and a binary transition and a static structural distribution over the two.
    """

    def __init__(self, variable, terminal_transition, binary_transition, terminal_prob=0.5, learn_structure=False):
        super().__init__(variable=variable)
        self.terminal_transition = terminal_transition
        self.binary_transition = binary_transition
        logit = torch.tensor(math.log(terminal_prob) - math.log(1 - terminal_prob))
        if learn_structure:
            self.terminal_logit = torch.nn.Parameter(logit)
        else:
            self.register_buffer("terminal_logit", logit)

    def transitions(self):
        yield from [self.terminal_transition, self.binary_transition]

    def inside_mixture(self, inside_marginals):
        term, binary = inside_marginals
        log_p_term = torch.nn.functional.logsigmoid(self.terminal_logit)
        log_p_non_term = torch.nn.functional.logsigmoid(-self.terminal_logit)
        components = ([p._replace(log_w=p.log_w + log_p_term) for p in term] +
                      [p._replace(log_w=p.log_w + log_p_non_term) for p in binary])
        return self.variable.mixture(components)


class ParticlePrior(Prior):
    r"""
    Prior :math:`p_P(x_{0:n})`; the marginal log-likelihood is estimated as
    :math:`\log \sum_m w^{(m)}_{0:n} \, p_P(x^{(m)}_{0:n})`.
    """

    def __init__(self, dim, mean=0., std=1., learn=False):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.get_default_dtype()).expand(dim).clone()
        log_std = torch.as_tensor(std, dtype=torch.get_default_dtype()).log().expand(dim).clone()
        if learn:
            self.mean, self.log_std = torch.nn.Parameter(mean), torch.nn.Parameter(log_std)
        else:
            self.register_buffer("mean", mean)
            self.register_buffer("log_std", log_std)

    def distribution(self):
        return Independent(Normal(self.mean, self.log_std.exp()), 1)

    def root_log_weights(self, root):
        return root.log_w + self.distribution().log_prob(root.x)

    def marginal_likelihood(self, root_location, inside_chart, **kwargs):
        return torch.logsumexp(self.root_log_weights(inside_chart[0][root_location]), 0)


class ParticleRBN(SequentialRBN):
    r"""
    An RBN with a single continuous non-terminal variable type of dimensionality ``dim`` that generates
    ``obs_dim``-dimensional observations, with arbitrary transition densities and particle-based inside computation.
    :meth:`inside` returns the estimated marginal *log*-likelihood :math:`\log\hat{p}(Y)`.

    Use :meth:`neural` or :meth:`linear_gaussian` to construct instances.
    """

    def __init__(self, dim, obs_dim, terminal_decoder, terminal_encoder, binary_decoder, binary_encoder,
                 prior=None, n_particles=64, alpha=1., min_per_group=1, pairs_factor=1, all_pairs=False,
                 terminal_prob=0.5, learn_structure=False):
        variable = ParticleNonTermVar(dim, n_particles=n_particles, alpha=alpha, min_per_group=min_per_group)
        cell = ParticleCell(
            variable=variable,
            terminal_transition=ParticleTerminalTransition(terminal_decoder, terminal_encoder, n_particles=n_particles),
            binary_transition=ParticleBinaryTransition(binary_decoder, binary_encoder,
                                                       pairs_factor=pairs_factor, all_pairs=all_pairs),
            terminal_prob=terminal_prob, learn_structure=learn_structure,
        )
        super().__init__(cells=[cell], prior=ParticlePrior(dim) if prior is None else prior)
        self.dim, self.obs_dim = dim, obs_dim

    def inside(self, *args, **kwargs):
        """As :meth:`rbnet.base.RBN.inside` (does not use a :class:`SpanGuide`; see :func:`batched_inside`)."""
        _check_no_guide_context(self, "ParticleRBN.inside")
        return super().inside(*args, **kwargs)

    @classmethod
    def neural(cls, dim, obs_dim=None, hidden=(64, 64), state_dependent_std=False, init_std=1.,
               decoder_init_std=None, **kwargs):
        """
        Neural RBN: all decoders and encoders are MLPs with Gaussian outputs (see :class:`ConditionalDiagGaussian`).

        :param init_std: initial standard deviation of encoders (and decoders unless ``decoder_init_std`` is given)
        :param decoder_init_std: [optional] initial standard deviation of decoders
        """
        obs_dim = dim if obs_dim is None else obs_dim
        decoder_init_std = init_std if decoder_init_std is None else decoder_init_std

        def g(i, o, std):
            return ConditionalDiagGaussian(i, o, hidden=hidden, state_dependent_std=state_dependent_std,
                                           init_std=std)

        return cls(dim, obs_dim,
                   terminal_decoder=g(dim, obs_dim, decoder_init_std), terminal_encoder=g(obs_dim, dim, init_std),
                   binary_decoder=g(dim, 2 * dim, decoder_init_std), binary_encoder=g(2 * dim, dim, init_std),
                   **kwargs)

    @classmethod
    def linear_gaussian(cls, dim, term_std, left_std, right_std, prior_std=1., encoder_hidden=(),
                        analytic_proposals=True, **kwargs):
        r"""
        Linear-Gaussian RBN with identity maps, equivalent to :class:`~rbnet.gaussian.GaussianRBN` with isotropic or
        diagonal covariances: :math:`x_{i:j} \sim \mathcal{N}(x_{i:k}, \sigma_L^2)`,
        :math:`x_{j:k} \sim \mathcal{N}(x_{i:k}, \sigma_R^2)`, :math:`y \sim \mathcal{N}(x, \sigma_T^2)`. Used to
        validate the particle approximation against exact results.

        If ``analytic_proposals``, the encoders are the local posteriors under a flat prior,
        :math:`q_T(x \mid y) = \mathcal{N}(y, \sigma_T^2)` and
        :math:`q_N(x \mid x_L, x_R) \propto \mathcal{N}(x_L; x, \sigma_L^2)\,\mathcal{N}(x_R; x, \sigma_R^2)`
        (this makes the local importance weights constant). Otherwise, encoders are learnable networks with hidden
        layers ``encoder_hidden``.
        """
        term_std, left_std, right_std = (torch.as_tensor(s, dtype=torch.get_default_dtype()).expand(dim)
                                         for s in (term_std, left_std, right_std))
        eye = torch.eye(dim)
        term_dec = ConditionalDiagGaussian(dim, dim, hidden=())
        term_dec.set_affine(eye, std=term_std)
        bin_dec = ConditionalDiagGaussian(dim, 2 * dim, hidden=())
        bin_dec.set_affine(torch.cat([eye, eye]), std=torch.cat([left_std, right_std]))
        for p in list(term_dec.parameters()) + list(bin_dec.parameters()):
            p.requires_grad_(False)
        if analytic_proposals:
            term_enc = ConditionalDiagGaussian(dim, dim, hidden=())
            term_enc.set_affine(eye, std=term_std)
            vl, vr = left_std ** 2, right_std ** 2
            bin_enc = ConditionalDiagGaussian(2 * dim, dim, hidden=())
            bin_enc.set_affine(torch.cat([torch.diag(vr / (vl + vr)), torch.diag(vl / (vl + vr))], dim=1),
                               std=(vl * vr / (vl + vr)).sqrt())
            # the analytic proposals are part of the exact reference: keep them fixed
            for p in list(term_enc.parameters()) + list(bin_enc.parameters()):
                p.requires_grad_(False)
        else:
            term_enc = ConditionalDiagGaussian(dim, dim, hidden=encoder_hidden)
            bin_enc = ConditionalDiagGaussian(2 * dim, dim, hidden=encoder_hidden)
        return cls(dim, dim, terminal_decoder=term_dec, terminal_encoder=term_enc,
                   binary_decoder=bin_dec, binary_encoder=bin_enc, prior=ParticlePrior(dim, std=prior_std), **kwargs)

    def init_inside(self, sequence):
        kwargs = self._factory_kwargs()
        sequence = (sequence.to(**kwargs) if torch.is_tensor(sequence) else
                    torch.as_tensor(np.asarray(sequence, dtype=np.float64)).to(**kwargs))
        if sequence.dim() == 1:
            sequence = sequence[:, None]
        super().init_inside(sequence=sequence)

    @torch.no_grad()
    def sample(self, min_len=1, max_len=None, max_tries=10000):
        """
        Sample a sequence from the generative model (rejection sampling on the length).

        :return: ``(y, tree, x)`` with observations ``y`` of shape ``(n, obs_dim)``, the tree (as in
         :meth:`sample_tree`) and a dict mapping spans to latent values
        """
        cell = self._cells[0]
        p_term = torch.sigmoid(cell.terminal_logit).item()
        for _ in range(max_tries):
            leaves, latents, ok = [], {}, True

            def gen(x, depth):
                nonlocal ok
                if not ok:
                    return None
                if torch.rand(()) < p_term:
                    i = len(leaves)
                    leaves.append(cell.terminal_transition.decoder(x[None]).sample()[0])
                    latents[(i, i + 1)] = x
                    return i, i + 1
                if max_len is not None and len(leaves) + 2 > max_len or depth > 100:
                    ok = False
                    return None
                children = cell.binary_transition.decoder(x[None]).sample()[0]
                left = gen(children[:self.dim], depth + 1)
                right = gen(children[self.dim:], depth + 1)
                if not ok:
                    return None
                start = left[0][0] if not isinstance(left[0], int) else left[0]
                end = right[0][1] if not isinstance(right[0], int) else right[1]
                latents[(start, end)] = x
                return (start, end), left, right

            tree = gen(self.prior.distribution().sample(), 0)
            if ok and len(leaves) >= min_len and (max_len is None or len(leaves) <= max_len):
                return torch.stack(leaves), tree, latents
        raise RuntimeError("could not sample sequence with requested length")

    def sleep_loss(self, n_samples=16, min_len=1, max_len=None):
        r"""
        Sleep-phase loss for the encoders (as in wake-sleep / reweighted wake-sleep): sample sequences, trees, and
        latent values from the generative model (decoders and prior) and return the average negative log-likelihood of
        the true parents under the encoders, :math:`-\log q_T(x \mid y)` for terminal transitions and
        :math:`-\log q_N(x \mid x_L, x_R)` for non-terminal transitions. If the model has a :class:`SpanGuide` as
        attribute ``guide``, its loss :math:`-\log q(x_{i:j} \mid Y)` (averaged over all nodes) is added. Only encoder
        and guide parameters receive gradients (samples are drawn without gradients).
        """
        cell = self._cells[0]
        guide = getattr(self, "guide", None)
        guide_loss, n_guide = 0., 0
        guide_context = guide is not None and getattr(self, "guide_context", False)
        bin_spans, bin_ctx = [], []
        term_in, term_out, bin_in, bin_out = [], [], [], []
        for _ in range(n_samples):
            y, tree, latents = self.sample(min_len=min_len, max_len=max_len)

            def walk(node):
                if isinstance(node[0], int):
                    term_in.append(y[node[0]])
                    term_out.append(latents[node])
                    return node
                left, right = walk(node[1]), walk(node[2])
                bin_in.append(torch.cat([latents[left], latents[right]]))
                bin_out.append(latents[node[0]])
                bin_spans.append(node[0])
                return node[0]

            n_bin_before = len(bin_spans)
            walk(tree)
            if guide is not None:
                context = guide.encode(y[None])
                if guide_context and len(bin_spans) > n_bin_before:
                    sp = bin_spans[n_bin_before:]
                    bin_ctx.append(guide.span_features(context, torch.tensor([a for a, _ in sp], device=y.device),
                                                       torch.tensor([b for _, b in sp], device=y.device))[0])
                spans = list(latents)
                start = torch.tensor([sp[0] for sp in spans], device=y.device)
                end = torch.tensor([sp[1] for sp in spans], device=y.device)
                guide_loss = guide_loss - guide.span_distribution(context, start, end).log_prob(
                    torch.stack([latents[sp] for sp in spans])[None]).sum()
                n_guide += len(spans)
        loss = -cell.terminal_transition.encoder(torch.stack(term_in)).log_prob(torch.stack(term_out)).sum()
        if bin_in:
            enc_in = torch.stack(bin_in)
            if guide_context:
                enc_in = torch.cat([enc_in, torch.cat(bin_ctx)], -1)
            loss = loss - cell.binary_transition.encoder(enc_in).log_prob(torch.stack(bin_out)).sum()
        loss = loss / (len(term_in) + len(bin_in))
        if guide is not None:
            loss = loss + guide_loss / n_guide
        return loss

    @torch.no_grad()
    def sample_tree(self, generator=None):
        """
        Trace back a tree from the particle ancestry (requires a preceding call to :meth:`inside`). The root particle
        is drawn proportional to its weight times the prior. This is an approximate posterior sample.

        :return: nested tuples of ``(start, end)`` spans: a leaf is ``(start, end)``, an internal node is
         ``((start, end), left_subtree, right_subtree)``
        """
        chart = self.inside_chart[0]
        root = chart[self.root_location]
        idx = torch.multinomial(self.prior.root_log_weights(root).softmax(0), 1, generator=generator).item()

        def trace(start, end, i):
            p = chart[start, end]
            j = int(p.split[i])
            if j < 0:
                return start, end
            return (start, end), trace(start, j, int(p.left[i])), trace(j, end, int(p.right[i]))

        return trace(*self.root_location, idx)

    @torch.no_grad()
    def split_posterior(self, location=None):
        """
        Approximate posterior over the split point of a span from the particle ancestry (mass of each split point among
        the particles of that span); defaults to the root span (including the prior).
        """
        location = self.root_location if location is None else location
        p = self.inside_chart[0][location]
        log_w = self.prior.root_log_weights(p) if location == self.root_location else p.log_w
        probs = torch.zeros(location[1] - location[0] + 1, dtype=log_w.dtype, device=log_w.device)
        probs.index_add_(0, (p.split - location[0]).clamp(min=0), log_w.softmax(0))
        return probs


def tree_spans(tree):
    """Set of internal (start, end) spans of a tree as returned by :meth:`ParticleRBN.sample_tree`."""
    if _is_leaf(tree):
        return set()
    return {tree_span(tree)} | tree_spans(tree[1]) | tree_spans(tree[2])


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

def enumerate_trees(start, end):
    """All binary trees over ``[start, end)`` (as in :meth:`ParticleRBN.sample_tree`); Catalan-many, small n only."""
    if end - start == 1:
        return [(start, end)]
    return [((start, end), l, r)
            for j in range(start + 1, end)
            for l in enumerate_trees(start, j)
            for r in enumerate_trees(j, end)]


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


# ----------------------------------------------------------------------------------------------------------------------
# Batched inside pass
# ----------------------------------------------------------------------------------------------------------------------

class BatchedChart(NamedTuple):
    """
    Particles of all cells of one span length (level) for a batch of sequences: ``x`` has shape ``(B, C, K, D)`` and
    the other fields ``(B, C, K)``, where ``C = n - length + 1`` is the number of cells (start positions) of the level.
    ``split`` is the absolute split point (``-1`` for terminals), ``left``/``right`` index the child particles.
    """
    x: torch.Tensor
    log_w: torch.Tensor
    split: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor


def _batched_allocation(log_mass, K, min_per_group):
    """
    Vectorised version of :func:`_allocate` for groups of equal size ``>= K``: ``log_mass`` has shape ``(..., G)``,
    returns integer allocations ``(..., G)`` summing to ``K`` (at least ``min_per_group`` per group, rest proportional
    to mass, largest remainder). Requires ``G * min_per_group <= K``.
    """
    G = log_mass.shape[-1]
    base = min_per_group
    remaining = K - G * base
    p = log_mass.softmax(-1)
    p = torch.where(torch.isnan(p), torch.full_like(p, 1. / G), p)         # all-zero rows: uniform allocation
    ideal = p * remaining
    alloc = ideal.floor().long()
    left_over = remaining - alloc.sum(-1, keepdim=True)                    # (..., 1)
    rank = (ideal - alloc).argsort(-1, descending=True).argsort(-1)        # rank of remainder
    alloc = alloc + (rank < left_over).long()
    return alloc + base


def batched_resample(pool: BatchedChart, K, alpha=1., min_per_group=1, n_groups=1):
    r"""
    Batched, unbiased reduction of particle pools to ``K`` particles (same scheme as :func:`resample`): pools have
    shape ``(B, C, N)`` with ``N = n_groups * P`` particles, ordered by group (``P`` particles per group, ``P >= K``).
    Each group gets at least ``min_per_group`` slots (if ``n_groups * min_per_group <= K``, otherwise no
    stratification), the rest proportional to the tempered group mass; within a group, particles are selected by
    systematic resampling with probabilities :math:`\pi \propto w^\alpha` and reweighted by :math:`w / (K_g \pi)`.
    Unlike :func:`resample`, ``min_per_group=0`` switches stratification off, and zero-weight particles are not
    dropped beforehand (a group with only zero weights is sampled uniformly and keeps zero weights).
    """
    B, C, N = pool.log_w.shape
    if N <= K:
        return pool
    log_w = pool.log_w.detach()
    if n_groups * min_per_group > K:
        # not enough slots for the minimum per group: at least one each if possible, otherwise no stratification
        min_per_group = 1 if n_groups <= K else 0
    if min_per_group == 0:
        n_groups, min_per_group = 1, 1
    G, P = n_groups, N // n_groups
    lw = log_w.view(B, C, G, P)
    # tempered weights (keep zero weights at zero, also for alpha = 0)
    log_pi = torch.where(torch.isfinite(lw), alpha * lw, lw).log_softmax(-1)  # within-group selection probabilities
    group_log_mass = torch.logsumexp(lw, -1)                                 # (B, C, G)
    # groups whose particles all have zero weight: select uniformly (selected weights stay zero, no NaNs)
    log_pi = torch.where(torch.isfinite(group_log_mass)[..., None], log_pi, torch.full_like(log_pi, -math.log(P)))
    alloc = _batched_allocation(torch.where(torch.isfinite(group_log_mass), alpha * group_log_mass, group_log_mass),
                                K, min_per_group)                            # (B, C, G)
    # slots: group of each slot and its rank within the group
    # vectorised: cumulative allocation -> group of slot k is the number of groups whose start <= k
    ends = alloc.cumsum(-1)                                                  # (B, C, G)
    k = torch.arange(K, device=log_w.device)
    slot_group = (k[None, None, :, None] >= ends[..., None, :]).sum(-1)      # (B, C, K)
    starts = ends - alloc
    slot_rank = k[None, None, :] - starts.gather(-1, slot_group)             # (B, C, K)
    k_g = alloc.gather(-1, slot_group).to(log_w.dtype)                       # (B, C, K)
    u = (torch.rand(B, C, G, device=log_w.device, dtype=log_w.dtype).gather(-1, slot_group) + slot_rank) / k_g
    cdf = log_pi.exp().cumsum(-1)                                            # (B, C, G, P)
    cdf[..., -1] = 1.
    cdf_slot = cdf.gather(2, slot_group[..., None].expand(B, C, K, P))       # (B, C, K, P)
    idx_in_group = torch.searchsorted(cdf_slot, u[..., None].clamp(max=1 - 1e-12)).squeeze(-1).clamp(max=P - 1)
    idx = slot_group * P + idx_in_group                                      # (B, C, K) index into pool
    sel_log_pi = log_pi.view(B, C, N).gather(-1, idx)
    out = BatchedChart(*(t.gather(2, idx) if t.dim() == 3 else
                         t.gather(2, idx[..., None].expand(B, C, K, t.shape[-1])) for t in pool))
    return out._replace(log_w=out.log_w - sel_log_pi - k_g.log())


def _check_no_guide_context(model, name):
    if getattr(model, "guide", None) is not None and getattr(model, "guide_context", False):
        raise NotImplementedError(f"{name} does not support guide_context (use batched_inside)")


def _defensive_mixture(x_q, log_q, x_g, log_g, guide_prob):
    """
    Sample from the defensive mixture ``(1 - guide_prob) q + guide_prob g``, given samples ``x_q`` and ``x_g`` of
    the same shape from both components and functions ``log_q``, ``log_g`` returning their log-densities. Returns
    the samples and their mixture log-density (both detached: the guide is trained separately).
    """
    use_guide = torch.rand(x_q.shape[:-1], device=x_q.device) < guide_prob
    x = torch.where(use_guide[..., None], x_g, x_q).detach()
    log_mix = math.log(guide_prob) + log_g(x)
    if guide_prob < 1:
        log_mix = torch.logaddexp(math.log1p(-guide_prob) + log_q(x), log_mix)
    return x, log_mix.detach()


def batched_inside(model: "ParticleRBN", Y, return_charts=False, checkpoint=False):
    r"""
    Batched particle inside pass for a :class:`ParticleRBN`: same estimator as :meth:`ParticleRBN.inside` (terminal
    proposals, random matchings of child particles, pooling over split points, :func:`batched_resample`), but
    vectorised over a batch of sequences *of equal length* and over all cells (and split points) of a span length.
    The cost is one encoder and one decoder call per span length.

    :param model: :class:`ParticleRBN` (only uses its modules and settings)
    :param Y: observations of shape ``(B, n, obs_dim)`` (or ``(B, n)`` for one-dimensional observations); converted to
     the model's dtype and device
    :param return_charts: also return the list of :class:`BatchedChart` per span length (index ``l - 1``)
    :param checkpoint: use gradient checkpointing per span length: intermediate results of a level (the pooled
     particles of all split points and the network activations) are recomputed in the backward pass instead of being
     stored. Only the reduced charts are kept, so memory grows like :math:`n^2` instead of :math:`n^3`, at the cost of
     a second forward pass. The random number state is restored for the recomputation, so the result is identical,
     provided all kernels are deterministic (a recomputation that selects different particles raises an error).
     Returned charts must not be modified in place before the backward pass.
    :return: estimated log-likelihoods of shape ``(B,)``

    If the model has a :class:`SpanGuide` as attribute ``guide``, particles are drawn from the defensive mixture
    :math:`(1 - \alpha)\,q + \alpha\,q_{\text{guide}}` of the encoder and the guide, with
    :math:`\alpha` = ``model.guide_prob`` (default 0.5), and weighted with the mixture density. The estimator stays
    unbiased; samples and proposal densities then carry no gradient (encoders and guide are trained with
    :meth:`ParticleRBN.sleep_loss`).
    """
    cell = model._cells[0]
    var, term, binary = cell.variable, cell.terminal_transition, cell.binary_transition
    if binary.all_pairs:
        raise NotImplementedError("all_pairs is not supported in the batched inside pass")
    kwargs = model._factory_kwargs()
    Y = (Y.to(**kwargs) if torch.is_tensor(Y) else torch.as_tensor(np.asarray(Y, dtype=np.float64)).to(**kwargs))
    if Y.dim() == 2:
        Y = Y[..., None]
    if term.n_particles < var.n_particles:
        raise ValueError(f"The batched inside pass needs at least as many terminal particles ({term.n_particles}) as "
                         f"particles per cell ({var.n_particles})")
    B, n, _ = Y.shape
    K, D = var.n_particles, model.dim
    dev = Y.device
    log_p_term = torch.nn.functional.logsigmoid(cell.terminal_logit)
    log_p_non_term = torch.nn.functional.logsigmoid(-cell.terminal_logit)
    # level 1: terminal proposals
    guide = getattr(model, "guide", None)
    if guide is not None:
        guide_prob = float(getattr(model, "guide_prob", 0.5))
        if not 0 <= guide_prob <= 1 or (guide_prob == 0 and not getattr(model, "guide_context", False)):
            raise ValueError(f"guide_prob must be in (0, 1], or in [0, 1] with guide_context (got {guide_prob})")
        context = guide.encode(Y)
    guide_context = guide is not None and getattr(model, "guide_context", False)
    q = term.encoder(Y)                                                      # batch (B, n)
    if guide is None or guide_prob == 0:
        x = q.rsample((term.n_particles,))                                   # (Kt, B, n, D)
        log_q = _proposal_log_prob(q, x)
    else:
        g = guide.level(context, 1)                                          # batch (B, n)
        x, log_q = _defensive_mixture(q.sample((term.n_particles,)), q.log_prob,
                                      g.sample((term.n_particles,)), g.log_prob, guide_prob)
    log_w = (term.decoder(x).log_prob(Y.expand(term.n_particles, -1, -1, -1)) - log_q
             - math.log(term.n_particles) + log_p_term)
    x, log_w = x.permute(1, 2, 0, 3), log_w.permute(1, 2, 0)                 # (B, n, Kt, D)
    minus_one = torch.full(log_w.shape, -1, dtype=torch.long, device=dev)
    charts = [batched_resample(BatchedChart(x, log_w, minus_one, minus_one, minus_one), K, var.alpha)]
    def level(length, _device_anchor):
        # _device_anchor: a tensor on the compute device, so that checkpointing saves and restores its RNG state
        C = n - length + 1
        S = length - 1
        xl, wl, xr, wr = [], [], [], []
        for s in range(1, length):
            left, right = charts[s - 1], charts[length - s - 1]
            xl.append(left.x[:, :C])
            wl.append(left.log_w[:, :C])
            xr.append(right.x[:, s:s + C])
            wr.append(right.log_w[:, s:s + C])
        xl, wl, xr, wr = (torch.stack(t, 1) for t in (xl, wl, xr, wr))     # (B, S, C, Kc, ...)
        Kl = Kr = xl.shape[3]
        # random matchings: pairs_factor permutations per (b, s, c)
        a = torch.rand(B, S, C, binary.pairs_factor, Kl, device=dev).argsort(-1).flatten(-2)   # (B, S, C, P)
        b = torch.rand(B, S, C, binary.pairs_factor, Kr, device=dev).argsort(-1).flatten(-2)
        P = a.shape[-1]
        children = torch.cat([xl.gather(3, a[..., None].expand(-1, -1, -1, -1, D)),
                              xr.gather(3, b[..., None].expand(-1, -1, -1, -1, D))], -1)       # (B, S, C, P, 2D)
        if guide_context:
            start = torch.arange(C, device=dev)
            # detached: the guide is trained with sleep_loss only, not through the importance weights
            feats = guide.span_features(context, start, start + length).detach()     # (B, C, F)
            q = binary.encoder(torch.cat([children, feats[:, None, :, None].expand(B, S, C, P, -1)], -1))
        else:
            q = binary.encoder(children)
        if guide is None or guide_prob == 0:
            x = q.rsample()                                                  # (B, S, C, P, D)
            log_q = _proposal_log_prob(q, x)
        else:
            g = guide.level(context, length)                                 # batch (B, C)
            # guide samples drawn as (S, P, B, C, D) and moved to the layout (B, S, C, P, D)
            x, log_q = _defensive_mixture(
                q.sample(), q.log_prob, g.sample((S, P)).permute(2, 0, 3, 1, 4),
                lambda v: g.log_prob(v.permute(1, 3, 0, 2, 4)).permute(2, 0, 3, 1), guide_prob)
        log_w = (binary.decoder(x).log_prob(children) - log_q
                 + wl.gather(3, a) + wr.gather(3, b) + math.log(Kl * Kr / P) + log_p_non_term)
        split = (torch.arange(C, device=dev)[None, :] + torch.arange(1, length, device=dev)[:, None])  # (S, C)
        split = split[None, :, :, None].expand(B, S, C, P)
        # pool over split points: (B, C, S * P), ordered by split
        pool = BatchedChart(*(t.transpose(1, 2).flatten(2, 3) for t in (x, log_w, split, a, b)))
        out = batched_resample(pool, K, var.alpha, var.min_per_group, n_groups=S)
        if len(charts) >= length:
            # recomputation in the backward pass (gradient checkpointing): it must select exactly the same particles
            # as the forward pass (this fails e.g. with non-deterministic GPU kernels); otherwise gradients would
            # silently belong to a different selection
            ref = charts[length - 1]
            if not (torch.equal(ref.split, out.split) and torch.equal(ref.left, out.left)
                    and torch.equal(ref.right, out.right)):
                raise RuntimeError("Gradient checkpointing: the recomputed level selected different particles "
                                   "than the forward pass (non-deterministic kernels?). Use "
                                   "torch.use_deterministic_algorithms(True) or checkpoint=False.")
        return out

    for length in range(2, n + 1):
        if checkpoint and torch.is_grad_enabled():
            # no early stop: the recomputation has to run to the end so that the check in level() is reached
            with torch.utils.checkpoint.set_checkpoint_early_stop(False):
                charts.append(BatchedChart(*torch.utils.checkpoint.checkpoint(level, length, Y, use_reentrant=False,
                                                                              preserve_rng_state=True)))
        else:
            charts.append(level(length, Y))
    root = charts[-1]
    ll = torch.logsumexp(root.log_w[:, 0] + model.prior.distribution().log_prob(root.x[:, 0]), -1)
    if return_charts:
        return ll, charts
    return ll


@torch.no_grad()
def batched_sample_trees(model: "ParticleRBN", charts):
    """Trace back one tree per sequence from the charts of :func:`batched_inside` (as :meth:`ParticleRBN.sample_tree`)."""
    root = charts[-1]
    root_log_w = root.log_w[:, 0] + model.prior.distribution().log_prob(root.x[:, 0])
    idx = torch.multinomial(root_log_w.softmax(-1), 1)[:, 0]
    n = len(charts)
    trees = []
    for bi in range(root.log_w.shape[0]):
        def trace(start, end, i):
            c = charts[end - start - 1]
            j = int(c.split[bi, start, i])
            if j < 0:
                return start, end
            return (start, end), trace(start, j, int(c.left[bi, start, i])), trace(j, end, int(c.right[bi, start, i]))
        trees.append(trace(0, n, int(idx[bi])))
    return trees


def tree_log_likelihood(model: "ParticleRBN", Y, tree):
    r"""
    Particle estimate of the joint log-probability :math:`\log p(Y, T)` of a sequence :math:`Y` and one fixed binary
    tree :math:`T` (structure probabilities included). It runs the same importance sampling scheme as
    :func:`batched_inside` (terminal proposals, random matchings of child particles, reduction to :math:`K`
    particles), but only for the spans of :math:`T`. The estimate of :math:`p(Y, T)` is unbiased, so its log is a
    stochastic lower bound. Comparing it for different trees shows which trees the model prefers, e.g. a reference
    tree against a predicted one.

    :param model: :class:`ParticleRBN` (only uses its modules and settings)
    :param Y: observations of shape ``(n, obs_dim)`` (or ``(n,)`` for one-dimensional observations)
    :param tree: nested tuples as returned by :meth:`ParticleRBN.sample_tree`: a leaf is ``(i, i + 1)``, an internal
     node is ``((start, end), left, right)``
    :return: scalar tensor
    """
    _check_no_guide_context(model, "tree_log_likelihood")
    cell = model._cells[0]
    var, term, binary = cell.variable, cell.terminal_transition, cell.binary_transition
    if binary.all_pairs:
        raise NotImplementedError("all_pairs is not supported in tree_log_likelihood")
    kwargs = model._factory_kwargs()
    Y = (Y.to(**kwargs) if torch.is_tensor(Y) else torch.as_tensor(np.asarray(Y, dtype=np.float64)).to(**kwargs))
    if Y.dim() == 1:
        Y = Y[:, None]
    n = Y.shape[0]
    _check_tree(tree, 0, n)
    K = var.n_particles
    log_p_term = torch.nn.functional.logsigmoid(cell.terminal_logit)
    log_p_non_term = torch.nn.functional.logsigmoid(-cell.terminal_logit)

    def reduce(x, log_w):
        # (N, D), (N,) -> K particles (unbiased, as in batched_resample with a single group)
        dummy = torch.full(log_w.shape, -1, dtype=torch.long, device=log_w.device)[None, None]
        out = batched_resample(BatchedChart(x[None, None], log_w[None, None], dummy, dummy, dummy), K, var.alpha)
        return out.x[0, 0], out.log_w[0, 0]

    def node(t):
        if _is_leaf(t):
            start, end = tree_span(t)
            y = Y[start]
            q = term.encoder(y)
            x = q.rsample((term.n_particles,))
            log_w = (term.decoder(x).log_prob(y.expand(term.n_particles, -1)) - _proposal_log_prob(q, x)
                     - math.log(term.n_particles) + log_p_term)
            return reduce(x, log_w)
        (start, end), left, right = t
        xl, wl = node(left)
        xr, wr = node(right)
        a = torch.cat([torch.randperm(xl.shape[0], device=xl.device) for _ in range(binary.pairs_factor)])
        b = torch.cat([torch.randperm(xr.shape[0], device=xr.device) for _ in range(binary.pairs_factor)])
        children = torch.cat([xl[a], xr[b]], -1)
        q = binary.encoder(children)
        x = q.rsample()
        log_w = (binary.decoder(x).log_prob(children) - _proposal_log_prob(q, x) + wl[a] + wr[b]
                 + math.log(xl.shape[0] * xr.shape[0] / a.shape[0]) + log_p_non_term)
        return reduce(x, log_w)

    x, log_w = node(tree)
    return torch.logsumexp(log_w + model.prior.distribution().log_prob(x), -1)


def _index(v):
    """``v`` as a Python int if it is an integer (not bool), otherwise None."""
    if isinstance(v, (bool, np.bool_)) or (torch.is_tensor(v) and v.dtype == torch.bool):
        return None
    try:
        return operator.index(v)
    except TypeError:
        return None


def _is_leaf(tree):
    return isinstance(tree, (tuple, list)) and len(tree) == 2 and all(_index(v) is not None for v in tree)


def tree_span(tree):
    """``(start, end)`` of a tree in the format of :meth:`ParticleRBN.sample_tree`."""
    span = tree if _is_leaf(tree) else tree[0]
    if not _is_leaf(span):
        raise ValueError(f"Not a valid (start, end) span: {span}")
    return _index(span[0]), _index(span[1])


def _check_tree(tree, start, end):
    """Raise a ValueError unless ``tree`` is a well-formed binary tree over ``[start, end)``."""
    if _is_leaf(tree):
        if tree_span(tree) != (start, end) or end != start + 1:
            raise ValueError(f"Leaf {tree} should be ({start}, {start + 1}) and cover exactly [{start}, {end})")
        return
    if not (isinstance(tree, (tuple, list)) and len(tree) == 3 and _is_leaf(tree[0])):
        raise ValueError(f"A node must be a leaf (start, end) or ((start, end), left, right), got {tree}")
    if tree_span(tree) != (start, end):
        raise ValueError(f"Node {tree[0]} should span ({start}, {end})")
    if not (_is_leaf(tree[1]) or (isinstance(tree[1], (tuple, list)) and len(tree[1]) == 3)):
        raise ValueError(f"Invalid child {tree[1]}")
    split = tree_span(tree[1])[1]
    if not start < split < end:
        raise ValueError(f"Invalid split {split} for span ({start}, {end})")
    _check_tree(tree[1], start, split)
    _check_tree(tree[2], split, end)


def batched_wake_loss(model: "ParticleRBN", Y, charts):
    r"""
    Wake-phase loss for the encoders (as in reweighted wake-sleep), computed from the charts of
    :func:`batched_inside` on real data: for every cell, the average negative log-likelihood of the particles under the
    encoder that proposes them, :math:`-\log q_T(x \mid y)` or :math:`-\log q_N(x \mid x_L, x_R)` given the
    particle's own children, weighted by the normalised importance weights within the cell. Unlike
    :meth:`ParticleRBN.sleep_loss`, which only uses samples from the generative model, this trains the encoders where
    the posterior of the data actually lies. Particles and weights are treated as constants, so only encoder parameters
    receive gradients. Every cell (span) counts equally, whether or not it is a plausible constituent, since the
    encoders propose particles for all of them; the root cell includes the prior.

    :param Y: the observations passed to :func:`batched_inside`, shape ``(B, n, obs_dim)`` (or ``(B, n)``)
    :param charts: list of :class:`BatchedChart` returned by :func:`batched_inside` with ``return_charts=True``
    :return: scalar loss (average over cells with at least one non-zero weight)
    """
    _check_no_guide_context(model, "batched_wake_loss")
    cell = model._cells[0]
    kwargs = model._factory_kwargs()
    Y = (Y.to(**kwargs) if torch.is_tensor(Y) else torch.as_tensor(np.asarray(Y, dtype=np.float64)).to(**kwargs))
    if Y.dim() == 2:
        Y = Y[..., None]
    B, n, _ = Y.shape

    def weighted_nll(q, x, log_w):
        # normalised weights; cells where all weights are -inf get zero weight and contribute neither to the loss nor
        # (as NaN) to the gradient; NaN or +inf weights are not masked, so upstream problems stay visible
        log_w = log_w.detach()
        valid = log_w.max(-1).values > -float("inf")
        w = torch.where(valid[..., None], log_w.softmax(-1), torch.zeros_like(log_w))
        lp = q.log_prob(x.detach())
        return -torch.where(w > 0, w * lp, torch.zeros_like(lp)).sum(-1), valid

    terms = []
    c = charts[0]
    q = cell.terminal_transition.encoder(Y[:, :, None, :].expand(-1, -1, c.x.shape[2], -1))
    terms.append(weighted_nll(q, c.x, c.log_w))
    for length in range(2, n + 1):
        c = charts[length - 1]
        C, K = c.x.shape[1], c.x.shape[2]
        b = torch.arange(B, device=Y.device)[:, None, None].expand(B, C, K)
        start = torch.arange(C, device=Y.device)[None, :, None].expand(B, C, K)
        left_len = c.split - start
        xl = torch.zeros_like(c.x)
        xr = torch.zeros_like(c.x)
        for s in range(1, length):
            mask = left_len == s
            if mask.any():
                xl[mask] = charts[s - 1].x[b[mask], start[mask], c.left[mask]]
                xr[mask] = charts[length - s - 1].x[b[mask], start[mask] + s, c.right[mask]]
        q = cell.binary_transition.encoder(torch.cat([xl, xr], -1).detach())
        log_w = c.log_w
        if length == n:  # root cell: the posterior includes the prior
            log_w = log_w + model.prior.distribution().log_prob(c.x)
        terms.append(weighted_nll(q, c.x, log_w))
    nll = torch.cat([t.flatten() for t, _ in terms])
    valid = torch.cat([v.flatten() for _, v in terms])
    return nll.sum() / valid.sum().clamp(min=1)
