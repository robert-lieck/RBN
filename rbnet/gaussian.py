"""
Implementation of the Gaussian RBN from `Lieck & Rohrmeier (2021) <https://arxiv.org/abs/2111.01853>`_ on top of the
generic :mod:`rbnet.base` interface. All non-terminal variables are continuous and real-valued, all transitions are
linear-Gaussian, and inside probabilities are represented as *scaled Gaussians*

.. math::
    \\beta(x_{i:k}) \\approx c_{i:k} \\, \\mathcal{N}(x_{i:k}; \\mu_{i:k}, \\Sigma_{i:k})~.

Because mixtures of Gaussians are not closed under the inside recursion, every mixture (over splitting points,
mixture components of transitions, and different transitions of a cell) is approximated by a single Gaussian via
moment matching (:class:`~rbnet.multivariate_normal.ApproximateMixture`). This is exactly the approximation used in
the paper.

The building blocks map onto the generic interface as follows (see :doc:`/gaussian_rbn` for a detailed mapping to the
original paper code):

- :class:`GaussianNonTermVar` (:class:`~rbnet.base.NonTermVar`): chart of scaled Gaussians, moment-matched mixtures
- :class:`GaussianBinaryNonTerminalTransition` (:class:`~rbnet.base.Transition`): linear-Gaussian binary split
  (with mixture components, e.g. transpositions)
- :class:`GaussianTerminalTransition` (:class:`~rbnet.base.Transition`): Gaussian observation model, optionally
  generating multiple terminals with a Poisson-distributed count
- :class:`GaussianCell` (:class:`~rbnet.base.Cell`): static structural distribution over transitions
- :class:`GaussianPrior` (:class:`~rbnet.base.Prior`): Gaussian prior over the root variable
- :class:`GaussianRBN` (:class:`~rbnet.sequential.SequentialRBN`): convenience class assembling all of the above with
  the same parameters as the paper code

All quantities are kept in log-space. Consequently, :meth:`GaussianRBN.inside` returns the marginal
*log*-likelihood.
"""
import math
import numbers
from typing import NamedTuple, Iterable, Union, Sequence

import torch
from torch.distributions import MultivariateNormal as TorchMultivariateNormal, Poisson

from rbnet.base import NonTermVar, Transition, Cell, Prior
from rbnet.sequential import SequentialRBN, SequentialBinaryTransition
from rbnet.multivariate_normal import PairwiseProduct, ApproximateMixture
from rbnet.util import TupleTMap, LogProb, ConstrainedModuleMixin, ConstrainedModuleList, as_detached_tensor


class ScaledGaussian(NamedTuple):
    r"""
    A (batch of) scaled Gaussian(s) :math:`\exp(\mbox{log\_coef}) \, \mathcal{N}(x; \mbox{mean}, \mbox{cov})`.
    Batch dimensions are leading; ``log_coef`` has shape ``(...)``, ``mean`` has shape ``(..., D)``, and ``cov`` has
    shape ``(..., D, D)``.
    """
    log_coef: torch.Tensor
    mean: torch.Tensor
    cov: torch.Tensor


class Covariance(torch.nn.Module):
    r"""
    A learnable covariance matrix :math:`\Sigma = S S^\top + \mbox{diag}(r)^2` parameterised via its square root
    :math:`S` (as in the paper code). :math:`S` may be a scalar (isotropic), 1D (diagonal), or 2D (full); the
    regularisation :math:`r` (scalar or 1D) is a fixed buffer that keeps :math:`\Sigma` from becoming degenerate.
    """

    def __init__(self, dim, sqrt_cov=1., reg=1e-2, *args, **kwargs):
        """
        :param dim: dimensionality of the variable
        :param sqrt_cov: square root of the covariance matrix (scalar, 1D, or 2D)
        :param reg: regularisation (scalar or 1D)
        """
        super().__init__(*args, **kwargs)
        self.dim = dim
        self.sqrt_cov = torch.nn.Parameter(torch.as_tensor(sqrt_cov, dtype=torch.get_default_dtype()).clone())
        self.register_buffer("reg", torch.as_tensor(reg, dtype=torch.get_default_dtype()).clone())

    def forward(self):
        sqrt = self.sqrt_cov
        if sqrt.dim() < 2:
            sqrt = torch.diag_embed(sqrt.expand(self.dim))
        return sqrt @ sqrt.T + torch.diag_embed(self.reg.expand(self.dim)) ** 2


def roll_matrices(dim, shifts):
    """
    Permutation matrices that cyclically shift a vector, as used for transpositions in the paper (e.g. for pitch-class
    distributions).

    :param dim: dimensionality
    :param shifts: iterable of integer shifts
    :return: tensor of shape ``(len(shifts), dim, dim)``
    """
    return torch.stack([torch.roll(torch.eye(dim), shifts=int(s), dims=0) for s in shifts])


def _as_maps(maps, dim, n_components=None):
    """Convert ``maps`` (None, iterable of integer shifts, or tensor) to a tensor of shape ``(M, dim, dim)``."""
    if maps is None:
        n = 1 if n_components is None else n_components
        return torch.eye(dim).expand(n, dim, dim).clone()
    if not torch.is_tensor(maps):
        maps = list(maps)
        if all((isinstance(m, numbers.Integral) and not isinstance(m, bool)) or
               (torch.is_tensor(m) and m.dim() == 0 and m.dtype in (torch.int8, torch.int16, torch.int32, torch.int64,
                                                                    torch.uint8))
               for m in maps):
            return roll_matrices(dim, maps)
        maps = torch.as_tensor(maps, dtype=torch.get_default_dtype())
    if maps.dim() == 2:
        maps = maps[None]
    if maps.shape[-2:] != (dim, dim):
        raise ValueError(f"Linear maps must have shape (M, {dim}, {dim}) but have shape {tuple(maps.shape)}")
    return maps


def _symmetrise(cov):
    """Symmetric part of a (batch of) matrices."""
    return (cov + cov.transpose(-2, -1)) / 2


class GaussianNonTermVar(NonTermVar):
    r"""
    A real-valued non-terminal variable of dimensionality ``dim``. Inside probabilities over this variable are
    represented as :class:`ScaledGaussian`\ s, mixtures are approximated by a single scaled Gaussian via moment
    matching.
    """

    def __init__(self, dim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dim = dim
        # dtype and device of the current chart (set by get_chart, used by empty)
        self._factory_kwargs = {}

    def get_chart(self, n, *args, dtype=None, device=None, **kwargs):
        """
        Chart for a sequence of length ``n``, storing (log_coef, mean, cov) for each location.

        :param dtype: dtype of the chart (default: ``torch.get_default_dtype()``)
        :param device: device of the chart (default: CPU); :meth:`empty` uses the same dtype and device afterwards
        """
        self._factory_kwargs = dict(dtype=dtype, device=device)
        size = TupleTMap.size_from_n(n)
        return TupleTMap([
            torch.full((size,), -math.inf, **self._factory_kwargs),
            torch.zeros((size, self.dim), **self._factory_kwargs),
            torch.eye(self.dim, **self._factory_kwargs).expand(size, self.dim, self.dim).clone(),
        ])

    def empty(self, like: torch.Tensor = None):
        """
        A scaled Gaussian with zero weight (representing zero probability).

        :param like: [optional] tensor whose dtype and device to use (default: those of the last :meth:`get_chart`)
        """
        kwargs = self._factory_kwargs if like is None else dict(dtype=like.dtype, device=like.device)
        return ScaledGaussian(torch.tensor(-math.inf, **kwargs), torch.zeros(self.dim, **kwargs),
                              torch.eye(self.dim, **kwargs))

    def mixture(self, components: Union[ScaledGaussian, Iterable[ScaledGaussian]], log_weights=None):
        """
        Approximate a mixture of scaled Gaussians by a single scaled Gaussian (moment matching). The overall weight
        (coefficient) is the sum of the component weights.

        :param components: a :class:`ScaledGaussian` with components along the first dimension or an iterable of
         such objects (which are concatenated)
        :param log_weights: [optional] additional log weights, broadcastable to ``components.log_coef``
        :return: :class:`ScaledGaussian` approximating the mixture
        """
        if not isinstance(components, ScaledGaussian):
            components = [c for c in components if c is not None and c.log_coef.numel() > 0]
            if not components:
                return self.empty()
            components = ScaledGaussian(*(torch.cat(t, dim=0) for t in zip(*components)))
        log_coef = components.log_coef
        if log_weights is not None:
            log_coef = log_coef + log_weights
        if log_coef.numel() == 0 or torch.all(torch.isneginf(log_coef)):
            return self.empty(like=components.mean)
        approx = ApproximateMixture(means=components.mean, log_weights=log_coef, covariances=components.cov)
        return ScaledGaussian(approx.log_norm, approx.mean, approx.covariance)

    def zero_log_scale(self, value):
        """A scalar (node-existence marginal) matching the dtype and device of the inside coefficient."""
        return torch.zeros((), dtype=value.log_coef.dtype, device=value.log_coef.device)

    def scale(self, value, log_scale):
        return ScaledGaussian(value.log_coef + log_scale, value.mean, value.cov)


class GaussianBinaryNonTerminalTransition(SequentialBinaryTransition, ConstrainedModuleMixin):
    r"""
    A binary linear-Gaussian transition, which is a mixture over :math:`M` components

    .. math::
        p(x_{i:j}, x_{j:k} \mid x_{i:k}) = \sum_{m=1}^M w_m \,
        \mathcal{N}(x_{i:j}; A^{(L)}_m x_{i:k}, \Sigma_L) \,
        \mathcal{N}(x_{j:k}; A^{(R)}_m x_{i:k}, \Sigma_R)~.

    The paper uses permutation matrices :math:`A_m` (transpositions), but any invertible matrices may be used.
    Marginalising out a child with inside probability :math:`c \, \mathcal{N}(\mu, S)` gives

    .. math::
        \int \mathcal{N}(x'; A x, \Sigma) \, c \, \mathcal{N}(x'; \mu, S) \, dx'
        = c \, |A|^{-1} \, \mathcal{N}(x; A^{-1}\mu, A^{-1}(S + \Sigma)A^{-\top})~,

    and the inside marginal is the product of the left and right terms.
    """

    def __init__(self, dim, left_cov: Covariance, right_cov: Covariance = None,
                 left_maps=None, right_maps=None, mixture_weights=None,
                 left_idx=0, right_idx=0, prob_rep=LogProb, *args, **kwargs):
        """
        :param dim: dimensionality of the variables
        :param left_cov: :class:`Covariance` for the left child
        :param right_cov: :class:`Covariance` for the right child (if ``None``, ``left_cov`` is shared)
        :param left_maps: linear maps for left child: ``None`` (identity), an iterable of integer shifts (see
         :func:`roll_matrices`) or a tensor of shape ``(M, dim, dim)``
        :param right_maps: same as ``left_maps`` for the right child
        :param mixture_weights: weights of the ``M`` mixture components (default: uniform)
        :param left_idx: index of the left child variable
        :param right_idx: index of the right child variable
        """
        super().__init__(*args, **kwargs)
        self.dim = dim
        self.left_cov = left_cov
        self.right_cov = left_cov if right_cov is None else right_cov
        left_maps = _as_maps(left_maps, dim)
        right_maps = _as_maps(right_maps, dim)
        if len(left_maps) == 1 and len(right_maps) > 1:
            left_maps = left_maps.expand_as(right_maps)
        if len(right_maps) == 1 and len(left_maps) > 1:
            right_maps = right_maps.expand_as(left_maps)
        if len(left_maps) != len(right_maps):
            raise ValueError(f"Left and right maps have different number of components: "
                             f"{len(left_maps)} and {len(right_maps)}")
        n_components = len(left_maps)
        # store inverses and log-determinants (maps are fixed)
        self.register_buffer("left_inv_maps", torch.linalg.inv(left_maps))
        self.register_buffer("right_inv_maps", torch.linalg.inv(right_maps))
        self.register_buffer("log_det", torch.linalg.slogdet(left_maps)[1] + torch.linalg.slogdet(right_maps)[1])
        if mixture_weights is None:
            mixture_weights = torch.ones(n_components) / n_components
        mixture_weights = as_detached_tensor(mixture_weights).to(torch.get_default_dtype())
        if mixture_weights.shape != (n_components,):
            raise ValueError(f"Expected {n_components} mixture weights but got shape {tuple(mixture_weights.shape)}")
        self.mixture_weights = prob_rep(p=mixture_weights)
        self.left_idx = left_idx
        self.right_idx = right_idx

    @staticmethod
    def _marginalise_child(inv_maps, mean, cov, trans_cov):
        """Message to the parent from marginalising out a child; shapes (M, J, ...)."""
        inv_maps = inv_maps[:, None]  # (M, 1, D, D)
        new_mean = torch.einsum('...ij,...j->...i', inv_maps, mean[None])
        new_cov = inv_maps @ (cov + trans_cov)[None] @ inv_maps.transpose(-2, -1)
        return new_mean, new_cov

    def inside_marginals(self, location, inside_chart, terminal_chart, **kwargs):  # noqa: ARG002 (interface)
        splits = list(self.iterate_inside_splits(location))
        if not splits:
            return None
        left = [inside_chart[self.left_idx][start, split] for start, split, end in splits]
        right = [inside_chart[self.right_idx][split, end] for start, split, end in splits]
        # stack along split dimension J (clone to avoid in-place problems with autograd)
        l_coef, l_mean, l_cov = (torch.stack(t).clone() for t in zip(*left))
        r_coef, r_mean, r_cov = (torch.stack(t).clone() for t in zip(*right))
        # marginalise out children --> shape (M, J, ...)
        l_mean, l_cov = self._marginalise_child(self.left_inv_maps, l_mean, l_cov, self.left_cov())
        r_mean, r_cov = self._marginalise_child(self.right_inv_maps, r_mean, r_cov, self.right_cov())
        # product of left and right message
        prod = PairwiseProduct(mean1=l_mean, cov1=l_cov, mean2=r_mean, cov2=r_cov)
        log_coef = (l_coef[None] + r_coef[None] + prod.log_norm
                    + self.mixture_weights.log_p[:, None] - self.log_det[:, None])
        # flatten (mixture, splits)
        return ScaledGaussian(log_coef.flatten(), prod.mean.flatten(0, 1), prod.cov.flatten(0, 1))


class GaussianTerminalTransition(Transition):
    r"""
    A Gaussian observation model :math:`p(y \mid x) = \mathcal{N}(y; x, \Sigma_T)`.

    If ``multi_terminal_lambda`` is given, a non-terminal variable :math:`x_{i:k}` may directly generate all
    :math:`n=k-i` observations :math:`y_{i+1},\ldots,y_k` (i.i.d. given :math:`x_{i:k}`) with the number of generated
    observations distributed as :math:`n-1 \sim \mbox{Poisson}(\lambda)`. Otherwise, only a single observation can be
    generated (only for locations with :math:`k-i=1`).
    """

    def __init__(self, cov: Covariance, multi_terminal_lambda=None, term_idx=None, *args, **kwargs):
        """
        :param cov: :class:`Covariance` of the observation noise
        :param multi_terminal_lambda: [optional] rate of the Poisson distribution for the number of observations
        :param term_idx: [optional] index of the terminal variable; if ``None``, ``terminal_chart[i]`` directly is the
         observation, otherwise ``terminal_chart[i][term_idx]`` is used
        """
        super().__init__(*args, **kwargs)
        self.cov = cov
        if multi_terminal_lambda is None:
            self.log_multi_terminal_lambda = None
        else:
            self.log_multi_terminal_lambda = torch.nn.Parameter(
                torch.tensor(math.log(multi_terminal_lambda), dtype=torch.get_default_dtype()))
        self.term_idx = term_idx

    @property
    def multi_terminal(self):
        return self.log_multi_terminal_lambda is not None

    def _observation(self, terminal_chart, idx):
        obs = terminal_chart[idx]
        if self.term_idx is not None:
            obs = obs[self.term_idx]
        return obs

    def inside_marginals(self, location, inside_chart, terminal_chart, **kwargs):  # noqa: ARG002 (interface)
        start, end = location
        n = end - start
        if n > 1 and not self.multi_terminal:
            return None
        obs = [self._observation(terminal_chart, i) for i in range(start, end)]
        if any(o is None for o in obs):
            return None
        cov = self.cov()
        obs = torch.stack([torch.as_tensor(o, dtype=cov.dtype, device=cov.device) for o in obs])  # (n, D)
        # product of n Gaussians with equal covariance:
        # prod_l N(y_l; x, S) = N(x; y_mean, S/n) * prod_l N(y_l; y_mean, S) / N(y_mean; y_mean, S/n)
        mean = obs.mean(dim=0)
        log_coef = (TorchMultivariateNormal(loc=mean, covariance_matrix=cov).log_prob(obs).sum()
                    - TorchMultivariateNormal(loc=mean, covariance_matrix=cov / n).log_prob(mean))
        if self.multi_terminal:
            log_coef = log_coef + Poisson(self.log_multi_terminal_lambda.exp()).log_prob(
                torch.tensor(n - 1, dtype=cov.dtype, device=cov.device))
        return ScaledGaussian(log_coef[None], mean[None], (cov / n)[None])


class GaussianCell(Cell, ConstrainedModuleMixin):
    """
    A cell for a :class:`GaussianNonTermVar` with a static structural distribution (i.e. the probability of taking a
    transition does not depend on the variable's value).
    """

    def __init__(self, variable, weights, transitions, prob_rep=LogProb, *args, **kwargs):
        """
        :param variable: the :class:`GaussianNonTermVar` of this cell
        :param weights: weights for the structural distribution (one per transition)
        :param transitions: iterable over transitions
        """
        super().__init__(variable=variable, *args, **kwargs)
        weights = as_detached_tensor(weights).to(torch.get_default_dtype())
        if weights.dim() != 1:
            raise ValueError("'weights' must be one-dimensional")
        if len(transitions) != len(weights):
            raise ValueError(f"Number of transitions and weights must be the same, "
                             f"but got: {len(transitions)} and {len(weights)}")
        self.structural_distribution = prob_rep(p=weights)
        self._transitions = ConstrainedModuleList(transitions)

    def transitions(self):
        yield from self._transitions

    def inside_mixture(self, inside_marginals):
        components = []
        for log_w, marg in zip(self.structural_distribution.log_p, inside_marginals):
            if marg is not None:
                components.append(ScaledGaussian(marg.log_coef + log_w, marg.mean, marg.cov))
        return self.variable.mixture(components)


class GaussianPrior(Prior, ConstrainedModuleMixin):
    r"""
    A Gaussian prior over the root variable(s). For multiple non-terminal variables, ``weights`` define the
    probability of generating each variable type. The marginal log-likelihood for a root inside probability
    :math:`c \, \mathcal{N}(\mu, S)` is :math:`\log c + \log \mathcal{N}(\mu_P; \mu, S + \Sigma_P)`.
    """

    def __init__(self, means, covs: Sequence[Covariance], weights=None, prob_rep=LogProb, *args, **kwargs):
        """
        :param means: iterable over prior means (one per non-terminal variable)
        :param covs: iterable over :class:`Covariance` objects (one per non-terminal variable)
        :param weights: weights of the different variables (default: uniform)
        """
        super().__init__(*args, **kwargs)
        self.means = torch.nn.ParameterList([torch.nn.Parameter(torch.as_tensor(m, dtype=torch.get_default_dtype()).clone())
                                             for m in means])
        self.covs = torch.nn.ModuleList(covs)
        if len(self.means) != len(self.covs):
            raise ValueError("Need as many means as covariances")
        if weights is None:
            weights = torch.ones(len(self.means)) / len(self.means)
        self.structural_distribution = prob_rep(p=as_detached_tensor(weights).to(torch.get_default_dtype()))

    def marginal_likelihood(self, root_location, inside_chart, **kwargs):
        """
        :return: marginal *log*-likelihood
        """
        terms = []
        for log_w, mean, cov, chart in zip(self.structural_distribution.log_p, self.means, self.covs, inside_chart):
            log_coef, i_mean, i_cov = chart[root_location]
            mean = mean.expand(cov.dim)
            terms.append(log_w + log_coef + TorchMultivariateNormal(loc=i_mean,
                                                                    covariance_matrix=i_cov + cov()).log_prob(mean))
        return torch.logsumexp(torch.stack(terms), dim=0)

    def log_marginal_likelihood(self, root_location, inside_chart, **kwargs):
        """:meth:`marginal_likelihood` already returns the log-likelihood."""
        return self.marginal_likelihood(root_location=root_location, inside_chart=inside_chart, **kwargs)


class GaussianRBN(SequentialRBN, ConstrainedModuleMixin):
    """
    The Gaussian RBN from the paper: a single real-valued non-terminal variable with a Gaussian prior, a binary
    linear-Gaussian transition (optionally a mixture, e.g. over transpositions), and a Gaussian terminal transition
    (optionally generating multiple observations at once). The parameters mirror those of ``RBNBase`` in the paper code
    (``NeurIPS_2021_*`` branches), so models can be ported one-to-one.

    :meth:`inside` takes a sequence of shape ``(n, dim)`` (or ``(n,)`` for ``dim=1``) and returns the marginal
    log-likelihood.
    """

    def __init__(self, dim, terminal_log_prob=math.log(0.5), multi_terminal_lambda=None,
                 scale=1., reg=1e-2,
                 prior_mean=0., prior_sqrt_cov=None, prior_reg=None,
                 term_trans_sqrt_cov=None, term_trans_reg=None,
                 non_term_sqrt_cov=None, non_term_reg=None,
                 left_non_term_sqrt_cov=None, left_non_term_reg=None,
                 right_non_term_sqrt_cov=None, right_non_term_reg=None,
                 log_mixture_weights=(0.,), left_transpositions=(0,), right_transpositions=(0,),
                 left_maps=None, right_maps=None,
                 *args, **kwargs):
        """
        :param dim: dimensionality of the observations and latent variables
        :param terminal_log_prob: log-probability of taking the terminal transition
        :param multi_terminal_lambda: if given, allow generating multiple observations from one latent variable
         (see :class:`GaussianTerminalTransition`)
        :param scale: default for any unspecified ``*_sqrt_cov``
        :param reg: default for any unspecified ``*_reg``
        :param prior_mean: mean of the prior (scalar or 1D)
        :param non_term_sqrt_cov: if given, left and right transitions share this covariance
        :param log_mixture_weights: log weights of the mixture components of the non-terminal transition
        :param left_transpositions: shifts for the transposition matrices of the left child (ignored if ``left_maps``
         is given)
        :param right_transpositions: same as ``left_transpositions`` for the right child
        :param left_maps: [optional] explicit linear maps for the left child; tensor of shape ``(M, dim, dim)``
        :param right_maps: [optional] explicit linear maps for the right child; tensor of shape ``(M, dim, dim)``

        Other parameters are the square-roots and regularisation for the covariance matrices of the prior, terminal,
        and non-terminal transitions (see :class:`Covariance`).
        """
        def default(val, default_val):
            return default_val if val is None else val

        variable = GaussianNonTermVar(dim)
        prior = GaussianPrior(means=[torch.as_tensor(prior_mean, dtype=torch.get_default_dtype()).expand(dim)],
                              covs=[Covariance(dim, default(prior_sqrt_cov, scale), default(prior_reg, reg))])
        term_cov = Covariance(dim, default(term_trans_sqrt_cov, scale), default(term_trans_reg, reg))
        if non_term_sqrt_cov is not None:
            left_cov = Covariance(dim, non_term_sqrt_cov, default(non_term_reg, reg))
            right_cov = None
        else:
            left_cov = Covariance(dim, default(left_non_term_sqrt_cov, scale), default(left_non_term_reg, reg))
            right_cov = Covariance(dim, default(right_non_term_sqrt_cov, scale), default(right_non_term_reg, reg))
        non_term_transition = GaussianBinaryNonTerminalTransition(
            dim=dim, left_cov=left_cov, right_cov=right_cov,
            left_maps=left_transpositions if left_maps is None else left_maps,
            right_maps=right_transpositions if right_maps is None else right_maps,
            mixture_weights=torch.as_tensor(log_mixture_weights, dtype=torch.get_default_dtype()).softmax(dim=0),
        )
        term_transition = GaussianTerminalTransition(cov=term_cov, multi_terminal_lambda=multi_terminal_lambda)
        p_term = math.exp(terminal_log_prob)
        cell = GaussianCell(variable=variable,
                            weights=[p_term, 1 - p_term],
                            transitions=[term_transition, non_term_transition])
        super().__init__(cells=[cell], prior=prior, *args, **kwargs)
        self.dim = dim
        self.outside_chart = None
        self.node_log_probs = None

    def init_inside(self, sequence):
        # results of a previous sequence are invalid from here on (also if validation below fails)
        self.outside_chart = None
        self.node_log_probs = None
        self._inside_chart = None
        kwargs = self._factory_kwargs()
        sequence = torch.as_tensor(sequence).to(**kwargs)
        if sequence.dim() == 1:
            sequence = sequence[:, None]
        if sequence.dim() != 2 or sequence.shape[1] != self.dim:
            raise ValueError(f"Expected sequence of shape (n, {self.dim}) but got {tuple(sequence.shape)}")
        super().init_inside(sequence=sequence)

    def _check_inside(self, method):
        if self._inside_chart is None:
            raise RuntimeError(f"{method}() requires a preceding call to inside()")

    # ------------------------------------------------------------------------------------------------------------------
    # Tree estimate, outside probabilities, and marginal node probabilities
    # ------------------------------------------------------------------------------------------------------------------

    @property
    def _cell(self):
        return self._cells[0]

    @staticmethod
    def _log_mode(log_coef, cov):
        """Log-value of a scaled Gaussian at its mode: :math:`\\log c - \\frac{1}{2}\\log|2\\pi\\Sigma|`."""
        return log_coef - 0.5 * torch.linalg.slogdet(2 * math.pi * cov)[1]

    @torch.no_grad()
    def max_tree(self):
        r"""
        Tree estimate as in the paper (Section 2.3): starting at the root, at each node select the component (terminal
        transition or split point and mixture component of the non-terminal transition) whose scaled Gaussian
        :math:`c \, \mathcal{N}(x; \mu, \Sigma)` has the highest value at its mode, i.e. maximises
        :math:`c / \sqrt{|2\pi\Sigma|}`, and recurse into the children. Requires a preceding call to :meth:`inside`.

        :return: tuple ``(node_dict, label_dict)`` where ``node_dict`` maps each node ``(start, end)`` to a list of
         its children (empty for nodes that generate the observations via the terminal transition) and
         ``label_dict`` maps non-terminal nodes to the index of the selected mixture component (e.g. transposition)
        """
        self._check_inside("max_tree")
        node_dict = {}
        label_dict = {}
        stack = [self.root_location]
        while stack:
            location = stack.pop()
            best_score, best_children, best_label = -math.inf, [], None
            for log_w, transition in zip(self._cell.structural_distribution.log_p, self._cell.transitions()):
                marginals = transition.inside_marginals(location=location,
                                                        inside_chart=self.inside_chart,
                                                        terminal_chart=self.terminal_chart)
                if marginals is None:
                    continue
                scores = self._log_mode(marginals.log_coef + log_w, marginals.cov)
                idx = int(torch.argmax(scores))
                if scores[idx] <= best_score:
                    continue
                best_score = scores[idx]
                if isinstance(transition, SequentialBinaryTransition):
                    splits = list(transition.iterate_inside_splits(location))
                    component, split_idx = divmod(idx, len(splits))
                    start, split, end = splits[split_idx]
                    best_children, best_label = [(start, split), (split, end)], component
                else:
                    best_children, best_label = [], None
            node_dict[location] = best_children
            if best_children:
                label_dict[location] = best_label
            stack += best_children[::-1]
        return node_dict, label_dict

    def outside(self, method="gradient"):
        r"""
        Compute marginal node probabilities (requires a preceding call to :meth:`inside`).

        :param method: ``"gradient"`` computes them as derivatives of the (approximate) marginal log-likelihood via
         :meth:`~rbnet.base.RBN.marginals` (no outside chart is computed); ``"explicit"`` runs the approximate outside
         pass described below, as in the paper.
        :return: tensor of shape ``(n + 1, n + 1)`` with marginal node log-probabilities at ``[start, end]`` (entries
         with ``start >= end`` are ``-inf``); also stored as :attr:`node_log_probs`. With ``method="explicit"``, the
         outside chart is stored as :attr:`outside_chart`.

        The two methods agree whenever no approximation is involved, but generally differ otherwise: the gradient is
        the exact derivative of the approximate log-likelihood (which accounts for how moment matching shifts means
        and covariances), while the explicit pass approximates the outside probabilities themselves. With the
        gradient method, marginals are not guaranteed to lie in :math:`[0, 1]` (negative values give ``nan``
        log-probabilities); the linear-space values are stored as :attr:`node_probs` for both methods.

        As for the inside probabilities, outside probabilities are approximated by scaled Gaussians
        :math:`\alpha(x_{i:k}) \approx c^{(\alpha)}_{i:k} \mathcal{N}(x_{i:k}; \mu^{(\alpha)}_{i:k},
        \Sigma^{(\alpha)}_{i:k})`, which are computed top-down: the outside probability of the parent is multiplied
        with the message from marginalising out the sibling (left or right) and propagated through the transition to
        the child; the resulting mixture over parents, siblings, and mixture components is approximated by a single
        Gaussian. The marginal (posterior) probability of a node is then

        .. math::
            p(x_{i:k} \text{ exists} \mid Y) \approx \frac{1}{p(Y)} \, c^{(\beta)}_{i:k} \, c^{(\alpha)}_{i:k} \,
            \mathcal{N}(\mu^{(\beta)}_{i:k}; \mu^{(\alpha)}_{i:k}, \Sigma^{(\beta)}_{i:k} + \Sigma^{(\alpha)}_{i:k})~.

        """
        self._check_inside("outside")
        if method == "gradient":
            _, marginals = self.marginals()
            self.node_probs = self.marginal_chart(marginals)
            # no outside chart with this method (do not leave one from an earlier call)
            self.outside_chart = None
            with torch.no_grad():
                self.node_log_probs = torch.full((self.n + 1, self.n + 1), -math.inf, dtype=self.node_probs.dtype,
                                                 device=self.node_probs.device)
                upper = torch.triu(torch.ones(self.n + 1, self.n + 1, dtype=torch.bool,
                                              device=self.node_probs.device), diagonal=1)
                self.node_log_probs[upper] = self.node_probs[upper].log()
            return self.node_log_probs
        elif method != "explicit":
            raise ValueError(f"Unknown method '{method}' (use 'gradient' or 'explicit')")
        cell, n = self._cell, self.n
        variable = cell.variable
        transitions = list(cell.transitions())
        log_ws = cell.structural_distribution.log_p
        binary = [(log_w, t) for log_w, t in zip(log_ws, transitions)
                  if isinstance(t, GaussianBinaryNonTerminalTransition)]
        inside = self.inside_chart[0]
        kwargs = self._factory_kwargs()
        outside = variable.get_chart(n, **kwargs)
        prior_mean, prior_cov = self.prior.means[0].expand(self.dim), self.prior.covs[0]()
        outside[0, n] = (torch.zeros((), **kwargs), prior_mean, prior_cov)
        for span in range(n - 1, 0, -1):
            for start in range(n - span + 1):
                end = start + span
                components = []
                for log_w, trans in binary:
                    # generated as right child of (s, end), marginalising out left sibling (s, start)
                    if start > 0:
                        components.append(self._outside_components(
                            parents=[outside[s, end] for s in range(start)],
                            siblings=[inside[s, start] for s in range(start)],
                            sibling_inv_maps=trans.left_inv_maps, sibling_cov=trans.left_cov(),
                            this_inv_maps=trans.right_inv_maps, this_cov=trans.right_cov(),
                            log_weights=trans.mixture_weights.log_p + log_w))
                    # generated as left child of (start, e), marginalising out right sibling (end, e)
                    if end < n:
                        components.append(self._outside_components(
                            parents=[outside[start, e] for e in range(end + 1, n + 1)],
                            siblings=[inside[end, e] for e in range(end + 1, n + 1)],
                            sibling_inv_maps=trans.right_inv_maps, sibling_cov=trans.right_cov(),
                            this_inv_maps=trans.left_inv_maps, this_cov=trans.left_cov(),
                            log_weights=trans.mixture_weights.log_p + log_w))
                mix = variable.mixture(components)
                outside[start, end] = (mix.log_coef, mix.mean, _symmetrise(mix.cov))
        self.outside_chart = [outside]
        # marginal node probabilities
        log_likelihood = self.prior.marginal_likelihood(root_location=self.root_location,
                                                        inside_chart=self.inside_chart)
        self.node_log_probs = torch.full((n + 1, n + 1), -math.inf, **kwargs)
        for start in range(n):
            for end in range(start + 1, n + 1):
                in_coef, in_mean, in_cov = inside[start, end]
                out_coef, out_mean, out_cov = outside[start, end]
                # symmetrise and skip validation: rounding errors accumulated over long sequences can make the
                # covariance slightly asymmetric, which fails the (strict) symmetry check in torch.distributions
                self.node_log_probs[start, end] = (
                        in_coef + out_coef - log_likelihood +
                        TorchMultivariateNormal(loc=out_mean, covariance_matrix=_symmetrise(in_cov + out_cov),
                                                validate_args=False).log_prob(in_mean))
        self.node_probs = self.node_log_probs.exp()
        return self.node_log_probs

    @staticmethod
    def _outside_components(parents, siblings, sibling_inv_maps, sibling_cov, this_inv_maps, this_cov, log_weights):
        """
        Outside components for a variable from all its possible parents (and corresponding siblings) with mixture
        components (e.g. transpositions) of the transition; returns a :class:`ScaledGaussian` with shape (M * J, ...).
        """
        p_coef, p_mean, p_cov = (torch.stack(t) for t in zip(*parents))   # (J, ...)
        s_coef, s_mean, s_cov = (torch.stack(t) for t in zip(*siblings))  # (J, ...)
        # message from marginalising out the sibling (as a function of the parent) --> (M, J, ...)
        msg_mean, msg_cov = GaussianBinaryNonTerminalTransition._marginalise_child(sibling_inv_maps, s_mean, s_cov,
                                                                                   sibling_cov)
        sibling_log_det = -torch.linalg.slogdet(sibling_inv_maps)[1]
        # product with the parent's outside probability
        prod = PairwiseProduct(mean1=p_mean[None], cov1=_symmetrise(p_cov[None]), mean2=msg_mean,
                               cov2=_symmetrise(msg_cov))
        log_coef = (p_coef[None] + s_coef[None] + prod.log_norm
                    + log_weights[:, None] - sibling_log_det[:, None])
        # propagate through the transition to this child: x = A x_parent + noise
        maps = torch.linalg.inv(this_inv_maps)[:, None]  # (M, 1, D, D)
        mean = torch.einsum('...ij,...j->...i', maps, prod.mean)
        cov = _symmetrise(maps @ prod.cov @ maps.transpose(-2, -1)) + this_cov
        return ScaledGaussian(log_coef.flatten(), mean.flatten(0, 1), cov.flatten(0, 1))
