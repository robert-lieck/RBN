r"""
Typed RBNs: Gaussian-mixture inside pass over (span, type)
===========================================================

A typed RBN gives every node a discrete type :math:`t \in \{1, \dots, K\}` and a continuous latent :math:`x`. A node of
type :math:`t` is a terminal with probability :math:`\tau_t` (it emits an observation from ``terminal_decoder(x, t)``)
or expands by a rule :math:`r = (t \to t_l\, t_r)` with probability :math:`(1 - \tau_t)\, p(r \mid t)`, the children's
latents drawn from ``binary_decoder(x, r)``. The root has type :math:`t` with probability :math:`\pi_t` and latent
:math:`x \sim \mathcal{N}(0, P)`.

The inside function is one Gaussian-mixture message per span and type,
:math:`\beta^t_{ik}(x) = p(Y_{i:k} \mid x, t)`, computed exactly as in :mod:`gaussian_mixture_inside` (each transition
component linearised at its own mode) with an extra sum over rules. With linear transitions and no pruning the result
is exact.
"""
import math
from typing import NamedTuple

import torch

from gaussian_mixture_inside import _per_component, _sym, gaussian_components, integrate, log_mass


class TypedGrammar(NamedTuple):
    """The discrete part of a typed RBN."""
    rules: tuple            # R rules (t, t_l, t_r), type indices
    rule_logp: torch.Tensor     # (R,) log p(r | t) (normalised over the rules of each parent type)
    term_logp: torch.Tensor     # (K,) log tau_t (-inf: never a terminal)
    root_logp: torch.Tensor     # (K,) log pi_t

    @property
    def n_types(self):
        return self.term_logp.shape[0]


class TypedMessage(NamedTuple):
    """Mixture of unnormalised Gaussian functions (as :class:`gaussian_mixture_inside.Message`) with backpointers that
    include the rule (child types follow from it)."""
    c: torch.Tensor
    eta: torch.Tensor
    Lam: torch.Tensor
    split: torch.Tensor     # (N,) split point (-1 for terminals)
    rule: torch.Tensor      # (N,) rule index (-1 for terminals)
    left: torch.Tensor      # (N,) component index in the left child's message (terminals: decoder component)
    right: torch.Tensor     # (N,) component index in the right child's message


def _prune(msg, n_components, P):
    """Keep the ``n_components`` components with the largest mass under the prior."""
    if n_components is None or msg.c.shape[0] <= n_components:
        return msg
    keep = torch.topk(log_mass(msg.c, msg.eta, msg.Lam, P), n_components).indices
    return TypedMessage(*(t[keep] for t in msg))


def _log1mexp(a):
    """log(1 - exp(a)) for a <= 0, finite with finite gradients for a < 0 (a = 0 gives about -27.6)."""
    a = a.clamp(max=-1e-12)
    return torch.where(a > -math.log(2), torch.log(-torch.expm1(a)), torch.log1p(-torch.exp(a)))


def _components(decoder, x0):
    mean, jac, std, log_mix = gaussian_components(decoder, x0)
    a = mean - (jac @ _per_component(x0)[..., None])[..., 0]
    return a, jac, std, log_mix


def typed_gaussian_mixture_inside(y, grammar, terminal_decoder, binary_decoder, latent_dim, prior_cov=None,
                                  n_components=16, iterations=1, return_chart=False):
    r"""
    Log-likelihood of ``y`` under a typed RBN via a Gaussian-mixture inside pass over (span, type).

    :param y: observations (n, O)
    :param grammar: :class:`TypedGrammar`
    :param terminal_decoder: ``terminal_decoder(x, t)`` maps latents (N, D) to a distribution over observations
    :param binary_decoder: ``binary_decoder(x, r)`` maps latents (N, D) to a distribution over both children (N, 2D)
     (a diagonal Gaussian or a mixture of them)
    :param latent_dim: D
    :param prior_cov: root prior covariance (D, D); default identity
    :param n_components: components kept per (span, type) (``None``: no pruning)
    :param iterations: re-linearisations of each component at its own mode
    :return: log-likelihood (and, with ``return_chart``, the chart: dict span -> dict type -> :class:`TypedMessage`)
    """
    n, D = y.shape[0], latent_dim
    dt, dev = y.dtype, y.device
    P = torch.eye(D, dtype=dt, device=dev) if prior_cov is None else prior_cov.to(dtype=dt, device=dev)
    P_inv = torch.linalg.inv(P)
    minus = torch.full((1,), -1, dtype=torch.long, device=dev)
    term_logp, rule_logp = grammar.term_logp.to(dtype=dt, device=dev), grammar.rule_logp.to(dtype=dt, device=dev)
    root_logp = grammar.root_logp.to(dtype=dt, device=dev)
    bin_logp = _log1mexp(term_logp)
    chart = {(i, i + 1): {} for i in range(n)}

    # terminals: one message per word-emitting type
    for t in range(grammar.n_types):
        if not torch.isfinite(term_logp[t]):
            continue
        dec = lambda v, t=t: terminal_decoder(v, t)
        x0 = torch.zeros(n, D, dtype=dt, device=dev)
        for it in range(iterations + 1):
            a, jac, std, log_mix = _components(dec, x0)                                 # (n, M, O), (n, M, O, D)
            prec = std ** -2
            r = y[:, None, :] - a
            Lam = _sym(jac.transpose(-1, -2) @ (prec[..., None] * jac))
            eta = (jac.transpose(-1, -2) @ (prec * r)[..., None])[..., 0]
            c = (log_mix + term_logp[t] - 0.5 * (prec * r ** 2).sum(-1) - 0.5 * math.log(2 * math.pi) * r.shape[-1]
                 - torch.log(std).sum(-1))
            if it < iterations:
                x0 = torch.linalg.solve(Lam + P_inv, eta[..., None])[..., 0]
        M = c.shape[1]
        for i in range(n):
            chart[(i, i + 1)][t] = _prune(TypedMessage(c[i], eta[i], Lam[i], minus.expand(M), minus.expand(M),
                                                       torch.arange(M, device=dev), minus.expand(M)), n_components, P)

    by_parent = {}
    for ri, (t, tl, tr) in enumerate(grammar.rules):
        by_parent.setdefault(t, []).append((ri, tl, tr))
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            k = i + length
            cell = {}
            for t, rules in by_parent.items():
                parts = []
                for ri, tl, tr in rules:
                    dec = lambda v, ri=ri: binary_decoder(v, ri)
                    w = bin_logp[t] + rule_logp[ri]
                    for j in range(i + 1, k):
                        L, R = chart[(i, j)].get(tl), chart[(j, k)].get(tr)
                        if L is None or R is None:
                            continue
                        li, rj = torch.meshgrid(torch.arange(L.c.shape[0], device=dev),
                                                torch.arange(R.c.shape[0], device=dev), indexing="ij")
                        li, rj = li.reshape(-1), rj.reshape(-1)
                        x0 = torch.zeros(li.shape[0], D, dtype=dt, device=dev)
                        for it in range(iterations + 1):
                            a, jac, std, log_mix = _components(dec, x0)                 # (N, Mb, 2D, ...)
                            Sl, Sr = torch.diag_embed(std[..., :D] ** 2), torch.diag_embed(std[..., D:] ** 2)
                            cl, el, Ll = integrate(L.c[li, None], L.eta[li, None], L.Lam[li, None], a[..., :D],
                                                   jac[..., :D, :], Sl)
                            cr, er, Lr = integrate(R.c[rj, None], R.eta[rj, None], R.Lam[rj, None], a[..., D:],
                                                   jac[..., D:, :], Sr)
                            pc, pe, pL = cl + cr + log_mix + w, el + er, Ll + Lr
                            if it < iterations:
                                x0 = torch.linalg.solve(pL + P_inv, pe[..., None])[..., 0]
                        Mb = pc.shape[1]
                        N = li.shape[0] * Mb
                        parts.append(TypedMessage(pc.reshape(-1), pe.reshape(-1, D), pL.reshape(-1, D, D),
                                                  torch.full((N,), j, dtype=torch.long, device=dev),
                                                  torch.full((N,), ri, dtype=torch.long, device=dev),
                                                  li.repeat_interleave(Mb), rj.repeat_interleave(Mb)))
                if parts:
                    cell[t] = _prune(TypedMessage(*(torch.cat(p) for p in zip(*parts))), n_components, P)
            chart[(i, k)] = cell
    root = chart[(0, n)]
    terms = [root_logp[t] + torch.logsumexp(log_mass(m.c, m.eta, m.Lam, P), 0)
             for t, m in root.items() if torch.isfinite(root_logp[t])]
    ll = torch.logsumexp(torch.stack(terms), 0) if terms else torch.tensor(-math.inf, dtype=dt, device=dev)
    return (ll, chart) if return_chart else ll


# ---------------------------------------------------------------------------------------------------------------
# the PP test bed as a typed RBN (true decoders)
# ---------------------------------------------------------------------------------------------------------------

def pp_typed_model(spec):
    """
    The true model of a :class:`pp_testbed.PPSpec` as ``(grammar, terminal_decoder, binary_decoder, latent_dim,
    prior_cov)`` for :func:`typed_gaussian_mixture_inside`. Types are indexed in the order S, VP, NP, PP, V, P.
    """
    from torch.distributions import Independent, Normal
    from pp_testbed import RULES
    types = ("S", "VP", "NP", "PP", "V", "P")
    idx = {t: i for i, t in enumerate(types)}
    D = spec.offsets["NP"].shape[0]
    rules = tuple((idx[t], idx[lt], idx[rt]) for t, lt, rt, _ in RULES)
    rule_logp = torch.tensor([spec.rule_logp[r] for r in range(len(RULES))], dtype=torch.float64)
    term_logp = torch.tensor([math.log(spec.term_prob[t]) if spec.term_prob[t] > 0 else -math.inf for t in types],
                             dtype=torch.float64)
    root_logp = torch.tensor([0. if t == spec.root else -math.inf for t in types], dtype=torch.float64)
    grammar = TypedGrammar(rules, rule_logp, term_logp, root_logp)

    def terminal(x, t):
        h = spec.offsets[types[t]].to(x)
        return Independent(Normal(x + h, torch.full_like(x, spec.term_std)), 1)

    def binary(x, r):
        A_L, A_R = (m.to(x) for m in spec.maps[r])
        sl, sr = spec.noise[r]
        mean = torch.cat([x @ A_L.T, x @ A_R.T], -1)
        std = torch.cat([torch.full_like(x, sl), torch.full_like(x, sr)], -1)
        return Independent(Normal(mean, std), 1)

    return grammar, terminal, binary, D, spec.prior_std ** 2 * torch.eye(D)
