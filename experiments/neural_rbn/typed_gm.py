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


def _components_rules(decoder, x0, r, linearise=None):
    """:func:`_components` with a rule index per row: ``decoder(x, r)`` is called under ``vmap`` with 0-dim ``r``, or
    ``linearise(x, r)`` (batched ``r``) returns ``(mean (N, M, O), jac (N, M, O, D), std (N, M, O), logits (N, M))``
    directly."""
    def parts(v, ri):
        dist = decoder(v, ri)
        if isinstance(dist, torch.distributions.MixtureSameFamily):
            base = dist.component_distribution.base_dist
            return base.loc, (base.loc, base.scale, dist.mixture_distribution.logits)
        base = dist.base_dist
        return base.loc[..., None, :], (base.loc[..., None, :], base.scale[..., None, :],
                                        torch.zeros(base.loc.shape[:-1] + (1,), dtype=v.dtype, device=v.device))

    def flat(x, rr):
        if linearise is not None:
            mean, jac, std, logits = linearise(x, rr)
            return mean, jac, std, torch.log_softmax(logits, -1)
        validate = torch.distributions.Distribution._validate_args
        torch.distributions.Distribution.set_default_validate_args(False)
        try:
            jac, (mean, std, logits) = torch.func.vmap(torch.func.jacfwd(parts, has_aux=True))(x, rr)
        finally:
            torch.distributions.Distribution.set_default_validate_args(validate)
        return mean, jac, std, torch.log_softmax(logits, -1)

    if x0.dim() == 3:                   # one linearisation point per component
        N, M, D = x0.shape
        out = flat(x0.reshape(N * M, D), r.repeat_interleave(M))
        ar = torch.arange(M, device=x0.device)
        mean, jac, std, log_mix = (t.reshape(N, M, *t.shape[1:])[:, ar, ar] for t in out)
        log_mix = torch.log_softmax(log_mix, -1)
    else:
        mean, jac, std, log_mix = flat(x0, r)
    a = mean - (jac @ _per_component(x0)[..., None])[..., 0]
    return a, jac, std, log_mix


def typed_gaussian_mixture_inside(y, grammar, terminal_decoder, binary_decoder, latent_dim, prior_cov=None,
                                  n_components=16, iterations=1, return_chart=False, batched=False,
                                  allowed_spans=None, binary_linearise=None, leaf_types=None):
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
    :param batched: evaluate all (cell, rule, split) combinations of one span length in a single decoder call; then
     ``binary_decoder(x, r)`` must accept a 0-dim integer tensor ``r`` under ``vmap`` and all rules must have the same
     number of mixture components (same result, much faster for many rules)
    :param binary_linearise: [optional, with ``batched``] ``f(x, r)`` with batched rule indices returning the binary
     decoder's component means (N, M, 2D), Jacobians (N, M, 2D, D), stds (N, M, 2D) and mixture logits (N, M), instead
     of differentiating ``binary_decoder`` with ``jacfwd`` (same result, faster)
    :param leaf_types: [optional] per position the set of types that may emit that observation (e.g. word classes)
    :param allowed_spans: [optional] set of spans ``(i, k)`` (length >= 2) that may be constituents; others stay empty,
     so the result is the likelihood jointly with the bracketing constraint (e.g. ``p(Y, T)`` for a given tree's spans)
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
            if leaf_types is not None and t not in leaf_types[i]:
                continue
            chart[(i, i + 1)][t] = _prune(TypedMessage(c[i], eta[i], Lam[i], minus.expand(M), minus.expand(M),
                                                       torch.arange(M, device=dev), minus.expand(M)), n_components, P)

    by_parent = {}
    for ri, (t, tl, tr) in enumerate(grammar.rules):
        by_parent.setdefault(t, []).append((ri, tl, tr))
    if batched:
        _batched_binary_cells(chart, n, D, by_parent, binary_decoder, bin_logp, rule_logp, P, P_inv,
                              n_components, iterations, allowed_spans, binary_linearise)
    for length in range(2, n + 1) if not batched else ():
        for i in range(n - length + 1):
            k = i + length
            cell = {}
            if allowed_spans is not None and (i, k) not in allowed_spans:
                chart[(i, k)] = cell
                continue
            for t, rules in by_parent.items():
                parts = []
                for ri, tl, tr in rules:
                    dec = lambda v, ri=ri: binary_decoder(v, ri)
                    w = bin_logp[t] + rule_logp[ri]
                    if not torch.isfinite(rule_logp[ri]):
                        continue                    # impossible rule: no analysis through it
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


def _batched_binary_cells(chart, n, D, by_parent, binary_decoder, bin_logp, rule_logp, P, P_inv,
                          n_components, iterations, allowed_spans=None, linearise=None):
    """Fill the binary cells of ``chart`` one span length at a time, all (cell, rule, split) in one decoder call."""
    dt = rule_logp.dtype
    dev = rule_logp.device
    finite = torch.isfinite(rule_logp).tolist()
    for length in range(2, n + 1):
        cells = [(i, i + length) for i in range(n - length + 1)]
        for c in cells:
            chart[c] = {}
        if allowed_spans is not None:
            cells = [c for c in cells if c in allowed_spans]
        # enumerate (cell, parent type, rule, split) with both children present
        L_idx, R_idx, rows_rule, rows_split, rows_group, L_src, R_src = [], [], [], [], [], [], []
        groups = []                     # (cell, parent type)
        for (i, k) in cells:
            for t, rules in by_parent.items():
                g = None
                for ri, tl, tr in rules:
                    if not finite[ri]:
                        continue
                    for j in range(i + 1, k):
                        Lm, Rm = chart[(i, j)].get(tl), chart[(j, k)].get(tr)
                        if Lm is None or Rm is None:
                            continue
                        if g is None:
                            g = len(groups)
                            groups.append(((i, k), t))
                        nl, nr = Lm.c.shape[0], Rm.c.shape[0]
                        li = torch.arange(nl, device=dev).repeat_interleave(nr)
                        rj = torch.arange(nr, device=dev).repeat(nl)
                        L_idx.append(li)
                        R_idx.append(rj)
                        L_src.append((Lm, li))
                        R_src.append((Rm, rj))
                        m = nl * nr
                        rows_rule.append(torch.full((m,), ri, dtype=torch.long, device=dev))
                        rows_split.append(torch.full((m,), j, dtype=torch.long, device=dev))
                        rows_group.append(torch.full((m,), g, dtype=torch.long, device=dev))
        if not groups:
            continue
        Lc = torch.cat([m.c[ix] for m, ix in L_src])
        Le = torch.cat([m.eta[ix] for m, ix in L_src])
        LL = torch.cat([m.Lam[ix] for m, ix in L_src])
        Rc = torch.cat([m.c[ix] for m, ix in R_src])
        Re = torch.cat([m.eta[ix] for m, ix in R_src])
        RL = torch.cat([m.Lam[ix] for m, ix in R_src])
        rr, sp, gr = torch.cat(rows_rule), torch.cat(rows_split), torch.cat(rows_group)
        li, rj = torch.cat(L_idx), torch.cat(R_idx)
        parent = torch.tensor([t for _, t in groups], device=dev)[gr]
        w = bin_logp[parent] + rule_logp[rr]
        x0 = torch.zeros(rr.shape[0], D, dtype=dt, device=dev)
        for it in range(iterations + 1):
            a, jac, std, log_mix = _components_rules(binary_decoder, x0, rr, linearise)            # (N, Mb, 2D, ...)
            Sl, Sr = torch.diag_embed(std[..., :D] ** 2), torch.diag_embed(std[..., D:] ** 2)
            cl, el, Ll = integrate(Lc[:, None], Le[:, None], LL[:, None], a[..., :D], jac[..., :D, :], Sl)
            cr, er, Lr = integrate(Rc[:, None], Re[:, None], RL[:, None], a[..., D:], jac[..., D:, :], Sr)
            pc, pe, pL = cl + cr + log_mix + w[:, None], el + er, Ll + Lr
            if it < iterations:
                x0 = torch.linalg.solve(pL + P_inv, pe[..., None])[..., 0]
        Mb = pc.shape[1]
        rep_ = lambda v: v.repeat_interleave(Mb)
        c, eta, Lam = pc.reshape(-1), pe.reshape(-1, D), pL.reshape(-1, D, D)
        sp, rr, li, rj, gr = rep_(sp), rep_(rr), rep_(li), rep_(rj), rep_(gr)
        # keep the n_components components of largest prior mass per (cell, type)
        order = torch.argsort(gr, stable=True)
        if n_components is not None:
            score = log_mass(c, eta, Lam, P)
            o1 = torch.argsort(-score, stable=True)
            order = o1[torch.argsort(gr[o1], stable=True)]
        counts = torch.bincount(gr, minlength=len(groups)).tolist()
        start = 0
        for g, ((span, t), cnt) in enumerate(zip(groups, counts)):
            sel = order[start:start + (cnt if n_components is None else min(cnt, n_components))]
            start += cnt
            chart[span][t] = TypedMessage(c[sel], eta[sel], Lam[sel], sp[sel], rr[sel], li[sel], rj[sel])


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

    maps = torch.stack([torch.stack([torch.as_tensor(m, dtype=torch.float64) for m in spec.maps[r]])
                        for r in range(len(RULES))])                            # (R, 2, D, D)
    noise = torch.tensor([spec.noise[r] for r in range(len(RULES))], dtype=torch.float64)    # (R, 2)

    # warped edges: phi(x) = x + warp tanh(W x) (W = 0 where an edge is not warped, i.e. phi(x) = x)
    W = torch.zeros(len(RULES), 2, D, D, dtype=torch.float64)
    for r, ws in spec.warps.items():
        for side, w in enumerate(ws):
            if w is not None:
                W[r, side] = torch.as_tensor(w, dtype=torch.float64)

    def binary(x, r):
        # r: int or 0-dim tensor (also under vmap, hence index_select)
        r = torch.as_tensor(r, device=x.device).reshape(1)
        A = maps.to(x).index_select(0, r)[0]                                    # (2, D, D)
        s = noise.to(x).index_select(0, r)[0]
        if spec.warp:
            Wr = W.to(x).index_select(0, r)[0]
            xl, xr = (x + spec.warp * torch.tanh(x @ Wr[c].T) for c in (0, 1))
        else:
            xl = xr = x
        mean = torch.cat([xl @ A[0].T, xr @ A[1].T], -1)
        std = torch.cat([s[0] * torch.ones_like(x), s[1] * torch.ones_like(x)], -1)
        return Independent(Normal(mean, std), 1)

    return grammar, terminal, binary, D, spec.prior_std ** 2 * torch.eye(D)


# ---------------------------------------------------------------------------------------------------------------
# guided importance sampling
# ---------------------------------------------------------------------------------------------------------------

def typed_guided_importance_sampling(y, grammar, terminal_decoder, binary_decoder, latent_dim, prior_cov=None,
                                     n_samples=1000, chart=None, generator=None, defensive=0.1, grad=False,
                                     return_marginals=False, return_trees=False, **kwargs):
    r"""
    Unbiased importance-sampling estimate of the likelihood of ``y`` under a typed RBN, with a top-down proposal built
    from the typed mixture chart (as :func:`gaussian_mixture_inside.guided_importance_sampling`, plus types and rules).

    The root type and latent are drawn from the root cell's mixtures weighted by :math:`\pi_t`. At a node of type
    :math:`t` with latent :math:`x` over span :math:`(i, k)`, the rule :math:`r = (t \to t_l t_r)`, the split :math:`j`
    and the children are drawn from the exactly normalised mixture over rules, splits, child components of the child
    types' cells and transition components. With probability ``defensive`` the root is drawn from the prior (type from
    :math:`\pi`), and at a node the rule from :math:`p(r \mid t)`, the split uniformly and the children from the
    transition (both restricted to what the chart allows, i.e. to analyses of positive probability).

    :param chart: [optional] chart from :func:`typed_gaussian_mixture_inside` (``return_chart=True``); computed with
     ``kwargs`` if not given (``kwargs`` are ignored otherwise)
    :param grad: if true, ``log_w`` and ``log_z`` carry gradients with respect to the model (decoders and grammar)
     through :math:`\log p(y, T, X)` only, at fixed samples
    :param return_marginals: also return self-normalised estimates of the span marginals (dict span -> prob) and of
     the typed span marginals (dict (span, type) -> prob)
    :param return_trees: also return the self-normalised estimate of the posterior over untyped trees, as a dict
     from the tree's set of non-leaf spans (frozenset of ``(i, k)``) to its probability
    :return: ``(log_z, log_w)`` [, span marginals, typed span marginals] [, tree posterior]
    """
    record = []
    with torch.no_grad():
        logq = _typed_is_sample(y, grammar, terminal_decoder, binary_decoder, latent_dim, prior_cov, n_samples, chart,
                                generator, defensive, record, kwargs)
    with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
        logp = _typed_log_joint(y, grammar, terminal_decoder, binary_decoder, latent_dim, prior_cov, n_samples, record)
    log_w = logp - logq
    log_z = torch.logsumexp(log_w, 0) - math.log(n_samples)
    out = (log_z, log_w)
    w = torch.softmax(log_w.detach(), 0)
    if return_marginals:
        out = out + _typed_marginals(y, grammar, record, w)
    if return_trees:
        out = out + (_tree_posterior(record, w, n_samples),)
    return out


def _tree_posterior(record, w, S):
    """Self-normalised posterior over untyped trees (frozenset of non-leaf spans -> prob) from the recorded samples."""
    trees = [set() for _ in range(S)]
    for entry in record:
        if entry[0] == "binary":
            (i, _, k) = entry[4]
            for s in entry[1].tolist():
                trees[s].add((i, k))
    post = {}
    for s, tr in enumerate(trees):
        key = frozenset(tr)
        post[key] = post.get(key, 0.) + float(w[s])
    return post


def _typed_marginals(y, grammar, record, w):
    """Self-normalised span and typed span marginals from the recorded samples."""
    spans, typed = {(i, i + 1): 1. for i in range(y.shape[0])}, {}
    for entry in record:
        kind, idx = entry[0], entry[1]
        if kind == "root":
            for t in entry[3].unique().tolist():
                typed[((0, y.shape[0]), t)] = float(w[idx[entry[3] == t]].sum())
        elif kind == "binary":
            (i, j, k), t, ri = entry[4], entry[5], entry[6]
            spans[(i, k)] = spans.get((i, k), 0.) + float(w[idx].sum())
            _, tl, tr = grammar.rules[ri]
            for key in (((i, j), tl), ((j, k), tr)):
                typed[key] = typed.get(key, 0.) + float(w[idx].sum())
    return spans, typed


def _typed_log_joint(y, grammar, terminal_decoder, binary_decoder, D, prior_cov, S, record):
    """log p(y, T, X) of the recorded samples."""
    dt, dev = y.dtype, y.device
    P = torch.eye(D, dtype=dt, device=dev) if prior_cov is None else prior_cov.to(dtype=dt, device=dev)
    term_logp, rule_logp = grammar.term_logp.to(dtype=dt, device=dev), grammar.rule_logp.to(dtype=dt, device=dev)
    root_logp = grammar.root_logp.to(dtype=dt, device=dev)
    bin_logp = _log1mexp(term_logp)
    prior = torch.distributions.MultivariateNormal(torch.zeros(D, dtype=dt, device=dev), covariance_matrix=P)
    logp = torch.zeros(S, dtype=dt, device=dev)
    for entry in record:
        kind, idx, x = entry[0], entry[1], entry[2]
        if kind == "root":
            logp = logp.index_add(0, idx, prior.log_prob(x) + root_logp[entry[3]])
        elif kind == "binary":
            u, t, ri = entry[3], entry[5], entry[6]
            logp = logp.index_add(0, idx, bin_logp[t] + rule_logp[ri] + binary_decoder(x, ri).log_prob(u))
        else:
            v, t = entry[3], entry[5]
            logp = logp.index_add(0, idx, term_logp[t] + terminal_decoder(x, t).log_prob(v))
    return logp


def _typed_is_sample(y, grammar, terminal_decoder, binary_decoder, D, prior_cov, S, chart, generator, defensive,
                     record, kwargs):
    """Sampling part of :func:`typed_guided_importance_sampling`: records the sampled nodes, returns log q."""
    from gaussian_mixture_inside import _gauss_logpdf, _mix_defensive
    n = y.shape[0]
    dt, dev = y.dtype, y.device
    if chart is None:
        _, chart = typed_gaussian_mixture_inside(y, grammar, terminal_decoder, binary_decoder, D, prior_cov,
                                                 return_chart=True, **kwargs)
    P = torch.eye(D, dtype=dt, device=dev) if prior_cov is None else prior_cov.to(dtype=dt, device=dev)
    P_inv = torch.linalg.inv(P)
    rule_logp = grammar.rule_logp.to(dtype=dt, device=dev)
    root_logp = grammar.root_logp.to(dtype=dt, device=dev)
    by_parent = {}
    for ri, (t, tl, tr) in enumerate(grammar.rules):
        by_parent.setdefault(t, []).append((ri, tl, tr))

    def sample_mvn(mean, prec):
        Lc = torch.linalg.cholesky(prec)
        z = torch.randn(mean.shape, dtype=dt, device=dev, generator=generator)
        return mean + torch.linalg.solve_triangular(Lc.transpose(-1, -2), z[..., None], upper=True)[..., 0]

    def mvn_logpdf(u, mean, prec):
        # u (N, D); mean (N, C, D); prec (N, C, D, D)
        Lc = torch.linalg.cholesky(prec)
        z = (Lc.transpose(-1, -2) @ (u[:, None] - mean)[..., None])[..., 0]
        return (-0.5 * (z ** 2).sum(-1) - 0.5 * D * math.log(2 * math.pi)
                + torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1))

    def choose(logits):
        return torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)[..., 0]

    # root: mixture over (type, component)
    root = {t: m for t, m in chart[(0, n)].items() if torch.isfinite(root_logp[t])}
    if not root:
        raise ValueError("the sequence has no analysis under the grammar")
    rtypes = sorted(root)
    ctype = torch.cat([torch.full((root[t].c.shape[0],), t, device=dev) for t in rtypes])
    lw_r = torch.cat([root_logp[t] + log_mass(root[t].c, root[t].eta, root[t].Lam, P) for t in rtypes])
    prec_r = torch.cat([root[t].Lam + P_inv for t in rtypes])
    mean_r = torch.linalg.solve(prec_r, torch.cat([root[t].eta for t in rtypes])[..., None])[..., 0]
    comp = choose(lw_r.expand(S, -1))
    x = sample_mvn(mean_r[comp], prec_r[comp])
    t_s = ctype[comp]
    pi = torch.log_softmax(root_logp[rtypes], 0)                                    # defensive type distribution
    rt = torch.tensor(rtypes, device=dev)
    t_def = rt[choose(pi.expand(S, -1))]
    x_def = sample_mvn(torch.zeros(S, D, dtype=dt, device=dev), P_inv.expand(S, D, D))
    defend = torch.rand(S, dtype=dt, device=dev, generator=generator) < defensive
    x, t_s = torch.where(defend[:, None], x_def, x), torch.where(defend, t_def, t_s)
    lq = torch.log_softmax(lw_r, 0) + mvn_logpdf(x, mean_r.expand(S, -1, -1), prec_r.expand(S, -1, -1, -1))
    lq = torch.logsumexp(torch.where(ctype[None] == t_s[:, None], lq, torch.full_like(lq, -math.inf)), 1)
    prior_lp = -0.5 * (x * (P_inv @ x[..., None])[..., 0]).sum(-1) - 0.5 * torch.logdet(2 * math.pi * P)
    log_def = pi[torch.searchsorted(rt, t_s)] + prior_lp
    logq = _mix_defensive(lq, log_def, defensive)
    all_idx = torch.arange(S, device=dev)
    record.append(("root", all_idx, x, t_s))
    latents = {}

    def push(span, t, idx, v):
        if (span, t) in latents:
            a, b = latents[(span, t)]
            latents[(span, t)] = (torch.cat([a, idx]), torch.cat([b, v]))
        else:
            latents[(span, t)] = (idx, v)
    for t in t_s.unique().tolist():
        sel = t_s == t
        push((0, n), t, all_idx[sel], x[sel])

    for length in range(n, 1, -1):
        for i in range(n - length + 1):
            k = i + length
            for t in sorted(tt for (sp, tt) in latents if sp == (i, k)):
                idx, x = latents.pop(((i, k), t))
                N = idx.shape[0]
                terms = []      # (rule, split, log weights (N, Kl, Kr, Mb), child posteriors, transition)
                for ri, tl, tr in by_parent.get(t, []):
                    if not torch.isfinite(rule_logp[ri]):
                        continue
                    splits = [j for j in range(i + 1, k) if tl in chart[(i, j)] and tr in chart[(j, k)]]
                    if not splits:
                        continue
                    dist = binary_decoder(x, ri)
                    if isinstance(dist, torch.distributions.MixtureSameFamily):
                        base = dist.component_distribution.base_dist
                        f, var = base.loc, base.scale ** 2
                        lw = torch.log_softmax(dist.mixture_distribution.logits, -1)
                    else:
                        f, var = dist.base_dist.loc[:, None], dist.base_dist.scale[:, None] ** 2
                        lw = torch.zeros(N, 1, dtype=dt, device=dev)
                    for j in splits:
                        sides = []
                        for cell, sl in ((chart[(i, j)][tl], slice(0, D)), (chart[(j, k)][tr], slice(D, 2 * D))):
                            fm, vm = f[..., sl][:, None], var[..., sl][:, None]               # (N, 1, Mb, D)
                            Lam, eta = cell.Lam[None, :, None], cell.eta[None, :, None]
                            prec = Lam + torch.diag_embed(1 / vm)
                            h = eta + fm / vm
                            mean = torch.linalg.solve(prec, h[..., None])[..., 0]
                            logz = (cell.c[None, :, None] - 0.5 * (fm ** 2 / vm).sum(-1) - 0.5 * torch.log(vm).sum(-1)
                                    + 0.5 * (h * mean).sum(-1) - 0.5 * torch.linalg.slogdet(prec)[1])
                            sides.append((logz, mean, prec))
                        (zl, ml, pl), (zr, mr, pr) = sides
                        lwj = rule_logp[ri] + lw[:, None, None] + zl[:, :, None] + zr[:, None, :]
                        terms.append((ri, j, lwj, ml, pl, mr, pr, f, var, lw, len(splits)))
                # defensive distribution over terms: rule from p(r | t) (feasible rules), split uniform
                feas = sorted({tm[0] for tm in terms})
                lr = torch.log_softmax(rule_logp[feas], 0)
                log_def_term = torch.stack([lr[feas.index(tm[0])] - math.log(tm[10]) for tm in terms])
                flat = torch.cat([tm[2].reshape(N, -1) for tm in terms], 1)
                logpi = torch.log_softmax(flat, 1)
                choice = choose(logpi)
                sizes = [tm[2][0].numel() for tm in terms]
                offsets = torch.tensor([0] + sizes, device=dev).cumsum(0)
                term_idx = torch.searchsorted(offsets[1:], choice, right=True)
                defend = torch.rand(N, dtype=dt, device=dev, generator=generator) < defensive
                term_idx = torch.where(defend, choose(log_def_term.expand(N, -1)), term_idx)
                for s, (ri, j, lwj, ml, pl, mr, pr, f, var, lw, _) in enumerate(terms):
                    sel = term_idx == s
                    if not sel.any():
                        continue
                    _, tl, tr = grammar.rules[ri]
                    Kl, Kr, Mb = lwj.shape[1], lwj.shape[2], lwj.shape[3]
                    rows = torch.nonzero(sel)[:, 0]
                    R = rows.shape[0]
                    loc = (choice[rows] - offsets[s]).clamp(0, sizes[s] - 1)    # meaningless for defensive rows
                    cl, rest = loc // (Kr * Mb), loc % (Kr * Mb)
                    cr, m = rest // Mb, rest % Mb
                    ul, ur = sample_mvn(ml[rows, cl, m], pl[rows, cl, m]), sample_mvn(mr[rows, cr, m], pr[rows, cr, m])
                    m_def = choose(lw[rows])
                    ar = torch.arange(R, device=dev)
                    u_def = f[rows][ar, m_def] + var[rows][ar, m_def].sqrt() * torch.randn(
                        R, 2 * D, dtype=dt, device=dev, generator=generator)
                    d = defend[rows, None]
                    ul, ur = torch.where(d, u_def[:, :D], ul), torch.where(d, u_def[:, D:], ur)
                    u = torch.cat([ul, ur], -1)
                    lpi = logpi[rows, offsets[s]:offsets[s + 1]].reshape(R, Kl, Kr, Mb)
                    dl = mvn_logpdf(ul, ml[rows].reshape(R, Kl * Mb, D),
                                    pl[rows].reshape(R, Kl * Mb, D, D)).reshape(R, Kl, 1, Mb)
                    dr = mvn_logpdf(ur, mr[rows].reshape(R, Kr * Mb, D),
                                    pr[rows].reshape(R, Kr * Mb, D, D)).reshape(R, 1, Kr, Mb)
                    lq = torch.logsumexp((lpi + dl + dr).reshape(R, -1), 1)
                    log_def = log_def_term[s] + torch.logsumexp(lw[rows] + _gauss_logpdf(u[:, None], f[rows], var[rows]),
                                                                -1)
                    logq.index_add_(0, idx[rows], _mix_defensive(lq, log_def, defensive))
                    record.append(("binary", idx[rows], x[rows], u, (i, j, k), t, ri))
                    push((i, j), tl, idx[rows], ul)
                    push((j, k), tr, idx[rows], ur)
    for (span, t), (idx, x) in latents.items():
        record.append(("terminal", idx, x, y[span[0]].expand(x.shape[0], -1), span, t))
    return logq
