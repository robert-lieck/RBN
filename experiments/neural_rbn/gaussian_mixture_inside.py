r"""
Gaussian-mixture inside pass for RBNs with (possibly nonlinear) Gaussian transitions
=====================================================================================

The inside quantity of a span, :math:`\beta_{i:k}(x) = p(Y_{i:k} \mid x)`, is represented as a mixture of
unnormalised Gaussian functions in *information form*,

.. math:: \beta(x) \approx \sum_c \exp\big(c_c + \eta_c^\top x - \tfrac12 x^\top \Lambda_c x\big),

with positive semi-definite :math:`\Lambda_c` (a terminal with fewer observed than latent dimensions is flat in some
directions). Several components represent ambiguity: distinct interpretations of the same children (one component per
transition component) and distinct sub-trees (one component per split and pair of child components).

Transitions are Gaussian (or mixtures of Gaussians) with mean :math:`f_m(x)`; nonlinear means are linearised,
:math:`f_m(x) \approx f_m(x_0) + J (x - x_0)`, at the parent's approximate posterior mode (iterated). With linear
transitions and no pruning the result is exact. To bound the cost, each cell keeps the ``n_components`` components
with the largest mass under a reference Gaussian (the prior), which is the only other approximation.
"""
import math
from typing import NamedTuple

import torch


class Message(NamedTuple):
    """Mixture of unnormalised Gaussian functions: ``c`` (N,), ``eta`` (N, D), ``Lam`` (N, D, D); backpointers."""
    c: torch.Tensor
    eta: torch.Tensor
    Lam: torch.Tensor
    split: torch.Tensor     # (N,) split point (-1 for terminals)
    left: torch.Tensor      # (N,) component index in the left child cell
    right: torch.Tensor     # (N,) component index in the right child cell


def _sym(M):
    return 0.5 * (M + M.transpose(-1, -2))


def integrate(c, eta, Lam, a, J, Sig):
    r"""
    :math:`\int \mathcal{N}(u; a + J x, \Sigma)\, \exp(c + \eta^\top u - \frac12 u^\top \Lambda u)\, du` as an
    unnormalised Gaussian function of :math:`x` in information form. Batch shapes broadcast.

    :param c: (...,), eta (..., D), Lam (..., D, D): function of :math:`u`
    :param a: (..., D), J (..., D, P): linear(ised) mean; Sig (..., D, D) covariance
    :return: ``(c', eta', Lam')`` with shapes (...,), (..., P), (..., P, P)
    """
    D = eta.shape[-1]
    eye = torch.eye(D, dtype=eta.dtype, device=eta.device)
    A = eye + Lam @ Sig                                         # (I + Lam Sig)
    B = torch.linalg.solve(A, eye.expand_as(A))                # (I + Lam Sig)^-1
    K = _sym(B @ Lam)                                           # (Lam^-1 + Sig)^-1
    h = (B @ eta[..., None])[..., 0]
    logdet = torch.linalg.slogdet(A)[1]
    Ka = (K @ a[..., None])[..., 0]
    SBeta = (Sig @ (B @ eta[..., None]))[..., 0]
    c_new = c - 0.5 * logdet - 0.5 * (a * Ka).sum(-1) + (h * a).sum(-1) + 0.5 * (eta * SBeta).sum(-1)
    Jt = J.transpose(-1, -2)
    return c_new, (Jt @ (h - Ka)[..., None])[..., 0], _sym(Jt @ K @ J)


def log_mass(msg_c, msg_eta, msg_Lam, prior_cov):
    r""":math:`\log \int \beta_c(x)\, \mathcal{N}(x; 0, P)\, dx` per component."""
    D = msg_eta.shape[-1]
    zeros = torch.zeros_like(msg_eta)
    eye = torch.eye(D, dtype=msg_eta.dtype, device=msg_eta.device)
    c, _, _ = integrate(msg_c, msg_eta, msg_Lam, zeros, eye.expand(*msg_eta.shape[:-1], D, D),
                        prior_cov.expand(*msg_eta.shape[:-1], D, D))
    return c


def mode(msg, prior_prec):
    r"""Mode of :math:`\beta_c(x) \mathcal{N}(x; 0, P)` per component (``prior_prec`` = :math:`P^{-1}`)."""
    return torch.linalg.solve(msg.Lam + prior_prec, msg.eta[..., None])[..., 0]


def _per_component(x0):
    """Linearisation points as (N, 1 or M, D): one shared point (N, D) or one per component (N, M, D)."""
    return x0[:, None] if x0.dim() == 2 else x0


def gaussian_components(module, x):
    """
    Means, Jacobians, standard deviations and log mixture weights of a conditional (mixture of) diagonal Gaussian(s).

    :param module: maps ``x`` to an ``Independent(Normal)`` or a ``MixtureSameFamily`` of them
    :param x: (N, D), or (N, M, D) to evaluate each of the ``M`` components at its own point
    :return: ``mean`` (N, M, O), ``jac`` (N, M, O, D), ``std`` (N, M, O), ``log_mix`` (N, M)
    """
    if x.dim() == 3:
        N, M, D = x.shape
        out = gaussian_components(module, x.reshape(N * M, D))
        ar = torch.arange(M, device=x.device)
        mean, jac, std, log_mix = (t.reshape(N, M, *t.shape[1:])[:, ar, ar] for t in out)
        # input-dependent weights: each taken at its own component's point, renormalised
        return mean, jac, std, torch.log_softmax(log_mix, -1)
    def parts(v):
        dist = module(v)
        if isinstance(dist, torch.distributions.MixtureSameFamily):
            base = dist.component_distribution.base_dist
            return base.loc, (base.loc, base.scale, dist.mixture_distribution.logits)
        base = dist.base_dist
        return base.loc[..., None, :], (base.loc[..., None, :], base.scale[..., None, :],
                                        torch.zeros(base.loc.shape[:-1] + (1,), dtype=v.dtype, device=v.device))

    validate = torch.distributions.Distribution._validate_args
    torch.distributions.Distribution.set_default_validate_args(False)
    try:
        jac, (mean, std, logits) = torch.func.vmap(torch.func.jacfwd(parts, has_aux=True))(x)
    finally:
        torch.distributions.Distribution.set_default_validate_args(validate)
    return mean, jac, std, torch.log_softmax(logits, -1)


def gaussian_mixture_inside(y, terminal_decoder, binary_decoder, terminal_prob, prior_cov=None, n_components=16,
                            terminal_init=None, iterations=1, return_chart=False, merge_threshold=None,
                            cell_offsets=None, unobserved=()):
    r"""
    Log-likelihood of ``y`` under an RBN with (mixture-)Gaussian transitions via a Gaussian-mixture inside pass.

    :param y: observations (n, O)
    :param terminal_decoder: maps latents (N, D) to a distribution over observations (N, O)
    :param binary_decoder: maps latents (N, D) to a distribution over concatenated children (N, 2D)
    :param terminal_prob: probability of a terminal transition (scalar or tensor)
    :param prior_cov: prior covariance of the root (D, D); default identity
    :param n_components: components kept per cell (``None``: no pruning, exact for linear transitions)
    :param terminal_init: [optional] callable mapping observations (n, O) to initial linearisation points (n, D);
     default: zero
    :param iterations: number of re-linearisations at the posterior mode (0: linearise at the initial point only)
    :param merge_threshold: [optional] merge near-duplicate components when pruning (see :func:`_prune`)
    :param cell_offsets: [optional] dict mapping spans to scalar tensors added to the log weights of all components
     of the span's cell (zero-valued offsets with gradients give span marginals, see :func:`span_marginals_autograd`)
    :param unobserved: indices of leaves whose observation is marginalised out (flat terminal message)
    """
    n = y.shape[0]
    probe = binary_decoder.A if hasattr(binary_decoder, "A") else None
    D = probe.shape[-1] if probe is not None else _infer_dim(binary_decoder)
    dt, dev = y.dtype, y.device
    eye = torch.eye(D, dtype=dt, device=dev)
    P = eye if prior_cov is None else prior_cov.to(dt)
    P_inv = torch.linalg.inv(P)
    terminal_prob = torch.as_tensor(terminal_prob, dtype=dt, device=dev)
    log_t, log_nt = torch.log(terminal_prob), torch.log1p(-terminal_prob)
    minus = torch.full((1,), -1, dtype=torch.long, device=dev)

    # terminals: N(y; g(x0) + J (x - x0), diag(s^2)) as a function of x, one component per decoder component
    x0 = torch.zeros(n, D, dtype=dt, device=dev) if terminal_init is None else terminal_init(y).to(dt)
    chart = {}
    for it in range(iterations + 1):
        mean, jac, std, log_mix = gaussian_components(terminal_decoder, x0)          # (n, M, O), (n, M, O, D)
        a = mean - (jac @ _per_component(x0)[..., None])[..., 0]
        prec = std ** -2                                                              # (n, M, O)
        r = y[:, None, :] - a
        Lam = _sym(jac.transpose(-1, -2) @ (prec[..., None] * jac))
        eta = (jac.transpose(-1, -2) @ (prec * r)[..., None])[..., 0]
        c = (log_mix + log_t - 0.5 * (prec * r ** 2).sum(-1) - 0.5 * math.log(2 * math.pi) * r.shape[-1]
             + torch.log(std).neg().sum(-1))
        if it < iterations:
            # re-linearise each component at its own mode
            x0 = torch.linalg.solve(Lam + P_inv, eta[..., None])[..., 0]
    unobserved = sorted({int(i) % n for i in unobserved})
    if unobserved:
        # the observation integrates out: one flat component (c = log p_term, eta = 0, Lam = 0) per leaf
        u = torch.zeros(n, dtype=torch.bool, device=dev)
        u[list(unobserved)] = True
        c = torch.where(u[:, None], torch.cat([log_t.expand(n, 1), torch.full_like(c[:, 1:], -math.inf)], 1), c)
        eta = torch.where(u[:, None, None], torch.zeros_like(eta), eta)
        Lam = torch.where(u[:, None, None, None], torch.zeros_like(Lam), Lam)
    for i in range(n):
        M = c.shape[1]
        ci = c[i] if cell_offsets is None else c[i] + cell_offsets[(i, i + 1)]
        chart[(i, i + 1)] = _prune(Message(ci, eta[i], Lam[i], minus.expand(M), torch.arange(M, device=dev),
                                           minus.expand(M)), n_components, P, merge_threshold)

    for length in range(2, n + 1):
        for i in range(n - length + 1):
            k = i + length
            parts = []
            for j in range(i + 1, k):
                L, R = chart[(i, j)], chart[(j, k)]
                li, ri = torch.meshgrid(torch.arange(L.c.shape[0], device=dev), torch.arange(R.c.shape[0], device=dev),
                                        indexing="ij")
                li, ri = li.reshape(-1), ri.reshape(-1)
                # linearisation points: per component, the mode of the parent (iterated), starting from the prior mean
                x0 = torch.zeros(li.shape[0], D, dtype=dt, device=dev)
                for it in range(iterations + 1):
                    mean, jac, std, log_mix = gaussian_components(binary_decoder, x0)    # (N, M, 2D), (N, M, 2D, D)
                    a = mean - (jac @ _per_component(x0)[..., None])[..., 0]
                    Sl = torch.diag_embed(std[..., :D] ** 2)
                    Sr = torch.diag_embed(std[..., D:] ** 2)
                    cl, el, Ll = integrate(L.c[li, None], L.eta[li, None], L.Lam[li, None], a[..., :D], jac[..., :D, :], Sl)
                    cr, er, Lr = integrate(R.c[ri, None], R.eta[ri, None], R.Lam[ri, None], a[..., D:], jac[..., D:, :], Sr)
                    pc, pe, pL = cl + cr + log_mix + log_nt, el + er, Ll + Lr                   # (N, M, ...)
                    if it < iterations:
                        x0 = torch.linalg.solve(pL + P_inv, pe[..., None])[..., 0]
                Mb = pc.shape[1]
                parts.append(Message(pc.reshape(-1), pe.reshape(-1, D), pL.reshape(-1, D, D),
                                     torch.full((li.shape[0] * Mb,), j, dtype=torch.long, device=dev),
                                     li.repeat_interleave(Mb), ri.repeat_interleave(Mb)))
            msg = Message(*(torch.cat(t) for t in zip(*parts)))
            if cell_offsets is not None:
                msg = msg._replace(c=msg.c + cell_offsets[(i, k)])
            chart[(i, k)] = _prune(msg, n_components, P, merge_threshold)
    root = chart[(0, n)]
    ll = torch.logsumexp(log_mass(root.c, root.eta, root.Lam, P), 0)
    if return_chart:
        return ll, chart
    return ll


def _prune(msg, n_components, P, merge_threshold=None):
    """
    Keep the ``n_components`` components with the largest mass under the prior. With ``merge_threshold``, components
    whose posterior (under the prior) is close to a kept one (squared Mahalanobis distance of the means below the
    threshold) are merged into it instead (their mass is added), so that the kept components represent distinct
    interpretations and no mass is lost on near-duplicates (e.g. the same reading reached via different splits).
    """
    if n_components is None or msg.c.shape[0] <= n_components:
        return msg
    mass = log_mass(msg.c, msg.eta, msg.Lam, P)
    if merge_threshold is None:
        keep = torch.topk(mass, n_components).indices
        return Message(*(t[keep] for t in msg))
    prec = msg.Lam + torch.linalg.inv(P)                                   # posterior precisions
    mu = torch.linalg.solve(prec, msg.eta[..., None])[..., 0]
    order = torch.argsort(mass, descending=True)
    kept, extra = [], []
    for i in order.tolist():
        if kept:
            k = torch.tensor(kept, device=mu.device)
            diff = mu[k] - mu[i]
            avg = 0.5 * (prec[k] + prec[i])
            dist = (diff[:, None, :] @ avg @ diff[:, :, None])[:, 0, 0]
            j = int(torch.argmin(dist))
            if dist[j] < merge_threshold:
                extra[j].append(mass[i])
                continue
        if len(kept) < n_components:
            kept.append(i)
            extra.append([])
        else:
            # distinct but no room: dropped
            pass
    keep = torch.tensor(kept, device=mu.device)
    out = Message(*(t[keep] for t in msg))
    add = torch.stack([torch.logsumexp(torch.stack([mass[kept[j]]] + e), 0) - mass[kept[j]]
                       if e and torch.isfinite(mass[kept[j]]) else torch.zeros((), dtype=mass.dtype, device=mass.device)
                       for j, e in enumerate(extra)])
    return out._replace(c=out.c + add)


def _infer_dim(binary_decoder):
    if hasattr(binary_decoder, "latent_dim"):
        return binary_decoder.latent_dim
    for m in binary_decoder.modules():
        if isinstance(m, torch.nn.Linear):
            return m.in_features
    raise ValueError("cannot infer the latent dimension of the binary decoder")


def span_marginals(chart, n, P=None):
    r"""
    Posterior probability of each span being a node, from the root components' masses and the backpointers
    (each kept component stands for one sub-tree; probabilities are approximations under pruning). With
    ``merge_threshold``, the sub-trees of merged components are not counted: use :func:`span_marginals_autograd`.
    """
    root = chart[(0, n)]
    D = root.eta.shape[-1]
    P = torch.eye(D, dtype=root.eta.dtype, device=root.eta.device) if P is None else P
    w = torch.softmax(log_mass(root.c, root.eta, root.Lam, P), 0)
    marg = {}

    def walk(span, idx, p):
        marg[span] = marg.get(span, 0.) + p
        msg = chart[span]
        j = int(msg.split[idx])
        if j < 0:
            return
        walk((span[0], j), int(msg.left[idx]), p)
        walk((j, span[1]), int(msg.right[idx]), p)

    for idx in range(root.c.shape[0]):
        walk((0, n), idx, float(w[idx]))
    return marg


def span_marginals_autograd(y, terminal_decoder, binary_decoder, terminal_prob, **kwargs):
    r"""
    Posterior probability of each span being a node as the gradient of the log-likelihood w.r.t. a log-offset of
    the span's cell (as in :meth:`rbnet.base.RBN.marginals`). Unlike :func:`span_marginals`, this also accounts for
    the sub-trees of components that were merged into others when pruning.
    """
    if kwargs.pop("return_chart", False):
        raise ValueError("span_marginals_autograd does not support return_chart")
    n = y.shape[0]
    offsets = {(i, k): torch.zeros((), dtype=y.dtype, device=y.device, requires_grad=True)
               for i in range(n) for k in range(i + 1, n + 1)}
    with torch.enable_grad():
        ll = gaussian_mixture_inside(y, terminal_decoder, binary_decoder, terminal_prob, cell_offsets=offsets,
                                     **kwargs)
        grads = torch.autograd.grad(ll, list(offsets.values()), allow_unused=True)
    return {span: (0. if g is None else float(g)) for span, g in zip(offsets, grads)}


class ChartCell(NamedTuple):
    """Components of one chart cell (as :class:`Message`, without backpointers)."""
    c: torch.Tensor
    eta: torch.Tensor
    Lam: torch.Tensor


def batched_gaussian_mixture_inside(Y, terminal_decoder, binary_decoder, terminal_prob, prior_cov=None,
                                    n_components=4, iterations=1, checkpoint=False, return_charts=False):
    r"""
    Vectorised version of :func:`gaussian_mixture_inside` for a batch of sequences of equal length ``Y`` (B, n, O):
    all cells of a span length are processed at once, with exactly ``n_components`` components per cell (padded with
    zero-weight components) and plain pruning by prior mass (no merging, no backpointers). With ``checkpoint``,
    intermediate results of each span length are recomputed in the backward pass (gradient checkpointing; the pass
    is deterministic), which reduces memory substantially. ``terminal_prob`` must be a scalar (shared by the batch),
    and terminal messages always start from the default (zero) linearisation point.

    :param return_charts: also return one chart per sequence (dict span -> :class:`ChartCell`, padded components
     have weight -inf), e.g. as proposals for :func:`guided_importance_sampling`
    :return: log-likelihoods (B,) [, charts]
    """
    B, n, O = Y.shape
    dt, dev = Y.dtype, Y.device
    D = _infer_dim(binary_decoder) if not hasattr(binary_decoder, "A") else binary_decoder.A.shape[-1]
    K = n_components
    eye = torch.eye(D, dtype=dt, device=dev)
    P = eye if prior_cov is None else prior_cov.to(dt)
    P_inv = torch.linalg.inv(P)
    terminal_prob = torch.as_tensor(terminal_prob, dtype=dt, device=dev)
    log_t, log_nt = torch.log(terminal_prob), torch.log1p(-terminal_prob)

    def topk_pad(c, eta, Lam):
        # c (..., N), eta (..., N, D), Lam (..., N, D, D) -> exactly K components (padding with -inf weights)
        N = c.shape[-1]
        if N < K:
            pad = K - N
            c = torch.cat([c, torch.full(c.shape[:-1] + (pad,), -math.inf, dtype=dt, device=dev)], -1)
            eta = torch.cat([eta, torch.zeros(eta.shape[:-2] + (pad, D), dtype=dt, device=dev)], -2)
            Lam = torch.cat([Lam, torch.zeros(Lam.shape[:-3] + (pad, D, D), dtype=dt, device=dev)], -3)
            return c, eta, Lam
        idx = torch.topk(log_mass(c, eta, Lam, P), K, dim=-1).indices
        return (c.gather(-1, idx), eta.gather(-2, idx[..., None].expand(*idx.shape, D)),
                Lam.gather(-3, idx[..., None, None].expand(*idx.shape, D, D)))

    # terminals
    flatY = Y.reshape(B * n, O)
    x0 = torch.zeros(B * n, D, dtype=dt, device=dev)
    for it in range(iterations + 1):
        mean, jac, std, log_mix = gaussian_components(terminal_decoder, x0)
        a = mean - (jac @ _per_component(x0)[..., None])[..., 0]
        prec = std ** -2
        r = flatY[:, None, :] - a
        Lam = _sym(jac.transpose(-1, -2) @ (prec[..., None] * jac))
        eta = (jac.transpose(-1, -2) @ (prec * r)[..., None])[..., 0]
        c = (log_mix + log_t - 0.5 * (prec * r ** 2).sum(-1) - 0.5 * math.log(2 * math.pi) * O
             - torch.log(std).sum(-1))
        if it < iterations:
            x0 = torch.linalg.solve(Lam + P_inv, eta[..., None])[..., 0]
    M = c.shape[-1]
    charts = [topk_pad(c.reshape(B, n, M), eta.reshape(B, n, M, D), Lam.reshape(B, n, M, D, D))]
    # charts[l - 1]: (c (B, C, K), eta (B, C, K, D), Lam (B, C, K, D, D)) for span length l
    def level(length, *flat_charts):
        charts_ = [flat_charts[3 * i:3 * i + 3] for i in range(len(flat_charts) // 3)]
        C, S = n - length + 1, length - 1
        cl, el, Ll, cr, er, Lr = [], [], [], [], [], []
        for s in range(1, length):
            left, right = charts_[s - 1], charts_[length - s - 1]
            cl.append(left[0][:, :C]), el.append(left[1][:, :C]), Ll.append(left[2][:, :C])
            cr.append(right[0][:, s:s + C]), er.append(right[1][:, s:s + C]), Lr.append(right[2][:, s:s + C])
        # (B, C, S, K, ...) -> pairs (B, C, S, K, K, ...)
        cl, el, Ll, cr, er, Lr = (torch.stack(t, 2) for t in (cl, el, Ll, cr, er, Lr))
        pc_l, pe_l, pL_l = cl[..., :, None], el[..., :, None, :], Ll[..., :, None, :, :]
        pc_r, pe_r, pL_r = cr[..., None, :], er[..., None, :, :], Lr[..., None, :, :, :]
        shape = (B, C, S, K, K)
        N = B * C * S * K * K
        c_l, e_l, L_l = (t.expand(*shape, *t.shape[5:]).reshape(N, *t.shape[5:]) for t in (pc_l, pe_l, pL_l))
        c_r, e_r, L_r = (t.expand(*shape, *t.shape[5:]).reshape(N, *t.shape[5:]) for t in (pc_r, pe_r, pL_r))
        x0 = torch.zeros(N, D, dtype=dt, device=dev)
        for it in range(iterations + 1):
            mean, jac, std, log_mix = gaussian_components(binary_decoder, x0)              # (N, Mb, 2D, ...)
            a = mean - (jac @ _per_component(x0)[..., None])[..., 0]
            Sl, Sr = torch.diag_embed(std[..., :D] ** 2), torch.diag_embed(std[..., D:] ** 2)
            c1, e1, L1 = integrate(c_l[:, None], e_l[:, None], L_l[:, None], a[..., :D], jac[..., :D, :], Sl)
            c2, e2, L2 = integrate(c_r[:, None], e_r[:, None], L_r[:, None], a[..., D:], jac[..., D:, :], Sr)
            pc, pe, pL = c1 + c2 + log_mix + log_nt, e1 + e2, L1 + L2
            if it < iterations:
                x0 = torch.linalg.solve(pL + P_inv, pe[..., None])[..., 0]
        Mb = pc.shape[1]
        pc = pc.reshape(B, C, S * K * K * Mb)
        pe = pe.reshape(B, C, S * K * K * Mb, D)
        pL = pL.reshape(B, C, S * K * K * Mb, D, D)
        return topk_pad(pc, pe, pL)

    for length in range(2, n + 1):
        flat = [t for ch in charts for t in ch]
        if checkpoint and torch.is_grad_enabled():
            charts.append(tuple(torch.utils.checkpoint.checkpoint(level, length, *flat, use_reentrant=False)))
        else:
            charts.append(level(length, *flat))
    c, eta, Lam = charts[-1]
    ll = torch.logsumexp(log_mass(c[:, 0], eta[:, 0], Lam[:, 0], P), -1)
    if return_charts:
        out = [{(i, i + length): ChartCell(*(t[b, i] for t in charts[length - 1]))
                for length in range(1, n + 1) for i in range(n - length + 1)} for b in range(B)]
        return ll, out
    return ll


def _gauss_logpdf(u, mean, var):
    """Log density of diagonal Gaussians (summed over the last axis)."""
    return -0.5 * (((u - mean) ** 2) / var + torch.log(2 * math.pi * var)).sum(-1)


def _mix_defensive(log_q, log_d, eps):
    """log((1 - eps) q + eps d)"""
    if eps <= 0:
        return log_q.clone()
    if eps >= 1:
        return log_d.clone()
    return torch.logaddexp(log_q + math.log1p(-eps), log_d + math.log(eps))


def guided_importance_sampling(y, terminal_decoder, binary_decoder, terminal_prob, n_samples=1000, prior_cov=None,
                               chart=None, generator=None, defensive=0.1, grad=False, return_span_marginals=False,
                               **kwargs):
    r"""
    Unbiased importance-sampling estimate of the likelihood of ``y`` (to check the mixture pass, which is not a
    bound), with a top-down proposal built from the mixture chart. The root latent is drawn from the chart's root
    mixture (times the prior). At a node with latent :math:`x` over span :math:`(i, k)`, the split :math:`j` and the
    children :math:`u = (u_l, u_r)` are drawn from

    .. math:: q(j, u \mid x) \propto \sum_{c_l, c_r, m} w_m(x)\, \mathcal{N}(u; f_m(x), \Sigma_m(x))\,
              \beta_{c_l}(u_l)\, \beta_{c_r}(u_r),

    summing over the components :math:`c_l, c_r` of the child cells :math:`(i, j), (j, k)` and the decoder mixture
    components :math:`m`. Given :math:`x` the transition is Gaussian in :math:`u`, so this is an exactly normalised
    Gaussian mixture: the mixture messages only shape the proposal, and the weights
    :math:`p(y, T, X) / q(T, X)` use the exact (nonlinear) model. Leaves of length-1 spans are terminals.

    The pruned chart can miss a reading entirely, which the weights cannot reveal (the ESS stays high). So with
    probability ``defensive`` the root is drawn from the prior, and at each node the split is drawn uniformly and the
    children from the transition :math:`p(u \mid x)`; the proposal density is the corresponding mixture. As
    ``E[log estimate] <= log p(y)``, an estimate well above a mixture value shows that value is pessimistic, while
    one below it is only conclusive once it is stable in ``n_samples``.

    :param chart: [optional] chart from :func:`gaussian_mixture_inside` (``return_chart=True``, no merging) or
     :func:`batched_gaussian_mixture_inside` (``return_charts=True``);
     computed with ``kwargs`` if not given
    :param grad: if true, ``log_w`` (and ``log_z``) carry gradients with respect to the model parameters through
     :math:`\log p(y, T, X)` only (samples and proposal are held fixed), so that :math:`-\log \hat Z` is a training
     loss whose gradient :math:`-\sum_i \tilde w_i \nabla \log p(y, T_i, X_i)` is a self-normalised estimate of
     :math:`-\nabla \log p(y)`
    :param return_span_marginals: also return self-normalised estimates of the span marginals (dict span -> prob)
    :return: ``(log_z, log_w)``: log of the mean weight and the per-sample log weights (n_samples,)
     [, span marginals]
    """
    record = []
    with torch.no_grad():
        logp, logq, log_t, log_nt, logp_root = _guided_is_sample(
            y, terminal_decoder, binary_decoder, terminal_prob, n_samples, prior_cov, chart, generator, defensive,
            record, kwargs)
    if grad:
        # recompute log p(y, T, X) with gradients at the fixed samples
        logp = logp_root.clone()
        for kind, idx, x, v, _ in record:
            if kind == "binary":
                logp = logp.index_add(0, idx, log_nt + binary_decoder(x).log_prob(v))
            else:
                logp = logp.index_add(0, idx, log_t + terminal_decoder(x).log_prob(v))
    log_w = logp - logq
    log_z = torch.logsumexp(log_w, 0) - math.log(n_samples)
    if return_span_marginals:
        # self-normalised estimate of each span's posterior probability of being a node
        w = torch.softmax(log_w.detach(), 0)
        marg = {(i, i + 1): 1. for i in range(y.shape[0])}
        for kind, idx, _, _, span in record:
            if kind == "binary":
                i, _, k = span
                marg[(i, k)] = marg.get((i, k), 0.) + float(w[idx].sum())
        return log_z, log_w, marg
    return log_z, log_w


def _guided_is_sample(y, terminal_decoder, binary_decoder, terminal_prob, n_samples, prior_cov, chart, generator,
                      defensive, record, kwargs):
    """Sampling part of :func:`guided_importance_sampling` (records the sampled nodes in ``record``)."""
    n = y.shape[0]
    dt, dev = y.dtype, y.device
    if chart is None:
        _, chart = gaussian_mixture_inside(y, terminal_decoder, binary_decoder, terminal_prob, prior_cov=prior_cov,
                                           return_chart=True, **kwargs)
    D = chart[(0, 1)].eta.shape[-1]
    P = torch.eye(D, dtype=dt, device=dev) if prior_cov is None else prior_cov.to(dt).to(dev)
    P_inv = torch.linalg.inv(P)
    terminal_prob = torch.as_tensor(terminal_prob, dtype=dt, device=dev)
    log_t, log_nt = torch.log(terminal_prob), torch.log1p(-terminal_prob)
    S = n_samples

    def sample_mvn(mean, prec):
        # mean (N, D), prec (N, D, D): samples and log densities
        Lc = torch.linalg.cholesky(prec)
        z = torch.randn(mean.shape, dtype=dt, device=dev, generator=generator)
        u = mean + torch.linalg.solve_triangular(Lc.transpose(-1, -2), z[..., None], upper=True)[..., 0]
        logq = (-0.5 * (z ** 2).sum(-1) - 0.5 * D * math.log(2 * math.pi)
                + torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1))
        return u, logq

    def mvn_logpdf(u, mean, prec):
        # u (N, D); mean (N, C, D); prec (N, C, D, D)
        Lc = torch.linalg.cholesky(prec)
        d = (u[:, None] - mean)[..., None]
        z = (Lc.transpose(-1, -2) @ d)[..., 0]
        return (-0.5 * (z ** 2).sum(-1) - 0.5 * D * math.log(2 * math.pi)
                + torch.log(torch.diagonal(Lc, dim1=-2, dim2=-1)).sum(-1))

    # root
    root = chart[(0, n)]
    log_m = log_mass(root.c, root.eta, root.Lam, P)
    prec_r = root.Lam + P_inv
    mean_r = torch.linalg.solve(prec_r, root.eta[..., None])[..., 0]
    comp = torch.multinomial(torch.softmax(log_m, 0), S, replacement=True, generator=generator)
    x, _ = sample_mvn(mean_r[comp], prec_r[comp])
    x_prior, _ = sample_mvn(torch.zeros(S, D, dtype=dt, device=dev), P_inv.expand(S, D, D))
    x = torch.where((torch.rand(S, dtype=dt, device=dev, generator=generator) < defensive)[:, None], x_prior, x)
    logp = -0.5 * (x * (P_inv @ x[..., None])[..., 0]).sum(-1) - 0.5 * torch.logdet(2 * math.pi * P)
    logq = torch.logsumexp(torch.log_softmax(log_m, 0) + mvn_logpdf(x, mean_r.expand(S, -1, -1),
                                                                   prec_r.expand(S, -1, -1, -1)), 1)
    logq = _mix_defensive(logq, logp, defensive)
    logp_root = logp.clone()
    latents = {(0, n): (torch.arange(S, device=dev), x)}   # span -> (sample indices, latents)
    for length in range(n, 1, -1):
        for i in range(n - length + 1):
            k = i + length
            if (i, k) not in latents:
                continue
            idx, x = latents.pop((i, k))
            N = idx.shape[0]
            dist = binary_decoder(x)
            if isinstance(dist, torch.distributions.MixtureSameFamily):
                base = dist.component_distribution.base_dist
                f, var, lw = base.loc, base.scale ** 2, torch.log_softmax(dist.mixture_distribution.logits, -1)
            else:
                f, var = dist.base_dist.loc[:, None], dist.base_dist.scale[:, None] ** 2
                lw = torch.zeros(N, 1, dtype=dt, device=dev)
            Mb = f.shape[1]
            terms = []   # per split: (log weight (N, Kl, Kr, Mb), left/right posterior means and precisions)
            for j in range(i + 1, k):
                sides = []
                for cell, sl in ((chart[(i, j)], slice(0, D)), (chart[(j, k)], slice(D, 2 * D))):
                    fm, vm = f[..., sl][:, None], var[..., sl][:, None]                       # (N, 1, Mb, D)
                    Lam, eta = cell.Lam[None, :, None], cell.eta[None, :, None]               # (1, C, 1, D(,D))
                    prec = Lam + torch.diag_embed(1 / vm)
                    h = eta + fm / vm
                    mean = torch.linalg.solve(prec, h[..., None])[..., 0]
                    # log int N(u; fm, vm) exp(c + eta u - u Lam u / 2) du
                    logz = (cell.c[None, :, None] - 0.5 * (fm ** 2 / vm).sum(-1) - 0.5 * torch.log(vm).sum(-1)
                            + 0.5 * (h * mean).sum(-1) - 0.5 * torch.linalg.slogdet(prec)[1])
                    sides.append((logz, mean, prec))
                (zl, ml, pl), (zr, mr, pr) = sides
                lwj = lw[:, None, None] + zl[:, :, None] + zr[:, None, :]                     # (N, Kl, Kr, Mb)
                terms.append((lwj, ml, pl, mr, pr))
            # choose split and components; defensive samples: uniform split, children from the transition
            flat = torch.cat([t[0].reshape(N, -1) for t in terms], 1)
            logpi = torch.log_softmax(flat, 1)
            choice = torch.multinomial(logpi.exp(), 1, generator=generator)[:, 0]
            sizes = [t[0][0].numel() for t in terms]
            offsets = torch.tensor([0] + sizes, device=dev).cumsum(0)
            split_idx = torch.searchsorted(offsets[1:], choice, right=True)
            n_splits = k - i - 1
            defend = torch.rand(N, dtype=dt, device=dev, generator=generator) < defensive
            split_idx = torch.where(defend, torch.randint(n_splits, (N,), device=dev, generator=generator), split_idx)
            m_def = torch.multinomial(lw.exp(), 1, generator=generator)[:, 0]
            ar = torch.arange(N, device=dev)
            u_def = f[ar, m_def] + var[ar, m_def].sqrt() * torch.randn(N, 2 * D, dtype=dt, device=dev,
                                                                         generator=generator)
            for s, (lwj, ml, pl, mr, pr) in enumerate(terms):
                sel = split_idx == s
                if not sel.any():
                    continue
                j = i + 1 + s
                Kl, Kr = lwj.shape[1], lwj.shape[2]
                rows = torch.nonzero(sel)[:, 0]
                loc = (choice[rows] - offsets[s]).clamp(0, sizes[s] - 1)   # meaningless for defensive rows
                cl, rest = loc // (Kr * Mb), loc % (Kr * Mb)
                cr, m = rest // Mb, rest % Mb
                ul, _ = sample_mvn(ml[rows, cl, m], pl[rows, cl, m])
                ur, _ = sample_mvn(mr[rows, cr, m], pr[rows, cr, m])
                d = defend[rows, None]
                ul = torch.where(d, u_def[rows, :D], ul)
                ur = torch.where(d, u_def[rows, D:], ur)
                u = torch.cat([ul, ur], -1)
                log_trans = binary_decoder(x[rows]).log_prob(u)
                # proposal density: mixture over all components of this split, plus the defensive part
                lpi = logpi[rows, offsets[s]:offsets[s + 1]].reshape(-1, Kl, Kr, Mb)
                dl = mvn_logpdf(ul, ml[rows].reshape(rows.shape[0], Kl * Mb, D),
                                pl[rows].reshape(rows.shape[0], Kl * Mb, D, D)).reshape(-1, Kl, 1, Mb)
                dr = mvn_logpdf(ur, mr[rows].reshape(rows.shape[0], Kr * Mb, D),
                                pr[rows].reshape(rows.shape[0], Kr * Mb, D, D)).reshape(-1, 1, Kr, Mb)
                lq = torch.logsumexp((lpi + dl + dr).reshape(rows.shape[0], -1), 1)
                # defensive density: the mixture actually sampled from (equals log_trans for ordinary decoders;
                # differs for decoders whose log_prob is not their sampling density, e.g. tempered ones)
                log_def = torch.logsumexp(lw[rows] + _gauss_logpdf(u[:, None], f[rows], var[rows]), -1)
                lq = _mix_defensive(lq, log_def - math.log(n_splits), defensive)
                logq.index_add_(0, idx[rows], lq)
                logp.index_add_(0, idx[rows], log_nt + log_trans)       # exact transition density
                record.append(("binary", idx[rows], x[rows], u, (i, j, k)))
                for span, v in (((i, j), ul), ((j, k), ur)):
                    if span in latents:
                        latents[span] = (torch.cat([latents[span][0], idx[rows]]), torch.cat([latents[span][1], v]))
                    else:
                        latents[span] = (idx[rows], v)
    for i in range(n):
        idx, x = latents.pop((i, i + 1))
        lp = terminal_decoder(x).log_prob(y[i].expand(x.shape[0], -1))
        logp.index_add_(0, idx, log_t + lp)
        record.append(("terminal", idx, x, y[i].expand(x.shape[0], -1), (i, i + 1)))
    return logp, logq, log_t, log_nt, logp_root
