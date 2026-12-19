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


def gaussian_components(module, x):
    """
    Means, Jacobians, standard deviations and log mixture weights of a conditional (mixture of) diagonal Gaussian(s).

    :param module: maps ``x`` to an ``Independent(Normal)`` or a ``MixtureSameFamily`` of them
    :param x: (N, D)
    :return: ``mean`` (N, M, O), ``jac`` (N, M, O, D), ``std`` (N, M, O), ``log_mix`` (N, M)
    """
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
        a = mean - (jac @ x0[:, None, :, None])[..., 0]
        prec = std ** -2                                                              # (n, M, O)
        r = y[:, None, :] - a
        Lam = _sym(jac.transpose(-1, -2) @ (prec[..., None] * jac))
        eta = (jac.transpose(-1, -2) @ (prec * r)[..., None])[..., 0]
        c = (log_mix + log_t - 0.5 * (prec * r ** 2).sum(-1) - 0.5 * math.log(2 * math.pi) * r.shape[-1]
             + torch.log(std).neg().sum(-1))
        if it < iterations:
            # re-linearise at the mode of the most likely component
            best = log_mass(c, eta, Lam, P).argmax(-1)
            idx = torch.arange(n, device=dev)
            x0 = torch.linalg.solve(Lam[idx, best] + P_inv, eta[idx, best][..., None])[..., 0]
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
                # linearisation point: mode of the parent (iterated), starting from the prior mean
                x0 = torch.zeros(li.shape[0], D, dtype=dt, device=dev)
                for it in range(iterations + 1):
                    mean, jac, std, log_mix = gaussian_components(binary_decoder, x0)    # (N, M, 2D), (N, M, 2D, D)
                    a = mean - (jac @ x0[:, None, :, None])[..., 0]
                    Sl = torch.diag_embed(std[..., :D] ** 2)
                    Sr = torch.diag_embed(std[..., D:] ** 2)
                    cl, el, Ll = integrate(L.c[li, None], L.eta[li, None], L.Lam[li, None], a[..., :D], jac[..., :D, :], Sl)
                    cr, er, Lr = integrate(R.c[ri, None], R.eta[ri, None], R.Lam[ri, None], a[..., D:], jac[..., D:, :], Sr)
                    pc, pe, pL = cl + cr + log_mix + log_nt, el + er, Ll + Lr                   # (N, M, ...)
                    if it < iterations:
                        best = log_mass(pc, pe, pL, P).argmax(-1)
                        idx = torch.arange(li.shape[0], device=dev)
                        x0 = torch.linalg.solve(pL[idx, best] + P_inv, pe[idx, best][..., None])[..., 0]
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


def batched_gaussian_mixture_inside(Y, terminal_decoder, binary_decoder, terminal_prob, prior_cov=None,
                                    n_components=4, iterations=1, checkpoint=False):
    r"""
    Vectorised version of :func:`gaussian_mixture_inside` for a batch of sequences of equal length ``Y`` (B, n, O):
    all cells of a span length are processed at once, with exactly ``n_components`` components per cell (padded with
    zero-weight components) and plain pruning by prior mass (no merging, no backpointers). With ``checkpoint``,
    intermediate results of each span length are recomputed in the backward pass (gradient checkpointing; the pass
    is deterministic), which reduces memory substantially. ``terminal_prob`` must be a scalar (shared by the batch),
    and terminal messages always start from the default (zero) linearisation point.

    :return: log-likelihoods (B,)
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
        a = mean - (jac @ x0[:, None, :, None])[..., 0]
        prec = std ** -2
        r = flatY[:, None, :] - a
        Lam = _sym(jac.transpose(-1, -2) @ (prec[..., None] * jac))
        eta = (jac.transpose(-1, -2) @ (prec * r)[..., None])[..., 0]
        c = (log_mix + log_t - 0.5 * (prec * r ** 2).sum(-1) - 0.5 * math.log(2 * math.pi) * O
             - torch.log(std).sum(-1))
        if it < iterations:
            best = log_mass(c, eta, Lam, P).argmax(-1)
            idx = torch.arange(B * n, device=dev)
            x0 = torch.linalg.solve(Lam[idx, best] + P_inv, eta[idx, best][..., None])[..., 0]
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
            a = mean - (jac @ x0[:, None, :, None])[..., 0]
            Sl, Sr = torch.diag_embed(std[..., :D] ** 2), torch.diag_embed(std[..., D:] ** 2)
            c1, e1, L1 = integrate(c_l[:, None], e_l[:, None], L_l[:, None], a[..., :D], jac[..., :D, :], Sl)
            c2, e2, L2 = integrate(c_r[:, None], e_r[:, None], L_r[:, None], a[..., D:], jac[..., D:, :], Sr)
            pc, pe, pL = c1 + c2 + log_mix + log_nt, e1 + e2, L1 + L2
            if it < iterations:
                best = log_mass(pc, pe, pL, P).argmax(-1)
                idx = torch.arange(N, device=dev)
                x0 = torch.linalg.solve(pL[idx, best] + P_inv, pe[idx, best][..., None])[..., 0]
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
    return torch.logsumexp(log_mass(c[:, 0], eta[:, 0], Lam[:, 0], P), -1)
