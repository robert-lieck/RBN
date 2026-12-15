"""
Batched inside pass for the (single-terminal) Gaussian RBN of :func:`model.make_rbn`.

The generic implementation in :mod:`rbnet` loops over chart cells in Python, which costs ~0.3 s per sentence of
length 10, too slow for training on thousands of sentences. This module computes *exactly the same* quantities (the
same moment-matching approximation, taking all parameters from the rbnet model), but vectorised over a batch of
sentences of equal length and over all cells of a span level. It also stores, for each cell, the best (split,
component) choice, which gives the same tree as :meth:`rbnet.gaussian.GaussianRBN.max_tree` (that method chooses
independently at each cell the component whose scaled Gaussian has the highest value at its mode).

:func:`check_against_rbnet` verifies both against the reference implementation.
"""
import math

import torch

from model import binary_transition

LOG2PI = math.log(2 * math.pi)


def _mvn_logpdf(x, mean, cov):
    """log N(x; mean, cov) with batch broadcasting; returns also the Cholesky factor of cov."""
    L = torch.linalg.cholesky(cov)
    diff = (x - mean).unsqueeze(-1)
    sol = torch.linalg.solve_triangular(L, diff, upper=False).squeeze(-1)
    logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    return -0.5 * (sol.pow(2).sum(-1) + logdet + x.shape[-1] * LOG2PI)


def batched_inside(rbn, X, return_trees=False, span_mask=None):
    """
    :param rbn: model from :func:`model.make_rbn`
    :param X: tensor (B, n, D) with B sentences of the same length n
    :param return_trees: also return the max trees (list of span sets)
    :param span_mask: [optional] bool tensor (B, n + 1, n + 1); only spans ``[start, end]`` that are True are allowed.
     With the spans of a single binary tree, this gives the joint log-likelihood ``log p(Y, tree)``. For M=1 it is
     exact (only one component survives at each cell, so there is no moment matching); for M>1 the M mixture
     components of each cell are still moment-matched, so it is approximate.
    :return: marginal log-likelihoods (B,) [and trees]
    """
    B, n, D = X.shape
    cell = rbn._cell
    log_w_term, log_w_nonterm = cell.structural_distribution.log_p
    term = cell._transitions[0]
    trans = binary_transition(rbn)
    Linv, Rinv = trans.left_inv_maps, trans.right_inv_maps  # (M, D, D)
    log_det = trans.log_det  # (M,)
    mix_log_w = trans.mixture_weights.log_p  # (M,)
    SL, SR, ST = trans.left_cov(), trans.right_cov(), term.cov()
    M = Linv.shape[0]

    # level w (span length) -> (coef (B, S), mean (B, S, D), cov (B, S, D, D)) with S = n - w + 1 starts
    levels = {1: (log_w_term.expand(B, n), X, ST.expand(B, n, D, D))}
    best = {}  # level -> (B, S) flat index over (K, M)
    for w in range(2, n + 1):
        S = n - w + 1
        lc, lm, lC, rc, rm, rC = [], [], [], [], [], []
        for k in range(1, w):
            c, m, C = levels[k]
            lc.append(c[:, :S]), lm.append(m[:, :S]), lC.append(C[:, :S])
            c, m, C = levels[w - k]
            rc.append(c[:, k:k + S]), rm.append(m[:, k:k + S]), rC.append(C[:, k:k + S])
        # (B, S, K, 1, ...)
        lc, rc = torch.stack(lc, 2)[..., None], torch.stack(rc, 2)[..., None]
        lm, rm = torch.stack(lm, 2)[:, :, :, None], torch.stack(rm, 2)[:, :, :, None]
        lC, rC = torch.stack(lC, 2)[:, :, :, None], torch.stack(rC, 2)[:, :, :, None]
        # messages to the parent (B, S, K, M, ...)
        a = torch.einsum('mij,bskmj->bskmi', Linv, lm)
        P = Linv @ (lC + SL) @ Linv.transpose(-1, -2)
        b = torch.einsum('mij,bskmj->bskmi', Rinv, rm)
        Q = Rinv @ (rC + SR) @ Rinv.transpose(-1, -2)
        # product of the two Gaussians in x
        PQ = P + Q
        log_norm = _mvn_logpdf(a, b, PQ)
        PQ_inv_P = torch.linalg.solve(PQ, P)  # (P+Q)^-1 P
        PQ_inv_Q = torch.linalg.solve(PQ, Q)
        Cp = Q @ PQ_inv_P  # = P (P+Q)^-1 Q (symmetric)
        Cp = 0.5 * (Cp + Cp.transpose(-1, -2))
        mp = torch.einsum('...ij,...j->...i', PQ_inv_Q.transpose(-1, -2), a) + \
            torch.einsum('...ij,...j->...i', PQ_inv_P.transpose(-1, -2), b)
        log_coef = lc + rc + log_norm + mix_log_w - log_det + log_w_nonterm  # (B, S, K, M)
        if span_mask is not None:
            # large negative instead of -inf to avoid NaNs in the moment matching of excluded cells
            allowed = span_mask[:, torch.arange(S), torch.arange(S) + w]  # (B, S)
            log_coef = torch.where(allowed[:, :, None, None], log_coef, torch.full_like(log_coef, -1e10))
        if return_trees:
            score = log_coef - 0.5 * torch.linalg.slogdet(2 * math.pi * Cp)[1]
            best[w] = score.flatten(2).argmax(-1).detach()
        # moment matching over (K, M)
        log_coef, mp, Cp = log_coef.flatten(2), mp.flatten(2, 3), Cp.flatten(2, 3)
        coef = torch.logsumexp(log_coef, dim=-1)  # (B, S)
        wts = torch.softmax(log_coef, dim=-1)[..., None]
        mean = (wts * mp).sum(2)
        diff = mp - mean[:, :, None]
        cov = (wts[..., None] * (Cp + diff[..., :, None] * diff[..., None, :])).sum(2)
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        levels[w] = (coef, mean, cov)
    coef, mean, cov = (t[:, 0] for t in levels[n])
    prior = rbn.prior
    ll = coef + _mvn_logpdf(prior.means[0].expand(D), mean, cov + prior.covs[0]()) + prior.structural_distribution.log_p[0]
    if not return_trees:
        return ll
    trees = []
    for bi in range(B):
        spans, stack = set(), [(0, n)]
        while stack:
            s, e = stack.pop()
            spans.add((s, e))
            if e - s > 1:
                k = int(best[e - s][bi, s]) // M + 1
                stack += [(s, s + k), (s + k, e)]
        trees.append(spans)
    return ll, trees


def check_against_rbnet(dim=3, n_components=3, n=7, B=4, seed=1):
    from model import make_rbn
    torch.manual_seed(seed)
    rbn = make_rbn(dim, n_components, init_noise=0.3, seed=seed)
    X = torch.randn(B, n, dim)
    ll, trees = batched_inside(rbn, X, return_trees=True)
    max_diff, same_trees = 0., 0
    for b in range(B):
        ref = rbn.inside(X[b])
        ref_tree = set(rbn.max_tree()[0].keys())
        max_diff = max(max_diff, abs(ref.item() - ll[b].item()))
        same_trees += ref_tree == trees[b]
    # gradients
    rbn.zero_grad()
    batched_inside(rbn, X).sum().backward()
    g_fast = [p.grad.clone() for p in rbn.parameters()]
    rbn.zero_grad()
    sum(rbn.inside(X[b]) for b in range(B)).backward()
    g_ref = [p.grad.clone() for p in rbn.parameters()]
    gdiff = max(float((a - b).abs().max()) for a, b in zip(g_fast, g_ref))
    print(f"max |ll diff| = {max_diff:.2e}, identical trees {same_trees}/{B}, max |grad diff| = {gdiff:.2e}")
    return max_diff, same_trees, gdiff


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    for args in [dict(), dict(dim=1, n_components=1), dict(dim=5, n_components=2, n=10)]:
        check_against_rbnet(**args)
