"""
Exact inference for short sentences by enumerating all binary trees.

For a fixed binary tree, a linear-Gaussian RBN with ``M = 1`` is a linear-Gaussian model, so ``log p(Y, T)`` is
exact (:func:`fast_inside.batched_inside` with ``span_mask``; checked against an explicit joint Gaussian of the
leaves). Summing over all Catalan(n-1) trees gives the *exact* marginal likelihood (no moment matching), the exact MAP
tree, and exact posterior span marginals. This is feasible for n <= 9 or so (1430 trees).

(For ``M > 1`` each tree still mixes over components at every node, which ``batched_inside`` moment-matches, so the
result is only exact for ``M = 1``.)
"""
from functools import lru_cache

import numpy as np
import torch

from fast_inside import batched_inside


@lru_cache(maxsize=None)
def all_trees(n):
    """All binary trees over n leaves as tuples of spans (including leaves and root)."""
    def rec(s, e):
        if e - s == 1:
            return [((s, e),)]
        out = []
        for k in range(s + 1, e):
            for left in rec(s, k):
                for right in rec(k, e):
                    out.append(left + right + ((s, e),))
        return out
    return rec(0, n)


@lru_cache(maxsize=None)
def tree_masks(n):
    trees = all_trees(n)
    m = torch.zeros(len(trees), n + 1, n + 1, dtype=torch.bool)
    for t, spans in enumerate(trees):
        for s, e in spans:
            m[t, s, e] = True
    return m


@lru_cache(maxsize=None)
def _trees_dp(w):
    """Binary trees over w leaves (spans relative to 0) in the component order of :func:`tree_log_likelihoods`."""
    if w == 1:
        return [((0, 1),)]
    out = []
    for k in range(1, w):
        for left in _trees_dp(k):
            for right in _trees_dp(w - k):
                out.append(left + tuple((s + k, e + k) for s, e in right) + ((0, w),))
    return out


def tree_log_likelihoods(rbn, X):
    """
    Exact ``log p(Y, T)`` for all binary trees T (``M = 1``) by a dynamic programme that keeps *all* components at
    every cell instead of moment-matching them (cell of width w holds Catalan(w-1) components, one per subtree).

    :param X: tensor (B, n, D)
    :return: (tensor (B, T), list of the T trees as tuples of spans)
    """
    from model import binary_transition
    from fast_inside import _mvn_logpdf
    B, n, D = X.shape
    cell = rbn._cell
    log_w_term, log_w_nonterm = cell.structural_distribution.log_p
    trans = binary_transition(rbn)
    assert trans.left_inv_maps.shape[0] == 1, "exact inference only implemented for M = 1"
    Linv, Rinv = trans.left_inv_maps[0], trans.right_inv_maps[0]
    log_det = trans.log_det[0] - log_w_nonterm
    SL, SR, ST = trans.left_cov(), trans.right_cov(), cell._transitions[0].cov()
    # level w -> coef (B, S, C), mean (B, S, C, D), cov (B, S, C, D, D)
    levels = {1: (log_w_term.expand(B, n, 1), X[:, :, None], ST.expand(B, n, 1, D, D))}
    for w in range(2, n + 1):
        S = n - w + 1
        cs, ms, Cs = [], [], []
        for k in range(1, w):
            lc, lm, lC = (t[:, :S] for t in levels[k])
            rc, rm, rC = (t[:, k:k + S] for t in levels[w - k])
            # messages to the parent
            a = torch.einsum('ij,...j->...i', Linv, lm)  # (B, S, Cl, D)
            P = Linv @ (lC + SL) @ Linv.T
            b = torch.einsum('ij,...j->...i', Rinv, rm)  # (B, S, Cr, D)
            Q = Rinv @ (rC + SR) @ Rinv.T
            # all pairs (B, S, Cl, Cr, ...)
            a, P = a[:, :, :, None], P[:, :, :, None]
            b, Q = b[:, :, None], Q[:, :, None]
            PQ = P + Q
            log_norm = _mvn_logpdf(a, b, PQ)
            PQ_inv_P = torch.linalg.solve(PQ, P)
            PQ_inv_Q = torch.linalg.solve(PQ, Q)
            Cp = Q @ PQ_inv_P
            Cp = 0.5 * (Cp + Cp.transpose(-1, -2))
            mp = torch.einsum('...ji,...j->...i', PQ_inv_Q, a) + torch.einsum('...ji,...j->...i', PQ_inv_P, b)
            c = lc[:, :, :, None] + rc[:, :, None] + log_norm - log_det
            cs.append(c.flatten(2)), ms.append(mp.flatten(2, 3)), Cs.append(Cp.flatten(2, 3))
        levels[w] = (torch.cat(cs, 2), torch.cat(ms, 2), torch.cat(Cs, 2))
    coef, mean, cov = (t[:, 0] for t in levels[n])  # (B, T, ...)
    prior = rbn.prior
    ll = coef + _mvn_logpdf(prior.means[0].expand(D), mean, cov + prior.covs[0]()) + \
        prior.structural_distribution.log_p[0]
    return ll, _trees_dp(n)


def tree_log_likelihoods_masked(rbn, X, max_batch=4096):
    """
    :param X: tensor (B, n, D)
    :return: tensor (B, T) with log p(Y_b, tree_t) for all T binary trees (order of :func:`all_trees`)

    Same as :func:`tree_log_likelihoods` but slower (runs the full inside pass with a span mask for each tree); used
    for testing.
    """
    B, n, D = X.shape
    masks = tree_masks(n)
    T = masks.shape[0]
    # flatten (B, T) and process in chunks
    chunk = max(1, max_batch // B)
    out = []
    for t0 in range(0, T, chunk):
        m = masks[t0:t0 + chunk]
        tc = m.shape[0]
        Xr = X[:, None].expand(B, tc, n, D).reshape(B * tc, n, D)
        mr = m[None].expand(B, tc, n + 1, n + 1).reshape(B * tc, n + 1, n + 1)
        out.append(batched_inside(rbn, Xr, span_mask=mr).reshape(B, tc))
    return torch.cat(out, dim=1)


def exact_marginal(rbn, X):
    return torch.logsumexp(tree_log_likelihoods(rbn, X)[0], dim=1)


@torch.no_grad()
def exact_trees(rbn, X):
    """
    :return: (log marginal (B,), MAP trees, MBR trees (maximising the expected number of correct spans), posterior span
     marginals as (B, n+1, n+1) array)
    """
    from common import mbr_tree
    B, n, D = X.shape
    lls, trees = tree_log_likelihoods(rbn, X)
    log_marg = torch.logsumexp(lls, dim=1)
    post = torch.softmax(lls, dim=1)  # (B, T)
    masks = torch.zeros(len(trees), n + 1, n + 1, dtype=post.dtype)
    for t, spans in enumerate(trees):
        for s, e in spans:
            masks[t, s, e] = 1
    span_marg = torch.einsum('bt,tij->bij', post, masks).numpy()
    map_trees = [set(trees[int(i)]) for i in lls.argmax(dim=1)]
    mbr_trees = [mbr_tree(np.log(np.maximum(span_marg[b], 1e-300)), n) for b in range(B)]
    return log_marg, map_trees, mbr_trees, span_marg


def check(n=6, dim=3, B=3):
    from model import make_rbn
    torch.manual_seed(0)
    rbn = make_rbn(dim, 1, init_noise=0.3)
    X = torch.randn(B, n, dim)
    fast, trees = tree_log_likelihoods(rbn, X)
    slow = tree_log_likelihoods_masked(rbn, X)
    # compare as sets of (tree -> value)
    diff = 0.
    for b in range(B):
        ref = {frozenset(t): float(v) for t, v in zip(all_trees(n), slow[b])}
        diff = max(diff, max(abs(ref[frozenset(t)] - float(v)) for t, v in zip(trees, fast[b])))
    print(f"n={n}: {len(trees)} trees, max |fast - masked| = {diff:.2e}")
    return diff


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    check()
