r"""
Test beds with controlled ambiguity for RBNs with continuous latents
=====================================================================

Linear-Gaussian RBNs whose binary transitions are mixtures of linear maps, with exact likelihoods and exact
posteriors over trees (by enumerating trees and mixture components, feasible for short sequences). Four regimes:

- ``unambiguous``: one transition component with distinct left/right maps and small noise (unique tree, unique
  interpretation),
- ``meaning``: two transition components that produce the same children from different parents
  (:math:`(R_L x, R_R x)` or :math:`(R_L F x, R_R F x)` with rotations :math:`R_L \neq R_R` and an orthogonal
  :math:`F`), so a pair of children has two distinct parent interpretations that only context can resolve,
- ``structure``: identical left/right maps, so many trees explain a sequence about equally well,
- ``both``: meaning and structural ambiguity combined (:math:`(x, x)` or :math:`(Fx, Fx)`).

Latent dimension ``dim`` (even), observations ``y = x + noise`` at the leaves. Maps act on 2D blocks as rotations.

With ``warp > 0`` the transitions become nonlinear: the parent first passes through the invertible warp
:math:`\phi(x) = x + \alpha \tanh(W x)` (fixed random orthogonal :math:`W`, :math:`\alpha < 1`), then through the
linear maps, so a pair of children still has the same two parent interpretations (in warped coordinates). The
likelihood is then no longer available in closed form; :func:`reference` estimates it (and the span marginals) by
importance sampling with the true decoders.
"""
import math
from typing import NamedTuple

import numpy as np
import torch
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal


def rotation(dim, angle):
    """Block-diagonal rotation by ``angle`` in each 2D block of a ``dim``-dimensional space (``dim`` even)."""
    if dim % 2:
        raise ValueError(f"dim must be even (got {dim})")
    c, s = math.cos(angle), math.sin(angle)
    return torch.block_diag(*[torch.tensor([[c, -s], [s, c]])] * (dim // 2))


class Spec(NamedTuple):
    """A linear-Gaussian RBN with mixture binary transitions: component ``m`` maps ``x`` to ``(A_L[m] x, A_R[m] x)``."""
    A_L: torch.Tensor          # (M, D, D)
    A_R: torch.Tensor          # (M, D, D)
    log_mix: torch.Tensor      # (M,)
    left_std: float
    right_std: float
    term_std: float
    terminal_prob: float
    prior_std: float = 1.
    warp: float = 0.               # alpha of the warp phi(x) = x + alpha tanh(W x) applied to the parent (0: linear)
    W: torch.Tensor = None         # (D, D) warp matrix


def make_spec(regime, dim=2, noise=0.1, term_std=0.1, terminal_prob=0.5, angle=math.pi / 3, warp=0.,
              warp_scale=2., warp_seed=0, **pp_kwargs):
    """
    :param regime: "unambiguous", "meaning", "structure" or "both"
    :param angle: rotation angle of the left (and, with opposite sign, right) map in the unambiguous regime
    :param warp: alpha of the nonlinear warp (0: linear-Gaussian); ``warp * warp_scale < 1`` keeps it invertible
    :param warp_scale: scale of the warp matrix ``W = warp_scale * Q`` (``Q`` random orthogonal)
    :param warp_seed: seed of ``Q``
    :return: a :class:`Spec`; for ``regime="pp"`` the typed PP-attachment grammar of :mod:`pp_testbed` instead
     (``noise``, ``term_std`` and ``terminal_prob``, as probability of a one-word NP, are passed on; no warp)
    """
    if regime == "pp":
        from pp_testbed import make_pp_spec
        if warp:
            raise ValueError("the PP test bed has no warp")
        return make_pp_spec(dim=dim, noise=noise, term_std=term_std, np_term=terminal_prob, **pp_kwargs)
    if warp < 0 or warp * warp_scale >= 1:
        raise ValueError(f"need 0 <= warp * warp_scale < 1 for an invertible warp (got {warp} * {warp_scale})")
    eye = torch.eye(dim)
    F = rotation(dim, math.pi / 2)
    if regime == "unambiguous":
        A_L, A_R = rotation(dim, angle)[None], rotation(dim, -angle)[None]
    elif regime == "meaning":
        # left/right distinct (tree identifiable), but (R x, R^-1 x) and (R F x, R^-1 F x) give the same
        # children for parents x and F^-1 x' : two parent interpretations
        R_L, R_R = rotation(dim, angle), rotation(dim, -angle)
        A_L, A_R = torch.stack([R_L, R_L @ F]), torch.stack([R_R, R_R @ F])
    elif regime == "structure":
        A_L, A_R = eye[None], eye[None]
    elif regime == "both":
        A_L, A_R = torch.stack([eye, F]), torch.stack([eye, F])
    else:
        raise ValueError(f"unknown regime {regime}")
    M = A_L.shape[0]
    Q = torch.linalg.qr(torch.randn(dim, dim, generator=torch.Generator().manual_seed(warp_seed),
                                    dtype=torch.float64))[0].to(torch.get_default_dtype())
    return Spec(A_L, A_R, torch.full((M,), -math.log(M)), noise, noise, term_std, terminal_prob,
                warp=warp, W=warp_scale * Q)


def warp_map(spec, x):
    """The warp :math:`\phi(x) = x + \alpha \tanh(W x)` of a spec (identity if ``spec.warp == 0``); torch or numpy."""
    if not spec.warp:
        return x
    if isinstance(x, np.ndarray):
        return x + spec.warp * np.tanh(spec.W.numpy() @ x)
    return x + spec.warp * torch.tanh(x @ spec.W.to(x.dtype).T)


def sample(spec, min_len, max_len, rng, max_tries=100000):
    """Sample ``(y, tree)`` (tree as nested tuples, leaves ``(i, i + 1)``) with ``min_len <= len(y) <= max_len``."""
    if not isinstance(spec, Spec):
        from pp_testbed import sample_pp
        return sample_pp(spec, min_len, max_len, rng, max_tries)
    D = spec.A_L.shape[-1]
    A_L, A_R = spec.A_L.numpy(), spec.A_R.numpy()
    mix = np.exp(spec.log_mix.numpy())
    for _ in range(max_tries):
        leaves, ok = [], True

        def gen(x, depth):
            nonlocal ok
            if not ok:
                return None
            if rng.random() < spec.terminal_prob:
                i = len(leaves)
                leaves.append(x + spec.term_std * rng.standard_normal(D))
                return i, i + 1
            if len(leaves) + 2 > max_len or depth > 100:
                ok = False
                return None
            m = rng.choice(len(mix), p=mix)
            x = warp_map(spec, x)
            left = gen(A_L[m] @ x + spec.left_std * rng.standard_normal(D), depth + 1)
            right = gen(A_R[m] @ x + spec.right_std * rng.standard_normal(D), depth + 1)
            if not ok:
                return None
            return (left[0] if isinstance(left[0], int) else left[0][0],
                    right[1] if isinstance(right[0], int) else right[0][1]), left, right

        tree = gen(spec.prior_std * rng.standard_normal(D), 0)
        if ok and min_len <= len(leaves) <= max_len:
            return torch.tensor(np.array(leaves), dtype=torch.get_default_dtype()), tree
    raise RuntimeError("could not sample a sequence of the requested length")


def exact(spec, y, unobserved=()):
    r"""
    Exact log-likelihood and posteriors, by an inside pass whose "messages" are lists of linear-Gaussian components:
    for every span and every (subtree, assignment of mixture components) pair, the observations of the span are
    :math:`y = G x + \epsilon` with :math:`\epsilon \sim \mathcal{N}(0, S)` given the span's latent :math:`x`.

    :param y: observations ``(n, D)`` (keep ``n`` small: the number of components grows exponentially)
    :param unobserved: indices of observations to marginalise out (their values in ``y`` are ignored)
    :return: dict with ``log_likelihood``, ``tree_log_posterior`` (dict tree -> log posterior), ``span_marginals``
     (dict span -> posterior probability that the span is a node)
    """
    if not isinstance(spec, Spec):
        from pp_testbed import exact_pp
        return exact_pp(spec, y, unobserved)
    if spec.warp:
        raise ValueError("exact() needs a linear spec (warp 0); use reference() for warped specs")
    y = torch.as_tensor(y, dtype=torch.float64)
    n, D = y.shape
    unobserved = {int(i) % n for i in unobserved}
    A_L, A_R, log_mix = (t.to(torch.float64) for t in (spec.A_L, spec.A_R, spec.log_mix))
    eye = torch.eye(D, dtype=torch.float64)
    log_t, log_nt = math.log(spec.terminal_prob), math.log(1 - spec.terminal_prob)
    chart = {}
    for i in range(n):
        if i in unobserved:
            # an unobserved leaf: no observation term (G and S of size 0)
            chart[(i, i + 1)] = [((i, i + 1), log_t, eye[:0], eye[:0, :0])]
        else:
            chart[(i, i + 1)] = [((i, i + 1), log_t, eye, spec.term_std ** 2 * eye)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            k = i + length
            comps = []
            for j in range(i + 1, k):
                for tl, wl, Gl, Sl in chart[(i, j)]:
                    for tr, wr, Gr, Sr in chart[(j, k)]:
                        for m in range(A_L.shape[0]):
                            G = torch.cat([Gl @ A_L[m], Gr @ A_R[m]])
                            S = torch.block_diag(spec.left_std ** 2 * Gl @ Gl.T + Sl,
                                                 spec.right_std ** 2 * Gr @ Gr.T + Sr)
                            comps.append((((i, k), tl, tr), wl + wr + log_nt + log_mix[m].item(), G, S))
            chart[(i, k)] = comps
    flat = y[[i for i in range(n) if i not in unobserved]].reshape(-1)
    tree_ll = {}
    for tree, w, G, S in chart[(0, n)]:
        cov = spec.prior_std ** 2 * G @ G.T + S
        ll = w + torch.distributions.MultivariateNormal(torch.zeros_like(flat), covariance_matrix=cov).log_prob(flat).item()
        tree_ll.setdefault(tree, []).append(ll)
    tree_ll = {t: float(torch.logsumexp(torch.tensor(v), 0)) for t, v in tree_ll.items()}
    total = float(torch.logsumexp(torch.tensor(list(tree_ll.values())), 0))
    post = {t: v - total for t, v in tree_ll.items()}
    spans = {}
    for t, lp in post.items():
        for s in tree_spans(t):
            spans[s] = spans.get(s, 0.) + math.exp(lp)
    return {"log_likelihood": total, "tree_log_posterior": post, "span_marginals": spans}


def reference(spec, y, n_samples=20000, n_components=16, seed=0):
    """
    Reference log-likelihood and span marginals: :func:`exact` for linear specs, otherwise guided importance
    sampling with the true decoders (unbiased likelihood estimate; self-normalised span marginals).

    :return: dict with ``log_likelihood`` and ``span_marginals``
    """
    if not isinstance(spec, Spec) or not spec.warp:
        return exact(spec, y)
    from gaussian_mixture_inside import guided_importance_sampling
    y = torch.as_tensor(y, dtype=torch.float64)
    dec = LinearMixtureDecoder(spec).double()
    log_z, _, marg = guided_importance_sampling(y, IdentityGaussian(spec.term_std), dec, spec.terminal_prob,
                                                n_samples=n_samples, n_components=n_components, iterations=3,
                                                generator=torch.Generator().manual_seed(seed),
                                                return_span_marginals=True)
    return {"log_likelihood": float(log_z), "span_marginals": marg}


def tree_spans(tree):
    """All spans (nodes) of a tree."""
    if isinstance(tree[0], int):
        return [tuple(tree)]
    return [tree[0]] + tree_spans(tree[1]) + tree_spans(tree[2])


class LinearMixtureDecoder(torch.nn.Module):
    """Binary decoder of a :class:`Spec` (for particle RBNs): mixture over components of ``(A_L x, A_R x) + noise``."""

    def __init__(self, spec):
        super().__init__()
        self.register_buffer("A", torch.cat([spec.A_L, spec.A_R], 1))          # (M, 2D, D)
        self.register_buffer("log_mix", spec.log_mix.clone())
        D = spec.A_L.shape[-1]
        self.register_buffer("std", torch.cat([torch.full((D,), spec.left_std), torch.full((D,), spec.right_std)]))
        self.warp = spec.warp
        self.register_buffer("W", spec.W.clone() if spec.W is not None else torch.zeros(D, D))
        self.latent_dim = D

    def forward(self, x):
        if self.warp:
            x = x + self.warp * torch.tanh(x @ self.W.to(x.dtype).T)
        means = torch.einsum("mij,...j->...mi", self.A.to(x.dtype), x)         # (..., M, 2D)
        mix = Categorical(logits=self.log_mix.to(x.dtype).expand(*x.shape[:-1], -1))
        return MixtureSameFamily(mix, Independent(Normal(means, self.std.to(x.dtype).expand_as(means)), 1))


def ambiguity_stats(spec, y):
    """
    Exact ambiguity statistics of a sequence:

    - ``entropy``: entropy of the tree posterior (nats),
    - ``p1``, ``p2``: posterior probabilities of the two most likely trees (a "pun" has two clear readings:
      ``p1`` and ``p2`` both large),
    - ``garden_path_score``: how strongly the last observation overturns the analysis of the prefix: the maximum,
      over constituents (spans of length >= 2) within the first ``n - 1`` observations, of
      ``min(p_prefix(span), 1 - p_full(span))``, where ``p_prefix`` is the span's posterior given only the first
      ``n - 1`` observations (the last one marginalised, i.e. a reader who knows one more element follows) and
      ``p_full`` its posterior given all observations.
    """
    full = exact(spec, y)
    post = sorted(full["tree_log_posterior"].items(), key=lambda kv: -kv[1])
    p = np.exp([v for _, v in post])
    stats = {"entropy": float(-(p * np.log(np.maximum(p, 1e-300))).sum()), "p1": float(p[0]),
             "p2": float(p[1]) if len(p) > 1 else 0.}
    n = len(y)
    if n >= 3:
        pre = exact(spec, y, unobserved=(n - 1,))
        # spans within the observed prefix that the prefix analysis supports but the full analysis rejects
        scores = [min(p_pre, 1. - full["span_marginals"].get(span, 0.))
                  for span, p_pre in pre["span_marginals"].items() if span[1] <= n - 1 and span[1] - span[0] >= 2]
        stats.update(garden_path_score=max(scores, default=0.))
    return stats


def select(spec, n, min_len, max_len, rng, kind, max_tries=3000, confident=0.6, pun_min=0.3):
    """
    Sample ``n`` sequences of a given ambiguity ``kind``: "pun" (two readings, ``p1, p2 >= pun_min``),
    "garden_path" (``garden_path_score >= confident``: a constituent of the prefix with prefix posterior
    >= ``confident`` is rejected with probability >= ``confident`` once the last observation is seen), or "clear"
    (``p1 >= confident`` and ``garden_path_score < 1 - confident``).
    """
    out = []
    for _ in range(max_tries):
        y, tree = sample(spec, min_len, max_len, rng)
        st = ambiguity_stats(spec, y)
        ok = {"pun": st["p1"] >= pun_min and st["p2"] >= pun_min,
              "garden_path": st.get("garden_path_score", 0.) >= confident,
              "clear": st["p1"] >= confident and st.get("garden_path_score", 0.) < 1 - confident}[kind]
        if ok:
            out.append((y, tree, st))
            if len(out) == n:
                return out
    raise RuntimeError(f"found only {len(out)} sequences of kind {kind}")


class IdentityGaussian(torch.nn.Module):
    """Terminal decoder ``y = x + noise``."""

    def __init__(self, std):
        super().__init__()
        self.std = std

    def forward(self, x):
        return Independent(Normal(x, torch.full_like(x, self.std)), 1)


def particle_model(spec, n_particles, hidden=(64, 64)):
    """The true model of a :class:`Spec` as a :class:`~rbnet.neural.ParticleRBN` with learnable mixture encoders."""
    from rbnet.neural import ParticleRBN, ConditionalMixtureDiagGaussian
    D = spec.A_L.shape[-1]
    model = ParticleRBN(D, D, terminal_decoder=IdentityGaussian(spec.term_std),
                        terminal_encoder=ConditionalMixtureDiagGaussian(D, D, 2, hidden=hidden, residual=True),
                        binary_decoder=LinearMixtureDecoder(spec),
                        binary_encoder=ConditionalMixtureDiagGaussian(2 * D, D, 2, hidden=hidden, residual=True),
                        n_particles=n_particles, terminal_prob=spec.terminal_prob)
    return model


def span_marginals_from_trees(trees):
    """Span marginals from a list of sampled trees."""
    marg = {}
    for t in trees:
        for s in tree_spans(t):
            marg[s] = marg.get(s, 0.) + 1. / len(trees)
    return marg


def main():
    """Compare Gaussian-mixture messages and particles against the exact likelihood and span marginals."""
    import argparse
    import json
    import time
    from rbnet.neural import batched_inside, batched_sample_trees
    from gaussian_mixture_inside import gaussian_mixture_inside, span_marginals_autograd
    p = argparse.ArgumentParser()
    p.add_argument("--regimes", nargs="+", default=["unambiguous", "meaning", "structure", "both"])
    p.add_argument("--dims", type=int, nargs="+", default=[2, 4, 8, 20])
    p.add_argument("--noise", type=float, default=0.1, help="transition noise")
    p.add_argument("--term-std", type=float, default=0.1, help="observation noise")
    p.add_argument("--length", type=int, default=6, help="sequence length of the test sequences")
    p.add_argument("--n-test", type=int, default=20)
    p.add_argument("--kind", default="any", choices=["any", "clear", "pun", "garden_path"],
                   help="select test sequences by exact ambiguity statistics (see select)")
    p.add_argument("--merge-threshold", type=float, default=-1.,
                   help="merge near-duplicate components in the mixture pass (negative: off, plain pruning)")
    p.add_argument("--gm-components", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--particles", type=int, nargs="+", default=[256, 1024])
    p.add_argument("--sleep-steps", type=int, default=2000, help="encoder training steps (sleep phase)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    dev = torch.device(args.device)
    results = []
    for regime in args.regimes:
        for dim in args.dims:
            rng = np.random.default_rng(args.seed)
            spec = make_spec(regime, dim=dim, noise=args.noise, term_std=args.term_std)
            if args.kind == "any":
                data = [sample(spec, args.length, args.length, rng) for _ in range(args.n_test)]
            else:
                try:
                    data = [(y, t) for y, t, _ in select(spec, args.n_test, args.length, args.length, rng, args.kind)]
                except RuntimeError as e:
                    print(json.dumps({"regime": regime, "dim": dim, "kind": args.kind, "skipped": str(e)}), flush=True)
                    continue
            ref = [exact(spec, y) for y, _ in data]
            n_obs = args.n_test * args.length
            ref_ll = sum(r["log_likelihood"] for r in ref) / n_obs
            row = {"regime": regime, "dim": dim, "kind": args.kind, "exact": ref_ll}

            ref_prefix = ([exact(spec, y, unobserved=(len(y) - 1,)) for y, _ in data]
                          if args.kind == "garden_path" else None)

            def span_err(margs, refs=None):
                errs = []
                for m, r in zip(margs, ref if refs is None else refs):
                    spans = set(m) | set(r["span_marginals"])
                    errs.append(max(abs(m.get(s, 0.) - r["span_marginals"].get(s, 0.)) for s in spans))
                return float(np.mean(errs))

            dec = LinearMixtureDecoder(spec).double().to(dev)
            term = IdentityGaussian(spec.term_std)
            for K in args.gm_components:
                t = time.time()
                lls, margs = [], []
                kw = dict(n_components=K, iterations=0,
                          merge_threshold=args.merge_threshold if args.merge_threshold >= 0 else None)
                for y, _ in data:
                    yd = y.double().to(dev)
                    with torch.no_grad():
                        lls.append(gaussian_mixture_inside(yd, term, dec, spec.terminal_prob, **kw).item())
                    margs.append(span_marginals_autograd(yd, term, dec, spec.terminal_prob, **kw))
                row[f"gm{K}"] = sum(lls) / n_obs
                row[f"gm{K}_span_err"] = span_err(margs)
                if args.kind == "garden_path":
                    # analysis of the prefix (last observation marginalised) against the exact prefix analysis
                    pre_m = [span_marginals_autograd(y.double().to(dev), term, dec, spec.terminal_prob,
                                                     unobserved=(len(y) - 1,), **kw) for y, _ in data]
                    row[f"gm{K}_prefix_span_err"] = span_err(pre_m, ref_prefix)
                row[f"gm{K}_time"] = time.time() - t
            torch.manual_seed(args.seed)
            model = particle_model(spec, max(args.particles)).to(dev)
            opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=1e-3)
            t = time.time()
            for _ in range(args.sleep_steps):
                opt.zero_grad()
                model.sleep_loss(n_samples=8, min_len=2, max_len=args.length).backward()
                opt.step()
            row["sleep_time"] = time.time() - t
            Y = torch.stack([y for y, _ in data]).to(dev)
            for K in args.particles:
                model._cells[0].variable.n_particles = K
                model._cells[0].terminal_transition.n_particles = K
                with torch.no_grad():
                    ll, charts = batched_inside(model, Y, return_charts=True)
                    trees = [batched_sample_trees(model, charts) for _ in range(50)]
                row[f"pf{K}"] = ll.sum().item() / n_obs
                row[f"pf{K}_span_err"] = span_err([span_marginals_from_trees([tr[b] for tr in trees])
                                                   for b in range(len(data))])
            print(json.dumps(row), flush=True)
            results.append(row)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
