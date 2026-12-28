r"""
PP-attachment test bed
======================

A typed linear-Gaussian RBN that generates "sentences" with prepositional-phrase attachment ambiguity. Nonterminal
types and rules (each node also carries a continuous latent :math:`x \in \mathbb{R}^D`, its "meaning"):

- ``S -> NP VP``
- ``VP -> V NP`` | ``VP PP``  (PP attached to the verb phrase)
- ``NP -> word`` | ``NP PP``  (PP attached to the noun phrase)
- ``PP -> P NP``
- ``V -> word``, ``P -> word``

A rule ``t -> (l, r)`` maps the parent latent to the children by fixed random orthogonal maps,
:math:`x_l = A^{(t\to lr)}_L x + \epsilon`, :math:`x_r = A^{(t\to lr)}_R x + \epsilon`, and a word of type ``t``
(noun, verb or preposition) is observed as :math:`y = x + h_t + \epsilon` with a type offset :math:`h_t` (a
"part-of-speech" signal in the first coordinates). A sentence like ``N V N P N`` therefore has two analyses, verb
attachment ``[V N] [P N]`` and noun attachment ``V [N [P N]]``; which one the meanings favour depends on how well the
latent of the PP's noun fits a PP generated from the verb phrase or from the object noun phrase: lexical attachment
preferences arise from the continuous semantics. The attaching rules (``VP -> VP PP``, ``NP -> NP PP``) pass only a
fraction ``pp_coupling`` of the parent's meaning on to the PP (the rest is fresh noise of the same scale), so the
preferences are soft and a controlled share of sentences is genuinely ambiguous. In the attaching rules the head
child (``VP`` or ``NP``) keeps the parent's meaning (identity map, small noise ``head_noise``), so the analyses differ
only in where the PP's meaning comes from, not in how the verb and its object relate.

Likelihoods and posteriors are exact (enumeration of typed trees with linear-Gaussian components), as in
:func:`ambiguity_testbeds.exact`. With ``warp > 0`` the non-head children are generated from a warped parent,
:math:`x_c = A_c \phi_c(x) + \epsilon` with :math:`\phi_c(x) = x + \alpha \tanh(W_c x)` (an invertible warp with its own
random :math:`W_c` per edge, as in :func:`ambiguity_testbeds.make_spec`), so that conditionals of one child given
another are no longer Gaussian; likelihoods and posteriors then come from importance sampling with the true decoders
(:func:`reference_pp`). The learned models know nothing of the types: they must discover them.
"""
import math
from typing import NamedTuple

import numpy as np
import torch

# binary rules: parent -> (left, right), with weight among the parent's binary rules
RULES = (("S", "NP", "VP", 1.), ("VP", "V", "NP", 1.), ("VP", "VP", "PP", 1.), ("NP", "NP", "PP", 1.),
         ("PP", "P", "NP", 1.))
WORD_TYPES = ("NP", "V", "P")


class PPSpec(NamedTuple):
    """Typed linear-Gaussian RBN for PP attachment (see module docstring)."""
    maps: dict              # rule index -> (A_L (D, D), A_R (D, D))
    rule_logp: dict         # rule index -> log p(rule | parent type, binary)
    term_prob: dict         # type -> probability of emitting a word (0: always binary, 1: always a word)
    offsets: dict           # word type -> h_t (D,)
    noise: dict             # rule index -> (left std, right std) of the transition noise
    term_std: float         # word noise std
    prior_std: float = 1.
    root: str = "S"
    warps: dict = {}        # rule index -> (W_L or None, W_R or None): phi(x) = x + warp tanh(W x) before the map
    warp: float = 0.


def _orthogonal(D, gen):
    q, r = torch.linalg.qr(torch.randn(D, D, generator=gen, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def make_pp_spec(dim=4, noise=0.3, term_std=0.1, np_term=0.7, vp_pp=0.4, offset=3., pp_coupling=0.5, head_noise=0.05,
                 seed=0, vp_own=0., obj_noise=None, pp_align=False, warp=0., warp_scale=2.):
    """
    :param dim: latent and observation dimension (>= 3: the first three coordinates carry the type offsets)
    :param noise: transition noise (larger: weaker semantic constraints, more ambiguity)
    :param np_term: probability that an NP is a single word (otherwise NP -> NP PP)
    :param vp_pp: probability of VP -> VP PP (otherwise VP -> V NP)
    :param offset: size of the part-of-speech offsets of words
    :param pp_coupling: in (0, 1]: share of the parent's meaning the attaching rules pass on to the PP (1: as strong as
     all other rules, attachment mostly unambiguous; small: weak preferences, mostly ambiguous)
    :param head_noise: noise of the head child in the attaching rules
    :param seed: seed of the random maps
    :param vp_own: in [0, 1): share of the verb phrase's meaning in ``S -> NP VP`` that is its own rather than passed
     on from the sentence (the map is scaled by sqrt(1 - vp_own) and the noise variance raised by vp_own, keeping the
     scale). Larger values make a PP generated from the verb phrase carry information that a PP generated from the
     sentence cannot, so verb vs sentence attachment becomes identifiable from the data
    :param obj_noise: noise of the object in ``VP -> V NP`` (default ``noise``): small values make the object's meaning
     close to (a fixed map of) the verb phrase's, so that verb vs object attachment of a PP stays ambiguous even when
     PPs are strongly coupled to their head (high ``pp_coupling``, large ``dim``)
    :param pp_align: give ``NP -> NP PP`` the PP map that ``VP -> VP PP`` has, composed with the inverse object map of
     ``VP -> V NP``, so that a PP generated from the object reads the object's meaning as the verb phrase's: verb and
     object attachment then differ only by the object's own meaning (``obj_noise``)
    :param warp: alpha of the warp ``phi(x) = x + alpha tanh(W x)`` applied to the parent before the map of
     every non-head child (0: linear-Gaussian); ``warp * |warp_scale| < 1`` keeps each warp invertible. The head
     children of the attaching rules keep the parent's meaning unwarped
    :param warp_scale: scale of the warp matrices ``W = warp_scale * Q`` (``Q`` random orthogonal, one per edge, drawn
     after the maps so that the maps do not depend on ``warp``)
    """
    if dim < 3:
        raise ValueError("dim must be at least 3")
    gen = torch.Generator().manual_seed(seed)
    if not 0 < pp_coupling <= 1:
        raise ValueError("pp_coupling must be in (0, 1]")
    maps = {r: (_orthogonal(dim, gen), _orthogonal(dim, gen)) for r in range(len(RULES))}
    stds = {r: (noise, noise) for r in range(len(RULES))}
    for r in (2, 3):     # VP -> VP PP, NP -> NP PP: weak coupling, unit scale kept by extra noise
        maps[r] = (torch.eye(dim, dtype=torch.float64), pp_coupling * maps[r][1])
        stds[r] = (head_noise, math.sqrt(noise ** 2 + 1 - pp_coupling ** 2))
    if pp_align:
        maps[3] = (maps[3][0], maps[2][1] @ maps[1][1].T)
    if obj_noise is not None:
        if not obj_noise > 0:
            raise ValueError("obj_noise must be positive")
        stds[1] = (noise, obj_noise)
    if not 0 <= vp_own < 1:
        raise ValueError("vp_own must be in [0, 1)")
    if vp_own > 0:
        maps[0] = (maps[0][0], math.sqrt(1 - vp_own) * maps[0][1])
        stds[0] = (noise, math.sqrt(noise ** 2 + vp_own))
    if not 0 <= warp or (warp > 0 and not warp * abs(warp_scale) < 1):
        raise ValueError("need warp >= 0 and warp * |warp_scale| < 1 (invertible warps)")
    if warp > 0 and pp_align:
        raise ValueError("pp_align assumes linear maps: it cannot be combined with warp")
    warps = {}
    if warp > 0:
        for r in range(len(RULES)):
            W = [warp_scale * _orthogonal(dim, gen) for _ in range(2)]
            warps[r] = (None if r in (2, 3) else W[0], W[1])      # head children of the attaching rules unwarped
    p = {0: 1., 1: 1 - vp_pp, 2: vp_pp, 3: 1., 4: 1.}
    rule_logp = {r: math.log(v) for r, v in p.items()}
    term_prob = {"S": 0., "VP": 0., "PP": 0., "NP": np_term, "V": 1., "P": 1.}
    offsets = {t: offset * torch.eye(dim, dtype=torch.float64)[i] for i, t in enumerate(WORD_TYPES)}
    dt = torch.get_default_dtype()
    return PPSpec({r: (a.to(dt), b.to(dt)) for r, (a, b) in maps.items()}, rule_logp, term_prob,
                  {t: h.to(dt) for t, h in offsets.items()}, stds, term_std,
                  warps={r: tuple(None if W is None else W.to(dt) for W in ws) for r, ws in warps.items()}, warp=warp)


def warp_parent(spec, r, side, x):
    """The parent latent ``x`` (..., D) as the child ``side`` (0: left, 1: right) of rule ``r`` sees it before its map:
    ``x + alpha tanh(W x)``, or ``x`` itself where that edge is not warped. Works for tensors and arrays."""
    W = spec.warps.get(r, (None, None))[side]
    if W is None:
        return x
    if isinstance(x, np.ndarray):
        return x + spec.warp * np.tanh(x @ W.numpy().T)
    return x + spec.warp * torch.tanh(x @ W.to(x).T)


def sample_pp(spec, min_len, max_len, rng, max_tries=100000, return_types=False):
    """
    Sample ``(y, tree)`` (tree as nested tuples, leaves ``(i, i + 1)``) with ``min_len <= len(y) <= max_len``; with
    ``return_types`` also the leaves' types (``"NP"``, ``"V"`` or ``"P"``), without changing the random draws.
    The grammar only produces odd lengths >= 3 (each PP adds two words to ``N V N``).
    """
    if not any(n % 2 and n >= 3 for n in range(min_len, max_len + 1)):
        raise ValueError(f"the PP grammar only produces odd lengths >= 3 (got {min_len}..{max_len})")
    D = spec.offsets["NP"].shape[0]
    maps = {r: (a.numpy(), b.numpy()) for r, (a, b) in spec.maps.items()}
    offsets = {t: h.numpy() for t, h in spec.offsets.items()}
    by_parent = {}
    for r, (t, _, _, _) in enumerate(RULES):
        by_parent.setdefault(t, []).append(r)
    for _ in range(max_tries):
        leaves, types, ok = [], [], True

        def gen(t, x, depth):
            nonlocal ok
            if not ok:
                return None
            if rng.random() < spec.term_prob[t]:
                i = len(leaves)
                leaves.append(x + offsets[t] + spec.term_std * rng.standard_normal(D))
                types.append(t)
                return i, i + 1
            if len(leaves) + 2 > max_len or depth > 50:
                ok = False
                return None
            rs = by_parent[t]
            r = rs[rng.choice(len(rs), p=np.exp([spec.rule_logp[q] for q in rs]))]
            _, lt, rt, _ = RULES[r]
            A_L, A_R = maps[r]
            sl, sr = spec.noise[r]
            left = gen(lt, A_L @ warp_parent(spec, r, 0, x) + sl * rng.standard_normal(D), depth + 1)
            right = gen(rt, A_R @ warp_parent(spec, r, 1, x) + sr * rng.standard_normal(D), depth + 1)
            if not ok:
                return None
            return (left[0] if isinstance(left[0], int) else left[0][0],
                    right[1] if isinstance(right[0], int) else right[0][1]), left, right

        tree = gen(spec.root, spec.prior_std * rng.standard_normal(D), 0)
        if ok and min_len <= len(leaves) <= max_len:
            y = torch.tensor(np.array(leaves), dtype=torch.get_default_dtype())
            return (y, tree, types) if return_types else (y, tree)
    raise RuntimeError("could not sample a sequence of the requested length")


def exact_pp(spec, y, unobserved=()):
    r"""
    Exact log-likelihood and posteriors by enumerating typed trees: for every span, type and subtree the span's words
    are :math:`y = G x + h + \epsilon`, :math:`\epsilon \sim \mathcal{N}(0, S)`, given the node's latent :math:`x`.

    :return: dict with ``log_likelihood``, ``tree_log_posterior`` (dict untyped tree -> log posterior),
     ``span_marginals`` (dict span -> posterior probability that the span is a node)
    """
    from ambiguity_testbeds import tree_spans
    if spec.warp:
        raise ValueError("exact_pp needs a linear test bed (warp = 0): use reference_pp")
    y = torch.as_tensor(y, dtype=torch.float64)
    n, D = y.shape
    unobserved = {int(i) % n for i in unobserved}
    eye = torch.eye(D, dtype=torch.float64)
    empty = torch.zeros(0, dtype=torch.float64)
    maps = {r: (a.to(torch.float64), b.to(torch.float64)) for r, (a, b) in spec.maps.items()}
    log_bin = {t: math.log1p(-p) if p < 1 else -math.inf for t, p in spec.term_prob.items()}
    chart = {}
    for i in range(n):
        comps = []
        for t in WORD_TYPES:
            lt = math.log(spec.term_prob[t])
            if i in unobserved:
                comps.append(((i, i + 1), t, lt, eye[:0], empty, eye[:0, :0]))
            else:
                comps.append(((i, i + 1), t, lt, eye, spec.offsets[t].to(torch.float64), spec.term_std ** 2 * eye))
        chart[(i, i + 1)] = comps
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            k = i + length
            comps = []
            for j in range(i + 1, k):
                for r, (t, lt, rt, _) in enumerate(RULES):
                    A_L, A_R = maps[r]
                    sl, sr = spec.noise[r]
                    w0 = log_bin[t] + spec.rule_logp[r]
                    for tl, typ_l, wl, Gl, hl, Sl in chart[(i, j)]:
                        if typ_l != lt:
                            continue
                        for tr, typ_r, wr, Gr, hr, Sr in chart[(j, k)]:
                            if typ_r != rt:
                                continue
                            G = torch.cat([Gl @ A_L, Gr @ A_R])
                            S = torch.block_diag(sl ** 2 * Gl @ Gl.T + Sl, sr ** 2 * Gr @ Gr.T + Sr)
                            comps.append((((i, k), tl, tr), t, w0 + wl + wr, G, torch.cat([hl, hr]), S))
            chart[(i, k)] = comps
    flat = y[[i for i in range(n) if i not in unobserved]].reshape(-1)
    tree_ll = {}
    for tree, t, w, G, h, S in chart[(0, n)]:
        if t != spec.root:
            continue
        cov = spec.prior_std ** 2 * G @ G.T + S
        ll = w + torch.distributions.MultivariateNormal(h, covariance_matrix=cov).log_prob(flat).item()
        tree_ll.setdefault(tree, []).append(ll)
    if not tree_ll:
        raise ValueError("the sequence has no analysis under the grammar")
    tree_ll = {tr: float(torch.logsumexp(torch.tensor(v), 0)) for tr, v in tree_ll.items()}
    total = float(torch.logsumexp(torch.tensor(list(tree_ll.values())), 0))
    post = {tr: v - total for tr, v in tree_ll.items()}
    spans = {}
    for tr, lp in post.items():
        for s in tree_spans(tr):
            spans[s] = spans.get(s, 0.) + math.exp(lp)
    return {"log_likelihood": total, "tree_log_posterior": post, "span_marginals": spans}


def reference_pp(spec, y, n_samples=10000, generator=None, n_components=8, iterations=2):
    r"""
    Reference log-likelihood and posteriors of ``y`` for any test bed (also warped, where :func:`exact_pp` does not
    apply): :func:`typed_gm.typed_guided_importance_sampling` with the true decoders. The likelihood estimate is
    unbiased (in probability; its log is biased low by the estimator's variance) and the posteriors are
    self-normalised estimates.

    :return: dict with ``log_likelihood``, ``tree_posterior`` (dict untyped tree as the frozenset of its non-leaf spans
     -> posterior probability) and ``span_marginals`` (dict span -> posterior probability that the span is a node)
    """
    from typed_gm import pp_typed_model, typed_gaussian_mixture_inside, typed_guided_importance_sampling
    y = torch.as_tensor(y, dtype=torch.float64)
    grammar, terminal, binary, D, prior_cov = pp_typed_model(spec)
    with torch.no_grad():
        _, chart = typed_gaussian_mixture_inside(y, grammar, terminal, binary, D, prior_cov, n_components=n_components,
                                                 iterations=iterations, return_chart=True)
        z, _, spans, _, trees = typed_guided_importance_sampling(y, grammar, terminal, binary, D, prior_cov,
                                                                 n_samples=n_samples, chart=chart, generator=generator,
                                                                 return_marginals=True, return_trees=True)
    return {"log_likelihood": z.item(), "tree_posterior": trees, "span_marginals": spans}
