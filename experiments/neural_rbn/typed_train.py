"""
Train typed RBNs on the PP-attachment test bed
==============================================

A typed RBN (see :mod:`typed_gm`) with learnable decoders: per rule a mixture of linear maps plus a shared,
zero-initialised MLP correction fed with type embeddings (the hybrid decoder of the untyped experiments, typed), and
per type a linear emission plus a shared zero-initialised MLP correction. The discrete part is either the true PP
grammar's rule set (``--grammar known``; rule, terminal and root probabilities learned within it) or ``K`` anonymous
types with all ``K^3`` rules (``--grammar anonymous``). Training maximises the importance-sampling bound with the typed
mixture chart as proposal; evaluation reports the test likelihood by importance sampling, the exact likelihood, and
span-marginal errors on test sentences and on ambiguous ones ("puns").

Run with ``PYTHONPATH=<repo>:<repo>/experiments/neural_rbn``.
"""
import argparse
import json
import math
import os
import re
import time

import numpy as np
import torch
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal

from typed_gm import TypedGrammar, typed_gaussian_mixture_inside, typed_guided_importance_sampling

PP_TYPES = ("S", "VP", "NP", "PP", "V", "P")


def _mlp(d_in, d_out, hidden):
    layers, h = [], d_in
    for w in hidden:
        layers += [torch.nn.Linear(h, w), torch.nn.Tanh()]
        h = w
    last = torch.nn.Linear(h, d_out)
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    return torch.nn.Sequential(*layers, last)


class TypedModel(torch.nn.Module):
    """
    Learnable typed RBN.

    :param rules: tuple of rules ``(t, t_l, t_r)``
    :param n_types: K
    :param can_terminate: (K,) bool, types that may emit an observation
    :param can_expand: (K,) bool, types that may expand (have rules)
    :param root_types: (K,) bool, types allowed at the root
    """

    def __init__(self, rules, n_types, can_terminate, can_expand, root_types, d, obs_dim, components=2,
                 hidden=(64, 64), emb_dim=8, init_std=0.5, rule_param="free", gram_dim=32, vp_beta_min=None):
        super().__init__()
        self.rules, self.K, self.d, self.hidden = tuple(rules), n_types, d, tuple(hidden)
        R, M = len(self.rules), components
        self.register_buffer("rule_parent", torch.tensor([r[0] for r in self.rules]))
        self.register_buffer("rule_types", torch.tensor(self.rules))
        self.register_buffer("can_terminate", torch.as_tensor(can_terminate, dtype=torch.bool))
        self.register_buffer("can_expand", torch.as_tensor(can_expand, dtype=torch.bool))
        self.register_buffer("root_types", torch.as_tensor(root_types, dtype=torch.bool))
        self.rule_logits = torch.nn.Parameter(torch.zeros(R))
        self.term_logits = torch.nn.Parameter(torch.zeros(n_types))
        self.root_logits = torch.nn.Parameter(torch.zeros(n_types))
        self.emb = torch.nn.Parameter(0.1 * torch.randn(n_types, emb_dim))
        # binary: per rule a mixture of linear maps, shared MLP correction with type embeddings
        self.A = torch.nn.Parameter(torch.randn(R, M, 2 * d, d) / math.sqrt(d))
        self.mix_logits = torch.nn.Parameter(torch.zeros(R, M))
        self.log_std = torch.nn.Parameter(torch.full((R, M, 2 * d), math.log(init_std)))
        self.bin_min_std = 0.          # floor added to the binary decoders' stds (composition-noise regulariser)
        self.bin_net = _mlp(d + 3 * emb_dim, M * 2 * d, hidden)
        # terminal: per type linear emission plus shared MLP correction
        self.B = torch.nn.Parameter(torch.randn(n_types, obs_dim, d) / math.sqrt(d))
        self.b = torch.nn.Parameter(torch.zeros(n_types, obs_dim))
        self.term_log_std = torch.nn.Parameter(torch.full((n_types, obs_dim), math.log(init_std)))
        self.term_net = _mlp(d + emb_dim, obs_dim, hidden)
        # created last so that the decoders start from the same weights for either parameterisation
        self.rule_param = rule_param
        if rule_param == "neural":
            # rule, terminal and root scores from symbol embeddings (as in Kim et al.'s neural PCFG): random
            # embeddings break the symmetry between anonymous types and share statistics across rules
            self.gram_emb = torch.nn.Parameter(torch.randn(n_types, gram_dim))
            self.parent_net = torch.nn.Sequential(torch.nn.Linear(gram_dim, gram_dim), torch.nn.ReLU(),
                                                  torch.nn.Linear(gram_dim, gram_dim))
            self.child_net = torch.nn.Sequential(torch.nn.Linear(2 * gram_dim, gram_dim), torch.nn.ReLU(),
                                                 torch.nn.Linear(gram_dim, gram_dim))
            self.term_head = torch.nn.Linear(gram_dim, 1)
            self.root_head = torch.nn.Linear(gram_dim, 1)
        elif rule_param != "free":
            raise ValueError(f"unknown rule parameterisation {rule_param!r}")
        # created last (as the neural rule parameters), so that other parameters keep their seeded init
        # variance-preserving transitions (information bottleneck): each child is sqrt(1 - b) Q x + offset + sqrt(b) e
        # with Q orthogonal and b >= vp_beta_min, so latents keep unit scale and every edge carries a bounded amount
        # of information about its parent. Linear decoders: the correction sees only the type embeddings (a per-rule
        # offset). MLP decoders: each child's mean is sqrt(1 - b) sqrt(d) f / |f| with f = Q x + MLP(x, types), i.e.
        # normalised to the sphere of radius sqrt(d) so that the nonlinear map cannot amplify the signal either
        self.vp_beta_min = vp_beta_min
        self.vp_sphere = vp_beta_min is not None and bool(hidden)
        if vp_beta_min is not None:
            if not 0 < vp_beta_min < 1:
                raise ValueError("vp_beta_min must be in (0, 1)")
            self.vp_skew = torch.nn.Parameter(torch.randn(R, M, 2, d, d))
            # beta = beta_min + (1 - beta_min) sigmoid(raw), starting at the noise level init_std^2 where possible
            b0 = min(max(init_std ** 2, vp_beta_min + 1e-3), 1 - 1e-3)
            self.vp_beta_raw = torch.nn.Parameter(torch.full((R, M, 2), math.log((b0 - vp_beta_min) / (1 - b0))))

    def grammar(self):
        ninf = torch.tensor(-math.inf, dtype=self.rule_logits.dtype, device=self.rule_logits.device)
        # rule probabilities normalised per parent type
        logits, term_logits, root_logits = self.rule_logits, self.term_logits, self.root_logits
        if self.rule_param == "neural":
            e = self.gram_emb
            h = e + self.parent_net(e)                                              # (K, H)
            t, tl, tr = self.rule_types.unbind(-1)
            u = self.child_net(torch.cat([e[tl], e[tr]], -1))                       # (R, H)
            logits = (h[t] * u).sum(-1) / math.sqrt(e.shape[-1])
            term_logits, root_logits = self.term_head(h)[:, 0], self.root_head(h)[:, 0]
        lse = torch.full((self.K,), -math.inf, dtype=logits.dtype, device=logits.device)
        lse = lse.scatter_reduce(0, self.rule_parent, logits, reduce="amax", include_self=True)
        z = torch.zeros(self.K, dtype=logits.dtype, device=logits.device).index_add(
            0, self.rule_parent, (logits - lse[self.rule_parent]).exp())
        rule_logp = logits - lse[self.rule_parent] - z.log()[self.rule_parent]
        # terminal probabilities: free where both are possible, 0 / 1 otherwise
        lt = torch.nn.functional.logsigmoid(term_logits)
        both = self.can_terminate & self.can_expand
        term_logp = torch.where(both, lt, torch.where(self.can_terminate, torch.zeros_like(lt), ninf))
        root = torch.where(self.root_types, root_logits, ninf)
        return TypedGrammar(self.rules, rule_logp, term_logp, torch.log_softmax(root, 0))

    def _vp_parts(self):
        """Orthogonal maps Q (R, M, 2d, d), signal scales sqrt(1 - b) and noise stds sqrt(b) (both (R, M, 2d))."""
        R, M, _, d, _ = self.vp_skew.shape
        Q = torch.linalg.matrix_exp(self.vp_skew - self.vp_skew.transpose(-1, -2)).reshape(R, M, 2 * d, d)
        beta = self.vp_beta_min + (1 - self.vp_beta_min) * torch.sigmoid(self.vp_beta_raw)  # (R, M, 2)
        expand = lambda v: v[..., None].expand(R, M, 2, d).reshape(R, M, 2 * d)
        return Q, expand((1 - beta).clamp_min(0).sqrt()), expand(beta.sqrt())

    def transitions(self):
        """Linear maps ``A`` (R, M, 2d, d) and noise stds (R, M, 2d) of the binary decoders (before the MLP
        correction and ``bin_min_std``)."""
        if self.vp_beta_min is None:
            return self.A, self.log_std.exp()
        Q, sig, std = self._vp_parts()
        return sig[..., None] * Q, std

    def rule_capacity(self):
        """Per rule the information capacity of its two edges in nats, (R,): each child block is a Gaussian channel
        with signal power 1 - b and noise power b per coordinate, i.e. (d / 2) log(1 / b) nats, summed over the two
        children, and the largest over the mixture components (weighting by the prior mixture weights would let a
        rarely chosen but heavily used high-capacity component escape the charge) (variance-preserving transitions
        only; ignores ``bin_min_std``)."""
        if self.vp_beta_min is None:
            raise ValueError("rule capacities need variance-preserving transitions (vp_beta_min)")
        beta = self.vp_beta_min + (1 - self.vp_beta_min) * torch.sigmoid(self.vp_beta_raw)      # (R, M, 2)
        cap = (-0.5 * self.d * torch.log(beta)).sum(-1)                                          # (R, M)
        return cap.amax(-1)

    def _bin_input(self, x):
        # with the linear bottleneck the correction must not see the latent (it would bypass the orthogonal map)
        return torch.zeros_like(x) if self.vp_beta_min is not None and not self.vp_sphere else x

    SPHERE_EPS = 1e-3

    def _sphere(self, f, sig):
        """Sphere-normalised means sqrt(1 - b) sqrt(d) f / |f| per child block, for ``f`` (..., M, 2d) and the
        signal scales sqrt(1 - b) (..., M, 2d)."""
        d = self.d
        fb = f.unflatten(-1, (2, d))
        n = (fb.pow(2).sum(-1, keepdim=True) + self.SPHERE_EPS).sqrt()
        return (sig * math.sqrt(d)) * (fb / n).flatten(-2)

    def binary(self, x, r):
        # r: int, or a 0-dim tensor (also under vmap, hence index_select rather than indexing)
        r = torch.as_tensor(r, device=x.device).reshape(1)
        take = lambda p: p.index_select(0, r)[0]
        A, std = self.transitions()
        e = self.emb.index_select(0, take(self.rule_types)).flatten().expand(*x.shape[:-1], -1)
        corr = self.bin_net(torch.cat([self._bin_input(x), e], -1)).unflatten(-1, A.shape[1:3])
        if self.vp_sphere:
            Q, sig, _ = self._vp_parts()                                        # f = Q x + correction
            means = self._sphere(torch.einsum("mij,...j->...mi", take(Q), x) + corr, take(sig))
        else:
            means = torch.einsum("mij,...j->...mi", take(A), x) + corr
        mix = Categorical(logits=take(self.mix_logits).expand(*x.shape[:-1], -1))
        return MixtureSameFamily(mix, Independent(Normal(means, (self.bin_min_std + take(std)).expand_as(means)), 1))

    def binary_linearise(self, x, r):
        """Means, Jacobians (w.r.t. ``x``), stds and mixture logits of :meth:`binary` for rows ``x`` (N, D) with rule
        indices ``r`` (N,), computed analytically (tanh MLP) rather than by automatic differentiation."""
        N, d = x.shape
        A_all, std_all = self.transitions()
        e = self.emb[self.rule_types[r]].flatten(-2)                            # (N, 3E)
        h = torch.cat([self._bin_input(x), e], -1)
        if self.vp_beta_min is not None and not self.vp_sphere:
            for layer in self.bin_net:                                          # offset only: no Jacobian
                h = layer(h)
            M, O = A_all.shape[1:3]
            A = A_all[r]
            mean = torch.einsum("nmij,nj->nmi", A, x) + h.unflatten(-1, (M, O))
            return mean, A, self.bin_min_std + std_all[r], self.mix_logits[r]
        J = None                                                                # (d h / d x)^T, (N, d, H)
        for layer in self.bin_net:
            if isinstance(layer, torch.nn.Linear):
                W = layer.weight
                J = W[:, :d].T.expand(N, -1, -1) if J is None else J @ W.T     # one large matmul
                h = layer(h)
            elif isinstance(layer, torch.nn.Tanh):
                h = torch.tanh(h)
                J = J * (1 - h ** 2)[:, None, :]
            else:
                raise NotImplementedError(f"binary_linearise supports Linear and Tanh layers, not {layer}")
        M, O = A_all.shape[1:3]
        A = A_all[r]                                                            # (N, M, O, d)
        if self.vp_sphere:
            Q_all, sig_all, _ = self._vp_parts()
            Qr, s_, sd = Q_all[r], sig_all[r], std_all[r]                       # (N, M, O, d), (N, M, O) x 2
            f = torch.einsum("nmij,nj->nmi", Qr, x) + h.unflatten(-1, (M, O))
            jf = Qr + J.transpose(1, 2).unflatten(1, (M, O))                    # (N, M, O, d)
            fb, jb = f.unflatten(-1, (2, d)), jf.unflatten(2, (2, d))           # (N, M, 2, d), (N, M, 2, d, d)
            n2 = fb.pow(2).sum(-1, keepdim=True) + self.SPHERE_EPS
            proj = (torch.eye(d, dtype=x.dtype, device=x.device) - fb[..., :, None] * fb[..., None, :] / n2[..., None]) \
                / n2[..., None].sqrt()                                         # d(f / |f|) / df
            scale = (s_ * math.sqrt(d)).unflatten(-1, (2, d))[..., None]        # (N, M, 2, d, 1)
            jac = (scale * (proj @ jb)).flatten(2, 3)
            return self._sphere(f, s_), jac, self.bin_min_std + sd, self.mix_logits[r]
        mean = torch.einsum("nmij,nj->nmi", A, x) + h.unflatten(-1, (M, O))
        jac = A + J.transpose(1, 2).unflatten(1, (M, O))
        return mean, jac, self.bin_min_std + std_all[r], self.mix_logits[r]

    def terminal(self, x, t):
        e = self.emb[t].expand(*x.shape[:-1], -1)
        mean = x @ self.B[t].T + self.b[t] + self.term_net(torch.cat([x, e], -1))
        return Independent(Normal(mean, self.term_log_std[t].exp().expand_as(mean)), 1)


def parse_rules(text):
    """Rule set from text such as ``"S>NP VP, S>S PP, VP>V NP"``: comma-separated ``parent>left right`` over the PP
    test bed's types (:data:`PP_TYPES`)."""
    out = []
    for item in text.split(","):
        m = re.fullmatch(r"\s*(\w+)\s*>\s*(\w+)\s+(\w+)\s*", item)
        if m is None:
            raise ValueError(f"cannot parse rule {item!r} (expected 'parent>left right')")
        if any(t not in PP_TYPES for t in m.groups()):
            raise ValueError(f"rule {item!r}: types must be among {PP_TYPES}")
        out.append(m.groups())
    if len(set(out)) != len(out):
        raise ValueError("duplicate rules")
    # every type in a rule must derive some word sequence, and so must the root S
    productive, grew = {"NP", "V", "P"}, True
    while grew:
        new = {t for t, lt, rt in out if lt in productive and rt in productive} - productive
        productive, grew = productive | new, bool(new)
    dead = sorted({t for r in out for t in r} - productive)
    if dead or "S" not in productive:
        raise ValueError(f"rule set derives no words from {dead or ['S']}")
    return tuple(out)


def pp_structure(rules=None):
    """The PP test bed's typed structure, with its true rule set or with ``rules`` (triples of type names, e.g. from
    :func:`parse_rules`) over the same types: a competing grammar. Words are always NP, V or P; the root is S."""
    from pp_testbed import RULES
    idx = {t: i for i, t in enumerate(PP_TYPES)}
    if rules is None:
        rules = tuple((t, lt, rt) for t, lt, rt, _ in RULES)
    rules = tuple((idx[t], idx[lt], idx[rt]) for t, lt, rt in rules)
    can_expand = [any(r[0] == i for r in rules) for i in range(len(PP_TYPES))]
    can_terminate = [t in ("NP", "V", "P") for t in PP_TYPES]
    root = [t == "S" for t in PP_TYPES]
    return rules, len(PP_TYPES), can_terminate, can_expand, root


TOY_CLASSES = ("NP", "V", "P")     # word classes of the PP test bed (the types that emit words)


def lexical_structure(K, n_classes=len(TOY_CLASSES), preterminal=False):
    """K phrasal types (never terminals) plus one type per word class (NP, V, P; may terminate or expand, or with
    ``preterminal`` only terminate); all rules over the K + 3 types (with phrasal parents only, if ``preterminal``);
    root phrasal. Leaves are restricted to their word class's type (see :func:`leaf_types`)."""
    T = K + n_classes
    parents = range(K) if preterminal else range(T)
    rules = tuple((t, a, b) for t in parents for a in range(T) for b in range(T))
    return rules, T, [t >= K for t in range(T)], [t < K or not preterminal for t in range(T)], [t < K for t in range(T)]


def leaf_types(model, classes):
    """Per position the allowed leaf type under ``--grammar lexical`` given the words' classes (``None`` otherwise)."""
    if getattr(model, "lexical_k", None) is None or classes is None:
        return None
    return [{model.lexical_k + (TOY_CLASSES.index(c) if isinstance(c, str) else int(c))} for c in classes]


def kmeans(X, k, seed=0, iters=100):
    """Plain k-means (k-means++ initialisation); returns centroids (k, O)."""
    rng = np.random.default_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(-1), 1)
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.array(C)
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(new, C):
            break
        C = new
    return C


def induce_classes(train, k, seed=0):
    """Word classes by k-means on the training words' observations; returns a function y -> class indices."""
    X = torch.cat(train).numpy()
    C = kmeans(X, k, seed)
    return lambda y: ((y.numpy()[:, None] - C[None]) ** 2).sum(-1).argmin(1).tolist()


def select_puns(spec, n, min_len, max_len, rng, max_tries=3000, pun_min=0.3):
    """:func:`ambiguity_testbeds.select` for ``kind="pun"`` (same random draws, same sentences), also returning the
    words' classes."""
    from ambiguity_testbeds import ambiguity_stats
    from pp_testbed import sample_pp
    out = []
    for _ in range(max_tries):
        y, _, types = sample_pp(spec, min_len, max_len, rng, return_types=True)
        st = ambiguity_stats(spec, y)
        if st["p1"] >= pun_min and st["p2"] >= pun_min:
            out.append((y, types))
            if len(out) == n:
                return out
    raise RuntimeError(f"found only {len(out)} puns")


def anonymous_structure(K):
    rules = tuple((t, a, b) for t in range(K) for a in range(K) for b in range(K))
    return rules, K, [True] * K, [True] * K, [True] * K


def build(args, obs_dim):
    if args.grammar == "known":
        struct = pp_structure(parse_rules(args.rules) if args.rules is not None else None)
    elif args.grammar == "lexical":
        struct = lexical_structure(args.n_types, args.induced_classes or len(TOY_CLASSES),
                                   getattr(args, "lexical_preterminal", False))
    else:
        struct = anonymous_structure(args.n_types)
    model = TypedModel(*struct, d=args.latent_dim, obs_dim=obs_dim, components=args.components,
                      hidden=tuple(args.hidden), emb_dim=args.emb_dim, init_std=args.init_std,
                      rule_param=args.rule_param, gram_dim=args.gram_dim, vp_beta_min=args.vp_beta_min)
    model.lexical_k = args.n_types if args.grammar == "lexical" else None
    return model


def tree_spans(tree):
    """Constituent spans (length >= 2) of a tree from :func:`pp_testbed.sample_pp`: nodes ``(span, left, right)``,
    leaves ``(i, i + 1)``."""
    if isinstance(tree[0], int):
        return set()
    span, left, right = tree
    return {tuple(span)} | tree_spans(left) | tree_spans(right)


def parse_curriculum(spec, min_len=1):
    """Stages ``[(max_length, epochs), ...]`` of a curriculum ``'L1:E1,L2:E2,...'`` (validated; ``[]`` if none)."""
    if not spec:
        return []
    stages = []
    for stage in spec.split(","):
        try:
            length, epochs = (int(v) for v in stage.split(":"))
        except ValueError:
            raise ValueError(f"malformed curriculum stage {stage!r} in {spec!r} (expected 'length:epochs')") from None
        if length < min_len or epochs < 0:
            raise ValueError(f"curriculum stage {stage!r}: need length >= --min-len ({min_len}) and epochs >= 0")
        stages.append((length, epochs))
    return stages


def min_std_at(spec, frac):
    """Binary std floor at training progress ``frac`` in [0, 1] for ``--bin-min-std`` 'V' or 'START:END'."""
    parts = [float(v) for v in str(spec).split(":")]
    if len(parts) not in (1, 2) or min(parts) < 0:
        raise ValueError(f"--bin-min-std expects V or START:END with values >= 0, got {spec!r}")
    if len(parts) == 1:
        return parts[0]
    return parts[0] + (parts[1] - parts[0]) * frac


def head_penalty(model):
    """Soft head bias on the binary decoders' linear maps: for every rule and mixture component, the squared distance
    of the closer child map (left or right half of ``A``) to the identity, under a soft minimum, so that one child
    tends to inherit the parent's latent. Mean over rules and components."""
    d = model.d
    A, _ = model.transitions()
    eye = torch.eye(d, dtype=A.dtype, device=A.device)
    dist = torch.stack([(A[:, :, :d] - eye).pow(2).sum((-2, -1)),
                        (A[:, :, d:] - eye).pow(2).sum((-2, -1))], -1)             # (R, M, 2)
    return -torch.logsumexp(-dist, -1).mean()


def curriculum_cap(spec, epoch):
    """Maximum sentence length at ``epoch`` under a curriculum ``'L1:E1,L2:E2,...'`` (``None``: no limit)."""
    start = 0
    for length, epochs in parse_curriculum(spec):
        if epoch < start + epochs:
            return length
        start += epochs
    return None


def init_known(model):
    """Set an anonymous grammar's free logits to the PP grammar (type i = PP_TYPES[i]), as a stability test."""
    from pp_testbed import make_pp_spec
    known, K, _, _, root = pp_structure()
    if (model.rule_param != "free" or model.K < K or model.rules != anonymous_structure(model.K)[0]
            or getattr(model, "lexical_k", None) is not None):
        raise ValueError("--init-known needs --grammar anonymous, --rule-param free and --n-types >= 6")
    spec = make_pp_spec()
    with torch.no_grad():
        model.rule_logits.fill_(-5.)
        for r, (t, tl, tr) in enumerate(model.rules):
            if (t, tl, tr) in known:
                model.rule_logits[r] = 5. + spec.rule_logp[known.index((t, tl, tr))]
        tp = torch.tensor([spec.term_prob[t] for t in PP_TYPES]).clamp(0.01, 0.99)
        model.term_logits.fill_(-5.)
        model.term_logits[:K] = torch.log(tp) - torch.log1p(-tp)
        model.root_logits.fill_(-5.)
        model.root_logits[:K] = torch.tensor([5. if r else -5. for r in root])


RULE_PARAMS = ("rule_logits", "A", "mix_logits", "log_std", "vp_skew", "vp_beta_raw")   # first axis: rule


def init_from_checkpoint(model, path, new_rule_logit=-2.):
    """Start a --grammar known model from another known-grammar checkpoint with a different rule set: rules present in
    both take their parameters from the checkpoint (matched by name), new rules keep their initialisation, with a rule
    logit ``new_rule_logit`` above the parent's strongest inherited one; all other parameters (emissions, embeddings, MLPs) are copied (free rule
    parameterisation only, same dimensions)."""
    ck = torch.load(path, map_location="cpu")
    if "args" not in ck:
        raise ValueError(f"--init-from {path}: not a checkpoint written by --checkpoint")
    src_args = ck["args"]
    if list(src_args.get("hidden", [])) != list(model.hidden):
        raise ValueError(f"--init-from: hidden is {src_args.get('hidden')} in the checkpoint, {list(model.hidden)} here")
    for key, mine in (("vp_beta_min", model.vp_beta_min), ("latent_dim", model.d), ("components", model.A.shape[1]),
                      ("emb_dim", model.emb.shape[1])):
        if src_args.get(key) != mine:
            raise ValueError(f"--init-from: {key} is {src_args.get(key)} in the checkpoint, {mine} here")
    if src_args.get("grammar", "known") != "known" or src_args.get("rule_param", "free") != "free" \
            or model.rule_param != "free":
        raise ValueError("--init-from needs --grammar known checkpoints and models with --rule-param free")
    src_struct = pp_structure(parse_rules(src_args["rules"]) if src_args.get("rules") else None)
    src_rules = [tuple(PP_TYPES[i] for i in r) for r in src_struct[0]]
    dst_rules = [tuple(PP_TYPES[i] for i in r) for r in model.rules]
    state = ck["model"]
    with torch.no_grad():
        for name, p in model.named_parameters():                      # buffers (rule tables) stay as built
            if name not in state:
                continue
            if name.split(".")[0] in RULE_PARAMS:
                for r, rule in enumerate(dst_rules):
                    if rule in src_rules:
                        p[r] = state[name][src_rules.index(rule)]
                    elif name == "rule_logits":     # relative to the parent's strongest inherited rule
                        old = [state[name][src_rules.index(q)] for q in dst_rules if q[0] == rule[0] and q in src_rules]
                        p[r] = (max(old) if old else 0.) + new_rule_logit
            elif p.shape == state[name].shape:
                p.copy_(state[name])
                if name == "term_logits":       # types that could not expand before: (almost) always terminate
                    newly = model.can_expand & model.can_terminate & ~torch.as_tensor(src_struct[3])
                    p[newly] = 5.
            else:
                raise ValueError(f"--init-from: parameter {name} has shape {tuple(state[name].shape)} in the "
                                 f"checkpoint, {tuple(p.shape)} here")


def is_bound(model, y, n_samples, k, iterations, generator, grad=True, allowed=None, classes=None, grammar=None,
             defensive=0.1):
    g = model.grammar() if grammar is None else grammar
    with torch.no_grad():
        _, chart = typed_gaussian_mixture_inside(y, g, model.terminal, model.binary, model.d, n_components=k,
                                                 iterations=iterations, return_chart=True, batched=True,
                                                 allowed_spans=allowed, binary_linearise=model.binary_linearise,
                                                 leaf_types=leaf_types(model, classes))
    return typed_guided_importance_sampling(y, g, model.terminal, model.binary, model.d, n_samples=n_samples,
                                            chart=chart, generator=generator, grad=grad, defensive=defensive)


def anneal_at(temp0, epochs, epoch):
    """Tempering schedule of ``--anneal-temp``: temperature exponent tau rising linearly from ``temp0`` to 1 over
    ``epochs`` epochs, and the proposal's defensive share falling from 0.5 to the usual 0.1 alongside."""
    frac = 1. if epochs <= 0 else min(1., epoch / epochs)
    if frac >= 1:
        return 1., 0.1
    return temp0 + (1 - temp0) * frac, 0.5 + (0.1 - 0.5) * frac


def mirror_spans(spans, n):
    """Map spans of a reversed sequence of length ``n`` back to the original positions."""
    return {(n - k, n - i): v for (i, k), v in spans.items()} if isinstance(spans, dict) else \
        {(n - k, n - i) for (i, k) in spans}


def evaluate(model, spec, data, n_samples, k, iterations, seed=0, classes=None, mirror=False, ref_samples=5000):
    """Test IS log-likelihood and span-marginal error against the exact model (for a warped generator against
    :func:`pp_testbed.reference_pp` with ``ref_samples``); with ``mirror`` the model sees each sentence reversed (as in
    training) and its spans are mapped back before comparison."""
    from pp_testbed import exact_pp, reference_pp
    gen = torch.Generator().manual_seed(seed)
    ref_gen = torch.Generator().manual_seed(seed + 1)
    tot, ex, err, n_obs, tvs, hits, covs = 0., 0., [], 0, [], [], []
    with torch.no_grad():
        g = model.grammar()
    for idx, y_orig in enumerate(data):
        y = y_orig.flip(0) if mirror else y_orig
        cls = classes[idx] if classes else None
        if mirror and cls is not None:
            cls = cls[::-1]
        with torch.no_grad():
            _, chart = typed_gaussian_mixture_inside(y, g, model.terminal, model.binary, model.d, n_components=k,
                                                     iterations=iterations, return_chart=True, batched=True,
                                                     binary_linearise=model.binary_linearise,
                                                     leaf_types=leaf_types(model, cls))
            z, _, spans, _, trees = typed_guided_importance_sampling(y, g, model.terminal, model.binary, model.d,
                                                                     n_samples=n_samples, chart=chart, generator=gen,
                                                                     return_marginals=True, return_trees=True)
        if mirror:
            spans = mirror_spans(spans, len(y))
            trees = {frozenset(mirror_spans(set(tr), len(y))): p for tr, p in trees.items()}
        if spec.warp:
            ref = reference_pp(spec, y_orig, ref_samples, ref_gen)
            ref_trees = ref["tree_posterior"]
        else:
            ref = exact_pp(spec, y_orig)
            ref_trees = ref["tree_log_posterior"]
        tot, ex, n_obs = tot + z.item(), ex + ref["log_likelihood"], n_obs + len(y)
        keys = set(spans) | set(ref["span_marginals"])
        err.append(max(abs(spans.get(s, 0.) - ref["span_marginals"].get(s, 0.)) for s in keys))
        tv, hit, cov = tree_posterior_metrics(trees, ref_trees)
        tvs.append(tv)
        hits.append(hit)
        covs.append(cov)
    return {"is": tot / n_obs, "exact": ex / n_obs, "span_err": float(np.mean(err)), "tree_tv": float(np.mean(tvs)),
            "map_tree_acc": float(np.mean(hits)), "tree_coverage": float(np.mean(covs)),
            "reference_is_estimate": bool(spec.warp)}


def tree_posterior_metrics(model_post, exact_log_post):
    """Distances between the model's posterior over untyped trees (frozenset of non-leaf spans -> prob, as from
    :func:`typed_guided_importance_sampling`) and the exact one (tree -> log prob, as from ``exact_pp``; or, keyed by
    frozensets, probabilities, as from ``reference_pp``): total variation distance, whether the most probable trees
    agree, and the exact posterior mass of the trees that the model's estimate assigns positive probability
    (coverage)."""
    from ambiguity_testbeds import tree_spans
    exact = {}
    for tr, v in exact_log_post.items():
        if isinstance(tr, frozenset):
            exact[tr] = exact.get(tr, 0.) + v
            continue
        key = frozenset(s for s in tree_spans(tr) if s[1] - s[0] > 1)
        exact[key] = exact.get(key, 0.) + math.exp(v)
    keys = set(exact) | set(model_post)
    tv = 0.5 * sum(abs(model_post.get(k, 0.) - exact.get(k, 0.)) for k in keys)
    hit = float(max(model_post, key=model_post.get) == max(exact, key=exact.get))
    cov = sum(p for k, p in exact.items() if model_post.get(k, 0.) > 0)
    return tv, hit, cov


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--grammar", choices=["known", "anonymous", "lexical"], default="known",
                   help="known PP rule set; anonymous K types with all rules; lexical: K phrasal types plus one type "
                        "per word class (NP, V, P), leaves restricted to their class")
    p.add_argument("--rules", default=None,
                   help="--grammar known: use this rule set instead of the true one, e.g. a competing grammar "
                        "'S>NP VP, S>S PP, VP>V NP, NP>NP PP, PP>P NP' (types S VP NP PP V P; words are NP, V or P)")
    p.add_argument("--rule-sparsity", type=float, default=0.,
                   help="mu: sparse Dirichlet prior over each parent's binary rule probabilities with concentration "
                        "1 - mu (log prior -mu sum_r log(p_r + eps), mu in pseudo-counts for the whole training set; "
                        "favours few, sharp rules; 0: off)")
    p.add_argument("--rule-sparsity-eps", type=float, default=1e-3,
                   help="eps of --rule-sparsity (bounds the prior as a rule probability goes to 0)")
    p.add_argument("--rate-penalty", type=float, default=0.,
                   help="lambda: subtract lambda x the expected information capacity (nats) of the edges used, "
                        "per sentence, from the bound (compression pressure; needs --vp-beta-min, whose betas then "
                        "trade capacity against fit)")
    p.add_argument("--lexical-preterminal", action="store_true",
                   help="--grammar lexical: word-class types only emit words (no rules with them as parent), so only "
                        "the phrasal types can build phrases")
    p.add_argument("--n-types", type=int, default=6,
                   help="--grammar anonymous: number of types K; --grammar lexical: number of phrasal types")
    p.add_argument("--dim", type=int, default=4)
    p.add_argument("--latent-dim", type=int, default=4)
    p.add_argument("--noise", type=float, default=0.3)
    p.add_argument("--term-std", type=float, default=0.1)
    p.add_argument("--obj-noise", type=float, default=None,
                   help="noise of the object in VP -> V NP (default --noise): small values keep verb vs object "
                        "attachment ambiguous under strong PP coupling")
    p.add_argument("--head-noise", type=float, default=0.05,
                   help="noise of the head child (VP or NP) in the attaching rules VP -> VP PP, NP -> NP PP")
    p.add_argument("--warp", type=float, default=0.,
                   help="nonlinear generator: alpha of the warp x + alpha tanh(W x) of the parent before each non-head "
                        "child's map (0: linear-Gaussian); references then come from importance sampling with the "
                        "true decoders (--ref-samples)")
    p.add_argument("--warp-scale", type=float, default=2., help="scale of the warp matrices (warp * |scale| < 1)")
    p.add_argument("--ref-samples", type=int, default=5000,
                   help="importance samples per test sentence for the reference of a warped generator")
    p.add_argument("--pp-align", action="store_true",
                   help="NP -> NP PP reads the object's meaning as VP -> VP PP reads the verb phrase's (with "
                        "--obj-noise: verb vs object attachment differ only by the object's own meaning)")
    p.add_argument("--vp-own", type=float, default=0.,
                   help="share of the verb phrase's meaning that is its own, not the sentence's (in [0, 1)): makes verb "
                        "vs sentence attachment of PPs identifiable")
    p.add_argument("--pp-coupling", type=float, default=0.6)
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--max-len", type=int, default=7)
    p.add_argument("--n-train", type=int, default=500)
    p.add_argument("--supervised-fraction", type=float, default=0.,
                   help="fraction of training sentences trained with their gold bracketing (types stay latent); "
                        "the printed train LL then mixes log p(y, T) and log p(y), so compare runs on test LL")
    p.add_argument("--label-seed", type=int, default=0)
    p.add_argument("--curriculum", default=None,
                   help="length curriculum 'L1:E1,L2:E2,...': train only on sentences of length <= L1 for the first "
                        "E1 epochs, then <= L2 for E2 epochs, ..., then on all (train LL then covers only the "
                        "sentences used, so compare runs on test LL)")
    p.add_argument("--bin-min-std", default="0",
                   help="floor added to the binary decoders' stds (composition noise): a value, or START:END to anneal "
                        "linearly over the epochs; evaluation uses the final value")
    p.add_argument("--mlp-penalty", type=float, default=0.,
                   help="L2 penalty on the output layer of the binary decoders' MLP correction (capacity limit)")
    p.add_argument("--vp-beta-min", type=float, default=None,
                   help="variance-preserving binary transitions with per-edge noise fraction >= this value "
                        "(information bottleneck); with MLP decoders the means are normalised to the sphere")
    p.add_argument("--head-penalty", type=float, default=0.,
                   help="weight of a soft head bias: one child's linear map close to the identity (see head_penalty)")
    p.add_argument("--induced-classes", type=int, default=0,
                   help="--grammar lexical: use this many word classes induced by k-means on the training words "
                        "instead of the true classes")
    p.add_argument("--mirror", action="store_true",
                   help="train and evaluate on reversed sentences (spans mapped back): a check for hidden biases")
    p.add_argument("--init-known", action="store_true",
                   help="initialise an anonymous grammar (free logits) to the true PP grammar (stability test)")
    p.add_argument("--anneal-temp", type=float, default=1.,
                   help="deterministic annealing: train on the tempered bound (1/tau) log mean exp(tau log w), tau "
                        "rising linearly from this value to 1 over --anneal-epochs (proposal's defensive share 0.5 -> "
                        "0.1 alongside), so that early on all trees weigh nearly equally; 1: off")
    p.add_argument("--anneal-epochs", type=int, default=10)
    p.add_argument("--print-rules", action="store_true", help="--grammar known: print rule probabilities every epoch")
    p.add_argument("--init-from", default=None,
                   help="start from a --grammar known checkpoint with another rule set (shared rules by name; new "
                        "rules get --new-rule-logit), e.g. to test whether a union grammar stays at or leaves a "
                        "solution")
    p.add_argument("--new-rule-logit", type=float, default=-2.)
    p.add_argument("--init-true", action="store_true",
                   help="start from the generator's parameters (linear model with the true rule set; checks that "
                        "the true solution is a stable optimum of training)")
    p.add_argument("--n-test", type=int, default=50)
    p.add_argument("--pun-test", type=int, default=30)
    p.add_argument("--components", type=int, default=2, help="transition mixture components per rule")
    p.add_argument("--hidden", type=int, nargs="*", default=[64, 64])
    p.add_argument("--emb-dim", type=int, default=8)
    p.add_argument("--rule-param", choices=["free", "neural"], default="free",
                   help="rule/terminal/root probabilities as free logits or from symbol embeddings")
    p.add_argument("--gram-dim", type=int, default=32, help="--rule-param neural: symbol embedding size")
    p.add_argument("--init-std", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-final", type=float, default=1e-3)
    p.add_argument("--is-samples", type=int, default=32)
    p.add_argument("--is-eval-samples", type=int, default=1000)
    p.add_argument("--k-train", type=int, default=4, help="mixture components per (span, type) for training")
    p.add_argument("--k-eval", type=int, default=8)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="data seed")
    p.add_argument("--model-seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--checkpoint", default=None, help="save/resume model, optimiser and RNG state here")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)
    from pp_testbed import make_pp_spec, sample_pp
    rng = np.random.default_rng(args.seed)
    spec = make_pp_spec(dim=args.dim, noise=args.noise, term_std=args.term_std, pp_coupling=args.pp_coupling,
                        vp_own=args.vp_own, obj_noise=args.obj_noise,
                        pp_align=args.pp_align, head_noise=args.head_noise, warp=args.warp,
                        warp_scale=args.warp_scale)
    if args.warp and args.pun_test:     # (span/tree metrics against an IS reference also have a floor above 0)
        raise ValueError("--pun-test selects puns by exact posteriors: use --pun-test 0 with --warp")
    train_trees = [sample_pp(spec, args.min_len, args.max_len, rng, return_types=True) for _ in range(args.n_train)]
    train = [y for y, _, _ in train_trees]
    test_s = [sample_pp(spec, args.min_len, args.max_len, rng, return_types=True) for _ in range(args.n_test)]
    test, test_cls = [y for y, _, _ in test_s], [c for _, _, c in test_s]
    pun_s = select_puns(spec, args.pun_test, args.min_len, args.max_len, rng) if args.pun_test else []
    puns, pun_cls = [y for y, _ in pun_s], [c for _, c in pun_s]
    if args.induced_classes:
        if args.grammar != "lexical":
            raise ValueError("--induced-classes needs --grammar lexical")
        assign = induce_classes(train, args.induced_classes, args.seed)
        gold = [c for _, _, cs in train_trees for c in cs]
        ind = [c for y in train for c in assign(y)]
        purity = sum(max(sum(1 for g, i in zip(gold, ind) if i == j and g == c) for c in TOY_CLASSES)
                     for j in set(ind)) / len(gold)
        print(f"induced {args.induced_classes} word classes, purity w.r.t. the true classes {purity:.3f}", flush=True)
        train_trees = [(y, t, assign(y)) for y, t, _ in train_trees]
        test_cls, pun_cls = [assign(y) for y in test], [assign(y) for y in puns]
    min_std_at(args.bin_min_std, 0.)                   # validate early
    if not 0 < args.anneal_temp <= 1:
        raise ValueError("--anneal-temp must be in (0, 1]")
    if args.anneal_temp < 1 and not 1 <= args.anneal_epochs < args.epochs:
        raise ValueError("--anneal-epochs must be in [1, --epochs - 1] with --anneal-temp < 1")
    if args.lexical_preterminal and args.grammar != "lexical":
        raise ValueError("--lexical-preterminal needs --grammar lexical")
    if args.rule_sparsity < 0 or not args.rule_sparsity_eps > 0:
        raise ValueError("--rule-sparsity must be >= 0 and --rule-sparsity-eps > 0")
    if args.rate_penalty < 0 or (args.rate_penalty > 0 and args.vp_beta_min is None):
        raise ValueError("--rate-penalty must be >= 0 and needs --vp-beta-min")
    if args.rate_penalty > 0 and (min_std_at(args.bin_min_std, 0.) or min_std_at(args.bin_min_std, 1.)):
        raise ValueError("--rate-penalty ignores --bin-min-std (the capacity would be overstated): use one of them")
    if args.rules is not None:
        if args.grammar != "known":
            raise ValueError("--rules needs --grammar known")
        if args.supervised_fraction > 0:
            raise ValueError("--rules cannot be combined with --supervised-fraction (gold trees may be underivable)")
        parse_rules(args.rules)                       # validate early
    if args.mirror and args.grammar == "known":
        raise ValueError("--mirror needs a left/right-symmetric rule set (--grammar anonymous or lexical)")
    stages = parse_curriculum(args.curriculum, args.min_len)
    if any(not any(len(y) <= cap for y in train) for cap, e in stages if e > 0):
        raise ValueError("a curriculum stage admits no training sentence")
    torch.manual_seed(args.model_seed)
    model = build(args, args.dim)
    if args.init_known:
        init_known(model)
    if args.init_from:
        if args.init_true or args.grammar != "known":
            raise ValueError("--init-from needs --grammar known and cannot be combined with --init-true")
        init_from_checkpoint(model, args.init_from, args.new_rule_logit)
    if args.init_true:
        from typed_exact import set_true_params
        if args.grammar != "known" or args.rules is not None or args.hidden or args.latent_dim != args.dim \
                or min_std_at(args.bin_min_std, 0.) != min_std_at(args.bin_min_std, 1.):
            raise ValueError("--init-true needs --grammar known, the true rule set, --hidden (none), "
                             "--latent-dim == --dim and a constant --bin-min-std")
        set_true_params(model, spec, floor=min_std_at(args.bin_min_std, 0.))
    n_sup = int(round(args.supervised_fraction * len(train)))
    labelled = set(np.random.default_rng(args.label_seed).permutation(len(train))[:n_sup].tolist())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.model_seed)
    hist, start, t0 = [], 0, time.time()
    if args.checkpoint and os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint)
        free = ("out", "threads", "checkpoint", "is_eval_samples", "k_eval", "n_test", "pun_test", "ref_samples",
                "print_rules")  # eval/IO only
        old = {"rule_param": "free", "gram_dim": 32, "supervised_fraction": 0., "label_seed": 0,
               "init_known": False, "curriculum": None, "bin_min_std": "0",
               "mlp_penalty": 0., "head_penalty": 0., "vp_beta_min": None, "mirror": False, "induced_classes": 0,
               "rules": None, "rate_penalty": 0., "init_true": False, "vp_own": 0., "obj_noise": None, "pp_align": False, "head_noise": 0.05, "warp": 0., "warp_scale": 2., "ref_samples": 5000, "init_from": None, "new_rule_logit": -2., "anneal_temp": 1., "lexical_preterminal": False, "rule_sparsity": 0., "rule_sparsity_eps": 1e-3,
               "anneal_epochs": 10, **ck["args"]}      # checkpoints from before these options
        if {k: v for k, v in old.items() if k not in free} != {k: v for k, v in vars(args).items()
                                                                       if k not in free}:
            raise ValueError(f"checkpoint {args.checkpoint} is from a different configuration")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        hist, start = ck["hist"], ck["epoch"] + 1
    for epoch in range(start, args.epochs):
        frac = epoch / max(1, args.epochs - 1)
        for grp in opt.param_groups:
            grp["lr"] = args.lr_final + (args.lr - args.lr_final) * 0.5 * (1 + math.cos(math.pi * frac))
        perm = torch.randperm(len(train), generator=gen).tolist()
        model.bin_min_std = min_std_at(args.bin_min_std, frac)
        cap = curriculum_cap(args.curriculum, epoch)
        tau, defensive = anneal_at(args.anneal_temp, args.anneal_epochs, epoch) if args.anneal_temp < 1 else (1., 0.1)
        if cap is not None:
            perm = [i for i in perm if len(train[i]) <= cap]
        tot, n_obs, ess, rate, n_edges = 0., 0, [], 0., 0.
        n_train_words = sum(len(train[i]) for i in perm)    # (the sentences of this epoch, e.g. under a curriculum)
        for b in range(0, len(perm), args.batch_size):
            opt.zero_grad()
            loss, ll, n = 0., 0., 0
            for i in perm[b:b + args.batch_size]:
                allowed = tree_spans(train_trees[i][1]) if i in labelled else None
                y_i, cls_i = train[i], train_trees[i][2]
                if args.mirror:
                    y_i, cls_i = y_i.flip(0), cls_i[::-1]
                    allowed = mirror_spans(allowed, len(y_i)) if allowed is not None else None
                g_i = model.grammar()
                z, lw = is_bound(model, y_i, args.is_samples, args.k_train, args.iterations, gen,
                                 classes=cls_i, allowed=allowed, grammar=g_i, defensive=defensive)
                ll = ll + z.item()
                if tau < 1:     # tempered bound (1 / tau) log mean exp(tau log w): flatter weights over samples/trees
                    loss = loss - (torch.logsumexp(tau * lw, 0) - math.log(len(lw))) / tau
                else:
                    loss = loss - z
                if args.rate_penalty > 0 or model.vp_beta_min is not None:
                    # expected rule counts under the (self-normalised) importance-sampling posterior: the gradient
                    # of the estimate with respect to the log rule probabilities (the proposal is detached)
                    counts = torch.autograd.grad(z, g_i.rule_logp, retain_graph=True, allow_unused=True,
                                                 materialize_grads=True)[0]
                    r_i = (counts * model.rule_capacity()).sum()
                    rate, n_edges = rate + r_i.item(), n_edges + 2 * counts.sum().item()
                    if args.rate_penalty > 0:
                        loss = loss + args.rate_penalty * r_i
                n += len(train[i])
                w = torch.softmax(lw.detach(), 0)
                ess.append(float(1 / (w ** 2).sum() / len(w)))
            obj = loss / n
            if args.rule_sparsity > 0:
                # corpus-level prior, per training word: each batch carries it with weight 1 / (all training words)
                obj = obj + args.rule_sparsity * torch.log(model.grammar().rule_logp.exp()
                                                           + args.rule_sparsity_eps).sum() / n_train_words
            if args.mlp_penalty > 0:
                last = model.bin_net[-1]
                obj = obj + args.mlp_penalty * (last.weight.pow(2).sum() + last.bias.pow(2).sum())
            if args.head_penalty > 0:
                obj = obj + args.head_penalty * head_penalty(model)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            opt.step()
            tot, n_obs = tot + ll, n_obs + n
        hist.append(tot / n_obs)
        rate_txt = f", rate {rate / max(n_edges, 1e-9):.2f} nats/edge" if model.vp_beta_min is not None else ""
        if args.print_rules and args.grammar == "known":
            with torch.no_grad():
                gp = model.grammar().rule_logp.exp()
            rate_txt += " rules " + " ".join(f"{PP_TYPES[t]}>{PP_TYPES[a]}{PP_TYPES[b]}={float(v):.3f}"
                                           for (t, a, b), v in zip(model.rules, gp))
        print(f"epoch {epoch}: train LL/obs {hist[-1]:.3f}{rate_txt}, mean relative ESS {np.mean(ess):.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if args.checkpoint:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "hist": hist,
                        "epoch": epoch, "args": vars(args)}, args.checkpoint + ".tmp")
            os.replace(args.checkpoint + ".tmp", args.checkpoint)
    model.bin_min_std = min_std_at(args.bin_min_std, 1.)
    res = {"test": evaluate(model, spec, test, args.is_eval_samples, args.k_eval, args.iterations,
                            classes=test_cls, mirror=args.mirror, ref_samples=args.ref_samples)}
    if puns:
        res["pun"] = evaluate(model, spec, puns, args.is_eval_samples, args.k_eval, args.iterations,
                              classes=pun_cls, mirror=args.mirror, ref_samples=args.ref_samples)
    for name, r in res.items():
        print(f"{name}: IS LL/obs {r['is']:.3f}, {'reference' if spec.warp else 'exact'} {r['exact']:.3f}, span marginal error {r['span_err']:.3f}, "
              f"tree posterior TV {r['tree_tv']:.3f}, MAP tree accuracy {r['map_tree_acc']:.3f}, "
              f"tree coverage {r['tree_coverage']:.3f}", flush=True)
    with torch.no_grad():
        g = model.grammar()
    if args.grammar == "known":
        print("rule probabilities:", {f"{PP_TYPES[t]}>{PP_TYPES[a]} {PP_TYPES[b]}": round(float(v), 3)
                                      for (t, a, b), v in zip(model.rules, g.rule_logp.exp())}, flush=True)
    else:
        print("rule probabilities (first 20):", [round(float(v), 3) for v in g.rule_logp.exp()][:20], flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "hist": hist, **res}, f, indent=1)
        torch.save(model.state_dict(), os.path.splitext(args.out)[0] + ".pt")


if __name__ == "__main__":
    main()
