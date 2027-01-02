"""
The typed RBN without continuous latents: every node carries only its type, so the model is a PCFG with neural rule
probabilities and the inside pass is exact. Two kinds of types are used, as in neural PCFGs (Kim et al. 2019): phrasal
types, which only split, and lexical types, which only emit a word.

Two rule parameterisations:

* ``"full"``: a categorical over all child pairs for each phrasal type, p(B, C | A);
* ``"independent"``: the children are independent given the parent, p(B | A) p(C | A), which is how an RBN transition
  factorises and makes the inside pass linear in the number of child types per parent (Liu et al. 2023).

The inside pass is batched over sentences of equal length and over all spans of equal width. Span marginals and the
best tree are obtained as gradients of the (sum or max) partition function with respect to zero-valued span scores.
"""
import math

import torch
from torch import nn

def _shifted_product(x, m, w, log_w=None, chunk=2 ** 26):
    """``log(exp(x - m) @ w) + m``; with ``log_w`` (double precision), entries too small to be accurate are
    recomputed exactly."""
    out = (torch.exp(x - m) @ w).clamp_min(torch.finfo(x.dtype).tiny).log() + m
    return out if log_w is None else _exact_low(out, x, m, log_w, chunk)


def _accurate_above(x):
    """Log of the smallest shifted product that is accurate to rounding level: all terms are non-negative and each
    factor is at most 1, so a product loses at most the smallest normal number per term (also when subnormal numbers
    are flushed to zero)."""
    return math.log(torch.finfo(x.dtype).tiny) + math.log(x.shape[-1] / torch.finfo(x.dtype).eps)


def _exact_low(out, x, m, log_w, chunk):
    """Replace the entries of ``out`` that are too far below the shift ``m`` by an exact ``logsumexp``."""
    low = (out - m).detach() < _accurate_above(x)
    if not low.any():
        return out
    idx = low.nonzero(as_tuple=True)
    step = max(1, chunk // x.shape[-1])
    batched = log_w.dim() == 3
    exact = torch.cat([torch.logsumexp(
        x[tuple(i[k:k + step] for i in idx[:-1])]
        + (log_w[idx[0][k:k + step], idx[-1][k:k + step]] if batched else log_w[idx[-1][k:k + step]]), -1)
        for k in range(0, idx[0].numel(), step)])
    return out.index_put(idx, exact)


class Weights:
    """Log weights ``(A, S)`` or ``(batch, A, S)`` for :func:`combine`, with their exponentials computed once (per
    inside pass) instead of once per call."""

    def __init__(self, log_w):
        self.log_w, self._w, self._log_w64, self._w64 = log_w, None, None, None
        self.double = False

    @property
    def w(self):
        if self._w is None:
            self._w = self.log_w.exp().transpose(-1, -2)
        return self._w

    @property
    def log_w64(self):
        if self._log_w64 is None:
            self._log_w64 = self.log_w.double()
        return self._log_w64

    @property
    def w64(self):
        if self._w64 is None:
            self._w64 = self.log_w64.exp().transpose(-1, -2)
        return self._w64


def combine(x, log_w, maximise=False, chunk=2 ** 26):
    """``out[..., a] = log sum_s exp(x[..., s] + log_w[a, s])`` (or the max over ``s``) for finite ``x`` of shape
    ``(batch, ..., S)`` with at least three dimensions and non-positive ``log_w`` of shape ``(A, S)`` or
    ``(batch, A, S)``, given as a tensor or as :class:`Weights`.

    The sum is a matrix product of exponentials shifted by the largest entry of ``x``. Rows with entries too small
    relative to that shift to be accurate are recomputed in double precision, and what is too small even there by an
    exact ``logsumexp``. Once most rows of a call needed double precision, later calls with the same
    :class:`Weights` use it directly."""
    cache = log_w if isinstance(log_w, Weights) else Weights(log_w)
    log_w = cache.log_w
    batched = log_w.dim() == 3
    if not maximise:
        m = x.max(-1, keepdim=True).values
        w = cache.w
        if batched:  # matrix product over the last two dimensions of x
            w = w.reshape(w.shape[0], *([1] * (x.dim() - 3)), *w.shape[1:])
        if cache.double and x.dtype != torch.double:
            w64 = cache.w64.reshape(w.shape) if batched else cache.w64
            return _shifted_product(x.double(), m.double(), w64, cache.log_w64, chunk).to(x.dtype)
        out = _shifted_product(x, m, w)
        if x.dtype != torch.double:
            flag = ((out - m).detach() < _accurate_above(x)).any(-1)
            if flag.any():
                cache.double = flag.float().mean().item() > .5
                if batched:  # whole batch elements that have such rows: memory 2 * (x + log_w)
                    sel = flag.flatten(1).any(1).nonzero(as_tuple=True)[0]
                    w64 = cache.w64[sel]
                    w64 = w64.reshape(w64.shape[0], *([1] * (x.dim() - 3)), *w64.shape[1:])
                    redo = _shifted_product(x[sel].double(), m[sel].double(), w64, cache.log_w64[sel], chunk)
                    sub = flag[sel].nonzero(as_tuple=True)
                    out = out.index_put((sel[sub[0]], *sub[1:]), redo[sub].to(x.dtype))
                else:
                    rows = flag.nonzero(as_tuple=True)
                    redo = _shifted_product(x[rows].double(), m[rows].double(), cache.w64, cache.log_w64, chunk)
                    out = out.index_put(rows, redo.to(x.dtype))
        else:
            out = _exact_low(out, x, m, log_w, chunk)
        return out
    if batched:
        log_w = log_w.reshape(log_w.shape[0], *([1] * (x.dim() - 2)), *log_w.shape[1:])
    n_a = log_w.shape[-2]
    step = max(1, chunk // max(1, x.numel()))
    return torch.cat([(x.unsqueeze(-2) + log_w[..., a:a + step, :]).max(-1).values for a in range(0, n_a, step)], -1)


def inside(term, rules, root, span_scores=None, maximise=False):
    """
    Log partition function of a batch of equal-length sentences.

    :param term: ``(batch, n, T)`` finite log probabilities of each word under each lexical type
    :param rules: log rule probabilities over children ordered phrasal types first: either a tensor ``(NT, S, S)`` or
        ``(batch, NT, S, S)`` with ``S = NT + T``, or a pair ``(left, right)`` of tensors ``(NT, S)`` or
        ``(batch, NT, S)`` for independent children
    :param root: ``(NT,)`` or ``(batch, NT)`` log probabilities of the root type
    :param span_scores: optional ``(batch, n, n + 1)`` scores added to span ``[i, j)`` for ``j - i >= 2``
    :param maximise: replace all sums by maxima (score of the best tree)
    :return: ``(batch,)``
    """
    batch, n, n_t = term.shape
    independent = isinstance(rules, (tuple, list))
    n_nt = rules[0].shape[-2] if independent else rules.shape[-3]
    if n == 1:
        raise ValueError("sentences of length 1 have no phrasal root")

    def reduce(x, dim):
        return x.max(dim).values if maximise else torch.logsumexp(x, dim)

    blocks = {}

    def block(r, *key):
        if key not in blocks:
            lo_l, hi_l, lo_r, hi_r = key
            blocks[key] = Weights(r[..., lo_l:hi_l, lo_r:hi_r].flatten(-2))
        return blocks[key]

    s = n_nt + n_t
    if independent:
        left, right = rules
        lex_l, lex_r, phr_l, phr_r = (Weights(r) for r in (left[..., n_nt:], right[..., n_nt:],
                                                           left[..., :n_nt], right[..., :n_nt]))
        # messages from a child span to its parent type, for a left child and for a right child
        msg_l = {1: combine(term, lex_l, maximise)}
        msg_r = {1: combine(term, lex_r, maximise)}
    else:
        diag = {1: term}
    beta = None
    for w in range(2, n + 1):
        m = n - w + 1
        if independent:
            beta = reduce(torch.stack([msg_l[k][:, :m] + msg_r[w - k][:, k:k + m] for k in range(1, w)], 2), 2)
        else:
            parts = []
            if w == 2:
                pairs = diag[1][:, :m].unsqueeze(-1) + diag[1][:, 1:1 + m].unsqueeze(-2)
                parts.append(combine(pairs.flatten(-2), block(rules, n_nt, s, n_nt, s), maximise))
            else:
                pairs = diag[1][:, :m].unsqueeze(-1) + diag[w - 1][:, 1:1 + m].unsqueeze(-2)
                parts.append(combine(pairs.flatten(-2), block(rules, n_nt, s, 0, n_nt), maximise))
                pairs = diag[w - 1][:, :m].unsqueeze(-1) + diag[1][:, w - 1:w - 1 + m].unsqueeze(-2)
                parts.append(combine(pairs.flatten(-2), block(rules, 0, n_nt, n_nt, s), maximise))
                if w > 3:
                    pairs = reduce(torch.stack([diag[k][:, :m].unsqueeze(-1) + diag[w - k][:, k:k + m].unsqueeze(-2)
                                                for k in range(2, w - 1)], 2), 2)
                    parts.append(combine(pairs.flatten(-2), block(rules, 0, n_nt, 0, n_nt), maximise))
            beta = reduce(torch.stack(parts, 0), 0)
        if span_scores is not None:
            i = torch.arange(m, device=term.device)
            beta = beta + span_scores[:, i, i + w].unsqueeze(-1)
        if independent:
            if w < n:
                msg_l[w] = combine(beta, phr_l, maximise)
                msg_r[w] = combine(beta, phr_r, maximise)
        else:
            diag[w] = beta
    return reduce(beta[:, 0] + root, -1)


def span_marginals(term, rules, root, maximise=False):
    """Log partition function ``(batch,)`` and posterior span probabilities ``(batch, n, n + 1)`` (for
    ``maximise=True``: score and span indicators of the best tree)."""
    batch, n, _ = term.shape
    with torch.enable_grad():
        scores = torch.zeros(batch, n, n + 1, dtype=term.dtype, device=term.device, requires_grad=True)
        z = inside(term, rules, root, span_scores=scores, maximise=maximise)
        grad, = torch.autograd.grad(z.sum(), scores)
    return z.detach(), grad


def mbr_trees(marg):
    """Spans (width >= 2) of the binary trees maximising the summed span marginals ``marg`` ``(batch, n, n + 1)``."""
    marg = marg.detach().cpu().double()
    batch, n, _ = marg.shape
    best = torch.zeros(batch, n, n + 1, dtype=torch.double)
    split = torch.zeros(batch, n, n + 1, dtype=torch.long)
    for w in range(2, n + 1):
        i = torch.arange(n - w + 1)
        cand = torch.stack([best[:, i, i + k] + best[:, i + k, i + w] for k in range(1, w)], -1)
        value, arg = cand.max(-1)
        best[:, i, i + w] = value + marg[:, i, i + w]
        split[:, i, i + w] = arg + 1
    out = []
    for b in range(batch):
        spans, stack = set(), [(0, n)]
        while stack:
            i, j = stack.pop()
            if j - i >= 2:
                spans.add((i, j))
                k = i + int(split[b, i, j])
                stack += [(i, k), (k, j)]
        out.append(spans)
    return out


class Residual(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())

    def forward(self, x):
        return self.net(x) + x


def mlp(dim, out, extra=0):
    return nn.Sequential(nn.Linear(dim + extra, dim), Residual(dim), Residual(dim), nn.Linear(dim, out))


class DiscreteTypedRBN(nn.Module):
    """
    Typed RBN with ``n_phrasal`` splitting types and ``n_lexical`` word-emitting types and no continuous latents at
    the nodes. All probabilities are computed from type embeddings (Kim et al. 2019): the emission and root
    distributions by residual networks and the rules by a linear map of the parent embedding (``rules="full"``).
    With ``rules="independent"`` the parameterisation is that of Liu et al. (2023): one embedding per type, shared
    by its roles as parent and as child; the two child distributions are inner products of transformed child and
    parent embeddings, the root distribution an inner product with a start embedding, and the emissions an inner
    product of transformed type embeddings with word embeddings.

    With ``latent_dim > 0`` the sentence has one continuous latent with a standard normal prior, which is appended
    to the type embeddings, so all nodes share it (the compound PCFG of Kim et al.). It is inferred by an amortised
    Gaussian posterior (a bidirectional LSTM over the words with max pooling), and the model returns the evidence
    lower bound instead of the log likelihood.
    """

    def __init__(self, vocab, n_phrasal=30, n_lexical=60, dim=256, rules="full", latent_dim=0, encoder_dim=512):
        super().__init__()
        if rules not in ("full", "independent"):
            raise ValueError(f"unknown rule parameterisation '{rules}'")
        self.vocab, self.n_phrasal, self.n_lexical, self.rules = vocab, n_phrasal, n_lexical, rules
        self.latent_dim = latent_dim
        s = n_phrasal + n_lexical
        self.start = nn.Parameter(torch.randn(1, dim))
        if rules == "full":
            self.lexical = nn.Parameter(torch.randn(n_lexical, dim))
            self.phrasal = nn.Parameter(torch.randn(n_phrasal, dim))
            self.emit = mlp(dim, vocab, latent_dim)
            self.root = mlp(dim, n_phrasal, latent_dim)
            self.rule = nn.Linear(dim + latent_dim, s * s)
        else:
            if latent_dim:
                raise ValueError("the sentence latent is only available with rules='full'")
            self.types = nn.Parameter(torch.randn(s, dim))  # phrasal types first
            self.words = nn.Parameter(torch.randn(dim, vocab))
            self.emit = nn.Sequential(nn.Linear(dim, dim), Residual(dim), Residual(dim), Residual(dim))
            self.left = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
            self.right = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
            self.parent = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        if latent_dim:
            self.word = nn.Embedding(vocab, encoder_dim)
            self.lstm = nn.LSTM(encoder_dim, encoder_dim, bidirectional=True, batch_first=True)
            self.posterior = nn.Linear(2 * encoder_dim, 2 * latent_dim)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def grammar(self, z=None):
        """Log probabilities: emissions ``(T, V)``, rules (see :func:`inside`) and root ``(NT,)``; with a leading
        batch dimension for a ``(batch, latent_dim)`` sentence latent ``z``."""
        s = self.n_phrasal + self.n_lexical
        if self.rules == "independent":
            phrasal, lexical = self.types[:self.n_phrasal], self.types[self.n_phrasal:]
            emit = ((self.emit(lexical) + lexical) @ self.words).log_softmax(-1)
            root = (self.start @ phrasal.T).log_softmax(-1).squeeze(0)
            parent = self.parent(phrasal) + phrasal
            rules = ((parent @ (self.left(self.types) + self.types).T).log_softmax(-1),
                     (parent @ (self.right(self.types) + self.types).T).log_softmax(-1))
            return emit, rules, root
        lexical, phrasal, start = self.lexical, self.phrasal, self.start
        if self.latent_dim:
            if z is None:
                raise ValueError("a model with a sentence latent needs its value")

            def with_latent(e):
                return torch.cat([e.expand(z.shape[0], *e.shape), z.unsqueeze(1).expand(-1, e.shape[0], -1)], -1)
            lexical, phrasal, start = with_latent(lexical), with_latent(phrasal), with_latent(start)
        emit = self.emit(lexical).log_softmax(-1)
        root = self.root(start).log_softmax(-1).squeeze(-2)
        rules = self.rule(phrasal).log_softmax(-1).unflatten(-1, (s, s))
        return emit, rules, root

    def infer(self, words):
        """Mean and log variance ``(batch, latent_dim)`` of the approximate posterior of the sentence latent."""
        hidden, _ = self.lstm(self.word(words))
        return self.posterior(hidden.max(1).values).chunk(2, -1)

    def charts(self, words, sample=False):
        """Word scores, rules and root for :func:`inside`, and the KL divergence ``(batch,)`` of the approximate
        posterior of the sentence latent from its prior. The latent is sampled or set to the posterior mean."""
        if not self.latent_dim:
            emit, rules, root = self.grammar()
            return emit.T[words], rules, root, torch.zeros(words.shape[0], device=words.device)
        mean, log_var = self.infer(words)
        kl = -.5 * (log_var - mean ** 2 - log_var.exp() + 1).sum(-1)
        z = mean + (.5 * log_var).exp() * torch.randn_like(mean) if sample else mean
        emit, rules, root = self.grammar(z)
        term = emit.gather(-1, words.unsqueeze(1).expand(-1, self.n_lexical, -1)).transpose(1, 2)
        return term, rules, root, kl

    def forward(self, words):
        """Log likelihood ``(batch,)`` of a ``(batch, n)`` tensor of word indices. With a sentence latent it is
        replaced by a single-sample evidence lower bound in training mode and, in evaluation mode, by the same
        expression with the latent at its posterior mean (as in Kim et al.'s evaluation; not a bound)."""
        term, rules, root, kl = self.charts(words, sample=self.training)
        return inside(term, rules, root) - kl

    @torch.no_grad()
    def parse(self, words, method="viterbi"):
        """Log likelihood (as :meth:`forward` in evaluation mode) and predicted spans
        (width >= 2, end exclusive) for each sentence: the best tree (``"viterbi"``) or the tree with the largest
        summed span marginals (``"mbr"``)."""
        term, rules, root, kl = self.charts(words)
        if method == "mbr":
            z, marg = span_marginals(term, rules, root)
            return z - kl, mbr_trees(marg)
        if method != "viterbi":
            raise ValueError(f"unknown decoding method '{method}'")
        z = inside(term, rules, root)
        _, best = span_marginals(term, rules, root, maximise=True)
        return z - kl, [{(i, j) for i, j in (best[b] > 0.5).nonzero().tolist()} for b in range(best.shape[0])]
