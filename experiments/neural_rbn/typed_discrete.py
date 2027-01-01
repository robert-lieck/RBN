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
import torch
from torch import nn

def combine(x, log_w, maximise=False, chunk=2 ** 26):
    """``out[..., a] = log sum_s exp(x[..., s] + log_w[a, s])`` (or the max over ``s``) for finite ``x`` of shape
    ``(batch, ..., S)`` with at least three dimensions and ``log_w`` of shape ``(A, S)`` or ``(batch, A, S)``.

    The sum is a matrix product of exponentials shifted by the largest entry of ``x``; entries that are too small
    relative to that shift to be accurate are recomputed exactly."""
    batched = log_w.dim() == 3
    if not maximise:
        m = x.max(-1, keepdim=True).values
        w = log_w.exp().transpose(-1, -2)
        if batched:  # matrix product over the last two dimensions of x
            w = w.reshape(w.shape[0], *([1] * (x.dim() - 3)), *w.shape[1:])
        prod = torch.exp(x - m) @ w
        out = prod.clamp_min(torch.finfo(x.dtype).tiny).log() + m
        low = prod < torch.finfo(x.dtype).tiny ** .5  # no cancellation: only underflowing terms lose accuracy
        if low.any():
            idx = low.nonzero(as_tuple=True)
            step = max(1, chunk // x.shape[-1])
            exact = torch.cat([torch.logsumexp(
                x[tuple(i[k:k + step] for i in idx[:-1])]
                + (log_w[idx[0][k:k + step], idx[-1][k:k + step]] if batched else log_w[idx[-1][k:k + step]]), -1)
                for k in range(0, idx[0].numel(), step)])
            out = out.index_put(idx, exact)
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

    def block(r, lo_l, hi_l, lo_r, hi_r):
        return r[..., lo_l:hi_l, lo_r:hi_r].flatten(-2)

    s = n_nt + n_t
    if independent:
        left, right = rules
        # messages from a child span to its parent type, for a left child and for a right child
        msg_l = {1: combine(term, left[..., n_nt:], maximise)}
        msg_r = {1: combine(term, right[..., n_nt:], maximise)}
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
                msg_l[w] = combine(beta, left[..., :n_nt], maximise)
                msg_r[w] = combine(beta, right[..., :n_nt], maximise)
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


def mlp(dim, out):
    return nn.Sequential(nn.Linear(dim, dim), Residual(dim), Residual(dim), nn.Linear(dim, out))


class DiscreteTypedRBN(nn.Module):
    """
    Typed RBN with ``n_phrasal`` splitting types and ``n_lexical`` word-emitting types and no continuous latents. All
    probabilities are computed from type embeddings (Kim et al. 2019): the emission and root distributions by residual
    networks, the rules by a linear map of the parent embedding (``rules="full"``) or by one network per child side
    scored against child embeddings (``rules="independent"``).
    """

    def __init__(self, vocab, n_phrasal=30, n_lexical=60, dim=256, rules="full"):
        super().__init__()
        if rules not in ("full", "independent"):
            raise ValueError(f"unknown rule parameterisation '{rules}'")
        self.vocab, self.n_phrasal, self.n_lexical, self.rules = vocab, n_phrasal, n_lexical, rules
        s = n_phrasal + n_lexical
        self.lexical = nn.Parameter(torch.randn(n_lexical, dim))
        self.phrasal = nn.Parameter(torch.randn(n_phrasal, dim))
        self.start = nn.Parameter(torch.randn(1, dim))
        self.emit = mlp(dim, vocab)
        self.root = mlp(dim, n_phrasal)
        if rules == "full":
            self.rule = nn.Linear(dim, s * s)
        else:
            self.left = nn.Sequential(nn.Linear(dim, dim), Residual(dim))
            self.right = nn.Sequential(nn.Linear(dim, dim), Residual(dim))
            self.child = nn.Parameter(torch.randn(s, dim))
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def grammar(self):
        """Log probabilities: emissions ``(T, V)``, rules (see :func:`inside`) and root ``(NT,)``."""
        s = self.n_phrasal + self.n_lexical
        emit = self.emit(self.lexical).log_softmax(-1)
        root = self.root(self.start).log_softmax(-1).squeeze(0)
        if self.rules == "full":
            rules = self.rule(self.phrasal).log_softmax(-1).view(self.n_phrasal, s, s)
        else:
            rules = ((self.left(self.phrasal) @ self.child.T).log_softmax(-1),
                     (self.right(self.phrasal) @ self.child.T).log_softmax(-1))
        return emit, rules, root

    def charts(self, words):
        emit, rules, root = self.grammar()
        return emit.T[words], rules, root

    def forward(self, words):
        """Log likelihood ``(batch,)`` of a ``(batch, n)`` tensor of word indices."""
        return inside(*self.charts(words))

    @torch.no_grad()
    def parse(self, words, method="viterbi"):
        """Log likelihood and predicted spans (width >= 2, end exclusive) for each sentence: the best tree
        (``"viterbi"``) or the tree with the largest summed span marginals (``"mbr"``)."""
        term, rules, root = self.charts(words)
        if method == "mbr":
            z, marg = span_marginals(term, rules, root)
            return z, mbr_trees(marg)
        if method != "viterbi":
            raise ValueError(f"unknown decoding method '{method}'")
        z = inside(term, rules, root)
        _, best = span_marginals(term, rules, root, maximise=True)
        return z, [{(i, j) for i, j in (best[b] > 0.5).nonzero().tolist()} for b in range(best.shape[0])]
