"""
Shared code for the PTB experiment: data loading, embedding projection, trees, and bracket scores.
"""
import pickle

import numpy as np

TRAIN_SECTIONS = [f"{i:02d}" for i in range(2, 22)]
DEV_SECTIONS = ["22"]
TEST_SECTIONS = ["23"]


def load_sentences(ptb_file, sections, min_len=2, max_len=10):
    with open(ptb_file, "rb") as f:
        data = pickle.load(f)
    return [s for sec in sections for s in data[sec] if min_len <= len(s["words"]) <= max_len]


def training_sentences(ptb_file, min_len, max_len, max_train=None, seed=None, rng=None):
    """
    Training sentences, randomly subsampled to ``max_train`` if given. The subsample is drawn first from
    ``rng`` (or a fresh ``np.random.default_rng(seed)``), so that analysis scripts can reproduce the subsample (and with
    it the PCA projection) of a training run from its stored arguments.
    """
    train = load_sentences(ptb_file, TRAIN_SECTIONS, min_len, max_len)
    if max_train is not None and len(train) > max_train:
        rng = np.random.default_rng(seed) if rng is None else rng
        train = [train[i] for i in sorted(rng.choice(len(train), max_train, replace=False))]
    return train


def training_sentences_of_run(ptb_file, run_args):
    """The training sentences (incl. subsample) of a run, from the ``args`` stored in its ``results.json``."""
    return training_sentences(ptb_file, run_args["min_len"], run_args["max_len"],
                              max_train=run_args.get("max_train"), seed=run_args.get("seed", 0))


class Projection:
    """
    Linear projection of word embeddings to ``dim`` dimensions: PCA on the token-weighted embeddings of the training
    sentences, then a global rescaling so that the projected vectors have unit average variance per dimension
    (``whiten=False``, keeps the relative variances of the principal components) or unit variance in every
    dimension (``whiten=True``). Out-of-vocabulary words get the mean vector (zero after centring).
    """

    def __init__(self, emb, train_sents, dim, whiten=False, key="words"):
        self.emb = emb
        self.key = key
        X = np.stack([emb[w.lower()] for s in train_sents for w in s[key] if w.lower() in emb]).astype(np.float64)
        self.mean = X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.components = Vt[:dim]
        var = (S[:dim] ** 2) / len(X)
        self.explained = float(var.sum() / (S ** 2 / len(X)).sum())
        self.scale = np.sqrt(var) if whiten else np.sqrt(var.mean()) * np.ones(dim)
        self.dim = dim

    def sentence(self, s):
        return self(s[self.key])

    def __call__(self, words):
        X = np.stack([self.emb.get(w.lower(), self.mean) for w in words]).astype(np.float64)
        return ((X - self.mean) @ self.components.T / self.scale).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
# trees as sets of spans
# ----------------------------------------------------------------------------------------------------------------------

def nontrivial(spans, n):
    """Remove spans of length 1 and the whole sentence."""
    return {(s, e) for s, e in spans if e - s > 1 and not (s == 0 and e == n)}


def right_branching(n):
    return {(i, n) for i in range(n)}


def left_branching(n):
    return {(0, i) for i in range(1, n + 1)}


def random_tree(n, rng):
    """Random binary tree by recursively choosing a uniform split point."""
    spans = set()
    stack = [(0, n)]
    while stack:
        s, e = stack.pop()
        spans.add((s, e))
        if e - s > 1:
            k = int(rng.integers(s + 1, e))
            stack += [(s, k), (k, e)]
    return spans


def adjacent_clustering(X):
    """Greedy bottom-up merging of the adjacent pair with the closest (size-weighted mean) embeddings."""
    n = len(X)
    spans = [(i, i + 1) for i in range(n)]
    means = [X[i].astype(np.float64) for i in range(n)]
    out = set(spans)
    while len(spans) > 1:
        i = int(np.argmin([np.linalg.norm(means[j] - means[j + 1]) for j in range(len(means) - 1)]))
        (ls, le), (rs, re) = spans[i], spans[i + 1]
        means[i:i + 2] = [((le - ls) * means[i] + (re - rs) * means[i + 1]) / (re - ls)]
        spans[i:i + 2] = [(ls, re)]
        out.add((ls, re))
    return out


def mbr_tree(log_probs, n):
    """Binary tree maximising the sum of (marginal) node probabilities via CKY, given an (n+1, n+1) array."""
    p = np.exp(np.asarray(log_probs, dtype=np.float64))
    best = np.zeros((n + 1, n + 1))
    split = np.zeros((n + 1, n + 1), dtype=int)
    for span in range(2, n + 1):
        for s in range(n - span + 1):
            e = s + span
            scores = [best[s, k] + best[k, e] for k in range(s + 1, e)]
            k = int(np.argmax(scores))
            best[s, e] = p[s, e] + scores[k]
            split[s, e] = s + 1 + k
    spans, stack = set(), [(0, n)]
    while stack:
        s, e = stack.pop()
        spans.add((s, e))
        if e - s > 1:
            stack += [(s, split[s, e]), (split[s, e], e)]
    return spans


class BracketScore:
    """Unlabelled bracket scores over non-trivial spans: corpus-level and sentence-level (averaged) F1."""

    def __init__(self):
        self.tp = self.n_pred = self.n_gold = 0
        self.sent_f1 = []

    def add(self, gold, pred, n):
        """
        Add a sentence. Trivial spans (single words and the whole sentence) are removed. Sentences without
        non-trivial gold spans (e.g. flat sentences, n=2) count towards corpus precision but are excluded from the
        sentence-level F1 (conventions differ here; others count them with F1 = 0 or 1).
        """
        gold, pred = nontrivial(gold, n), nontrivial(pred, n)
        tp = len(gold & pred)
        self.tp += tp
        self.n_pred += len(pred)
        self.n_gold += len(gold)
        if gold:  # sentence-level F1 only for sentences with non-trivial gold spans
            p = tp / len(pred) if pred else 0.
            r = tp / len(gold)
            self.sent_f1.append(2 * p * r / (p + r) if p + r else 0.)

    def result(self):
        p = self.tp / self.n_pred if self.n_pred else 0.
        r = self.tp / self.n_gold if self.n_gold else 0.
        f = 2 * p * r / (p + r) if p + r else 0.
        return dict(precision=p, recall=r, corpus_f1=f, sentence_f1=float(np.mean(self.sent_f1)),
                    n_sentences=len(self.sent_f1))
