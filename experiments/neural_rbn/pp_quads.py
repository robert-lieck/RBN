"""
PP-attachment quadruples for typed RBNs
=======================================

Quadruples ``(v, n1, p, n2)`` with their attachment (``V`` or ``N``) in the RRR format (``id v n1 p n2 label`` per
line), observed through fixed word embeddings (a pickled ``{word: vector}`` dict, PCA-projected to ``obs_dim``; see
:class:`typed_pp_real.Embedder`). Each quadruple has exactly two analyses under the grammar of
:func:`typed_pp_real.quad_structure`: verb attachment ``[[v n1] [p n2]]`` and noun attachment ``[v [n1 [p n2]]]``.

Besides the loader this module holds what the evaluation reads the model against: the attachment metrics (accuracy,
log loss, expected calibration error) and two baselines computed from the same training data, the most frequent
attachment per preposition and a logistic regression on the same embedding features.
"""
import pickle

import numpy as np
import torch

from typed_pp_real import NOUN_SPANS, VERB_SPANS, Embedder, load_quads, quad_structure  # noqa: F401 (re-export)

CANDIDATES = (VERB_SPANS, NOUN_SPANS)      # candidate analyses, in the order of the labels below
LABELS = ("V", "N")


def load(train_path, test_path, embeddings, obs_dim, n_train=None, n_test=None, dev_path=None, n_dev=None):
    """
    Load and embed quadruples as lists of dicts with ``words``, ``y`` (tensor ``(4, obs_dim)``), ``cands``
    (the two candidate span sets) and ``gold`` (index into ``cands``); returns ``(train, dev, test)``.
    """
    train_q = load_quads(train_path, n_train)
    test_q = load_quads(test_path, n_test)
    dev_q = load_quads(dev_path, n_dev) if dev_path else []
    with open(embeddings, "rb") as f:
        vectors = pickle.load(f)
    emb = Embedder(vectors, [w for ws, _ in train_q for w in ws], obs_dim)

    def enc(qs):
        return [{"words": ws, "y": emb(ws).to(torch.get_default_dtype()), "cands": CANDIDATES,
                 "gold": LABELS.index(lab)} for ws, lab in qs]

    return enc(train_q), enc(dev_q), enc(test_q)


def attachment_metrics(probs, gold, n_bins=10):
    """
    Accuracy, mean log loss (nats) and expected calibration error of predicted distributions over candidate analyses
    (``probs``: array ``(n, C)``; ``gold``: indices). ECE uses ``n_bins`` equal-width bins of the top probability.
    """
    probs, gold = np.asarray(probs, dtype=float), np.asarray(gold)
    top = probs.argmax(1)
    conf = probs.max(1)
    correct = top == gold
    p_gold = np.clip(probs[np.arange(len(gold)), gold], 1e-12, 1.)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = sum(abs(correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(n_bins) if (bins == b).any())
    return {"accuracy": float(correct.mean()), "log_loss": float(-np.log(p_gold).mean()), "ece": float(ece)}


def preposition_majority(train, test):
    """Most frequent training attachment per preposition (overall majority for unseen prepositions; ties to noun
    attachment), as probabilities smoothed with add-one counts."""
    counts = {}
    for it in train:
        counts.setdefault(it["words"][2], np.ones(len(LABELS)))[it["gold"]] += 1
    overall = np.ones(len(LABELS)) + np.bincount([it["gold"] for it in train], minlength=len(LABELS))
    probs = [counts.get(it["words"][2], overall) for it in test]
    tie = np.zeros(len(LABELS))
    tie[LABELS.index("N")] = 1e-9       # exact ties go to noun attachment (as in typed_pp_real.baselines)
    probs = [c + tie for c in probs]
    probs = np.stack([c / c.sum() for c in probs])
    return attachment_metrics(probs, [it["gold"] for it in test])


def logistic_regression(train, test, l2=1e-3, steps=500):
    """Logistic regression on the concatenated embedded words (the model's own observations), L2-regularised, fitted
    by L-BFGS."""
    X = torch.stack([it["y"].reshape(-1) for it in train]).double()
    t = torch.tensor([it["gold"] for it in train], dtype=torch.long)
    W = torch.zeros(X.shape[1], len(LABELS), dtype=torch.float64, requires_grad=True)
    b = torch.zeros(len(LABELS), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ W + b, t) + l2 * W.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    Xt = torch.stack([it["y"].reshape(-1) for it in test]).double()
    with torch.no_grad():
        probs = torch.softmax(Xt @ W + b, 1).numpy()
    return attachment_metrics(probs, [it["gold"] for it in test])
