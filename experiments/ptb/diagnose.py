"""
Does the trained RBN prefer the gold trees? For each sentence, compute the joint log-likelihood ``log p(Y, T)`` (see
``span_mask`` in :func:`fast_inside.batched_inside`; exact for M=1, moment-matched over mixture components for M>1)
for different trees T: the gold tree
(n-ary nodes binarised to the right, and to the left), the purely right- and left-branching trees, and the RBN's own
max tree; also the (approximate) marginal ``log p(Y)``. Reports averages per word and how often each tree beats the
gold tree.

Usage::

    python diagnose.py <ptb.pkl> <run_dir> [<run_dir> ...]
"""
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch

from common import training_sentences_of_run, load_sentences, Projection, right_branching, left_branching
from model import make_rbn
from fast_inside import batched_inside
from train import batches_by_length


def binarise(spans, n, right=True):
    """Binarise an n-ary tree (set of spans) by adding spans for right- (or left-) branching within each node."""
    spans = set(spans) | {(0, n)} | {(i, i + 1) for i in range(n)}
    out = set(spans)
    for (s, e) in spans:
        # children of (s, e): maximal proper sub-spans
        kids, pos = [], s
        while pos < e:
            nxt = max((b for (a, b) in spans if a == pos and b <= e and (a, b) != (s, e)), default=pos + 1)
            kids.append((pos, nxt))
            pos = nxt
        if len(kids) > 2:
            if right:
                for k in kids[1:-1]:
                    out.add((k[0], e))
            else:
                for k in kids[1:-1]:
                    out.add((s, k[1]))
    return out


def mask(spans_list, n):
    m = torch.zeros(len(spans_list), n + 1, n + 1, dtype=torch.bool)
    for b, spans in enumerate(spans_list):
        for s, e in spans:
            m[b, s, e] = True
    return m


@torch.no_grad()
def diagnose(ptb, run_dir, n_max=2000):
    with open(os.path.join(run_dir, "results.json")) as f:
        a = json.load(f)["args"]
    train = training_sentences_of_run(ptb, a)
    sents = load_sentences(ptb, ["22", "23"], 3, a["eval_max_len"] or a["max_len"])[:n_max]
    with open(a["emb"], "rb") as f:
        proj = Projection(pickle.load(f), train, a["dim"], whiten=a["whiten"], key=a.get("input", "words"))
    rbn = make_rbn(a["dim"], n_components=a["components"], learn_maps=not a["fixed_maps"],
                   diag_cov=not a.get("iso_cov", False), shared_cov=a.get("shared_cov", False), reg=a["reg"])
    rbn.load_state_dict(torch.load(os.path.join(run_dir, "best.pt")))
    X = [proj.sentence(s).astype(np.float64) for s in sents]
    totals, wins, words = defaultdict(float), defaultdict(int), 0
    for batch in batches_by_length(X, 256):
        xb = torch.as_tensor(np.stack([X[i] for i in batch]))
        n = xb.shape[1]
        marginal, max_trees = batched_inside(rbn, xb, return_trees=True)
        trees = dict(
            gold_right=[binarise(sents[i]["spans"], n, True) for i in batch],
            gold_left=[binarise(sents[i]["spans"], n, False) for i in batch],
            right_branching=[right_branching(n) | {(i, i + 1) for i in range(n)} for _ in batch],
            left_branching=[left_branching(n) | {(i, i + 1) for i in range(n)} for _ in batch],
            max_tree=max_trees)
        lls = {"marginal": marginal}
        for k, t in trees.items():
            lls[k] = batched_inside(rbn, xb, span_mask=mask(t, n))
        gold = torch.maximum(lls["gold_right"], lls["gold_left"])
        for k, v in lls.items():
            totals[k] += float(v.sum())
            wins[k] += int((v > gold + 1e-9).sum())
        words += xb.shape[0] * n
    res = {k: dict(ll_per_word=totals[k] / words, frac_better_than_gold=wins[k] / len(sents)) for k in totals}
    return res


def main(ptb, *run_dirs):
    torch.set_default_dtype(torch.float64)
    out = {}
    for d in run_dirs:
        res = diagnose(ptb, d)
        out[os.path.basename(d.rstrip("/"))] = res
        print(os.path.basename(d.rstrip("/")),
              " ".join(f"{k}={v['ll_per_word']:.3f}({v['frac_better_than_gold']:.2f})" for k, v in res.items()),
              flush=True)
    return out


if __name__ == "__main__":
    out = main(*sys.argv[1:])
    with open("diagnose.json" if not os.environ.get("DIAG_OUT") else os.environ["DIAG_OUT"], "w") as f:
        json.dump(out, f, indent=1)
