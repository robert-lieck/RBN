"""
Baselines for the PTB experiment: right/left-branching, random binary trees, greedy adjacent clustering of the
projected embeddings (same input as the RBN, no learning), and the binary-tree upper bound.

Usage::

    python baselines.py <ptb.pkl> <emb_dir> <out.json> [max_len]
"""
import json
import os
import pickle
import sys

import numpy as np

from common import (TRAIN_SECTIONS, DEV_SECTIONS, TEST_SECTIONS, load_sentences, Projection, BracketScore,
                    nontrivial, right_branching, left_branching, random_tree, adjacent_clustering)


def oracle_binary(gold, n):
    """A binary tree containing all gold spans (right-binarised), i.e. the best possible binary tree."""
    return set(gold) | {(0, n)}


def score(sents, tree_fn):
    sc = BracketScore()
    for i, s in enumerate(sents):
        n = len(s["words"])
        sc.add(s["spans"], tree_fn(i, s, n), n)
    return sc.result()


def oracle_score(sents):
    """Upper bound: all gold spans recalled, a binary tree has n-2 non-trivial spans."""
    sc = BracketScore()
    for s in sents:
        n = len(s["words"])
        gold = nontrivial(s["spans"], n)
        sc.tp += len(gold)
        sc.n_gold += len(gold)
        sc.n_pred += max(n - 2, 0)
        if gold:
            p, r = len(gold) / (n - 2), 1.
            sc.sent_f1.append(2 * p * r / (p + r))
    return sc.result()


def main(ptb, emb_dir, out, max_len=10):
    max_len = int(max_len)
    train = load_sentences(ptb, TRAIN_SECTIONS, 2, max_len)
    results = {}
    for split, secs in [("dev", DEV_SECTIONS), ("test", TEST_SECTIONS), ("wsj_all", None)]:
        if secs is None:
            secs = [f"{i:02d}" for i in range(25)]
        sents = load_sentences(ptb, secs, 2, max_len)
        r = dict(n=len(sents))
        r["right_branching"] = score(sents, lambda i, s, n: right_branching(n))
        r["left_branching"] = score(sents, lambda i, s, n: left_branching(n))
        rand = [score(sents, lambda i, s, n: random_tree(n, rng))
                for rng in (np.random.default_rng(k) for k in range(10))]
        r["random"] = {k: float(np.mean([x[k] for x in rand])) for k in rand[0]}
        r["oracle_binary"] = oracle_score(sents)
        for emb_name, key, dims in [("w2v", "words", (2, 5, 10, 20, 50)), ("glove", "words", (2, 5, 10, 20, 50)),
                                    ("tags_w2v", "tags", (5, 10, 20))]:
            with open(os.path.join(emb_dir, f"{emb_name}.pkl"), "rb") as f:
                emb = pickle.load(f)
            for dim in dims:
                proj = Projection(emb, train, dim, key=key)
                r[f"adjacent_clustering_{emb_name}_d{dim}"] = score(
                    sents, lambda i, s, n: adjacent_clustering(proj.sentence(s)))
        results[split] = r
        print(split, json.dumps({k: (v["corpus_f1"], v["sentence_f1"]) if isinstance(v, dict) else v
                                 for k, v in r.items()}, indent=1), flush=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
