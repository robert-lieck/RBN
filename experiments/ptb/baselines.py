"""
Baselines for the PTB experiment: right/left-branching, random binary trees, greedy adjacent clustering of the
projected embeddings (same input as the RBN, no learning), and the binary-tree upper bound.

Usage::

    python baselines.py <ptb.pkl> <emb_dir> <out.json> [max_len]

``max_len`` is 10 by default; ``all`` evaluates sentences of all lengths (the standard test set of recent work: all of
section 23). Training sentences for the projection are then limited to length 40.
"""
import json
import os
import pickle
import sys

import numpy as np

from common import (TRAIN_SECTIONS, DEV_SECTIONS, TEST_SECTIONS, load_sentences, Projection, BracketScore,
                    binarize, right_branching, left_branching, random_tree, adjacent_clustering)


def score(sents, tree_fn):
    sc = BracketScore()
    for i, s in enumerate(sents):
        n = len(s["words"])
        sc.add(s["spans"], tree_fn(i, s, n), n, root_unary=s.get("root_unary", False))
    return sc.result()


def oracle_score(sents):
    """Upper bound for binary trees: the gold tree, binarized (all gold spans recalled)."""
    return score(sents, lambda _i, s, n: binarize(s["spans"], n))


def main(ptb, emb_dir, out, max_len=10):
    max_len = None if max_len == "all" else int(max_len)
    train = load_sentences(ptb, TRAIN_SECTIONS, 2, 40 if max_len is None else max_len)
    results = {}
    for split, secs in [("dev", DEV_SECTIONS), ("test", TEST_SECTIONS), ("wsj_all", None)]:
        if secs is None:
            secs = [f"{i:02d}" for i in range(25)]
        sents = load_sentences(ptb, secs, 2, max_len)
        r = dict(n=len(sents))
        r["right_branching"] = score(sents, lambda _i, _s, n: right_branching(n))
        r["left_branching"] = score(sents, lambda _i, _s, n: left_branching(n))
        rand = [score(sents, lambda _i, _s, n: random_tree(n, rng))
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
                    sents, lambda _i, s, _n: adjacent_clustering(proj.sentence(s)))
        results[split] = r
        print(split, json.dumps({k: (v["corpus_f1"], v["sentence_f1"], v["sentence_f1_kim"]) if isinstance(v, dict) else v
                                 for k, v in r.items()}, indent=1), flush=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
