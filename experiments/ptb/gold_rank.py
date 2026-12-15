"""
Where do the gold trees rank under the model? For short sentences (n <= 8) compute the exact ``log p(Y, T)`` of all
binary trees (``M = 1``) and report, averaged over sentences, the percentile of the gold tree (best of its right/left
binarisations) and of the right-/left-branching trees among all trees (0.5 = like a random tree, 1 = the model's
favourite), and the posterior probability of the gold tree relative to a uniform distribution over trees.

Usage::

    python gold_rank.py <ptb.pkl> <out.json> <run_dir> [<run_dir> ...]
"""
import json
import math
import os
import sys

import numpy as np
import torch

from common import right_branching, left_branching, load_sentences
from diagnose import binarise
from exact import tree_log_likelihoods
from mbr_eval import load


@torch.no_grad()
def gold_rank(ptb, run_dir, max_len=8):
    rbn, _, proj = load(ptb, run_dir)
    if rbn._cell._transitions[1].left_inv_maps.shape[0] != 1:
        return None
    sents = load_sentences(ptb, ["22", "23"], 3, max_len)
    stats = {k: [] for k in ("gold", "right_branching", "left_branching")}
    gold_post_ratio = []
    for n in range(3, max_len + 1):
        ss = [s for s in sents if len(s["words"]) == n]
        if not ss:
            continue
        X = torch.as_tensor(np.stack([proj.sentence(s).astype(np.float64) for s in ss]))
        lls, trees = tree_log_likelihoods(rbn, X)
        index = {frozenset(t): i for i, t in enumerate(trees)}
        leaves = {(i, i + 1) for i in range(n)}
        for b, s in enumerate(ss):
            ll = lls[b]
            T = len(trees)
            def pct(t):
                v = ll[index[frozenset(t)]]
                return float(((ll < v).sum() + 0.5 * ((ll == v).sum() - 1)) / (T - 1))
            g = max([binarise(s["spans"], n, True), binarise(s["spans"], n, False)],
                    key=lambda t: float(ll[index[frozenset(t)]]))
            stats["gold"].append(pct(g))
            stats["right_branching"].append(pct(right_branching(n) | leaves))
            stats["left_branching"].append(pct(left_branching(n) | leaves))
            post = torch.softmax(ll, 0)[index[frozenset(g)]]
            gold_post_ratio.append(float(torch.log(post * T)))
    res = {f"{k}_percentile": float(np.mean(v)) for k, v in stats.items()}
    res["gold_log_posterior_vs_uniform"] = float(np.mean(gold_post_ratio))
    res["n_sentences"] = len(stats["gold"])
    return res


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    ptb, out, *runs = sys.argv[1:]
    results = {}
    for r in runs:
        res = gold_rank(ptb, r)
        results[os.path.basename(r.rstrip("/"))] = res
        print(os.path.basename(r.rstrip("/")), json.dumps(res), flush=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
