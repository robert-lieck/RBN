"""
MBR trees (maximising the sum of marginal node probabilities from rbnet's approximate outside pass) for a trained run,
on all WSJ sentences up to the run's evaluation length, in chunks (for a Slurm array).

Usage::

    python mbr_eval.py <ptb.pkl> <run_dir> <chunk> <n_chunks>      # writes <run_dir>/mbr_<chunk>.pkl
    python mbr_eval.py <ptb.pkl> <run_dir> combine <n_chunks>       # writes <run_dir>/mbr_wsj_all.json
"""
import json
import os
import pickle
import sys

import numpy as np
import torch

from common import (training_sentences_of_run, load_sentences, Projection, BracketScore, mbr_tree, right_branching,
                    left_branching)
from model import make_rbn


def load(ptb, run_dir):
    with open(os.path.join(run_dir, "results.json")) as f:
        a = json.load(f)["args"]
    train = training_sentences_of_run(ptb, a)
    sents = load_sentences(ptb, [f"{i:02d}" for i in range(25)], 2, a["eval_max_len"] or a["max_len"])
    with open(a["emb"], "rb") as f:
        proj = Projection(pickle.load(f), train, a["dim"], whiten=a["whiten"], key=a.get("input", "words"))
    rbn = make_rbn(a["dim"], n_components=a["components"], learn_maps=not a["fixed_maps"],
                   diag_cov=not a.get("iso_cov", False), shared_cov=a.get("shared_cov", False), reg=a["reg"])
    rbn.load_state_dict(torch.load(os.path.join(run_dir, "best.pt")))
    return rbn, sents, proj


def main(ptb, run_dir, chunk, n_chunks):
    torch.set_default_dtype(torch.float64)
    n_chunks = int(n_chunks)
    rbn, sents, proj = load(ptb, run_dir)
    if chunk == "combine":
        trees = {}
        for c in range(n_chunks):
            with open(os.path.join(run_dir, f"mbr_{c}.pkl"), "rb") as f:
                trees.update(pickle.load(f))
        res = {}
        sc, rb, lb = BracketScore(), BracketScore(), BracketScore()
        failed = 0
        for i, s in enumerate(sents):
            n = len(s["words"])
            if trees.get(i) is None:
                failed += 1
                continue
            sc.add(s["spans"], trees[i], n, root_unary=s.get("root_unary", False))
            rb.add(right_branching(n), trees[i], n)
            lb.add(left_branching(n), trees[i], n)
        res = dict(**sc.result(), sim_right_branching=rb.result()["corpus_f1"],
                   sim_left_branching=lb.result()["corpus_f1"], failed=failed, n_total=len(sents))
        with open(os.path.join(run_dir, "mbr_wsj_all.json"), "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res))
        return
    chunk = int(chunk)
    trees = {}
    with torch.no_grad():
        for i in range(chunk, len(sents), n_chunks):
            x = torch.as_tensor(proj.sentence(sents[i]).astype(np.float64))
            try:
                rbn.inside(x)
                trees[i] = mbr_tree(rbn.outside().numpy(), len(x))
            except (ValueError, RuntimeError):
                trees[i] = None
    with open(os.path.join(run_dir, f"mbr_{chunk}.pkl"), "wb") as f:
        pickle.dump(trees, f)
    print(f"chunk {chunk}: {len(trees)} sentences, {sum(t is None for t in trees.values())} failed")


if __name__ == "__main__":
    main(*sys.argv[1:])
