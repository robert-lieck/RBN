"""
Train a Gaussian RBN on (projected) word embeddings of PTB sentences and compare its max trees to the gold trees.

Example::

    python train.py --ptb work/ptb.pkl --emb work/emb/w2v.pkl --dim 5 --components 4 --out work/runs/test
"""
import argparse
import json
import math
import os
import pickle
import time
from collections import defaultdict

import numpy as np
import torch

from common import (TRAIN_SECTIONS, DEV_SECTIONS, TEST_SECTIONS, load_sentences, Projection, BracketScore, mbr_tree)
from model import make_rbn, binary_transition
from fast_inside import batched_inside


def batches_by_length(X, batch_size, rng=None):
    """Group sentence indices by length and cut into batches (shuffled if rng is given)."""
    by_len = defaultdict(list)
    for i, x in enumerate(X):
        by_len[len(x)].append(i)
    batches = []
    for n, idx in by_len.items():
        idx = list(idx)
        if rng is not None:
            rng.shuffle(idx)
        batches += [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


@torch.no_grad()
def evaluate(rbn, sents, X, batch_size=256):
    score = BracketScore()
    total_ll, total_words = 0., 0
    trees = [None] * len(sents)
    for batch in batches_by_length(X, batch_size):
        xb = torch.as_tensor(np.stack([X[i] for i in batch]))
        ll, tb = batched_inside(rbn, xb, return_trees=True)
        total_ll += float(ll.sum())
        total_words += xb.shape[0] * xb.shape[1]
        for i, t in zip(batch, tb):
            trees[i] = t
    for s, t in zip(sents, trees):
        score.add(s["spans"], t, len(s["words"]))
    return dict(ll_per_word=total_ll / total_words, **score.result()), trees


def mbr_evaluate(rbn, sents, X, max_sents):
    """Trees maximising the expected number of correct nodes, from rbnet's outside pass (slow, so on a subset)."""
    score = BracketScore()
    with torch.no_grad():
        for s, x in list(zip(sents, X))[:max_sents]:
            rbn.inside(torch.as_tensor(x))
            log_probs = rbn.outside().numpy()
            n = len(x)
            score.add(s["spans"], mbr_tree(log_probs, n), n)
    return score.result()


def tree_str(words, spans):
    """Bracketed string of a binary tree given as a set of spans."""
    n = len(words)
    children = {}
    for s, e in spans:
        if e - s > 1:
            for k in range(s + 1, e):
                if (s, k) in spans and (k, e) in spans:
                    children[(s, e)] = k
                    break

    def rec(s, e):
        if e - s == 1:
            return words[s]
        k = children[(s, e)]
        return f"({rec(s, k)} {rec(k, e)})"
    return rec(0, n)


def gold_str(words, spans):
    """Bracketed string of the (n-ary) gold tree."""
    spans = sorted(spans, key=lambda x: (x[0], -x[1]))
    out = []
    opens = defaultdict(int)
    closes = defaultdict(int)
    for s, e in spans:
        if e - s > 1:
            opens[s] += 1
            closes[e] += 1
    for i, w in enumerate(words):
        out.append("(" * opens[i] + w + ")" * closes[i + 1])
    return " ".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ptb", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dim", type=int, default=5)
    p.add_argument("--components", type=int, default=1)
    p.add_argument("--fixed-maps", action="store_true", help="identity (M=1) or fixed random maps")
    p.add_argument("--full-cov", action="store_true")
    p.add_argument("--whiten", action="store_true")
    p.add_argument("--min-len", type=int, default=2)
    p.add_argument("--max-len", type=int, default=10)
    p.add_argument("--eval-max-len", type=int, default=None)
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--init-noise", type=float, default=0.1)
    p.add_argument("--non-term-std", type=float, default=0.5)
    p.add_argument("--term-std", type=float, default=0.5)
    p.add_argument("--reg", type=float, default=1e-2)
    p.add_argument("--mbr", type=int, default=0, help="number of dev sentences for MBR evaluation (0: none)")
    p.add_argument("--time-limit", type=float, default=None, help="stop training after this many hours")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    eval_max = args.eval_max_len or args.max_len
    train = load_sentences(args.ptb, TRAIN_SECTIONS, args.min_len, args.max_len)
    if args.max_train is not None and len(train) > args.max_train:
        train = [train[i] for i in sorted(rng.choice(len(train), args.max_train, replace=False))]
    dev = load_sentences(args.ptb, DEV_SECTIONS, 2, eval_max)
    test = load_sentences(args.ptb, TEST_SECTIONS, 2, eval_max)
    with open(args.emb, "rb") as f:
        emb = pickle.load(f)
    proj = Projection(emb, train, args.dim, whiten=args.whiten)
    Xtr, Xdev, Xtest = ([proj(s["words"]) .astype(np.float64) for s in ss] for ss in (train, dev, test))
    print(f"train {len(train)}, dev {len(dev)}, test {len(test)} sentences; PCA explains {proj.explained:.1%} "
          f"of variance", flush=True)

    rbn = make_rbn(args.dim, n_components=args.components, learn_maps=not args.fixed_maps,
                   diag_cov=not args.full_cov, non_term_sqrt_cov=args.non_term_std,
                   term_trans_sqrt_cov=args.term_std, reg=args.reg, init_noise=args.init_noise, seed=args.seed)
    opt = torch.optim.Adam(rbn.parameters(), lr=args.lr)

    history = []
    res, _ = evaluate(rbn, dev, Xdev)
    history.append(dict(epoch=0, **{f"dev_{k}": v for k, v in res.items()}))
    print(json.dumps(history[-1]), flush=True)
    best = (res["ll_per_word"], 0)
    torch.save(rbn.state_dict(), os.path.join(args.out, "init.pt"))
    torch.save(rbn.state_dict(), os.path.join(args.out, "best.pt"))
    for epoch in range(1, args.epochs + 1):
        total, words, skipped = 0., 0, 0
        for batch in batches_by_length(Xtr, args.batch_size, rng):
            xb = torch.as_tensor(np.stack([Xtr[i] for i in batch]))
            opt.zero_grad()
            try:
                ll = batched_inside(rbn, xb)
                loss = -ll.sum() / xb.shape[0] / xb.shape[1]
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")
                loss.backward()
            except (RuntimeError, torch.linalg.LinAlgError) as e:
                skipped += 1
                continue
            torch.nn.utils.clip_grad_norm_(rbn.parameters(), 10.)
            opt.step()
            rbn.enforce_constraints()
            total += float(ll.sum())
            words += xb.shape[0] * xb.shape[1]
        res, _ = evaluate(rbn, dev, Xdev)
        trans = binary_transition(rbn)
        history.append(dict(epoch=epoch, train_ll_per_word=total / max(words, 1), skipped=skipped,
                            mixture_weights=trans.mixture_weights.log_p.exp().tolist(),
                            time_h=(time.time() - t0) / 3600, **{f"dev_{k}": v for k, v in res.items()}))
        print(json.dumps(history[-1]), flush=True)
        if res["ll_per_word"] > best[0]:
            best = (res["ll_per_word"], epoch)
            torch.save(rbn.state_dict(), os.path.join(args.out, "best.pt"))
        torch.save(rbn.state_dict(), os.path.join(args.out, "last.pt"))
        if args.time_limit is not None and (time.time() - t0) / 3600 > args.time_limit:
            print("time limit reached", flush=True)
            break

    # final evaluation with the model of best dev likelihood (model selection without trees)
    rbn.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    final = dict(best_epoch=best[1])
    for name, ss, XX in [("dev", dev, Xdev), ("test", test, Xtest)]:
        res, trees = evaluate(rbn, ss, XX)
        final[name] = res
        if name == "dev":
            with open(os.path.join(args.out, "dev_trees.txt"), "w") as f:
                for s, t in list(zip(ss, trees))[:200]:
                    f.write("GOLD " + gold_str(s["words"], s["spans"]) + "\n")
                    f.write("RBN  " + tree_str(s["words"], t) + "\n\n")
    if args.mbr:
        final["dev_mbr"] = mbr_evaluate(rbn, dev, Xdev, args.mbr)
    out = dict(args=vars(args), pca_explained=proj.explained, n_train=len(train), history=history, final=final,
               time_h=(time.time() - t0) / 3600)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
