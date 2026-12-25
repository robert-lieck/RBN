"""
Typed RBNs on real PP-attachment data
=====================================

Each example is a quadruple ``(v, n1, p, n2)`` with its attachment (``V``: the PP modifies the verb, ``N``: it modifies
``n1``), in the RRR format (``id v n1 p n2 label`` per line). The words are observed through fixed word embeddings
(a pickled ``{word: vector}`` dict, PCA-projected to ``--obs-dim``). The typed RBN has the types VP, NP, PP, V, P and
the rules VP -> V NP | VP PP, NP -> NP PP, PP -> P NP, root VP, so a quadruple has exactly two analyses:

* verb attachment ``[[v n1] [p n2]]`` (spans (0, 2), (2, 4)),
* noun attachment ``[v [n1 [p n2]]]`` (spans (1, 4), (2, 4)).

Training maximises the importance-sampling bound on ``log p(y)`` (unsupervised), and optionally on ``log p(y, T)`` for
a labelled fraction of the training set (the chart restricted to the gold tree's spans). The attachment prediction is
the posterior ``p(N | y)`` from the two restricted likelihoods.

Run with ``PYTHONPATH=<repo>:<repo>/experiments/neural_rbn``.
"""
import argparse
import json
import math
import os
import pickle
import time

import numpy as np
import torch

from typed_gm import typed_gaussian_mixture_inside, typed_guided_importance_sampling
from typed_train import TypedModel

QUAD_TYPES = ("VP", "NP", "PP", "V", "P")
VERB_SPANS = frozenset({(0, 2), (2, 4), (0, 4)})
NOUN_SPANS = frozenset({(1, 4), (2, 4), (0, 4)})


def quad_structure():
    idx = {t: i for i, t in enumerate(QUAD_TYPES)}
    rules = tuple((idx[a], idx[b], idx[c]) for a, b, c in
                  (("VP", "V", "NP"), ("VP", "VP", "PP"), ("NP", "NP", "PP"), ("PP", "P", "NP")))
    can_expand = [t in ("VP", "NP", "PP") for t in QUAD_TYPES]
    can_terminate = [t in ("NP", "V", "P") for t in QUAD_TYPES]
    root = [t == "VP" for t in QUAD_TYPES]
    return rules, len(QUAD_TYPES), can_terminate, can_expand, root


def load_quads(path, limit=None):
    """RRR format: ``id v n1 p n2 label`` (label ``V`` or ``N``), whitespace separated."""
    out = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 6 or parts[5] not in ("V", "N"):
                raise ValueError(f"{path}: malformed line {line!r}")
            out.append((tuple(w.lower() for w in parts[1:5]), parts[5]))
            if limit is not None and len(out) >= limit:
                break
    return out


class Embedder:
    """Fixed word vectors, PCA-projected (fit on the training vocabulary) and scaled to unit mean component std."""

    def __init__(self, vectors, train_words, dim):
        words = sorted({w for w in train_words if w in vectors})
        if not words:
            raise ValueError("no training word has an embedding")
        X = np.stack([vectors[w] for w in words]).astype(np.float64)
        if dim > min(X.shape):
            raise ValueError(f"--obs-dim {dim} exceeds min(vocabulary {X.shape[0]}, embedding size {X.shape[1]})")
        self.mean = X.mean(0)
        _, _, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.W = Vt[:dim].T
        Z = (X - self.mean) @ self.W
        self.scale = Z.std(0).mean()
        self.vectors, self.dim = vectors, dim
        self.oov = 0

    def __call__(self, words):
        rows = []
        for w in words:
            if w in self.vectors:
                rows.append((np.asarray(self.vectors[w], dtype=np.float64) - self.mean) @ self.W / self.scale)
            else:
                self.oov += 1
                rows.append(np.zeros(self.dim))          # the mean embedding
        return torch.tensor(np.stack(rows))


def bound(model, y, n_samples, k, iterations, generator, allowed=None, grad=True):
    g = model.grammar()
    with torch.no_grad():
        _, chart = typed_gaussian_mixture_inside(y, g, model.terminal, model.binary, model.d, n_components=k,
                                                 iterations=iterations, return_chart=True, batched=True,
                                                 allowed_spans=allowed, binary_linearise=model.binary_linearise)
    return typed_guided_importance_sampling(y, g, model.terminal, model.binary, model.d, n_samples=n_samples,
                                            chart=chart, generator=generator, grad=grad)


def evaluate(model, data, n_samples, k, iterations, seed=0, method="is"):
    """Attachment accuracy from p(N | y) and log-likelihood per word, both trees' likelihoods estimated by importance
    sampling (``method="is"``) or taken as the deterministic mixture-inside value (``"mixture"``; exact for linear
    decoders without pruning, approximate otherwise)."""
    gen = torch.Generator().manual_seed(seed)
    correct, ll, p_noun = 0, 0., []
    with torch.no_grad():
        g = model.grammar()
        for y, label in data:
            if method == "is":
                lv, _ = bound(model, y, n_samples, k, iterations, gen, VERB_SPANS, grad=False)
                ln, _ = bound(model, y, n_samples, k, iterations, gen, NOUN_SPANS, grad=False)
            else:
                lv, ln = (typed_gaussian_mixture_inside(y, g, model.terminal, model.binary, model.d, n_components=k,
                                                        iterations=iterations, batched=True, allowed_spans=a,
                                                        binary_linearise=model.binary_linearise)
                          for a in (VERB_SPANS, NOUN_SPANS))
            p = torch.sigmoid(ln - lv).item()
            p_noun.append(p)
            correct += (p > 0.5) == (label == "N")
            ll += torch.logaddexp(lv, ln).item()
    return {"accuracy": correct / len(data), "ll": ll / (4 * len(data)), "mean_p_noun": float(np.mean(p_noun))}


def baselines(train, test):
    """Always-noun and most-frequent attachment per preposition (from the training labels)."""
    counts = {}
    for (_, _, p, _), lab in train:
        c = counts.setdefault(p, [0, 0])
        c[lab == "N"] += 1
    n_frac = sum(lab == "N" for _, lab in train) / len(train)
    per_p = [(counts[p][1] >= counts[p][0]) if p in counts else n_frac >= 0.5 for (_, _, p, _), _ in test]
    return {"always_noun": sum(lab == "N" for _, lab in test) / len(test),
            "preposition_majority": float(np.mean([pn == (lab == "N") for pn, (_, lab) in zip(per_p, test)]))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--train", required=True, help="training quadruples (RRR format)")
    p.add_argument("--test", required=True, help="test quadruples (RRR format)")
    p.add_argument("--dev", default=None, help="[optional] dev quadruples, evaluated every --eval-every epochs")
    p.add_argument("--embeddings", required=True, help="pickled {word: vector} dict")
    p.add_argument("--obs-dim", type=int, default=10)
    p.add_argument("--latent-dim", type=int, default=10)
    p.add_argument("--n-train", type=int, default=None, help="use the first n training quadruples")
    p.add_argument("--n-test", type=int, default=None)
    p.add_argument("--supervised-fraction", type=float, default=0., help="fraction of training quadruples with "
                   "their gold attachment (trained on log p(y, T)); the rest are unlabelled")
    p.add_argument("--label-seed", type=int, default=0, help="seed for drawing the labelled subset")
    p.add_argument("--cond-weight", type=float, default=0., help="weight of the conditional (discriminative) term "
                   "log p(T | y) for labelled quadruples, added to the joint term log p(y, T)")
    p.add_argument("--eval-method", choices=["is", "mixture"], default="is",
                   help="how the two trees' likelihoods are computed for evaluation")
    p.add_argument("--components", type=int, default=2)
    p.add_argument("--hidden", type=int, nargs="*", default=[64, 64])
    p.add_argument("--emb-dim", type=int, default=8)
    p.add_argument("--rule-param", choices=["free", "neural"], default="free")
    p.add_argument("--init-std", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-final", type=float, default=1e-3)
    p.add_argument("--clip-norm", type=float, default=10., help="gradient norm clipping threshold")
    p.add_argument("--is-samples", type=int, default=16)
    p.add_argument("--is-eval-samples", type=int, default=200)
    p.add_argument("--k-train", type=int, default=4)
    p.add_argument("--k-eval", type=int, default=8)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--n-dev", type=int, default=500)
    p.add_argument("--model-seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)

    train_q = load_quads(args.train, args.n_train)
    test_q = load_quads(args.test, args.n_test)
    dev_q = load_quads(args.dev, args.n_dev) if args.dev else []
    with open(args.embeddings, "rb") as f:
        vectors = pickle.load(f)
    emb = Embedder(vectors, [w for ws, _ in train_q for w in ws], args.obs_dim)
    oov = {}

    def enc(name, qs):
        emb.oov = 0
        out = [(emb(ws), lab) for ws, lab in qs]
        oov[name] = emb.oov / max(1, 4 * len(qs))
        return out

    train, test, dev = enc("train", train_q), enc("test", test_q), enc("dev", dev_q)
    print(f"{len(train)} train / {len(dev)} dev / {len(test)} test quadruples; OOV token rate {oov}; "
          f"baselines {baselines(train_q, test_q)}", flush=True)
    # labelled subset: a seeded random sample (file order is corpus order)
    n_sup = int(round(args.supervised_fraction * len(train)))
    labelled = set(np.random.default_rng(args.label_seed).permutation(len(train))[:n_sup].tolist())

    torch.manual_seed(args.model_seed)
    model = TypedModel(*quad_structure(), d=args.latent_dim, obs_dim=args.obs_dim, components=args.components,
                       hidden=tuple(args.hidden), emb_dim=args.emb_dim, init_std=args.init_std,
                       rule_param=args.rule_param)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.model_seed)
    hist, start, t0 = [], 0, time.time()
    best = None                     # (dev accuracy, epoch, model state) of the best dev epoch
    if args.checkpoint and os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint, weights_only=False)
        free = ("out", "threads", "checkpoint", "is_eval_samples", "k_eval", "n_test", "test", "eval_every",
                "eval_method")
        old = {"cond_weight": 0., "eval_method": "is", "clip_norm": 10., **ck["args"]}      # checkpoints from before these options
        if {k: v for k, v in old.items() if k not in free} != {k: v for k, v in vars(args).items()
                                                                       if k not in free}:
            raise ValueError(f"checkpoint {args.checkpoint} is from a different configuration")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        hist, start = ck["hist"], ck["epoch"] + 1
        best = ck.get("best")
    for epoch in range(start, args.epochs):
        frac = epoch / max(1, args.epochs - 1)
        for grp in opt.param_groups:
            grp["lr"] = args.lr_final + (args.lr - args.lr_final) * 0.5 * (1 + math.cos(math.pi * frac))
        perm = torch.randperm(len(train), generator=gen).tolist()
        tot, ess = 0., []
        for b in range(0, len(perm), args.batch_size):
            opt.zero_grad()
            loss = 0.
            idx = perm[b:b + args.batch_size]
            for i in idx:
                y, label = train[i]
                allowed = (NOUN_SPANS if label == "N" else VERB_SPANS) if i in labelled else None
                z, lw = bound(model, y, args.is_samples, args.k_train, args.iterations, gen, allowed)
                loss = loss - z
                if allowed is not None and args.cond_weight > 0:
                    # conditional term log p(T | y) = log p(y, T) - log(p(y, T) + p(y, T')) for labelled items
                    other = VERB_SPANS if label == "N" else NOUN_SPANS
                    z_o, _ = bound(model, y, args.is_samples, args.k_train, args.iterations, gen, other)
                    loss = loss - args.cond_weight * (z - torch.logaddexp(z, z_o))
                w = torch.softmax(lw.detach(), 0)
                ess.append(float(1 / (w ** 2).sum() / len(w)))
            (loss / (4 * len(idx))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            opt.step()
            tot -= loss.item()
        entry = {"epoch": epoch, "train": tot / (4 * len(train)), "ess": float(np.mean(ess))}
        if dev and (epoch + 1) % args.eval_every == 0:
            entry["dev"] = evaluate(model, dev, args.is_eval_samples, args.k_eval, args.iterations,
                                    method=args.eval_method)
            if best is None or entry["dev"]["accuracy"] > best[0]:
                best = (entry["dev"]["accuracy"], epoch, {k: v.clone() for k, v in model.state_dict().items()})
        hist.append(entry)
        print(f"epoch {epoch}: {json.dumps(entry)} ({time.time() - t0:.0f}s)", flush=True)
        if args.checkpoint:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "hist": hist,
                        "epoch": epoch, "args": vars(args), "best": best}, args.checkpoint + ".tmp")
            os.replace(args.checkpoint + ".tmp", args.checkpoint)
    res = evaluate(model, test, args.is_eval_samples, args.k_eval, args.iterations, method=args.eval_method)
    if best is not None:
        # model selection by dev accuracy (early stopping)
        final_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best[2])
        res["best_dev"] = {"dev_accuracy": best[0], "epoch": best[1],
                           **evaluate(model, test, args.is_eval_samples, args.k_eval, args.iterations,
                                      method=args.eval_method)}
        model.load_state_dict(final_state)
    with torch.no_grad():
        g = model.grammar()
    rules = dict(zip(("VP->V NP", "VP->VP PP", "NP->NP PP", "PP->P NP"), g.rule_logp.exp().tolist()))
    print(f"test: {json.dumps(res)}; rules {json.dumps({k: round(v, 3) for k, v in rules.items()})}; "
          f"p(term NP) {g.term_logp.exp()[QUAD_TYPES.index('NP')].item():.3f}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "hist": hist, "test": res, "rules": rules}, f, indent=1)
        torch.save(model.state_dict(), os.path.splitext(args.out)[0] + ".pt")


if __name__ == "__main__":
    main()
