"""
Discriminative constituency test (no RBN): train a small transformer from scratch to tell real PTB sentences from
corrupted ones (:mod:`corrupt`), score each span by how well-formed the sentence stays when the span is transformed,
and parse with CKY on these span scores.

Span score of ``(i, j)``: D's probability that the transformed sentence is real, for each kind of transform (move the
span to the front, to the end, drop it, substitute same-length spans from other sentences, swap its children at the
best split), centred per kind over all spans of the same length in the sentence, then averaged over kinds. The tree is the
binary tree maximising the sum of span scores (CKY).

Example::

    python discriminator.py --ptb work/ptb.pkl --emb work/emb/glove.pkl --out work/runs/disc_glove --device cuda
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch

from common import (TRAIN_SECTIONS, DEV_SECTIONS, TEST_SECTIONS, load_sentences, Projection, BracketScore,
                    max_score_tree, right_branching)
from corrupt import KINDS, corrupt, span_transforms


class Discriminator(torch.nn.Module):
    """Transformer encoder over (projected) word embeddings with learned positions; outputs a real/corrupted logit."""

    def __init__(self, in_dim, d_model=128, n_layers=3, n_heads=4, max_len=128, dropout=0.1):
        super().__init__()
        self.inp = torch.nn.Linear(in_dim, d_model)
        # fixed sinusoidal positions (position 0 = CLS), so that sentences longer than in training still get
        # meaningful positions
        pos = torch.arange(max_len + 1)[:, None] / 10000 ** (torch.arange(0, d_model, 2) / d_model)[None]
        pe = torch.zeros(max_len + 1, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos), torch.cos(pos)
        self.register_buffer("pe", pe)
        self.cls = torch.nn.Parameter(torch.zeros(d_model))
        layer = torch.nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, n_layers)
        self.out = torch.nn.Linear(d_model, 1)

    def forward(self, X, lengths):
        """``X``: (B, L, in_dim) padded, ``lengths``: (B,) -> logits (B,)"""
        B, L, _ = X.shape
        h = self.inp(X) + self.pe[1:L + 1][None]
        h = torch.cat([(self.cls + self.pe[0]).expand(B, 1, -1), h], 1)
        pad = torch.arange(L + 1, device=X.device)[None] > lengths[:, None]           # CLS at 0 is never padding
        h = self.enc(h, src_key_padding_mask=pad)
        return self.out(h[:, 0]).squeeze(-1)


def pad(seqs, dim, device):
    L = max(len(s) for s in seqs)
    X = np.zeros((len(seqs), L, dim), dtype=np.float32)
    for k, s in enumerate(seqs):
        X[k, :len(s)] = s
    return torch.as_tensor(X, device=device), torch.as_tensor([len(s) for s in seqs], device=device)


@torch.no_grad()
def predict(D, seqs, dim, device, batch_size=2048):
    """Probability that each sequence (list of vectors) is real."""
    D.eval()
    order = np.argsort([len(s) for s in seqs])  # batch similar lengths together
    probs = np.zeros(len(seqs))
    for b in range(0, len(seqs), batch_size):
        idx = order[b:b + batch_size]
        X, lens = pad([seqs[i] for i in idx], dim, device)
        probs[idx] = torch.sigmoid(D(X, lens)).cpu().numpy()
    return probs


def make_batch(sents, rng, pool, kinds):
    """Half real, half corrupted (corruption kind uniform among ``kinds``)."""
    seqs, labels = [], []
    for s in sents:
        if rng.random() < 0.5:
            seqs.append(s)
            labels.append(1.)
        else:
            c, failures = None, 0
            while c is None:
                kind = kinds[int(rng.integers(0, len(kinds)))] if failures < 20 else "substitute"
                c = corrupt(s, rng, kind, pool)
                failures += 1
            seqs.append(c)
            labels.append(0.)
    return seqs, labels


def span_scores(D, seq, rng, pool, dim, device, n_substitutes=2):
    """
    (n+1, n+1) array of span scores for non-trivial spans (0 elsewhere). For each transform kind, the span's value is
    D's mean P(real) over its transformed sentences (``swap``: the best split), centred over all spans of the same
    length to which the kind applies; the span score is the mean of its centred values. Centring per kind keeps spans
    at the sentence edges (which have no ``front`` or ``end`` transform) comparable with interior spans.
    """
    n = len(seq)
    spans = [(i, i + length) for length in range(2, n) for i in range(n - length + 1)]
    if not spans:
        return np.zeros((n + 1, n + 1))
    seqs, owner = [], []
    for k, (i, j) in enumerate(spans):
        for kind, ts in span_transforms(seq, i, j, rng, pool, n_substitutes).items():
            seqs += ts
            owner += [(k, kind)] * len(ts)
    p = predict(D, seqs, dim, device)
    vals = {}
    for key, v in zip(owner, p):
        vals.setdefault(key, []).append(v)
    value = {key: (max(v) if key[1] == "swap" else float(np.mean(v))) for key, v in vals.items()}
    lengths = [j - i for i, j in spans]
    centred = {}
    for kind in {kind for _, kind in value}:
        for length in set(lengths):
            keys = [(k, kind) for k in range(len(spans)) if lengths[k] == length and (k, kind) in value]
            if keys:
                m = np.mean([value[key] for key in keys])
                for key in keys:
                    centred[key] = value[key] - m
    S = np.zeros((n + 1, n + 1))
    for k, (i, j) in enumerate(spans):
        S[i, j] = np.mean([v for (kk, _), v in centred.items() if kk == k])
    return S


def evaluate(D, sents, X, rng, pool, dim, device):
    score, rb = BracketScore(), BracketScore()
    trees = []
    for s, x in zip(sents, X):
        n = len(x)
        seq = list(x)
        tree = max_score_tree(span_scores(D, seq, rng, pool, dim, device), n)
        trees.append(tree)
        score.add(s["spans"], tree, n, root_unary=s.get("root_unary", False))
        rb.add(right_branching(n), tree, n)
    return dict(**score.result(), sim_right_branching=rb.result()["corpus_f1"]), trees


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ptb", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dim", type=int, default=50, help="PCA dimension of the embeddings (50: full GloVe)")
    p.add_argument("--train-max-len", type=int, default=None,
                   help="maximum length of training sentences (default: all, so that length is no cue at test time)")
    p.add_argument("--kinds", nargs="*", default=list(KINDS))
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-sets", nargs="*", default=["le8", "test_all"],
                   help="le8: dev/test/wsj_all up to length 8; le10: same up to 10; test_all: section 23, all lengths")
    p.add_argument("--max-eval", type=int, default=None, help="evaluate on at most this many sentences per set")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    train = load_sentences(args.ptb, TRAIN_SECTIONS, 2, args.train_max_len)
    dev_all = load_sentences(args.ptb, DEV_SECTIONS, 2, args.train_max_len)  # for D's accuracy
    with open(args.emb, "rb") as f:
        emb = pickle.load(f)
    proj = Projection(emb, train, args.dim)
    Xtr = [list(proj.sentence(s)) for s in train]
    Xdv = [list(proj.sentence(s)) for s in dev_all]
    print(f"train {len(train)} sentences; PCA explains {proj.explained:.1%}", flush=True)

    D = Discriminator(args.dim, args.d_model, args.layers, max_len=512).to(device)
    opt = torch.optim.AdamW(D.parameters(), lr=args.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history = []
    dev_rng = np.random.default_rng(12345)
    dev_seqs, dev_labels = make_batch(Xdv, dev_rng, Xdv, args.kinds)  # fixed dev set of corruptions
    dev_kinds_acc = {}
    for step in range(1, args.steps + 1):
        D.train()
        idx = rng.integers(0, len(Xtr), args.batch_size)
        seqs, labels = make_batch([Xtr[i] for i in idx], rng, Xtr, args.kinds)
        X, lens = pad(seqs, args.dim, device)
        loss = loss_fn(D(X, lens), torch.as_tensor(labels, device=device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(D.parameters(), 1.)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            pr = predict(D, dev_seqs, args.dim, device)
            acc = float(np.mean((pr > 0.5) == (np.array(dev_labels) > 0.5)))
            history.append(dict(step=step, loss=float(loss), dev_acc=acc, time_h=(time.time() - t0) / 3600))
            print(json.dumps(history[-1]), flush=True)
    # accuracy per corruption kind (on fresh dev corruptions)
    for kind in args.kinds:
        cs = [c for c in (corrupt(s, dev_rng, kind, Xdv) for s in Xdv) if c is not None]
        dev_kinds_acc[kind] = float(np.mean(predict(D, cs, args.dim, device) < 0.5))
    dev_kinds_acc["real"] = float(np.mean(predict(D, Xdv, args.dim, device) > 0.5))
    print("dev accuracy by kind", json.dumps(dev_kinds_acc), flush=True)
    torch.save(D.state_dict(), os.path.join(args.out, "discriminator.pt"))

    pool = Xtr  # substitutes come from training sentences
    final = dict(dev_acc_by_kind=dev_kinds_acc)
    eval_rng = np.random.default_rng(args.seed + 1)
    sets = []
    for es in args.eval_sets:
        if es in ("le8", "le10"):
            m = int(es[2:])
            sets += [(f"dev_{es}", DEV_SECTIONS, m), (f"test_{es}", TEST_SECTIONS, m),
                     (f"wsj_all_{es}", [f"{i:02d}" for i in range(25)], m)]
        elif es == "test_all":
            sets.append(("test_all", TEST_SECTIONS, None))
        else:
            raise ValueError(es)
    for name, secs, m in sets:
        ss = load_sentences(args.ptb, secs, 2, m)[:args.max_eval]
        res, trees = evaluate(D, ss, [proj.sentence(s) for s in ss], eval_rng, pool, args.dim, device)
        final[name] = res
        print(name, json.dumps(res), flush=True)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(dict(args=vars(args), history=history, final=final, time_h=(time.time() - t0) / 3600), f,
                      indent=1)
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
