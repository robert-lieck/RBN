"""
Fit typed RBNs to a sequence corpus (one entry point for all data sets)
=======================================================================

The lean entry point for unsupervised typed RBNs: one model (:class:`typed_train.TypedModel`), one objective (the
importance-sampling bound with the typed mixture chart as proposal), and a data set argument. It keeps only the core
options; the experimental biases of :mod:`typed_train` (noise floors, penalties, annealing, curricula, ...) are left
out on purpose.

Data sets (``--data``):

- ``pp``: the warped PP-attachment test bed (:mod:`pp_testbed`), with gold trees and word classes;
- ``jht``: the Jazz Harmony Treebank (:mod:`music_jht`), cut into segments of ``--segment-bars`` bars (default 8, the
  usual phrase length), so that the cubic inside pass stays affordable; gold spans are those inside a segment (spans
  crossing a segment boundary are lost, so a segment's gold is often a partial tree, which caps precision: compare
  with the branching baselines, which are scored on the same segments).

Grammars (``--grammar``): ``anonymous`` (``K`` types, all ``K^3`` rules) or ``lexical`` (``K`` phrasal types plus one
type per word class; classes are the test bed's true classes with ``--classes true``, or induced by k-means on the
training observations with ``--classes N``).

Evaluation reports the test log-likelihood per observation by importance sampling and the span F1 of the
minimum-Bayes-risk tree (the binary tree maximising the summed span marginals; ties go to the leftmost split, so spans
no sample covers default to right-branching) against the gold trees, next to left- and right-branching baselines.

Run with ``PYTHONPATH=<repo>:<repo>/experiments/neural_rbn``.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from typed_gm import typed_gaussian_mixture_inside, typed_guided_importance_sampling
from typed_train import TOY_CLASSES, TypedModel, anonymous_structure, is_bound, kmeans, leaf_types, \
    lexical_structure, tree_spans


def segments(measures, n, bars):
    """Split positions ``0..n-1`` into consecutive segments of ``bars`` bars; ``measures`` gives each chord's bar
    (positions past its end, such as an appended final tonic, join the last segment)."""
    seg = [(measures[min(i, len(measures) - 1)] - 1) // bars for i in range(n)]
    out, start = [], 0
    for i in range(1, n + 1):
        if i == n or seg[i] != seg[start]:
            out.append((start, i))
            start = i
    return out


def jht_data(path, bars, test_fraction, jitter, seed):
    """Segments of the Jazz Harmony Treebank as ``(y, gold span sets, classes=None)``, train and test."""
    import ast
    from music_jht import load
    with open(path) as f:
        meta = {t["title"]: t for t in json.load(f) if "trees" in t}
    out = []
    for split in load(path, test_fraction, jitter, seed):
        items = []
        for t in split:
            m = meta[t["title"]]["measures"]
            m = ast.literal_eval(m) if isinstance(m, str) else m
            for i, k in segments(m, len(t["chords"]), bars):
                if k - i < 2:
                    continue
                golds = [{(a - i, b - i) for a, b in g if i <= a and b <= k and b - a >= 2} for g in t["trees"]]
                items.append((t["y"][i:k], golds, None))
        out.append(items)
    return out


def pp_data(args):
    """The warped PP test bed as ``(y, [gold spans], classes)``, train and test."""
    from pp_testbed import make_pp_spec, sample_pp
    rng = np.random.default_rng(args.seed)
    spec = make_pp_spec(dim=args.dim, noise=args.noise, pp_coupling=args.pp_coupling, head_noise=args.noise,
                        obj_noise=args.noise, warp=args.warp)
    out = []
    for n in (args.n_train, args.n_test):
        items = []
        for _ in range(n):
            y, tree, cls = sample_pp(spec, args.min_len, args.max_len, rng, return_types=True)
            items.append((y, [tree_spans(tree)], cls))
        out.append(items)
    return out


def mbr_spans(marg, n):
    """Spans (length >= 2) of the binary tree over ``n`` leaves maximising the summed span marginals ``marg``."""
    best, split = {}, {}
    for i in range(n):
        best[(i, i + 1)] = 0.
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            k = i + length
            j = max(range(i + 1, k), key=lambda j: best[(i, j)] + best[(j, k)])
            best[(i, k)] = marg.get((i, k), 0.) + best[(i, j)] + best[(j, k)]
            split[(i, k)] = j
    out, stack = set(), [(0, n)]
    while stack:
        i, k = stack.pop()
        if k - i >= 2:
            out.add((i, k))
            stack += [(i, split[(i, k)]), (split[(i, k)], k)]
    return out


def span_f1(pred, gold, n):
    """Unlabelled span F1 ignoring the whole-sequence span (1 if both are empty)."""
    pred, gold = pred - {(0, n)}, gold - {(0, n)}
    if not pred and not gold:
        return 1.
    tp = len(pred & gold)
    return 0. if tp == 0 else 2 * tp / (len(pred) + len(gold))


def evaluate(model, data, n_samples, k, iterations, seed=0):
    """Test log-likelihood per observation (importance sampling) and mean MBR span F1 (best over gold analyses)."""
    gen = torch.Generator().manual_seed(seed)
    tot, n_obs, f1, f1_left, f1_right = 0., 0, [], [], []
    with torch.no_grad():
        g = model.grammar()
        for y, golds, cls in data:
            _, chart = typed_gaussian_mixture_inside(y, g, model.terminal, model.binary, model.d, n_components=k,
                                                     iterations=iterations, return_chart=True, batched=True,
                                                     binary_linearise=model.binary_linearise,
                                                     leaf_types=leaf_types(model, cls))
            z, _, marg, _ = typed_guided_importance_sampling(y, g, model.terminal, model.binary, model.d,
                                                          n_samples=n_samples, chart=chart, generator=gen,
                                                          return_marginals=True)
            tot, n_obs = tot + z.item(), n_obs + len(y)
            pred = mbr_spans(marg, len(y))
            n = len(y)
            f1.append(max(span_f1(pred, gold, n) for gold in golds))
            f1_left.append(max(span_f1({(0, j) for j in range(2, n + 1)}, gold, n) for gold in golds))
            f1_right.append(max(span_f1({(i, n) for i in range(n - 1)}, gold, n) for gold in golds))
    return {"ll": tot / n_obs, "span_f1": float(np.mean(f1)), "left_f1": float(np.mean(f1_left)),
            "right_f1": float(np.mean(f1_right))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--data", choices=["pp", "jht"], required=True)
    p.add_argument("--data-path", help="--data jht: treebank.json")
    p.add_argument("--segment-bars", type=int, default=8)
    p.add_argument("--jitter", type=float, default=0.1, help="--data jht: dequantisation noise")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--dim", type=int, default=4, help="--data pp: observation dimension")
    p.add_argument("--noise", type=float, default=0.9, help="--data pp: edge noise (all edges)")
    p.add_argument("--pp-coupling", type=float, default=0.9)
    p.add_argument("--warp", type=float, default=0.45)
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--max-len", type=int, default=7)
    p.add_argument("--n-train", type=int, default=1500)
    p.add_argument("--n-test", type=int, default=100)
    p.add_argument("--grammar", choices=["anonymous", "lexical"], default="lexical")
    p.add_argument("--n-types", type=int, default=5, help="(phrasal) types K")
    p.add_argument("--classes", default="true", help="--grammar lexical: 'true' (pp only) or a number to induce")
    p.add_argument("--latent-dim", type=int, default=4)
    p.add_argument("--components", type=int, default=1)
    p.add_argument("--hidden", type=int, nargs="*", default=[32])
    p.add_argument("--emb-dim", type=int, default=8)
    p.add_argument("--rule-param", choices=["free", "neural"], default="neural")
    p.add_argument("--gram-dim", type=int, default=32)
    p.add_argument("--init-std", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lr-final", type=float, default=1e-3)
    p.add_argument("--clip-norm", type=float, default=10.)
    p.add_argument("--is-samples", type=int, default=32)
    p.add_argument("--is-eval-samples", type=int, default=1000)
    p.add_argument("--k-train", type=int, default=4)
    p.add_argument("--k-eval", type=int, default=8)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="data seed")
    p.add_argument("--model-seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--checkpoint")
    p.add_argument("--out")
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    if args.data == "jht":
        if not args.data_path:
            raise ValueError("--data jht needs --data-path")
        train, test = jht_data(args.data_path, args.segment_bars, args.test_fraction, args.jitter, args.seed)
    else:
        train, test = pp_data(args)
    obs_dim = train[0][0].shape[1]
    if args.grammar == "lexical":
        if args.classes == "true":
            if args.data != "pp":
                raise ValueError("--classes true needs --data pp")
            n_classes = len(TOY_CLASSES)
        else:
            n_classes = int(args.classes)
            C = kmeans(torch.cat([y for y, _, _ in train]).numpy(), n_classes, args.seed)
            assign = lambda y: ((y.numpy()[:, None] - C[None]) ** 2).sum(-1).argmin(1).tolist()  # noqa: E731
            train = [(y, g, assign(y)) for y, g, _ in train]
            test = [(y, g, assign(y)) for y, g, _ in test]
        struct = lexical_structure(args.n_types, n_classes)
    else:
        struct = anonymous_structure(args.n_types)
        train = [(y, g, None) for y, g, _ in train]
        test = [(y, g, None) for y, g, _ in test]
    print(f"{len(train)} train / {len(test)} test sequences, lengths {min(len(y) for y, _, _ in train)}-"
          f"{max(len(y) for y, _, _ in train)}, obs dim {obs_dim}", flush=True)

    torch.manual_seed(args.model_seed)
    model = TypedModel(*struct, d=args.latent_dim, obs_dim=obs_dim, components=args.components,
                       hidden=tuple(args.hidden), emb_dim=args.emb_dim, init_std=args.init_std,
                       rule_param=args.rule_param, gram_dim=args.gram_dim)
    model.lexical_k = args.n_types if args.grammar == "lexical" else None
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.model_seed)
    hist, start, t0 = [], 0, time.time()
    free = ("out", "threads", "checkpoint", "is_eval_samples", "k_eval", "n_test", "data_path")
    if args.checkpoint and os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint)
        if {k: v for k, v in ck["args"].items() if k not in free} != \
                {k: v for k, v in vars(args).items() if k not in free}:
            raise ValueError(f"checkpoint {args.checkpoint} is from a different configuration")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        hist, start = ck["hist"], ck["epoch"] + 1
    for epoch in range(start, args.epochs):
        frac = epoch / max(1, args.epochs - 1)
        for grp in opt.param_groups:
            grp["lr"] = args.lr_final + (args.lr - args.lr_final) * 0.5 * (1 + math.cos(math.pi * frac))
        perm = torch.randperm(len(train), generator=gen).tolist()
        tot, n_obs, ess = 0., 0, []
        for b in range(0, len(perm), args.batch_size):
            opt.zero_grad()
            batch = perm[b:b + args.batch_size]
            batch_gen_state = gen.get_state()
            n = sum(len(train[i][0]) for i in batch)
            for i in batch:     # backward per sequence (same gradient as the batch sum; memory of one graph)
                y, _, cls = train[i]
                gen_state = gen.get_state()
                try:
                    z, lw = is_bound(model, y, args.is_samples, args.k_train, args.iterations, gen, classes=cls)
                except Exception:
                    if args.checkpoint:     # keep the failing state for diagnosis
                        torch.save({"model": model.state_dict(), "epoch": epoch, "index": i, "gen": gen_state,
                                    "args": vars(args)},
                                   args.checkpoint + ".fail")
                    print(f"failed on training sequence {i} (length {len(y)}) in epoch {epoch}", flush=True)
                    raise
                (-z / n).backward()
                tot += z.item()
                w = torch.softmax(lw.detach(), 0)
                ess.append(float(1 / (w ** 2).sum() / len(w)))
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            if not torch.isfinite(norm):    # stop before the step writes NaN into every parameter
                if args.checkpoint:
                    torch.save({"model": model.state_dict(), "epoch": epoch, "batch": batch, "gen": batch_gen_state,
                                "args": vars(args)}, args.checkpoint + ".nanbatch")
                raise FloatingPointError(f"non-finite gradient in epoch {epoch}, batch {b // args.batch_size} "
                                         f"(sequences {batch})")
            opt.step()
            n_obs += n
        hist.append(tot / n_obs)
        print(f"epoch {epoch}: train LL/obs {hist[-1]:.3f}, mean relative ESS {np.mean(ess):.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if args.checkpoint:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "hist": hist,
                        "epoch": epoch, "args": vars(args)}, args.checkpoint + ".tmp")
            os.replace(args.checkpoint + ".tmp", args.checkpoint)
    res = evaluate(model, test, args.is_eval_samples, args.k_eval, args.iterations, seed=args.seed + 12345)
    print(f"test LL/obs {res['ll']:.3f}, MBR span F1 {res['span_f1']:.3f} (left-branching {res['left_f1']:.3f}, "
          f"right-branching {res['right_f1']:.3f})", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "hist": hist, **res}, f, indent=1)
        torch.save(model.state_dict(), os.path.splitext(args.out)[0] + ".pt")


if __name__ == "__main__":
    main()
