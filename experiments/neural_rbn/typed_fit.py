"""
Fit typed RBNs to a sequence corpus (one entry point for all data sets)
=======================================================================

The lean entry point for unsupervised typed RBNs: one model (:class:`typed_train.TypedModel`), one objective (the
importance-sampling bound with the typed mixture chart as proposal), and a data set argument. It keeps only the core
options; the experimental biases of :mod:`typed_train` (noise floors, penalties, annealing, curricula, ...) are left
out on purpose.

Data sets (``--data``):

- ``pp``: the warped PP-attachment test bed (:mod:`pp_testbed`), with gold trees and word classes;
- ``rrr``: PP-attachment quadruples (:mod:`pp_quads`, RRR format, with fixed word embeddings) under the fixed
  four-rule quadruple grammar (``--grammar`` is ignored), each with two candidate analyses; a ``--supervised-fraction``
  of the training items is labelled;
- ``jht``: the Jazz Harmony Treebank (:mod:`music_jht`), cut into segments of ``--segment-bars`` bars (default 8, the
  usual phrase length), so that the cubic inside pass stays affordable; gold spans are those inside a segment (spans
  crossing a segment boundary are lost, so a segment's gold is often a partial tree, which caps precision: compare
  with the branching baselines, which are scored on the same segments).

Grammars (``--grammar``): ``anonymous`` (``K`` types, all ``K^3`` rules) or ``lexical`` (``K`` phrasal types plus one
type per word class; classes are the test bed's true classes with ``--classes true``, or induced by k-means on the
training observations with ``--classes N``).

Labelled items are trained on the hybrid generative-discriminative objective ``log p(y, T) + lambda log p(T | y)``
(Bouchard & Triggs 2004; McCallum, Pal & Druck 2006), with ``log p(T | y) = log p(y, T) - log p(y)``, both terms
estimated by importance sampling; ``--cond-weight`` is lambda (0: purely generative); unlabelled items contribute
``log p(y)``.

Evaluation reports the test log-likelihood per observation by importance sampling; for data with candidate analyses
(``rrr``) the accuracy, log loss and calibration error of the posterior over candidates, next to the preposition
majority and a logistic regression on the same features; otherwise the span F1 of the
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
    """Segments of the Jazz Harmony Treebank as items ``{"y", "golds" (gold span sets), "cls": None}``, train and
    test."""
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
                items.append({"y": t["y"][i:k].to(torch.get_default_dtype()), "golds": golds, "cls": None})
        out.append(items)
    return out


def pp_data(args):
    """The warped PP test bed as items ``{"y", "golds": [gold spans], "cls"}``, train and test."""
    from pp_testbed import make_pp_spec, sample_pp
    rng = np.random.default_rng(args.seed)
    spec = make_pp_spec(dim=args.dim, noise=args.noise, pp_coupling=args.pp_coupling, head_noise=args.noise,
                        obj_noise=args.noise, warp=args.warp)
    out = []
    for n in (args.n_train, args.n_test):
        items = []
        for _ in range(n):
            y, tree, cls = sample_pp(spec, args.min_len, args.max_len, rng, return_types=True)
            items.append({"y": y.to(torch.get_default_dtype()), "golds": [tree_spans(tree)], "cls": cls})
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


def evaluate_candidates(model, data, n_samples, k, iterations, seed=0):
    """Posterior over each item's candidate analyses from the candidates' restricted likelihoods (importance
    sampling): attachment metrics and the log-likelihood per observation (log-sum of the candidates)."""
    from pp_quads import attachment_metrics
    gen = torch.Generator().manual_seed(seed)
    probs, gold, tot, n_obs = [], [], 0., 0
    with torch.no_grad():
        for it in data:
            z = torch.stack([is_bound(model, it["y"], n_samples, k, iterations, gen, grad=False, allowed=c,
                                      classes=it["cls"])[0] for c in it["cands"]])
            probs.append(torch.softmax(z, 0).tolist())
            gold.append(it["gold"])
            tot, n_obs = tot + torch.logsumexp(z, 0).item(), n_obs + len(it["y"])
    return {"ll": tot / n_obs, **attachment_metrics(probs, gold)}


def evaluate(model, data, n_samples, k, iterations, seed=0):
    """Test log-likelihood per observation (importance sampling) and mean MBR span F1 (best over gold analyses)."""
    if data and "cands" in data[0]:
        return evaluate_candidates(model, data, n_samples, k, iterations, seed)
    gen = torch.Generator().manual_seed(seed)
    tot, n_obs, f1, f1_left, f1_right = 0., 0, [], [], []
    with torch.no_grad():
        g = model.grammar()
        for it in data:
            y, golds, cls = it["y"], it["golds"], it["cls"]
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
    p.add_argument("--data", choices=["pp", "jht", "rrr"], required=True)
    p.add_argument("--data-path", help="--data jht: treebank.json; --data rrr: training quadruples")
    p.add_argument("--test-path", help="--data rrr: test quadruples")
    p.add_argument("--dev-path", help="--data rrr: [optional] dev quadruples, evaluated at the end")
    p.add_argument("--embeddings", help="--data rrr: pickled {word: vector} dict")
    p.add_argument("--obs-dim", type=int, default=25, help="--data rrr: PCA dimension of the word vectors")
    p.add_argument("--supervised-fraction", type=float, default=0., help="--data rrr: labelled share of training")
    p.add_argument("--label-seed", type=int, default=0)
    p.add_argument("--cond-weight", type=float, default=0., help="lambda of the hybrid objective (labelled items)")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--segment-bars", type=int, default=8)
    p.add_argument("--jitter", type=float, default=0.1, help="--data jht: dequantisation noise")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--dim", type=int, default=4, help="--data pp: observation dimension")
    p.add_argument("--noise", type=float, default=0.9, help="--data pp: edge noise (all edges)")
    p.add_argument("--pp-coupling", type=float, default=0.9)
    p.add_argument("--warp", type=float, default=0.45)
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--max-len", type=int, default=7)
    p.add_argument("--n-train", type=int, default=None, help="default: 1500 for pp, all for rrr")
    p.add_argument("--n-test", type=int, default=None, help="default: 100 for pp, all for rrr")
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
    torch.set_default_dtype(getattr(torch, args.dtype))
    if args.data == "pp":
        args.n_train = 1500 if args.n_train is None else args.n_train
        args.n_test = 100 if args.n_test is None else args.n_test
    if args.supervised_fraction and args.data != "rrr":
        raise ValueError("--supervised-fraction needs --data rrr")
    if args.cond_weight < 0 or (args.cond_weight > 0 and not args.supervised_fraction):
        raise ValueError("--cond-weight must be >= 0 and needs labelled items (--supervised-fraction)")

    dev = []
    if args.data == "rrr":
        import pp_quads
        if not (args.data_path and args.test_path and args.embeddings):
            raise ValueError("--data rrr needs --data-path, --test-path and --embeddings")
        train, dev, test = pp_quads.load(args.data_path, args.test_path, args.embeddings, args.obs_dim,
                                         args.n_train, args.n_test, args.dev_path)
        for it in train + dev + test:
            it["golds"], it["cls"] = [it["cands"][it["gold"]]], None
        print(f"baselines on test: preposition majority {pp_quads.preposition_majority(train, test)}, "
              f"logistic regression {pp_quads.logistic_regression(train, test)}", flush=True)
    elif args.data == "jht":
        if not args.data_path:
            raise ValueError("--data jht needs --data-path")
        train, test = jht_data(args.data_path, args.segment_bars, args.test_fraction, args.jitter, args.seed)
    else:
        train, test = pp_data(args)
    obs_dim = train[0]["y"].shape[1]
    if args.data == "rrr":
        struct = pp_quads.quad_structure()
    elif args.grammar == "lexical":
        if args.classes == "true":
            if args.data != "pp":
                raise ValueError("--classes true needs --data pp")
            n_classes = len(TOY_CLASSES)
        else:
            n_classes = int(args.classes)
            C = kmeans(torch.cat([it["y"] for it in train]).numpy(), n_classes, args.seed)
            for it in train + test:
                it["cls"] = ((it["y"].numpy()[:, None] - C[None]) ** 2).sum(-1).argmin(1).tolist()
        struct = lexical_structure(args.n_types, n_classes)
    else:
        struct = anonymous_structure(args.n_types)
        for it in train + test:
            it["cls"] = None
    n_sup = int(round(args.supervised_fraction * len(train)))
    labelled = set(np.random.default_rng(args.label_seed).permutation(len(train))[:n_sup].tolist())
    print(f"{len(train)} train ({len(labelled)} labelled) / {len(test)} test sequences, lengths "
          f"{min(len(it['y']) for it in train)}-{max(len(it['y']) for it in train)}, obs dim {obs_dim}", flush=True)

    torch.manual_seed(args.model_seed)
    model = TypedModel(*struct, d=args.latent_dim, obs_dim=obs_dim, components=args.components,
                       hidden=tuple(args.hidden), emb_dim=args.emb_dim, init_std=args.init_std,
                       rule_param=args.rule_param, gram_dim=args.gram_dim)
    model.lexical_k = args.n_types if args.grammar == "lexical" and args.data != "rrr" else None
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.model_seed)
    hist, start, t0 = [], 0, time.time()
    free = ("out", "threads", "checkpoint", "is_eval_samples", "k_eval", "n_test", "data_path", "test_path",
            "dev_path", "embeddings")
    if args.checkpoint and os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint)
        ck["args"] = {k: ck["args"].get(k, p.get_default(k)) for k in vars(args)}   # options added since
        if args.data == "jht":  # (jht ignores --n-train; older checkpoints stored the pp default)
            free = free + ("n_train",)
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
            n = sum(len(train[i]["y"]) for i in batch)
            for i in batch:     # backward per sequence (same gradient as the batch sum; memory of one graph)
                y, cls = train[i]["y"], train[i]["cls"]
                allowed = train[i]["golds"][0] if i in labelled else None
                gen_state = gen.get_state()
                try:
                    z, lw = is_bound(model, y, args.is_samples, args.k_train, args.iterations, gen, classes=cls,
                                     allowed=allowed)
                    obj = z
                    if allowed is not None and args.cond_weight > 0:     # + lambda (log p(y, T) - log p(y))
                        # log p(y) as the log-sum over the candidate analyses, reusing the gold estimate, so that
                        # the estimate of log p(T | y) stays <= 0
                        others = [is_bound(model, y, args.is_samples, args.k_train, args.iterations, gen,
                                           classes=cls, allowed=c)[0]
                                  for j, c in enumerate(train[i]["cands"]) if j != train[i]["gold"]]
                        z_all = torch.logsumexp(torch.stack([z] + others), 0)
                        obj = z + args.cond_weight * (z - z_all)
                except Exception:
                    if args.checkpoint:     # keep the failing state for diagnosis
                        torch.save({"model": model.state_dict(), "epoch": epoch, "index": i, "gen": gen_state,
                                    "args": vars(args)},
                                   args.checkpoint + ".fail")
                    print(f"failed on training sequence {i} (length {len(y)}) in epoch {epoch}", flush=True)
                    raise
                (-obj / n).backward()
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
        note = " (log p(y, T) on labelled items)" if labelled else ""
        print(f"epoch {epoch}: train LL/obs {hist[-1]:.3f}{note}, mean relative ESS {np.mean(ess):.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if args.checkpoint:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "hist": hist,
                        "epoch": epoch, "args": vars(args)}, args.checkpoint + ".tmp")
            os.replace(args.checkpoint + ".tmp", args.checkpoint)
    res = evaluate(model, test, args.is_eval_samples, args.k_eval, args.iterations, seed=args.seed + 12345)
    if "span_f1" in res:
        print(f"test LL/obs {res['ll']:.3f}, MBR span F1 {res['span_f1']:.3f} (left-branching {res['left_f1']:.3f}, "
              f"right-branching {res['right_f1']:.3f})", flush=True)
    else:
        print(f"test {json.dumps(res)}", flush=True)
    if dev:
        res["dev"] = evaluate(model, dev, args.is_eval_samples, args.k_eval, args.iterations, seed=args.seed + 54321)
        print(f"dev {json.dumps(res['dev'])}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "hist": hist, **res}, f, indent=1)
        torch.save(model.state_dict(), os.path.splitext(args.out)[0] + ".pt")


if __name__ == "__main__":
    main()
