"""
Verb vs noun attachment of PPs on the PP test bed
=================================================

Scores how well trained typed RBNs (``typed_train.py --checkpoint``) recover the attachment of each prepositional
phrase, in dependency terms: a PP (the largest node starting at a preposition) attaches to the verb if its parent's
part to the left of it contains the verb (``VP -> VP PP`` and ``S -> S PP`` alike), to a noun otherwise, and to
nothing (``O``) if nothing lies to its left (a preposition first in the sentence). This works for
any untyped trees, so also for learned (lexical or anonymous) grammars. Each model's posterior over a sentence's
attachments (the tuple over its PPs, from :func:`typed_gm.typed_guided_importance_sampling`) is compared with the
generator's (exact, or :func:`pp_testbed.reference_pp` for a warped generator) by total variation distance and by
whether the most probable attachments agree.

Usage::

    python pp_attachment.py CKPT [CKPT ...] [--n-test 100] [--seed 777] [--cache refs.pkl]

Run with ``PYTHONPATH=<repo>:<repo>/experiments/neural_rbn``.
"""
import argparse
import os
import pickle

import numpy as np
import torch


def attachments(tree, types):
    """Attachment of each PP of a sentence, in order: ``"V"``, ``"N"`` or ``"O"`` (see module docstring).

    :param tree: set of the tree's non-leaf spans ``(i, k)``
    :param types: word classes (``"NP"``, ``"V"``, ``"P"``) of the sentence's words
    """
    spans = set(tree) | {(i, i + 1) for i in range(len(types))}
    out = []
    for i, t in enumerate(types):
        if t != "P":
            continue
        k = max(e for b, e in spans if b == i)          # the largest node starting at the preposition: the PP
        parents = [s for s in spans if s[0] < i and s[1] >= k]
        if not parents:
            out.append("O")
            continue
        parent = min(parents, key=lambda s: s[1] - s[0])
        out.append("V" if any(types[j] == "V" for j in range(parent[0], i)) else "N")
    return tuple(out)


def attachment_posterior(tree_posterior, types):
    """Posterior over attachment tuples from a posterior over trees (frozenset of non-leaf spans -> probability)."""
    out = {}
    for tree, p in tree_posterior.items():
        a = attachments(tree, types)
        out[a] = out.get(a, 0.) + p
    return out


def generator_kwargs(args):
    """:func:`pp_testbed.make_pp_spec` arguments of a training run (with defaults for older checkpoints)."""
    return dict(dim=args["dim"], noise=args["noise"], term_std=args["term_std"], pp_coupling=args["pp_coupling"],
                vp_own=args.get("vp_own", 0.), obj_noise=args.get("obj_noise"), pp_align=args.get("pp_align", False),
                head_noise=args.get("head_noise", 0.05), warp=args.get("warp", 0.),
                warp_scale=args.get("warp_scale", 2.))


def main():
    from ambiguity_testbeds import tree_spans
    from pp_testbed import make_pp_spec, sample_pp, exact_pp, reference_pp
    from typed_train import build, leaf_types, min_std_at
    from typed_gm import typed_gaussian_mixture_inside, typed_guided_importance_sampling
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("checkpoints", nargs="+", help="checkpoints of runs on the same generator")
    p.add_argument("--n-test", type=int, default=100, help="test sentences (each with at least one PP)")
    p.add_argument("--seed", type=int, default=777, help="test sentences (independent of training data)")
    p.add_argument("--is-samples", type=int, default=1000)
    p.add_argument("--ref-samples", type=int, default=5000, help="for the reference of a warped generator")
    p.add_argument("--cache", default=None, help="store/reuse the generator's attachment posteriors here")
    a = p.parse_args()
    torch.set_default_dtype(torch.float64)
    cks = [torch.load(path) for path in a.checkpoints]
    first = cks[0]["args"]
    setting = (generator_kwargs(first), first["min_len"], first["max_len"], a.seed, a.n_test, a.ref_samples)
    for path, ck in zip(a.checkpoints, cks):
        args = ck["args"]
        if (generator_kwargs(args), args["min_len"], args["max_len"]) != setting[:3]:
            raise ValueError(f"{path}: trained on another generator than {a.checkpoints[0]}")
        if args.get("induced_classes"):
            raise ValueError(f"{path}: --induced-classes runs need their induced word classes; not supported")
        if ck.get("epoch", -1) != args["epochs"] - 1:
            raise ValueError(f"{path}: unfinished run (epoch {ck.get('epoch')} of {args['epochs']})")
        if args.get("mirror"):
            raise ValueError(f"{path}: --mirror runs see reversed sentences; not supported")
        if args.get("seed") == a.seed:
            raise ValueError(f"{path}: trained with --seed {a.seed}; pick another --seed for fresh test sentences")
    spec = make_pp_spec(**setting[0])
    rng = np.random.default_rng(a.seed)
    test = []
    while len(test) < a.n_test:
        y, _, types = sample_pp(spec, first["min_len"], first["max_len"], rng, return_types=True)
        if "P" in types:
            test.append((y, types))
    if a.cache and os.path.exists(a.cache):
        with open(a.cache, "rb") as f:
            cached_setting, refs = pickle.load(f)
        if cached_setting != setting:
            raise ValueError(f"{a.cache} holds references for another setting")
    else:
        gen = torch.Generator().manual_seed(a.seed + 1)
        refs = []
        for y, types in test:
            if spec.warp:
                trees = reference_pp(spec, y, a.ref_samples, gen)["tree_posterior"]
            else:
                trees = {}
                for tr, lp in exact_pp(spec, y)["tree_log_posterior"].items():
                    key = frozenset(s for s in tree_spans(tr) if s[1] - s[0] > 1)
                    trees[key] = trees.get(key, 0.) + float(np.exp(lp))
            refs.append(attachment_posterior(trees, types))
        if a.cache:
            with open(a.cache, "wb") as f:
                pickle.dump((setting, refs), f)
    n_pp = sum(len(next(iter(ref))) for ref in refs)
    p_verb = sum(p * att.count("V") for ref in refs for att, p in ref.items()) / n_pp
    print(f"generator: P(verb attachment) {p_verb:.3f} over {n_pp} PPs in {len(test)} sentences", flush=True)
    for path, ck in zip(a.checkpoints, cks):
        args = ck["args"]
        defaults = dict(rules=None, induced_classes=0, rule_param="free", gram_dim=32, vp_beta_min=None)
        model = build(argparse.Namespace(**{**defaults, **args}), args["dim"])
        model.load_state_dict(ck["model"])
        model.bin_min_std = min_std_at(args.get("bin_min_std", "0"), 1.)      # as at the end of training
        with torch.no_grad():
            g = model.grammar()
        gen = torch.Generator().manual_seed(0)
        tvs, hits, verb, other = [], [], 0., 0.
        for (y, types), ref in zip(test, refs):
            with torch.no_grad():
                _, chart = typed_gaussian_mixture_inside(y, g, model.terminal, model.binary, model.d,
                                                         n_components=args.get("k_eval", 8),
                                                         iterations=args.get("iterations", 2), return_chart=True,
                                                         batched=True, binary_linearise=model.binary_linearise,
                                                         leaf_types=leaf_types(model, types))
                *_, trees = typed_guided_importance_sampling(y, g, model.terminal, model.binary, model.d,
                                                             n_samples=a.is_samples, chart=chart, generator=gen,
                                                             return_trees=True)
            post = attachment_posterior(trees, types)
            keys = set(post) | set(ref)
            tvs.append(0.5 * sum(abs(post.get(k, 0.) - ref.get(k, 0.)) for k in keys))
            hits.append(max(post, key=post.get) == max(ref, key=ref.get))
            verb += sum(p * att.count("V") for att, p in post.items())
            other += sum(p * att.count("O") for att, p in post.items())
        print(f"{path}: attachment TV {np.mean(tvs):.3f}, most probable attachments agree {np.mean(hits):.2f}, "
              f"P(verb) {verb / n_pp:.3f}, P(no left sibling) {other / n_pp:.3f}", flush=True)


if __name__ == "__main__":
    main()
