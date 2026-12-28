"""
Exact likelihoods of linear typed RBNs on the PP test bed
=========================================================

For a :class:`typed_train.TypedModel` whose decoders are affine in the latent (``hidden=()`` and no
variance-preserving sphere), every typed tree with a choice of mixture component per node is a linear-Gaussian
model, so the exact log-likelihood follows by enumerating trees and components (as :func:`pp_testbed.exact_pp` does
for the generator). This separates model quality from the looseness of the importance-sampling estimate. Models with MLP decoders
get only the importance-sampling estimate, and a warped (nonlinear) generator's likelihood comes from importance
sampling with its true decoders (:func:`pp_testbed.reference_pp`).
:func:`set_true_params` puts the generator's parameters into such a model (true rule set, ``--rule-param free``).

Usage (checkpoints written by ``typed_train.py --checkpoint``)::

    python typed_exact.py CKPT [CKPT ...] [--n-test 300] [--is-samples 2000]

Run with ``PYTHONPATH=<repo>:<repo>/experiments/neural_rbn``.
"""
import argparse
import math

import numpy as np
import torch


def _affine(fn, d, dtype):
    """Mean of an affine map ``fn`` (latent (N, d) -> means (N, ...)) as offset and Jacobian (..., d)."""
    X = torch.cat([torch.zeros(1, d, dtype=dtype), torch.eye(d, dtype=dtype)])
    out = fn(X)
    c = out[0]
    return c, (out[1:] - c).movedim(0, -1)


def linear_parts(model):
    """Affine decoders of a linear model: per rule (offsets (M, 2d), maps (M, 2d, d), stds (M, 2d), log mixture
    weights (M,)) and per type (offset (O,), map (O, d), std (O,))."""
    if model.vp_sphere or any(isinstance(m, torch.nn.Tanh) for m in model.bin_net.modules()):
        raise ValueError("exact likelihoods need affine decoders (hidden=() and no sphere bottleneck)")
    d, dt = model.d, model.A.dtype
    rules = []
    with torch.no_grad():
        for r in range(len(model.rules)):
            comp = model.binary(torch.zeros(d + 1, d, dtype=dt), r).component_distribution.base_dist
            c, J = _affine(lambda X: model.binary(X, r).component_distribution.base_dist.loc, d, dt)
            rules.append((c, J, comp.scale[0], torch.log_softmax(model.mix_logits[r], -1)))
        terms = []
        for t in range(model.K):
            c, J = _affine(lambda X: model.terminal(X, t).base_dist.loc, d, dt)
            terms.append((c, J, model.terminal(torch.zeros(1, d, dtype=dt), t).base_dist.scale[0]))
    return rules, terms


def exact_model(model, y, parts=None, max_entries=200000):
    """Exact log p(y) and posterior over untyped trees (frozenset of non-leaf spans -> prob) of a linear model."""
    from ambiguity_testbeds import tree_spans
    rules, terms = linear_parts(model) if parts is None else parts
    with torch.no_grad():
        g = model.grammar()
    y = torch.as_tensor(y, dtype=torch.float64)
    n, d = y.shape[0], model.d
    term_logp, rule_logp, root_logp = (v.double() for v in (g.term_logp, g.rule_logp, g.root_logp))
    bin_logp = torch.log(-torch.expm1(term_logp)).nan_to_num(neginf=-math.inf)
    chart = {}
    for i in range(n):
        comps = []
        for t in range(model.K):
            if term_logp[t] > -math.inf:
                c, J, s = (v.double() for v in terms[t])
                comps.append(((i, i + 1), t, float(term_logp[t]), J, c, torch.diag(s ** 2)))
        chart[(i, i + 1)] = comps
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            k, comps = i + length, []
            for j in range(i + 1, k):
                for r, (t, lt, rt) in enumerate(model.rules):
                    if bin_logp[t] == -math.inf:
                        continue
                    c, J, s, lw = (v.double() for v in rules[r])
                    for tl, typ_l, wl, Gl, hl, Sl in chart[(i, j)]:
                        if typ_l != lt:
                            continue
                        for tr, typ_r, wr, Gr, hr, Sr in chart[(j, k)]:
                            if typ_r != rt:
                                continue
                            for m in range(c.shape[0]):
                                AL, AR, cL, cR, sL, sR = J[m, :d], J[m, d:], c[m, :d], c[m, d:], s[m, :d], s[m, d:]
                                G = torch.cat([Gl @ AL, Gr @ AR])
                                h = torch.cat([hl + Gl @ cL, hr + Gr @ cR])
                                S = torch.block_diag(Gl @ torch.diag(sL ** 2) @ Gl.T + Sl,
                                                     Gr @ torch.diag(sR ** 2) @ Gr.T + Sr)
                                w = float(bin_logp[t] + rule_logp[r] + lw[m]) + wl + wr
                                comps.append((((i, k), tl, tr), t, w, G, h, S))
            if len(comps) > max_entries:
                raise ValueError(f"span {(i, k)} has {len(comps)} components: sentence too long for enumeration")
            chart[(i, k)] = comps
    flat, tree_ll = y.reshape(-1), {}
    for tree, t, w, G, h, S in chart[(0, n)]:
        if root_logp[t] == -math.inf:
            continue
        ll = w + float(root_logp[t]) + torch.distributions.MultivariateNormal(
            h, covariance_matrix=G @ G.T + S).log_prob(flat).item()
        key = frozenset(s for s in tree_spans(tree) if s[1] - s[0] > 1)
        tree_ll.setdefault(key, []).append(ll)
    if not tree_ll:
        raise ValueError("the sequence has no analysis under the model")
    tree_ll = {tr: float(torch.logsumexp(torch.tensor(v), 0)) for tr, v in tree_ll.items()}
    total = float(torch.logsumexp(torch.tensor(list(tree_ll.values())), 0))
    return total, {tr: math.exp(v - total) for tr, v in tree_ll.items()}


def set_true_params(model, spec, floor=0.):
    """Generator parameters in a linear model with the true rule set (``pp_structure()``, ``rule_param="free"``,
    ``hidden=()``, any number of components: all get the same map). ``floor``: the model's ``bin_min_std``, which is
    added to its binary stds (must be below every true binary std)."""
    from pp_testbed import RULES
    from typed_train import PP_TYPES
    if model.rule_param != "free" or model.vp_beta_min is not None:
        raise ValueError("set_true_params needs rule_param='free' and no bottleneck")
    if spec.warp:
        raise ValueError("set_true_params needs a linear generator (warp = 0)")
    true = [(t, lt, rt) for t, lt, rt, _ in RULES]
    names = [tuple(PP_TYPES[i] for i in r) for r in model.rules]
    if sorted(names) != sorted(true):
        raise ValueError("set_true_params needs the true rule set")
    with torch.no_grad():
        for r, name in enumerate(names):
            q = true.index(name)
            A_L, A_R = spec.maps[q]
            sl, sr = spec.noise[q]
            model.A[r] = torch.cat([A_L, A_R]).to(model.A.dtype)
            if min(sl, sr) <= floor:
                raise ValueError(f"true std {min(sl, sr)} of rule {name} is not above the floor {floor}")
            model.log_std[r] = torch.cat([torch.full((model.d,), math.log(sl - floor)),
                                          torch.full((model.d,), math.log(sr - floor))])
            model.rule_logits[r] = spec.rule_logp[q]
        model.mix_logits.zero_()
        for mod in (model.bin_net, model.term_net):
            for p in mod.parameters():
                p.zero_()
        for t, name in enumerate(PP_TYPES):
            model.B[t] = torch.eye(model.d)
            model.b[t] = spec.offsets[name].to(model.b.dtype) if name in spec.offsets else 0.
            model.term_log_std[t] = math.log(spec.term_std)
            p = spec.term_prob.get(name, 0.)
            model.term_logits[t] = math.log(p) - math.log1p(-p) if 0 < p < 1 else 0.
            model.root_logits[t] = 0.


def main():
    from typed_train import TypedModel, pp_structure, parse_rules, is_bound
    from pp_testbed import make_pp_spec, sample_pp
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("checkpoints", nargs="+",
                   help="checkpoints of typed_train.py --checkpoint runs (exact likelihoods for linear models; models "
                        "with MLP decoders get only the IS estimate)")
    p.add_argument("--true", action="store_true", help="also evaluate the generator's parameters in the model class")
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--is-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=12345, help="test sentences (independent of training data)")
    p.add_argument("--ref-samples", type=int, default=20000,
                   help="importance samples per sentence for the true likelihood of a warped generator")
    a = p.parse_args()
    torch.set_default_dtype(torch.float64)           # as typed_train
    from typed_train import min_std_at

    def evaluate(model, spec, test, true_ll, label, k=8, iterations=2):
        linear = not model.hidden and not model.vp_sphere
        parts = linear_parts(model) if linear else None
        gen = torch.Generator().manual_seed(0)
        ex, isv, n_obs = 0., 0., 0
        for y in test:
            if linear:
                ex += exact_model(model, y, parts)[0]
            with torch.no_grad():
                isv += is_bound(model, y, a.is_samples, k, iterations, gen, grad=False)[0].item()
            n_obs += len(y)
        ref = "true LL (IS, biased low)" if spec.warp else "true LL"
        if linear:
            print(f"{label}: exact model LL/obs {ex / n_obs:.4f}, IS {isv / n_obs:.4f} (IS - exact "
                  f"{(isv - ex) / n_obs:+.4f}), {ref}/obs {true_ll / n_obs:.4f} (model - true "
                  f"{(ex - true_ll) / n_obs:+.4f})", flush=True)
        else:
            print(f"{label}: model IS LL/obs {isv / n_obs:.4f} (MLP decoders: no exact value), {ref}/obs "
                  f"{true_ll / n_obs:.4f} (model IS - true {(isv - true_ll) / n_obs:+.4f})", flush=True)

    cache = {}

    def data(args):
        """Generator, test sentences and the generator's total log-likelihood of them (exact, or IS with the true
        decoders for a warped generator), computed once per generator setting."""
        from pp_testbed import exact_pp, reference_pp
        kw = dict(dim=args["dim"], noise=args["noise"], term_std=args["term_std"], pp_coupling=args["pp_coupling"],
                  vp_own=args.get("vp_own", 0.), obj_noise=args.get("obj_noise"),
                  pp_align=args.get("pp_align", False), head_noise=args.get("head_noise", 0.05),
                  warp=args.get("warp", 0.), warp_scale=args.get("warp_scale", 2.))
        key = tuple(sorted(kw.items())) + (args["min_len"], args["max_len"])
        if key not in cache:
            spec = make_pp_spec(**kw)
            rng = np.random.default_rng(a.seed)
            test = [sample_pp(spec, args["min_len"], args["max_len"], rng)[0] for _ in range(a.n_test)]
            gen = torch.Generator().manual_seed(a.seed + 1)
            true_ll = sum(reference_pp(spec, y, a.ref_samples, gen)["log_likelihood"] if spec.warp
                          else exact_pp(spec, y)["log_likelihood"] for y in test)
            cache[key] = spec, test, true_ll
        return cache[key]

    for path in a.checkpoints:
        ck = torch.load(path)
        args = ck["args"]
        if args.get("grammar", "known") != "known" or args.get("mirror"):
            raise ValueError(f"{path}: exact likelihoods only for --grammar known runs without --mirror")
        struct = pp_structure(parse_rules(args["rules"]) if args.get("rules") else None)
        model = TypedModel(*struct, d=args["latent_dim"], obs_dim=args["dim"], components=args["components"],
                           hidden=tuple(args["hidden"]), emb_dim=args["emb_dim"], init_std=args["init_std"],
                           rule_param=args.get("rule_param", "free"), gram_dim=args.get("gram_dim", 32),
                           vp_beta_min=args.get("vp_beta_min"))
        model.load_state_dict(ck["model"])
        model.bin_min_std = min_std_at(args.get("bin_min_std", "0"), 1.)      # as typed_train's evaluation
        if args.get("seed") == a.seed:
            raise ValueError(f"{path}: trained with --seed {a.seed}; pick another --seed for fresh test sentences")
        spec, test, true_ll = data(args)
        evaluate(model, spec, test, true_ll, path, args.get("k_eval", 8), args.get("iterations", 2))
        if a.true and spec.warp:
            print("  (--true: the warped generator has no parameters in the linear model class; skipped)")
        if a.true and not spec.warp:
            tm = TypedModel(*pp_structure(), d=args["dim"], obs_dim=args["dim"], components=1, hidden=(),
                            emb_dim=args["emb_dim"])
            set_true_params(tm, spec)
            evaluate(tm, spec, test, true_ll, "  generator parameters")


if __name__ == "__main__":
    main()
