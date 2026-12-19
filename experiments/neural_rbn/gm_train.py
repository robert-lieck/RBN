"""
Train a neural RBN (MLP decoders, no encoders) by maximising the Gaussian-mixture inside log-likelihood
(:mod:`gaussian_mixture_inside`) on the synthetic data of :mod:`neural_rbn_synthetic`. Run as
``PYTHONPATH=.:experiments/neural_rbn python experiments/neural_rbn/gm_train.py [options]``.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from rbnet.neural import ConditionalDiagGaussian, ConditionalMixtureDiagGaussian
from neural_rbn_synthetic import make_data, TERM_PROB
from gaussian_mixture_inside import (gaussian_mixture_inside, guided_importance_sampling, span_marginals_autograd,
                                     batched_gaussian_mixture_inside)
from ambiguity_testbeds import make_spec, sample, select, exact


def build(args):
    d, D, h = args.latent_dim, args.dim, tuple(args.hidden)
    term = ConditionalDiagGaussian(d, D, hidden=h, init_std=args.init_std)
    if args.decoder_components > 1:
        binary = ConditionalMixtureDiagGaussian(d, 2 * d, args.decoder_components, hidden=h, residual=True)
    else:
        binary = ConditionalDiagGaussian(d, 2 * d, hidden=h, init_std=args.init_std)
    return torch.nn.ModuleDict({"terminal": term, "binary": binary})


def evaluate(model, data, K, iterations, term_prob=TERM_PROB):
    with torch.no_grad():
        tot = sum(gaussian_mixture_inside(y, model["terminal"], model["binary"], term_prob, n_components=K,
                                          iterations=iterations).item() for y in data)
    return tot / sum(len(y) for y in data)


def _run_config(args):
    """Arguments that must match to resume from a checkpoint."""
    return {k: v for k, v in vars(args).items() if k not in ("threads", "out", "checkpoint", "max_steps", "device", "k_eval", "is_eval_samples",
                                                            "pun_test")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=20)
    p.add_argument("--latent-dim", type=int, default=20)
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    p.add_argument("--decoder-components", type=int, default=2)
    p.add_argument("--init-std", type=float, default=0.5)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--min-len", type=int, default=2)
    p.add_argument("--max-len", type=int, default=8)
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-final", type=float, default=3e-4)
    p.add_argument("--k-train", type=int, default=4)
    p.add_argument("--k-eval", type=int, default=16)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (quick tests)")
    p.add_argument("--float32", action="store_true", help="compute in float32 (default: float64)")
    p.add_argument("--objective", choices=["mixture", "is"], default="mixture",
                   help="mixture: the mixture-pass value (not a bound, can be exploited); is: importance sampling "
                        "with the mixture chart as proposal (log mean weight, gradient through log p only)")
    p.add_argument("--is-samples", type=int, default=64, help="samples per sequence for --objective is")
    p.add_argument("--is-eval-samples", type=int, default=0,
                   help="if > 0, also report the test LL by guided importance sampling with this many samples")
    p.add_argument("--data", choices=["synthetic", "testbed"], default="synthetic",
                   help="synthetic: paper-style transposition data; testbed: ambiguity test bed (exact evaluation)")
    p.add_argument("--regime", default="both", choices=["unambiguous", "meaning", "structure", "both"], help="test-bed regime: unambiguous, meaning, structure or both")
    p.add_argument("--term-std", type=float, default=0.1, help="test-bed terminal noise (--noise: transitions)")
    p.add_argument("--pun-test", type=int, default=0, help="test beds: also evaluate on this many pun sequences")
    p.add_argument("--out", default=None)
    p.add_argument("--checkpoint", default=None,
                   help="save model, optimiser and RNG state here after every epoch, and resume from it if it exists")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if not args.float32:
        torch.set_default_dtype(torch.float64)
    dev = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    spec, puns = None, []
    if args.data == "testbed":
        if args.max_len > 6:
            raise ValueError("--data testbed evaluates exactly (cost exponential in length): use --max-len <= 6")
        spec = make_spec(args.regime, dim=args.dim, noise=args.noise, term_std=args.term_std)
        term_prob = spec.terminal_prob
        draw = lambda m: [torch.as_tensor(sample(spec, args.min_len, args.max_len, rng)[0],
                                          dtype=torch.get_default_dtype()).to(dev) for _ in range(m)]
        train, test = draw(args.n_train), draw(args.n_test)
        if args.pun_test:
            try:
                puns = [torch.as_tensor(y, dtype=torch.get_default_dtype()).to(dev)
                        for y, _, _ in select(spec, args.pun_test, args.min_len, args.max_len, rng, "pun")]
            except RuntimeError as e:
                print(f"no pun test set: {e}", flush=True)
    else:
        term_prob = TERM_PROB
        train = [y.to(dev) for y, _ in make_data(args.n_train, args.noise, args.min_len, args.max_len, rng, args.dim)]
        test = [y.to(dev) for y, _ in make_data(args.n_test, args.noise, args.min_len, args.max_len, rng, args.dim)]
    torch.manual_seed(args.model_seed)
    model = build(args).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    hist, step, t0, start = [], 0, time.time(), 0
    gen = torch.Generator().manual_seed(args.model_seed)
    if args.checkpoint and os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint, map_location="cpu")
        saved = {k: ck["args"].get(k, p.get_default(k)) for k in _run_config(args)}   # older checkpoints: defaults
        mismatch = {k: (v, saved[k]) for k, v in _run_config(args).items() if saved[k] != v}
        if mismatch:
            raise ValueError(f"checkpoint {args.checkpoint} is from a different configuration: {mismatch}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        hist, step, start = ck["hist"], ck["step"], ck["epoch"] + 1
        print(f"resumed after epoch {ck['epoch']} (step {step})", flush=True)
    for epoch in range(start, args.epochs):
        frac = epoch / max(1, args.epochs - 1)
        for g in opt.param_groups:
            g["lr"] = args.lr_final + (args.lr - args.lr_final) * 0.5 * (1 + math.cos(math.pi * frac))
        perm = torch.randperm(len(train), generator=gen).tolist()
        tot, n_obs = 0., 0
        for b in range(0, len(perm), args.batch_size):
            batch = [train[i] for i in perm[b:b + args.batch_size]]
            opt.zero_grad()
            if args.objective == "is":
                # proposal charts: batched over sequences of equal length (no gradients needed)
                charts = {}
                with torch.no_grad():
                    for L in sorted({len(y) for y in batch}):
                        ids = [i for i, y in enumerate(batch) if len(y) == L]
                        _, ch = batched_gaussian_mixture_inside(torch.stack([batch[i] for i in ids]), model["terminal"],
                                                                model["binary"], term_prob,
                                                                n_components=args.k_train,
                                                                iterations=args.iterations, return_charts=True)
                        charts.update(zip(ids, ch))
                ll = sum(guided_importance_sampling(y, model["terminal"], model["binary"], term_prob,
                                                    n_samples=args.is_samples, chart=charts[i], generator=gen,
                                                    grad=True)[0]
                         for i, y in enumerate(batch))
            else:
                ll = sum(gaussian_mixture_inside(y, model["terminal"], model["binary"], term_prob,
                                                 n_components=args.k_train, iterations=args.iterations)
                         for y in batch)
            n = sum(len(y) for y in batch)
            (-ll / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
            opt.step()
            tot += ll.item()
            n_obs += n
            step += 1
            if step % 20 == 0:
                print(f"step {step}: train LL/obs {ll.item() / n:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        hist.append(tot / n_obs)
        print(f"epoch {epoch}: train LL/obs {hist[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
        stopped_mid_epoch = args.max_steps and step >= args.max_steps and b + args.batch_size < len(perm)
        if args.checkpoint and not stopped_mid_epoch:
            tmp = args.checkpoint + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "hist": hist,
                        "step": step, "epoch": epoch, "args": _run_config(args)}, tmp)
            os.replace(tmp, args.checkpoint)
        if args.max_steps and step >= args.max_steps:
            break
    test_ll = evaluate(model, test, args.k_eval, args.iterations, term_prob)
    print(f"test LL/obs (K={args.k_eval}): {test_ll:.3f}", flush=True)
    test_is = None
    if args.is_eval_samples > 0:
        g = torch.Generator().manual_seed(0)
        test_is = sum(guided_importance_sampling(y, model["terminal"], model["binary"], term_prob,
                                                 n_samples=args.is_eval_samples, n_components=args.k_eval,
                                                 iterations=max(args.iterations, 3), generator=g)[0].item()
                      for y in test) / sum(len(y) for y in test)
        print(f"test LL/obs, importance sampling ({args.is_eval_samples} samples): {test_is:.3f}", flush=True)
    extra = {}
    if spec is not None:
        for name, data in (("test", test), ("pun", puns)):
            if not data:
                continue
            ex, err = 0., []
            for y in data:
                ref = exact(spec, y.cpu())
                ex += float(ref["log_likelihood"])
                m = span_marginals_autograd(y, model["terminal"], model["binary"], term_prob,
                                            n_components=args.k_eval, iterations=max(args.iterations, 3))
                spans = set(m) | set(ref["span_marginals"])
                err.append(max(abs(float(m.get(sp, 0.)) - float(ref["span_marginals"].get(sp, 0.))) for sp in spans))
            n_obs = sum(len(y) for y in data)
            key = name + "_exact"
            extra[key] = {"exact": ex / n_obs, "span_err": sum(err) / len(err)}
            if name == "pun":
                extra[key]["model"] = evaluate(model, data, args.k_eval, args.iterations, term_prob)
            print(f"{name}: exact LL/obs {ex / n_obs:.3f}, span marginal error {sum(err) / len(err):.3f}"
                  + (f", model LL/obs {extra[key]['model']:.3f}" if "model" in extra[key] else ""), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "hist": hist, "test": test_ll, "test_is": test_is, **extra}, f, indent=1)
        torch.save(model.state_dict(), args.out.rsplit(".", 1)[0] + ".pt")


if __name__ == "__main__":
    main()
