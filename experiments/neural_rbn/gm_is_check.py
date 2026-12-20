"""
Check the Gaussian-mixture inside pass (not a bound) against an unbiased importance-sampling estimate whose proposal
is built from the mixture chart (:func:`gaussian_mixture_inside.guided_importance_sampling`), for a model trained with
``gm_train.py`` (``--ckpt``, same architecture flags) or for the true synthetic model (``--true``). The test set is
regenerated as in ``gm_train.py`` (same ``--seed``, ``--n-train``, ``--n-test``, lengths and noise).
"""
import argparse
import json

import numpy as np
import torch

from neural_rbn_toy import FunctionGaussian
from neural_rbn_synthetic import make_data, TERM_PROB, TranspositionMixture, NON_TERM_STD
from gaussian_mixture_inside import gaussian_mixture_inside, guided_importance_sampling
from gm_train import build


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--true", action="store_true")
    p.add_argument("--dim", type=int, default=20)
    p.add_argument("--latent-dim", type=int, default=20)
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    p.add_argument("--decoder-components", type=int, default=2)
    p.add_argument("--init-std", type=float, default=0.5)
    p.add_argument("--decoder", choices=["mlp", "linear", "hybrid"], default="mlp")
    p.add_argument("--terminal-decoder", choices=["mlp", "linear"], default="mlp")
    p.add_argument("--mixture-weights", choices=["input", "global", "equal"], default="input")
    p.add_argument("--component-linear-init", type=float, default=0.)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--min-len", type=int, default=2)
    p.add_argument("--max-len", type=int, default=8)
    p.add_argument("--n-train", type=int, default=3000)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-eval", type=int, default=50, help="evaluate the first n-eval test sequences")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(args.seed)
    make_data(args.n_train, args.noise, args.min_len, args.max_len, rng, args.dim)
    test = [y for y, _ in make_data(args.n_test, args.noise, args.min_len, args.max_len, rng, args.dim)][:args.n_eval]
    if args.true:
        term, binary = FunctionGaussian(lambda x: x, args.noise), TranspositionMixture(NON_TERM_STD)
        binary.latent_dim = args.dim
    else:
        model = build(args)
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        term, binary = model["terminal"], model["binary"]
    gen = torch.Generator().manual_seed(0)
    rows, n_obs = [], 0
    for y in test:
        with torch.no_grad():
            gm, chart = gaussian_mixture_inside(y, term, binary, TERM_PROB, n_components=args.k,
                                                iterations=args.iterations, return_chart=True)
        z, lw = guided_importance_sampling(y, term, binary, TERM_PROB, n_samples=args.samples, chart=chart,
                                           generator=gen)
        w = torch.softmax(lw, 0)
        rows.append(dict(n=len(y), gm=gm.item(), is_=z.item(), ess=(1 / (w ** 2).sum()).item(),
                         max_w=w.max().item()))
        n_obs += len(y)
        print("n=%d gm %.3f IS %.3f ess %.0f" % (len(y), gm, z, rows[-1]["ess"]), flush=True)
    res = dict(args=vars(args), gm=sum(r["gm"] for r in rows) / n_obs, is_=sum(r["is_"] for r in rows) / n_obs,
               median_ess=float(np.median([r["ess"] for r in rows])), rows=rows)
    print("per obs: gm %.3f IS %.3f, median ESS %.0f" % (res["gm"], res["is_"], res["median_ess"]))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
