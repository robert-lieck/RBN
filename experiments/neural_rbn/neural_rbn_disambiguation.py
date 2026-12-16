"""
Delayed disambiguation: does particle inference keep locally unlikely modes?
===========================================================================

A linear-Gaussian RBN (identity maps, as in :meth:`rbnet.neural.ParticleRBN.linear_gaussian`) whose observations are
generated, with probability ``flip_prob``, from the sign-flipped latent :math:`F x` (first dimension negated) instead
of :math:`x` (:class:`rbnet.neural.SignFlipGaussian`). Locally, the latent behind an observation is therefore bimodal,
with the flipped mode being the *minority* mode for small ``flip_prob``. Which mode is correct can only be decided
from the context (siblings and ancestors). This is exactly the situation where exact dynamic programming keeps the
locally unlikely solution, but sampling may lose it. The exact likelihood is still available by enumerating trees and
flip patterns (:func:`rbnet.neural.exact_linear_gaussian_log_likelihood`).

We compare terminal proposals (unimodal, ignoring flips; the exact local posterior; a defensive 50/50 mixture) and
resampling settings (tempering ``alpha``, minimum particles per split) and report the bias of the log-likelihood
estimate, separately for sequences with and without flipped observations.

Run as ``python experiments/neural_rbn/neural_rbn_disambiguation.py`` (a few minutes on one CPU).
"""
import argparse
import json

import torch

from rbnet.neural import (ParticleRBN, ConditionalDiagGaussian, ConditionalMixtureDiagGaussian, SignFlipGaussian,
                          exact_linear_gaussian_log_likelihood)

STDS = dict(term_std=0.2, left_std=0.4, right_std=0.4, prior_std=1.5)


def make_model(flip_prob, proposal, n_particles=64, alpha=1., min_per_group=1):
    model = ParticleRBN.linear_gaussian(2, n_particles=n_particles, alpha=alpha, min_per_group=min_per_group, **STDS)
    term = model._cells[0].terminal_transition
    term.decoder = SignFlipGaussian(2, STDS["term_std"], flip_prob)
    if proposal == "unimodal":
        pass  # N(y, term_std^2), as for the plain linear-Gaussian model
    elif proposal == "exact local":
        term.encoder = SignFlipGaussian(2, STDS["term_std"], flip_prob)
    elif proposal == "defensive 50/50":
        term.encoder = SignFlipGaussian(2, STDS["term_std"], 0.5)
    elif proposal.startswith("learned"):
        # learned terminal encoder (trained with the sleep-phase loss, see learn_proposal)
        n_comp = 1 if "unimodal" in proposal else 2
        term.encoder = (ConditionalDiagGaussian(2, 2, hidden=(64, 64), init_std=0.5) if n_comp == 1 else
                        ConditionalMixtureDiagGaussian(2, 2, n_components=n_comp, hidden=(64, 64)))
        learn_proposal(model, term.encoder)
    else:
        raise ValueError(proposal)
    return model


def learn_proposal(model, encoder, steps=5000, lr=3e-3):
    """Train the terminal encoder with the sleep-phase loss (binary encoder stays analytic, i.e. fixed)."""
    # fixed seed for training, without resetting the global random state of the experiment
    with torch.random.fork_rng():
        torch.manual_seed(123)
        opt = torch.optim.Adam(encoder.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            model.sleep_loss(n_samples=8, max_len=8).backward()
            opt.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--n-seqs", type=int, default=20)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--flip-probs", type=float, nargs="+", default=[0.5, 0.2, 0.05])
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--proposals", nargs="+",
                        default=["unimodal", "exact local", "defensive 50/50"])
    parser.add_argument("--settings", nargs="+", default=["64,1,1", "64,0.5,1", "64,1,8", "256,1,1"],
                        help="K,alpha,min_per_group")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    results = []
    for flip_prob in args.flip_probs:
        gen = make_model(flip_prob, "unimodal")
        data, n_flipped = [], []
        # rejection: make half of the sequences contain at least one flipped observation (heuristic: an observation
        # counts as flipped if it is closer to the flipped latent; ambiguous observations may be mislabelled)
        while len(data) < args.n_seqs:
            y, tree, latents = gen.sample(min_len=args.n, max_len=args.n)
            leaves = torch.stack([latents[(i, i + 1)] for i in range(args.n)])
            flips = int(((y - leaves).norm(dim=-1) > (y - leaves * gen._cells[0].terminal_transition.decoder.sign)
                         .norm(dim=-1)).sum())
            want_flip = len(data) % 2 == 1
            if (flips > 0) == want_flip:
                data.append(y)
                n_flipped.append(flips)
        exact = [exact_linear_gaussian_log_likelihood(y, flip_prob=flip_prob, **STDS).item() for y in data]
        for proposal in args.proposals:
            trained = None
            for setting in args.settings:
                K, alpha, mpg = setting.split(",")
                K, alpha, mpg = int(K), float(alpha), int(mpg)
                model = make_model(flip_prob, proposal if trained is None else "unimodal", K, alpha, mpg)
                if trained is None:
                    trained = model._cells[0].terminal_transition.encoder
                else:
                    model._cells[0].terminal_transition.encoder = trained
                bias = {True: [], False: []}
                sds = []
                with torch.no_grad():
                    for y, ex, nf in zip(data, exact, n_flipped):
                        est = torch.stack([model.inside(y) for _ in range(args.reps)])
                        bias[nf > 0].append((est.mean() - ex).item())
                        sds.append(est.std().item())
                row = dict(flip_prob=flip_prob, proposal=proposal, K=K, alpha=alpha, min_per_group=mpg,
                           bias_no_flip=sum(bias[False]) / len(bias[False]),
                           bias_flip=sum(bias[True]) / len(bias[True]),
                           worst_flip=min(bias[True]), sd=sum(sds) / len(sds))
                results.append(row)
                print(f"flip_prob={flip_prob} {proposal:16s} K={K:3d} alpha={alpha} min/split={mpg}: "
                      f"bias without flips {row['bias_no_flip']:+.2f}, with flips {row['bias_flip']:+.2f} "
                      f"(worst {row['worst_flip']:+.1f}), sd {row['sd']:.2f}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
