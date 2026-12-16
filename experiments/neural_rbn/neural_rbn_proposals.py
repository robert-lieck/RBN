"""
Training proposals (encoders) for a fixed generative model
=========================================================

For a fixed linear-Gaussian RBN (exact likelihood available), learn MLP encoders from scratch with

- the IWAE objective (maximise :math:`\\log\\hat p(Y)` w.r.t. encoder parameters only), or
- the sleep-phase objective (:meth:`rbnet.neural.ParticleRBN.sleep_loss`: maximum likelihood on samples from the
  model)

and track the gap :math:`\\mathbb{E}[\\log\\hat p] - \\log p` on held-out sequences. Short run (a few minutes).
"""
import argparse
import json
import time

import torch

from rbnet.neural import ParticleRBN, exact_linear_gaussian_log_likelihood

STDS = dict(term_std=0.3, left_std=0.5, right_std=0.4)


@torch.no_grad()
def gap(model, data, exact, reps=5):
    return sum((torch.stack([model.inside(y) for _ in range(reps)]).mean() - ex).item()
               for y, ex in zip(data, exact)) / len(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    gen = ParticleRBN.linear_gaussian(2, **STDS)
    train = [gen.sample(4, 8)[0] for _ in range(500)]
    test = [gen.sample(8, 8)[0] for _ in range(15)]
    exact = [exact_linear_gaussian_log_likelihood(y, **STDS).item() for y in test]
    ref = ParticleRBN.linear_gaussian(2, n_particles=args.k, **STDS)
    print(f"analytic proposals: gap {gap(ref, test, exact):+.3f}", flush=True)
    results = {"analytic": gap(ref, test, exact)}
    for method in ["iwae", "sleep", "sleep+iwae"]:
        torch.manual_seed(1)
        model = ParticleRBN.linear_gaussian(2, n_particles=args.k, analytic_proposals=False, encoder_hidden=(64, 64),
                                            **STDS)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=1e-3)
        hist = [(0, gap(model, test, exact))]
        t = time.time()
        for step in range(1, args.steps + 1):
            opt.zero_grad()
            loss = 0.
            if "iwae" in method:
                y = train[step % len(train)]
                loss = loss - model.inside(y) / len(y)
            if "sleep" in method:
                loss = loss + model.sleep_loss(n_samples=4, max_len=8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.)
            opt.step()
            if step % args.eval_every == 0:
                hist.append((step, gap(model, test, exact)))
                print(f"[{method}] step {step}: gap {hist[-1][1]:+.3f} ({time.time() - t:.0f}s)", flush=True)
        results[method] = hist
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
