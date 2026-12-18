"""
Neural RBN on toy data
======================

Sequences are generated from a *non-linear* RBN (2D latent variables, tanh-rotations as split functions). We train

- a neural RBN (MLP decoders and encoders, particle-based inside algorithm, see :mod:`rbnet.neural`)
- the Gaussian RBN from the paper (linear-Gaussian transitions, moment matching) as baseline

and compare held-out log-likelihoods and recovered tree structure. The ground-truth likelihood is estimated with the
same particle method, using the true decoders and encoders trained for them (amortised inference only).

Run as ``python experiments/neural_rbn/neural_rbn_toy.py [--quick]`` (about 15 min per seed on one thread).
The arguments of each run are stored in its JSON output (``--out``).
"""
import argparse
import json
import os
import math
import time

import torch
from torch.distributions import Normal, Independent

from rbnet.neural import batched_inside, batched_sample_trees, batched_wake_loss, ParticleRBN, ConditionalDiagGaussian, ConditionalMixtureDiagGaussian, tree_spans
from rbnet.gaussian import GaussianRBN


class FunctionGaussian(torch.nn.Module):
    """Fixed conditional Gaussian N(f(c), std^2) for the ground-truth model."""

    def __init__(self, f, std):
        super().__init__()
        self.f, self.std = f, std

    def forward(self, c):
        mean = self.f(c)
        return Independent(Normal(mean, torch.full_like(mean, self.std)), 1)


def rot(deg):
    a = math.radians(deg)
    return torch.tensor([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def ground_truth(n_particles=64):
    R1, R2 = rot(70), rot(-110)

    def split(x):
        return torch.cat([1.5 * torch.tanh(x @ R1.to(x).T + 0.3), 1.5 * torch.tanh(x @ R2.to(x).T - 0.3)], dim=-1)

    dim = 2
    return ParticleRBN(dim, dim,
                       terminal_decoder=FunctionGaussian(lambda x: x, 0.1),
                       terminal_encoder=ConditionalDiagGaussian(dim, dim, hidden=(64, 64), init_std=0.1),
                       binary_decoder=FunctionGaussian(split, 0.15),
                       binary_encoder=ConditionalDiagGaussian(2 * dim, dim, hidden=(64, 64), init_std=0.3),
                       n_particles=n_particles)


def length_batches(data, batch_size):
    """Shuffled batches of sequences of equal length (at most ``batch_size`` each)."""
    if batch_size <= 1:
        return [[data[i]] for i in torch.randperm(len(data)).tolist()]
    by_len = {}
    for i in torch.randperm(len(data)).tolist():
        by_len.setdefault(len(data[i]), []).append(data[i])
    batches = [seqs[j:j + batch_size] for seqs in by_len.values() for j in range(0, len(seqs), batch_size)]
    return [batches[i] for i in torch.randperm(len(batches)).tolist()]


def set_particles(model, k):
    model._cells[0].variable.n_particles = k
    model._cells[0].terminal_transition.n_particles = k


def train(model, data, epochs, lr, k_train, log_every=1, name="", params=None, particle=True, checkpoint=None,
          curriculum=None, noise_warmup=0, warmup_std=0.1, encoder_objective="iwae", sleep_samples=4,
          k_warmup=(0, None), batch_size=1, grad_checkpoint=False, lr_final=None):
    """
    Train by maximising the (estimated) log-likelihood; optionally checkpoint after every epoch and resume.

    :param curriculum: [optional] ``(epochs, data)``: train on ``data`` (e.g. short sequences) for the first ``epochs``
    :param noise_warmup: number of epochs during which decoder noise levels are fixed at ``warmup_std``
    :param batch_size: if > 1, use :func:`~rbnet.neural.batched_inside` on batches of equal-length sequences
    :param k_warmup: ``(epochs, K)``: use ``K`` particles (instead of ``k_train``) for the first ``epochs``
    :param encoder_objective: "iwae" (end-to-end), "sleep" (encoders only trained on
     :meth:`~rbnet.neural.ParticleRBN.sleep_loss`, decoders on IWAE), "wake" (encoders only on
     :func:`~rbnet.neural.batched_wake_loss`), "wake-sleep" (both), or "both" (IWAE and sleep)
    :param lr_final: [optional] cosine decay of the learning rate from ``lr`` (first epoch) to ``lr_final`` (last)
    """
    if particle:
        set_particles(model, k_train)
    params = [p for p in (model.parameters() if params is None else params) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    hist, first = [], 0
    device = next(model.parameters()).device
    settings = dict(device=str(device), lr=lr, k_train=k_train, batch_size=batch_size, epochs=epochs, encoder_objective=encoder_objective,
                    noise_warmup=noise_warmup, k_warmup=list(k_warmup),
                    curriculum_epochs=None if curriculum is None else curriculum[0], lr_final=lr_final)
    if checkpoint is not None and os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location="cpu")  # load_state_dict moves tensors to the parameters' devices
        saved = state.get("settings", {})
        changed = {key: (saved[key], val) for key, val in settings.items()
                   if key in saved and key != "epochs" and saved[key] != val}
        if changed:
            raise RuntimeError(f"checkpoint {checkpoint} was written with different settings (saved, now): {changed}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        hist, first = state["hist"], state["epoch"] + 1
        if "rng" in state:
            torch.set_rng_state(state["rng"].cpu())
        if state.get("cuda_rng") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        print(f"[{name}] resumed from {checkpoint} at epoch {first}", flush=True)
    decoders = []
    if noise_warmup > 0:
        cell = model._cells[0]
        decoders = [d for d in (cell.terminal_transition.decoder, cell.binary_transition.decoder)
                    if getattr(d, "raw_std", None) is not None]
    for epoch in range(first, epochs):
        if lr_final is not None:
            frac = epoch / max(1, epochs - 1)
            for group in opt.param_groups:
                group["lr"] = lr_final + (lr - lr_final) * 0.5 * (1 + math.cos(math.pi * frac))
        t = time.time()
        epoch_data = curriculum[1] if curriculum is not None and epoch < curriculum[0] else data
        if particle:
            set_particles(model, k_warmup[1] if epoch < k_warmup[0] else k_train)
        for d in decoders:
            frozen = epoch < noise_warmup
            if frozen:
                with torch.no_grad():
                    d.raw_std.fill_(math.log(math.expm1(warmup_std - d.min_std)))
            d.raw_std.requires_grad_(not frozen)
        tot, tot_n = 0., 0
        for batch in length_batches(epoch_data, batch_size if particle else 1):
            opt.zero_grad()
            if batch_size <= 1 or not particle:
                y = batch[0]
                ll = model.inside(y)
            else:
                y = torch.stack(batch)
                ll, charts = batched_inside(model, y, checkpoint=grad_checkpoint, return_charts=True)
                ll = ll.sum()
            n_obs = sum(len(s) for s in batch)
            loss = -ll / n_obs
            if loss.requires_grad:  # not the case if nothing but encoders/guide (trained separately) is learned
                loss.backward()
            if encoder_objective != "iwae":
                cell = model._cells[0]
                encoder_params = (list(cell.terminal_transition.encoder.parameters()) +
                                  list(cell.binary_transition.encoder.parameters()))
                if encoder_objective != "both":
                    for p in encoder_params:
                        p.grad = None
                if encoder_objective in ("sleep", "both", "wake-sleep"):
                    model.sleep_loss(n_samples=sleep_samples,
                                     max_len=max(len(s) for s in epoch_data[:50])).backward()
                if encoder_objective in ("wake", "wake-sleep"):
                    if batch_size <= 1 or not particle:
                        raise ValueError("wake-phase encoder training needs a particle model and batch_size > 1")
                    batched_wake_loss(model, y, charts).backward()
            torch.nn.utils.clip_grad_norm_(params, 10.)
            opt.step()
            if hasattr(model, "enforce_constraints"):
                model.enforce_constraints()
            tot += ll.item()
            tot_n += n_obs
        hist.append(tot / tot_n)
        if checkpoint is not None:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "hist": hist, "epoch": epoch,
                        "settings": settings, "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None},
                       checkpoint + ".tmp")
            os.replace(checkpoint + ".tmp", checkpoint)
        if epoch % log_every == 0:
            extra = ""
            if particle and batch_size > 1:
                # latent scale diagnostics from the last batch: weighted mean norm of root and terminal particles
                with torch.no_grad():
                    root, term = charts[-1], charts[0]
                    root_log_w = root.log_w[:, 0] + model.prior.distribution().log_prob(root.x[:, 0])
                    root_norm = (root_log_w.softmax(-1) * root.x[:, 0].norm(dim=-1)).sum(-1).mean()
                    term_norm = (term.log_w.softmax(-1) * term.x.norm(dim=-1)).sum(-1).mean()
                extra = f", |x| root {root_norm:.2f} terminal {term_norm:.2f}"
            print(f"[{name}] epoch {epoch}: train LL/obs {tot / tot_n:.3f}{extra} ({time.time() - t:.0f}s)", flush=True)
    return hist


@torch.no_grad()
def evaluate_particle(model, data, k, reps=4, batched=False, eval_batch_size=16):
    """Held-out log-likelihood per observation (log-mean-exp over reps) and tree-span F1 against true trees."""
    set_particles(model, k)
    lls, f1s = [], []
    if batched:
        by_len = {}
        for y, tree in data:
            by_len.setdefault(len(y), []).append((y, tree))
        chunks = [items[j:j + eval_batch_size] for items in by_len.values()
                  for j in range(0, len(items), eval_batch_size)]
        for items in chunks:
            Y = torch.stack([y for y, _ in items])
            ests = []
            for _ in range(reps):
                ll, charts = batched_inside(model, Y, return_charts=True)
                ests.append(ll)
            lls += (torch.logsumexp(torch.stack(ests), 0) - math.log(reps)).tolist()
            for (y, tree), t in zip(items, batched_sample_trees(model, charts)):
                f1s.append(span_f1(tree_spans(t), tree_spans(tree), len(y)))
    else:
        for y, tree in data:
            ests = torch.stack([model.inside(y) for _ in range(reps)])
            lls.append((torch.logsumexp(ests, 0) - math.log(reps)).item())
            f1s.append(span_f1(tree_spans(model.sample_tree()), tree_spans(tree), len(y)))
    n = sum(len(y) for y, _ in data)
    return sum(lls) / n, sum(f1s) / len(f1s)


@torch.no_grad()
def evaluate_gaussian(model, data):
    lls, f1s = [], []
    for y, tree in data:
        lls.append(model.inside(y).item())
        f1s.append(span_f1(gaussian_spans(model.max_tree()), tree_spans(tree), len(y)))
    n = sum(len(y) for y, _ in data)
    return sum(lls) / n, sum(f1s) / len(f1s)


def gaussian_spans(max_tree_out):
    tree = max_tree_out[0] if isinstance(max_tree_out, tuple) else max_tree_out
    return {k for k, v in tree.items() if len(v) > 0}


def span_f1(pred, true, n):
    # ignore root span and leaves (always present)
    pred, true = pred - {(0, n)}, true - {(0, n)}
    if not pred and not true:
        return 1.
    tp = len(pred & true)
    return 2 * tp / (len(pred) + len(true))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--k-train", type=int, default=32)
    parser.add_argument("--k-eval", type=int, default=256)
    parser.add_argument("--min-len", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--skip-gaussian", action="store_true")
    parser.add_argument("--skip-ground-truth", action="store_true")
    parser.add_argument("--model-seed", type=int, default=None, help="separate seed for initialising/training the "
                                                                      "neural RBN (data always uses --seed)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--curriculum-epochs", type=int, default=0,
                        help="train on short sequences (length 2-4) for the first epochs")
    parser.add_argument("--noise-warmup", type=int, default=0,
                        help="keep decoder noise fixed at 0.1 for the first epochs")
    parser.add_argument("--k-warmup", type=int, nargs=2, default=(0, 0), metavar=("EPOCHS", "K"),
                        help="use K particles for the first EPOCHS epochs")
    parser.add_argument("--encoder-components", type=int, default=1,
                        help="mixture components of the encoders (>1: mixture density networks; use with "
                             "--encoder-objective sleep, as mixture samples are not reparameterised)")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="> 1: batched inside pass on batches of equal-length sequences")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cuda")
    parser.add_argument("--lr-final", type=float, default=None,
                        help="cosine decay of the neural RBN learning rate from --lr to this value")
    parser.add_argument("--residual-encoders", action="store_true",
                        help="binary mixture encoder means relative to the average of the children (only with "
                             "--encoder-components > 1; single Gaussian encoders always have this skip path)")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="gradient checkpointing per span length in batched training (less memory, slower)")
    parser.add_argument("--gt-epochs", type=int, default=None, help="epochs for the ground-truth encoders")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate (neural RBN and ground-truth encoders)")
    parser.add_argument("--latent-dim", type=int, default=2, help="latent dimension of the neural RBN")
    parser.add_argument("--encoder-objective", default="iwae", choices=["iwae", "sleep", "both", "wake", "wake-sleep"])
    parser.add_argument("--decoder-init-std", type=float, default=None,
                        help="initial decoder noise (default: same as encoders, 0.5)")
    args = parser.parse_args()
    if args.residual_encoders and args.encoder_components <= 1:
        parser.error("--residual-encoders only applies with --encoder-components > 1")
    if args.encoder_objective in ("wake", "wake-sleep") and args.batch_size <= 1:
        parser.error("--encoder-objective wake/wake-sleep needs --batch-size > 1")
    if args.encoder_components > 1 and args.encoder_objective not in ("sleep", "wake", "wake-sleep"):
        parser.error("--encoder-components > 1 requires --encoder-objective sleep (mixture samples are not "
                     "reparameterised, so the IWAE objective gives no encoder gradient)")
    if args.quick:
        args.n_train, args.n_test, args.epochs, args.k_eval = 30, 10, 2, 64
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    gt = ground_truth()
    train_data = [gt.sample(args.min_len, args.max_len)[:2] for _ in range(args.n_train)]
    test_data = [gt.sample(args.min_len, args.max_len)[:2] for _ in range(args.n_test)]
    # data are always generated on the CPU (identical across devices), then moved
    device = torch.device(args.device)
    gt.to(device)
    train_data = [(y.to(device), tree) for y, tree in train_data]
    test_data = [(y.to(device), tree) for y, tree in test_data]
    results = {"args": vars(args)}

    # ground truth: train encoders only (decoders are fixed functions)
    if not args.skip_ground_truth:
        print("== ground truth: amortised encoders ==", flush=True)
        gt_epochs = args.gt_epochs if args.gt_epochs is not None else max(1, args.epochs // 3)
        results["gt_train"] = train(gt, [y for y, _ in train_data], gt_epochs, args.lr,
                                    args.k_train, name="GT encoders", batch_size=args.batch_size,
                                    grad_checkpoint=args.grad_checkpoint,
                                    checkpoint=None if args.out is None else os.path.splitext(args.out)[0] + "_gt.ckpt")
        results["gt_test"] = evaluate_particle(gt, test_data, args.k_eval, batched=args.batch_size > 1,
                                                eval_batch_size=args.batch_size)
        print("GT test LL/obs, tree F1:", results["gt_test"], flush=True)

    # Gaussian RBN baseline (paper model, moment matching), parameters learned
    if args.skip_gaussian:
        gauss = None
    else:
        print("== Gaussian RBN baseline ==", flush=True)
        # the structural (terminal) probability is fixed to the true value 0.5 as for the neural RBN (learning it together
        # with the covariances at lr=1e-2 made training diverge)
        gauss = GaussianRBN(dim=2, scale=0.5, reg=1e-2).to(device)
        results["gauss_train"] = train(gauss, [y for y, _ in train_data], max(1, args.epochs // 2), 3e-3, None,
                                       name="Gaussian RBN", particle=False,
                                       params=[p for n, p in gauss.named_parameters() if "structural" not in n])
        results["gauss_test"] = evaluate_gaussian(gauss, test_data)
        print("Gaussian RBN test LL/obs, tree F1:", results["gauss_test"], flush=True)

    # neural RBN
    print("== neural RBN ==", flush=True)
    # short sequences from the same generator for the length curriculum (sampled after the standard data so the
    # standard train/test sets stay the same)
    short_data = None
    if args.curriculum_epochs:
        gt.cpu()  # generate on the CPU (CPU RNG; identical across devices only without GT/Gaussian training)
        short_data = [gt.sample(2, 4)[0].to(device) for _ in range(args.n_train)]
        gt.to(device)
    if args.model_seed is not None:
        torch.manual_seed(args.model_seed)
    neural = ParticleRBN.neural(dim=args.latent_dim, obs_dim=2, hidden=(64, 64), init_std=0.5, decoder_init_std=args.decoder_init_std,
                                n_particles=args.k_train)
    if args.encoder_components > 1:
        cell = neural._cells[0]
        d = args.latent_dim
        cell.terminal_transition.encoder = ConditionalMixtureDiagGaussian(2, d, args.encoder_components)
        cell.binary_transition.encoder = ConditionalMixtureDiagGaussian(2 * d, d, args.encoder_components,
                                                                        residual=args.residual_encoders)
    neural.to(device)
    results["neural_train"] = train(neural, [y for y, _ in train_data], args.epochs, args.lr, args.k_train,
                                    name="neural RBN",
                                    checkpoint=None if args.out is None else os.path.splitext(args.out)[0] + ".ckpt",
                                    curriculum=(args.curriculum_epochs, short_data) if args.curriculum_epochs else None,
                                    noise_warmup=args.noise_warmup, encoder_objective=args.encoder_objective,
                                    k_warmup=tuple(args.k_warmup), batch_size=args.batch_size,
                                    grad_checkpoint=args.grad_checkpoint, lr_final=args.lr_final)
    results["neural_test"] = evaluate_particle(neural, test_data, args.k_eval, batched=args.batch_size > 1,
                                               eval_batch_size=args.batch_size)
    print("neural RBN test LL/obs, tree F1:", results["neural_test"], flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        def cpu_state(m):
            return None if m is None else {k: v.cpu() for k, v in m.state_dict().items()}

        torch.save({"gt": cpu_state(gt), "neural": cpu_state(neural), "gauss": cpu_state(gauss)},
                   os.path.splitext(args.out)[0] + ".pt")


if __name__ == "__main__":
    main()
