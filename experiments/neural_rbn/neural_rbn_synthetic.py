"""
Neural RBN on the synthetic data of the paper
=============================================

Sequences come from the data-generating model of the paper (:mod:`rbnet.synthetic`, Appendix C.1 of Lieck &
Rohrmeier 2021): three-dimensional by default (``--dim``), the left child is transposed (cyclically rolled) with probability 1/2. Here every
terminal node generates a single observation (``multi_terminal_lambda=0``) and sequences are shorter than in the paper,
because the particle RBN has no multi-observation terminal transitions.

The true model is a linear-Gaussian RBN with a two-component (transposition) mixture in the binary transition. It is
evaluated

- as a :class:`~rbnet.gaussian.GaussianRBN` with the true parameters (inside probabilities with moment matching), and
- as a :class:`~rbnet.neural.ParticleRBN` with the true decoders and trained encoders (particle estimate).

A neural RBN with a two-component mixture binary decoder is trained on the data and should approach, but not beat,
the true model. Note that all three models charge the root a split probability (1 - 0.6), while in the data the
root always splits, so their log-likelihoods are about 0.92 nats per sequence below the true data likelihood (equally
for all three). The Gaussian RBN number is an approximation (moment matching), not a bound. Run as ``PYTHONPATH=. python experiments/neural_rbn/neural_rbn_synthetic.py [--quick]``.
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal

from rbnet.gaussian import GaussianRBN
from rbnet.neural import ParticleRBN, ConditionalDiagGaussian, ConditionalMixtureDiagGaussian, SpanGuide
from rbnet.synthetic import sample_sequence

from neural_rbn_toy import FunctionGaussian, train, evaluate_particle, evaluate_gaussian

LEFT, RIGHT = (0, 1), (0, 0)
NON_TERM_STD, TERM_PROB = 0.1, 0.6


class TranspositionMixture(torch.nn.Module):
    """True binary transition: (x_L, x_R) = (roll(x, l_m), roll(x, r_m)) + noise with m uniform over transpositions."""

    def __init__(self, std, left=LEFT, right=RIGHT):
        super().__init__()
        self.std, self.left, self.right = std, left, right

    def forward(self, x):
        means = torch.stack([torch.cat([torch.roll(x, l, -1), torch.roll(x, r, -1)], -1)
                             for l, r in zip(self.left, self.right)], -2)            # (..., M, 2D)
        mix = Categorical(logits=torch.zeros(means.shape[:-1], dtype=x.dtype, device=x.device))
        return MixtureSameFamily(mix, Independent(Normal(means, torch.full_like(means, self.std)), 1))


class MaxStd(torch.nn.Module):
    """
    Wrap a conditional Gaussian or Gaussian-mixture module and softly bound its standard deviations by ``max_std``
    (``max_std * tanh(std / max_std)``: close to ``std`` for small values, never above ``max_std``, and with a non-zero
    gradient everywhere, so a large std can still shrink). The wrapper adds a ``module.`` level to state dict keys.
    """

    def __init__(self, module, max_std):
        super().__init__()
        if not (max_std > 0 and math.isfinite(max_std)):
            raise ValueError(f"max_std must be positive and finite (got {max_std})")
        self.module, self.max_std = module, max_std

    def _bound(self, std):
        return self.max_std * torch.tanh(std / self.max_std)

    def forward(self, x):
        dist = self.module(x)
        if isinstance(dist, MixtureSameFamily):
            comp = dist.component_distribution.base_dist
            return type(dist)(dist.mixture_distribution,
                              Independent(Normal(comp.loc, self._bound(comp.scale)), 1))
        base = dist.base_dist
        return Independent(Normal(base.loc, self._bound(base.scale)), 1)


def to_nested(tree, start, end):
    """Convert the node dict of :func:`~rbnet.synthetic.sample_sequence` to nested tuples (as sample_tree)."""
    children = tree[(start, end)]
    if not children:
        if end != start + 1:
            raise ValueError("expected single-observation terminals")
        return start, end
    (s, j), (_, e) = children
    return (start, end), to_nested(tree, s, j), to_nested(tree, j, e)


def make_data(n, noise, min_len, max_len, rng, dim=3):
    data = []
    for _ in range(n):
        obs, tree = sample_sequence(noise, rng=rng, multi_terminal_lambda=0., min_length=min_len, max_length=max_len,
                                    dim=dim)
        data.append((torch.tensor(obs, dtype=torch.get_default_dtype()), to_nested(tree, 0, len(obs))))
    return data


def ground_truth(noise, n_particles=64, residual=False, dim=3):
    return ParticleRBN(dim, dim,
                       terminal_decoder=FunctionGaussian(lambda x: x, noise),
                       terminal_encoder=ConditionalDiagGaussian(dim, dim, hidden=(64, 64), init_std=max(noise, 0.05)),
                       binary_decoder=TranspositionMixture(NON_TERM_STD),
                       binary_encoder=ConditionalMixtureDiagGaussian(2 * dim, dim, 2, residual=residual),
                       n_particles=n_particles, terminal_prob=TERM_PROB)


def pretrain_from_truth(neural, gt, steps, n_seqs=2000, lr=3e-3, min_len=4, max_len=16, batch=512):
    """
    Initialise a neural RBN near the true model: fit its decoders and encoders by maximum likelihood on latent values
    and observations sampled from the true model. The neural latent dimension must equal the true one.
    """
    cell, d = neural._cells[0], neural.dim
    if d != gt.dim:
        raise ValueError("initialisation from the true model needs --latent-dim equal to --dim")
    device = next(neural.parameters()).device
    gt = gt.cpu()
    pairs_x, pairs_c, term_x, term_y = [], [], [], []
    for _ in range(n_seqs):
        y, tree, x = gt.sample(min_len, max_len)

        def walk(t):
            if isinstance(t[0], int):
                term_x.append(x[tuple(t)])
                term_y.append(y[t[0]])
                return
            span, left, right = t
            pairs_x.append(x[span])
            pairs_c.append(torch.cat([x[left if isinstance(left[0], int) else left[0]],
                                      x[right if isinstance(right[0], int) else right[0]]]))
            walk(left)
            walk(right)
        walk(tree)

    px, tx, ty, pc = (torch.stack(v).to(device) for v in (pairs_x, term_x, term_y, pairs_c))
    modules = [cell.binary_transition.decoder, cell.binary_transition.encoder,
               cell.terminal_transition.decoder, cell.terminal_transition.encoder]
    opt = torch.optim.Adam([p for m in modules for p in m.parameters()], lr=lr)
    for step in range(steps):
        i = torch.randint(px.shape[0], (batch,), device=device)
        j = torch.randint(tx.shape[0], (batch,), device=device)
        loss = -(cell.binary_transition.decoder(px[i]).log_prob(pc[i]).mean()
                 + cell.binary_transition.encoder(pc[i]).log_prob(px[i]).mean()
                 + cell.terminal_transition.decoder(tx[j]).log_prob(ty[j]).mean()
                 + cell.terminal_transition.encoder(ty[j]).log_prob(tx[j]).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"[pretrain from truth] step {step}: loss {loss.item():.3f}", flush=True)


def add_guide(model, args):
    """Attach a :class:`~rbnet.neural.SpanGuide` (sequence-level proposal) to the model if requested."""
    if args.guide or args.guide_context:
        model.guide = SpanGuide(args.dim, model.dim, rnn_hidden=args.guide_hidden, hidden=tuple(args.hidden))
        model.guide_prob = args.guide_prob if args.guide else 0.
    if args.guide_context:
        # binary encoder that also sees the span representation; its skip path averages the children only
        d, F = model.dim, 4 * args.guide_hidden
        enc = ConditionalMixtureDiagGaussian(2 * d + F, d, 2, hidden=tuple(args.hidden))
        if args.residual_encoders:
            enc.skip = torch.cat([ConditionalDiagGaussian._skip_matrix(2 * d, d), torch.zeros(d, F)], 1)
        model._cells[0].binary_transition.encoder = enc
        model.guide_context = True
    if args.pairs_factor > 1:
        model._cells[0].binary_transition.pairs_factor = args.pairs_factor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--min-len", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=16)
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--gt-epochs", type=int, default=None)
    parser.add_argument("--k-train", type=int, default=128)
    parser.add_argument("--k-eval", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--latent-dim", type=int, default=4)
    parser.add_argument("--dim", type=int, default=3, help="dimension of the data (and of the true model)")
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64], help="hidden layers of the neural RBN")
    parser.add_argument("--decoder-components", type=int, default=2)
    parser.add_argument("--decoder-max-std", type=float, default=None,
                        help="softly bound the standard deviations of the binary decoder (latent scale drift test)")
    parser.add_argument("--seed", type=int, default=0, help="data seed")
    parser.add_argument("--model-seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--skip-ground-truth", action="store_true")
    parser.add_argument("--pretrain-truth-steps", type=int, default=0,
                        help="initialise the neural RBN near the true model (supervised on samples from it)")
    parser.add_argument("--lr-final", type=float, default=None,
                        help="cosine decay of the neural RBN learning rate from --lr to this value")
    parser.add_argument("--encoder-objective", default="sleep", choices=["sleep", "wake", "wake-sleep"])
    parser.add_argument("--no-residual-encoders", dest="residual_encoders", action="store_false",
                        help="mixture encoder means without the skip path from the (averaged) input")
    parser.add_argument("--guide", action="store_true",
                        help="add a per-span guide q(x | Y) (bidirectional LSTM) as a proposal, mixed with the encoders")
    parser.add_argument("--guide-prob", type=float, default=0.5, help="probability of proposing from the guide")
    parser.add_argument("--guide-hidden", type=int, default=64, help="LSTM size of the guide")
    parser.add_argument("--guide-context", action="store_true",
                        help="feed the guide's span representation into the binary encoder (without --guide: the "
                             "guide is only used for this, not sampled from)")
    parser.add_argument("--pairs-factor", type=int, default=1, help="child pairs per particle and split point")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.encoder_objective != "sleep" and args.batch_size <= 1:
        parser.error("--encoder-objective wake/wake-sleep needs --batch-size > 1")
    if (args.guide or args.guide_context) and (args.encoder_objective == "wake" or args.batch_size <= 1):
        parser.error("--guide/--guide-context need sleep-phase training (sleep or wake-sleep) and --batch-size > 1")
    if args.guide_context and (args.pretrain_truth_steps or args.encoder_objective != "sleep"):
        parser.error("--guide-context does not support --pretrain-truth-steps or wake-phase encoder training")
    if args.quick:
        args.n_train, args.n_test, args.epochs, args.k_eval, args.k_train = 32, 8, 1, 64, 16
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    train_data = make_data(args.n_train, args.noise, args.min_len, args.max_len, rng, args.dim)
    test_data = make_data(args.n_test, args.noise, args.min_len, args.max_len, rng, args.dim)
    train_data = [(y.to(device), t) for y, t in train_data]
    test_data = [(y.to(device), t) for y, t in test_data]
    results = {"args": vars(args)}

    def ckpt(suffix):
        return None if args.out is None else os.path.splitext(args.out)[0] + suffix

    # true model as Gaussian RBN (moment matching)
    gauss = GaussianRBN(dim=args.dim, terminal_log_prob=math.log(TERM_PROB), prior_mean=0., prior_sqrt_cov=1.,
                        term_trans_sqrt_cov=args.noise, non_term_sqrt_cov=NON_TERM_STD,
                        left_transpositions=LEFT, right_transpositions=RIGHT, log_mixture_weights=(0., 0.),
                        reg=0.).to(device)
    results["gauss_true_test"] = evaluate_gaussian(gauss, test_data)
    print("true model, Gaussian RBN: test LL/obs, tree F1:", results["gauss_true_test"], flush=True)

    torch.manual_seed(args.model_seed)
    if not args.skip_ground_truth:
        gt = ground_truth(args.noise, args.k_train, residual=args.residual_encoders, dim=args.dim).to(device)
        add_guide(gt, args)
        gt.to(device)
        results["gt_train"] = train(gt, [y for y, _ in train_data],
                                    args.gt_epochs if args.gt_epochs is not None else max(1, args.epochs // 3),
                                    args.lr, args.k_train, name="GT encoders", batch_size=args.batch_size,
                                    encoder_objective=args.encoder_objective, grad_checkpoint=args.grad_checkpoint,
                                    checkpoint=ckpt("_gt.ckpt"))
        results["gt_test"] = evaluate_particle(gt, test_data, args.k_eval, batched=True,
                                               eval_batch_size=args.batch_size)
        print("true model, particle estimate: test LL/obs, tree F1:", results["gt_test"], flush=True)

    torch.manual_seed(args.model_seed)  # independent of whether the ground truth was trained
    d = args.latent_dim
    D, hidden = args.dim, tuple(args.hidden)
    neural = ParticleRBN.neural(dim=d, obs_dim=D, hidden=hidden, init_std=0.5, n_particles=args.k_train,
                                terminal_prob=TERM_PROB)
    cell = neural._cells[0]
    if args.decoder_components > 1:
        cell.binary_transition.decoder = ConditionalMixtureDiagGaussian(d, 2 * d, args.decoder_components, hidden=hidden)
    # the terminal encoder only gets a skip path if the latent dimension is a multiple of the observation dimension
    cell.terminal_transition.encoder = ConditionalMixtureDiagGaussian(D, d, 2, hidden=hidden,
                                                                      residual=args.residual_encoders and d % D == 0)
    cell.binary_transition.encoder = ConditionalMixtureDiagGaussian(2 * d, d, 2, hidden=hidden,
                                                                    residual=args.residual_encoders)
    add_guide(neural, args)
    if args.decoder_max_std is not None:
        cell.binary_transition.decoder = MaxStd(cell.binary_transition.decoder, args.decoder_max_std)
    neural.to(device)
    if args.pretrain_truth_steps and args.latent_dim != args.dim:
        parser.error("--pretrain-truth-steps needs --latent-dim equal to --dim")
    if args.pretrain_truth_steps:
        pretrain_from_truth(neural, ground_truth(args.noise, dim=args.dim), args.pretrain_truth_steps,
                            min_len=args.min_len, max_len=args.max_len)
        results["neural_init_test"] = evaluate_particle(neural, test_data, args.k_eval, batched=True,
                                                        eval_batch_size=args.batch_size)
        print("neural RBN after initialisation from truth: test LL/obs, tree F1:", results["neural_init_test"],
              flush=True)
        torch.manual_seed(args.model_seed + 1000)
    results["neural_train"] = train(neural, [y for y, _ in train_data], args.epochs, args.lr, args.k_train,
                                    name="neural RBN", batch_size=args.batch_size, encoder_objective=args.encoder_objective,
                                    lr_final=args.lr_final,
                                    grad_checkpoint=args.grad_checkpoint,
                                    checkpoint=ckpt(("_init_truth" if args.pretrain_truth_steps else "")
                                                    + ("" if args.decoder_max_std is None
                                                       else f"_maxstd{args.decoder_max_std:g}") + ".ckpt"))
    results["neural_test"] = evaluate_particle(neural, test_data, args.k_eval, batched=True,
                                               eval_batch_size=args.batch_size)
    print("neural RBN: test LL/obs, tree F1:", results["neural_test"], flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        torch.save({"neural": {k: v.cpu() for k, v in neural.state_dict().items()}},
                   os.path.splitext(args.out)[0] + ".pt")


if __name__ == "__main__":
    main()
