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
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal

from rbnet.neural import ConditionalDiagGaussian, ConditionalMixtureDiagGaussian
from neural_rbn_synthetic import make_data, TERM_PROB
from gaussian_mixture_inside import (gaussian_mixture_inside, guided_importance_sampling, span_marginals_autograd,
                                     batched_gaussian_mixture_inside)
from ambiguity_testbeds import make_spec, sample, select, reference


class LinearGaussian(torch.nn.Module):
    """Learnable linear-Gaussian decoder ``y = W x + b + noise`` (diagonal noise)."""

    def __init__(self, d, D, init_std=0.5):
        super().__init__()
        self.W = torch.nn.Parameter(torch.randn(D, d) / math.sqrt(d))
        self.b = torch.nn.Parameter(torch.zeros(D))
        self.log_std = torch.nn.Parameter(torch.full((D,), math.log(init_std)))

    def forward(self, x):
        mean = x @ self.W.T + self.b
        return Independent(Normal(mean, self.log_std.exp().expand_as(mean)), 1)


class LinearMixture(torch.nn.Module):
    """Learnable mixture of linear-Gaussian binary decoders: component ``m`` maps ``x`` to ``A[m] x`` (2d) + noise."""

    def __init__(self, d, M, init_std=0.5):
        super().__init__()
        self.A = torch.nn.Parameter(torch.randn(M, 2 * d, d) / math.sqrt(d))
        self.logits = torch.nn.Parameter(torch.zeros(M))
        self.log_std = torch.nn.Parameter(torch.full((M, 2 * d), math.log(init_std)))

    def forward(self, x):
        means = torch.einsum("mij,...j->...mi", self.A, x)
        mix = Categorical(logits=self.logits.expand(*x.shape[:-1], -1))
        return MixtureSameFamily(mix, Independent(Normal(means, self.log_std.exp().expand_as(means)), 1))


class _TemperedIndependent(Independent):
    """Diagonal Gaussian with standard deviation ``std / sqrt(beta)`` (what the mixture pass sees) whose
    ``log_prob`` is ``beta`` times the untempered log density (what the importance weights use)."""

    def __init__(self, loc, scale, beta):
        super().__init__(Normal(loc, scale / math.sqrt(beta)), 1, validate_args=False)
        self._orig = Independent(Normal(loc, scale), 1, validate_args=False)
        self._beta = beta

    def log_prob(self, value):
        return self._beta * self._orig.log_prob(value)


class _TemperedMixture(MixtureSameFamily):
    """Gaussian mixture whose components have std ``std / sqrt(beta)`` (what the mixture pass and the proposal see)
    and whose ``log_prob`` is ``beta`` times the untempered log density (what the importance weights use)."""

    def __init__(self, logits, loc, scale, beta):
        super().__init__(Categorical(logits=logits), Independent(Normal(loc, scale / math.sqrt(beta)), 1),
                         validate_args=False)
        self._orig = MixtureSameFamily(Categorical(logits=logits), Independent(Normal(loc, scale), 1),
                                       validate_args=False)
        self._beta = beta

    def log_prob(self, value):
        return self._beta * self._orig.log_prob(value)


class Tempered(torch.nn.Module):
    """
    Decoder with a tempered density (for annealing; ``beta = 1``: unchanged), for diagonal Gaussians and mixtures of
    them. ``mode="power"``: the unnormalised ``p(. | x) ** beta`` (exploitable with learned noise: its integral grows
    with the std); ``"inflate"``: the normalised density with stds divided by ``sqrt(beta)`` (a proper likelihood).
    """

    def __init__(self, module, beta, mode="power"):
        super().__init__()
        self.module, self.beta, self.mode = module, beta, mode
        if hasattr(module, "A"):
            self.latent_dim = module.A.shape[-1]

    def forward(self, x):
        dist = self.module(x)
        if self.beta >= 1:
            return dist
        inflate = self.mode == "inflate"
        f = math.sqrt(self.beta)
        if isinstance(dist, MixtureSameFamily):
            base = dist.component_distribution.base_dist
            if inflate:
                return MixtureSameFamily(Categorical(logits=dist.mixture_distribution.logits),
                                         Independent(Normal(base.loc, base.scale / f), 1), validate_args=False)
            return _TemperedMixture(dist.mixture_distribution.logits, base.loc, base.scale, self.beta)
        if not isinstance(dist, Independent) or not isinstance(dist.base_dist, Normal):
            raise ValueError("tempering needs a diagonal-Gaussian (mixture) decoder")
        if inflate:
            return Independent(Normal(dist.base_dist.loc, dist.base_dist.scale / f), 1, validate_args=False)
        return _TemperedIndependent(dist.base_dist.loc, dist.base_dist.scale, self.beta)


class MixtureControl(torch.nn.Module):
    """
    Wraps a conditional mixture decoder (mixture density network) to (i) replace its input-dependent mixture weights
    by learnable global ones (``weights="global"``) or fixed equal ones (``"equal"``), and/or (ii) add a learnable
    per-component linear map ``B[m] x`` to the component means, initialised randomly with scale ``linear_init``, so
    that the components start out distinct (an MLP whose last layer starts near zero gives identical components,
    and a symmetric start gives no gradient to split them).
    """

    def __init__(self, module, d, out_dim, n_components, weights="input", linear_init=0.):
        super().__init__()
        self.module, self.weights = module, weights
        self.logits = torch.nn.Parameter(torch.zeros(n_components)) if weights == "global" else None
        self.B = (torch.nn.Parameter(linear_init * torch.randn(n_components, out_dim, d) / math.sqrt(d))
                  if linear_init > 0 else None)

    def forward(self, x):
        dist = self.module(x)
        comp = dist.component_distribution
        logits = dist.mixture_distribution.logits
        if self.weights == "global":
            logits = self.logits.expand_as(logits)
        elif self.weights == "equal":
            logits = torch.zeros_like(logits)
        if self.B is not None:
            loc = comp.base_dist.loc + torch.einsum("mij,...j->...mi", self.B, x)
            comp = Independent(Normal(loc, comp.base_dist.scale), 1)
        return MixtureSameFamily(Categorical(logits=logits), comp)


class LinearPlusMLPMixture(LinearMixture):
    """
    :class:`LinearMixture` plus a nonlinear correction of the component means, ``A[m] x + MLP(x)_m``, with the MLP's
    last layer initialised to zero (so the decoder starts out linear); noise stays global. Mixture weights are global,
    or, with ``input_weights``, global logits plus an input-dependent correction from a zero-initialised head on the
    MLP's hidden layer (so rule choice can depend on the parent, e.g. on its "type").
    """

    def __init__(self, d, M, hidden=(64, 64), init_std=0.5, input_weights=False):
        super().__init__(d, M, init_std)
        layers, h_in = [], d
        for h in hidden:
            layers += [torch.nn.Linear(h_in, h), torch.nn.Tanh()]
            h_in = h
        last = torch.nn.Linear(h_in, M * 2 * d)
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        self.net = torch.nn.Sequential(*layers, last)
        self.gate = None
        if input_weights:
            self.gate = torch.nn.Linear(h_in, M)
            torch.nn.init.zeros_(self.gate.weight)
            torch.nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        hid = self.net[:-1](x)
        means = torch.einsum("mij,...j->...mi", self.A, x) + self.net[-1](hid).unflatten(-1, self.A.shape[:2])
        logits = self.logits.expand(*x.shape[:-1], -1)
        if self.gate is not None:
            logits = logits + self.gate(hid)
        mix = Categorical(logits=logits)
        return MixtureSameFamily(mix, Independent(Normal(means, self.log_std.exp().expand_as(means)), 1))


@torch.no_grad()
def split_move(binary, opt, std_ratio=1.5, max_weight=0.65, perturb=0.3, generator=None):
    """
    EM-style split move for a linear(-plus-MLP) mixture binary decoder stuck with one sharp and one broad component:
    if the broadest component's mean std exceeds ``std_ratio`` times the sharpest one's, replace the broadest component
    by a perturbed copy of the sharpest; otherwise, if one weight exceeds ``max_weight``, replace the lightest component
    by a perturbed copy of the heaviest. The copy covers maps, noise and, for the hybrid, its MLP correction; the
    weights are reset to equal and the optimiser state of these parameters is cleared.
    Returns True if a split was made.
    """
    if not isinstance(binary, LinearMixture) or binary.A.shape[0] < 2:
        return False
    stds = binary.log_std.exp().mean(-1)
    w = torch.softmax(binary.logits, 0)
    broad, sharp = int(stds.argmax()), int(stds.argmin())
    if broad == sharp or stds[broad] < std_ratio * stds[sharp]:
        # no noise imbalance: split by weight (replace the lightest component by a copy of the heaviest); not with
        # input-dependent weights, whose global logits don't show the actual weights
        if getattr(binary, "gate", None) is not None:
            return False
        broad, sharp = int(w.argmin()), int(w.argmax())
        if broad == sharp or w[sharp] < max_weight:
            return False
    d = binary.A.shape[-1]
    noise = torch.randn(binary.A[sharp].shape, dtype=binary.A.dtype, generator=generator).to(binary.A.device)
    binary.A[broad] = binary.A[sharp] + perturb * noise / math.sqrt(d)
    binary.log_std[broad] = binary.log_std[sharp]
    binary.logits.zero_()
    params = [binary.A, binary.log_std, binary.logits]
    if isinstance(binary, LinearPlusMLPMixture):
        last = binary.net[-1]
        rows = last.weight.shape[0] // binary.A.shape[0]
        last.weight[broad * rows:(broad + 1) * rows] = last.weight[sharp * rows:(sharp + 1) * rows]
        last.bias[broad * rows:(broad + 1) * rows] = last.bias[sharp * rows:(sharp + 1) * rows]
        params += [last.weight, last.bias]
        if binary.gate is not None:
            # input-dependent weights: reset to equal, like the global logits
            binary.gate.weight.zero_()
            binary.gate.bias.zero_()
            params += [binary.gate.weight, binary.gate.bias]
    for prm in params:
        opt.state.pop(prm, None)
    return True


def scale_anchor_penalty(binary, d, n=256, generator=None):
    """
    Squared Frobenius distance between the second moment of each child latent and the identity, for parents drawn
    from the N(0, I) prior: a stationarity anchor that stops the latent scale and shape from drifting across tree
    levels. Second moments are computed exactly per parent from the decoder's (mixture of) Gaussians.
    """
    p0 = next(binary.parameters())
    x = torch.randn(n, d, dtype=p0.dtype, device=p0.device, generator=generator)
    dist = binary(x)
    if isinstance(dist, MixtureSameFamily):
        w = torch.softmax(dist.mixture_distribution.logits, -1)                     # (n, M)
        mu, sd = dist.component_distribution.base_dist.loc, dist.component_distribution.base_dist.scale
    else:
        w = torch.ones(n, 1, dtype=x.dtype, device=x.device)
        mu, sd = dist.base_dist.loc[:, None], dist.base_dist.scale[:, None]
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    pen = 0.
    for sl in (slice(0, d), slice(d, 2 * d)):
        m, v = mu[..., sl], sd[..., sl] ** 2
        second = (w[..., None, None] * (m[..., :, None] * m[..., None, :] + torch.diag_embed(v))).sum(1).mean(0)
        pen = pen + ((second - eye) ** 2).sum()
    return pen


def init_from_spec(model, spec):
    """Set linear decoders to a test bed's true parameters (latent dim = data dim, as many components)."""
    with torch.no_grad():
        term, binary = model["terminal"], model["binary"]
        term.W.copy_(torch.eye(term.W.shape[0]))
        term.b.zero_()
        term.log_std.fill_(math.log(spec.term_std))
        if binary.A.shape[0] != spec.A_L.shape[0]:
            raise ValueError(f"--decoder-components must be {spec.A_L.shape[0]} for --init-truth")
        binary.A.copy_(torch.cat([spec.A_L, spec.A_R], 1))
        binary.logits.copy_(spec.log_mix)
        D = spec.A_L.shape[-1]
        binary.log_std[:, :D] = math.log(spec.left_std)
        binary.log_std[:, D:] = math.log(spec.right_std)


def build(args):
    d, D, h = args.latent_dim, args.dim, tuple(args.hidden)
    if getattr(args, "decoder", "mlp") == "linear":
        return torch.nn.ModuleDict({"terminal": LinearGaussian(d, D, args.init_std),
                                    "binary": LinearMixture(d, args.decoder_components, args.init_std)})
    if getattr(args, "decoder", "mlp") == "hybrid":
        term = (LinearGaussian(d, D, args.init_std) if getattr(args, "terminal_decoder", "mlp") == "linear"
                else ConditionalDiagGaussian(d, D, hidden=h, init_std=args.init_std))
        return torch.nn.ModuleDict({"terminal": term,
                                    "binary": LinearPlusMLPMixture(d, args.decoder_components, h, args.init_std,
                                                                   getattr(args, "hybrid_input_weights", False))})
    if getattr(args, "terminal_decoder", "mlp") == "linear":
        term = LinearGaussian(d, D, args.init_std)
    else:
        term = ConditionalDiagGaussian(d, D, hidden=h, init_std=args.init_std)
    if args.decoder_components > 1:
        binary = ConditionalMixtureDiagGaussian(d, 2 * d, args.decoder_components, hidden=h, residual=True)
        weights, lin = getattr(args, "mixture_weights", "input"), getattr(args, "component_linear_init", 0.)
        if weights != "input" or lin > 0:
            binary = MixtureControl(binary, d, 2 * d, args.decoder_components, weights, lin)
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
    return {k: v for k, v in vars(args).items() if k not in ("threads", "out", "checkpoint", "max_steps", "device", "k_eval", "is_eval_samples", "ref_samples",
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
    p.add_argument("--data", choices=["synthetic", "testbed", "music"], default="synthetic",
                   help="synthetic: paper-style transposition data; testbed: ambiguity test bed (exact evaluation); "
                        "music: melody phrases from --music-file (see music_data; --dim is set from the features)")
    p.add_argument("--music-file", default=None, help="JSON-lines file of melody phrases for --data music")
    p.add_argument("--music-features", nargs="+", default=["pitch", "fifths", "dur", "beat"],
                   help="note features for --data music: pitch, fifths, dur, beat")
    p.add_argument("--music-jitter", type=float, default=0.3,
                   help="--data music: std of the Gaussian dequantisation noise on the (lattice-valued) features, in "
                        "units of each feature's lattice spacing (see music_data)")
    p.add_argument("--regime", default="both", choices=["unambiguous", "meaning", "structure", "both", "pp"],
                   help="test-bed regime: unambiguous, meaning, structure, both, or pp (PP-attachment grammar, "
                        "see pp_testbed; --dim >= 3)")
    p.add_argument("--pp-coupling", type=float, default=0.6,
                   help="pp regime: share of meaning passed to an attached PP (smaller: more ambiguous attachments)")
    p.add_argument("--term-std", type=float, default=0.1, help="test-bed terminal noise (--noise: transitions)")
    p.add_argument("--warp", type=float, default=0.,
                   help="test beds: nonlinear warp alpha (< 0.5) of the true transitions; evaluation then uses "
                        "importance sampling with the true decoders as the reference")
    p.add_argument("--ref-samples", type=int, default=20000,
                   help="importance samples per sequence for the reference with --warp > 0")
    p.add_argument("--decoder", choices=["mlp", "linear", "hybrid"], default="mlp",
                   help="linear: learnable linear(-mixture) Gaussian decoders (the test-bed model class); hybrid: "
                        "linear-mixture binary decoder plus a zero-initialised MLP correction of the means "
                        "(terminal per --terminal-decoder)")
    p.add_argument("--hybrid-input-weights", action="store_true",
                   help="--decoder hybrid: input-dependent mixture weights (zero-initialised gate on the MLP's hidden "
                        "layer added to the global logits)")
    p.add_argument("--init-truth", action="store_true",
                   help="test beds with --decoder linear: start from the true parameters (is the truth an optimum?)")
    p.add_argument("--terminal-decoder", choices=["mlp", "linear"], default="mlp",
                   help="with MLP decoders: use a linear-Gaussian terminal decoder instead (binary stays an MLP)")
    p.add_argument("--mixture-weights", choices=["input", "global", "equal"], default="input",
                   help="MLP mixture decoder weights: input-dependent (default), learnable global, or fixed equal")
    p.add_argument("--component-linear-init", type=float, default=0.,
                   help="MLP mixture decoder: add learnable per-component linear maps with this random init scale")
    p.add_argument("--scale-anchor", type=float, default=0.,
                   help="weight of a penalty keeping each child latent's second moment at the identity for parents "
                        "from the prior (stationary latent scale)")
    p.add_argument("--split-every", type=int, default=0,
                   help="linear/hybrid decoders: try an EM-style split move (see split_move) every this many epochs")
    p.add_argument("--split-until", type=int, default=0, help="last epoch at which a split move may be applied (0: no limit)")
    p.add_argument("--anneal-epochs", type=float, default=0,
                   help="anneal the terminal likelihood (see --anneal-mode) with beta from --beta0 to 1 over this many epochs "
                        "(linearly per step; training only)")
    p.add_argument("--beta0", type=float, default=0.1)
    p.add_argument("--anneal-mode", choices=["power", "inflate"], default="power",
                   help="power: p**beta (unnormalised; exploitable with learned noise); inflate: normalised "
                        "Gaussians with stds / sqrt(beta)")
    p.add_argument("--no-anneal-terminal", action="store_true",
                   help="do not temper the terminal decoder (with --anneal-binary: anneal the transitions only)")
    p.add_argument("--anneal-binary", action="store_true",
                   help="anneal the binary transitions too (tempered joint p(Y, X | T) ** beta)")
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
    if args.warp and args.data != "testbed":
        raise ValueError("--warp applies to --data testbed only")
    if args.data == "testbed":
        if args.max_len > (7 if args.regime == "pp" else 6) and not args.warp:
            raise ValueError("--data testbed evaluates exactly (cost exponential in length): use --max-len <= 6 "
                             "(7 for --regime pp)")
        if args.warp and args.pun_test:
            raise ValueError("--pun-test selects sequences by exact posteriors: not available with --warp")
        spec = make_spec(args.regime, dim=args.dim, noise=args.noise, term_std=args.term_std, warp=args.warp,
                         **({"pp_coupling": args.pp_coupling} if args.regime == "pp" else {}))
        term_prob = getattr(spec, "terminal_prob", 0.5)   # pp: the learned model has no types
        draw = lambda m: [torch.as_tensor(sample(spec, args.min_len, args.max_len, rng)[0],
                                          dtype=torch.get_default_dtype()).to(dev) for _ in range(m)]
        train, test = draw(args.n_train), draw(args.n_test)
        if args.pun_test:
            try:
                puns = [torch.as_tensor(y, dtype=torch.get_default_dtype()).to(dev)
                        for y, _, _ in select(spec, args.pun_test, args.min_len, args.max_len, rng, "pun")]
            except RuntimeError as e:
                print(f"no pun test set: {e}", flush=True)
    elif args.data == "music":
        from music_data import load_phrases, feature_dim
        if not args.music_file:
            raise ValueError("--data music needs --music-file")
        args.dim = feature_dim(args.music_features)
        term_prob = TERM_PROB
        train, test = load_phrases(args.music_file, args.music_features, args.min_len, args.max_len,
                                   jitter=args.music_jitter)
        print(f"music: {len(train)} train and {len(test)} test phrases, {args.dim} features", flush=True)
        if args.n_train:
            train = [train[i] for i in rng.permutation(len(train))[:args.n_train]]
        if args.n_test:
            test = [test[i] for i in rng.permutation(len(test))[:args.n_test]]
        train, test = [y.to(dev) for y in train], [y.to(dev) for y in test]
        print(f"music: using {len(train)} train and {len(test)} test phrases (--n-train / --n-test)", flush=True)
    else:
        term_prob = TERM_PROB
        train = [y.to(dev) for y, _ in make_data(args.n_train, args.noise, args.min_len, args.max_len, rng, args.dim)]
        test = [y.to(dev) for y, _ in make_data(args.n_test, args.noise, args.min_len, args.max_len, rng, args.dim)]
    torch.manual_seed(args.model_seed)
    model = build(args)
    if args.no_anneal_terminal and not args.anneal_binary:
        raise ValueError("--no-anneal-terminal needs --anneal-binary (otherwise nothing is annealed)")
    if args.anneal_binary and args.anneal_epochs <= 0:
        raise ValueError("--anneal-binary needs --anneal-epochs")
    if args.anneal_epochs > 0 and (args.anneal_epochs >= args.epochs or args.objective != "is"):
        raise ValueError("--anneal-epochs needs --objective is and fewer anneal epochs than --epochs")
    if args.init_truth:
        if spec is None or args.regime == "pp" or spec.warp or args.decoder != "linear" or args.latent_dim != args.dim:
            raise ValueError("--init-truth needs --data testbed (not pp) without --warp, --decoder linear and --latent-dim equal "
                             "to --dim")
        init_from_spec(model, spec)
    model = model.to(dev)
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
        tot, n_obs, ess_tot, ess_n = 0., 0, 0., 0
        for b in range(0, len(perm), args.batch_size):
            batch = [train[i] for i in perm[b:b + args.batch_size]]
            opt.zero_grad()
            beta = 1.
            if args.anneal_epochs > 0:
                progress = (epoch + b / len(perm)) / args.anneal_epochs
                beta = min(1., args.beta0 + (1. - args.beta0) * progress)
            term_train = (model["terminal"] if args.no_anneal_terminal
                          else Tempered(model["terminal"], beta, args.anneal_mode))
            bin_train = Tempered(model["binary"], beta, args.anneal_mode) if args.anneal_binary else model["binary"]
            if args.objective == "is":
                # proposal charts: batched over sequences of equal length (no gradients needed)
                charts = {}
                with torch.no_grad():
                    for L in sorted({len(y) for y in batch}):
                        ids = [i for i, y in enumerate(batch) if len(y) == L]
                        _, ch = batched_gaussian_mixture_inside(torch.stack([batch[i] for i in ids]), term_train,
                                                                bin_train, term_prob,
                                                                n_components=args.k_train,
                                                                iterations=args.iterations, return_charts=True)
                        charts.update(zip(ids, ch))
                ll = 0.
                for i, y in enumerate(batch):
                    lz, lw = guided_importance_sampling(y, term_train, bin_train, term_prob,
                                                        n_samples=args.is_samples, chart=charts[i], generator=gen,
                                                        grad=True)
                    ll = ll + lz
                    w = torch.softmax(lw.detach(), 0)
                    ess_tot += (1 / (w ** 2).sum()).item() / args.is_samples
                    ess_n += 1
            else:
                ll = sum(gaussian_mixture_inside(y, term_train, bin_train, term_prob,
                                                 n_components=args.k_train, iterations=args.iterations)
                         for y in batch)
            n = sum(len(y) for y in batch)
            loss = -ll / n
            if args.scale_anchor > 0:
                loss = loss + args.scale_anchor * scale_anchor_penalty(model["binary"], args.latent_dim, generator=gen)
            loss.backward()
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
        if args.split_every and (epoch + 1) % args.split_every == 0 and (not args.split_until or epoch + 1 <= args.split_until):
            if split_move(model["binary"], opt, generator=gen):
                print(f"epoch {epoch}: split move applied", flush=True)
        ess = f", mean relative ESS {ess_tot / ess_n:.2f}" if ess_n else ""
        print(f"epoch {epoch}: train LL/obs {hist[-1]:.3f}{ess} ({time.time() - t0:.0f}s)", flush=True)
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
                ref = reference(spec, y.cpu(), n_samples=args.ref_samples)
                ex += float(ref["log_likelihood"])
                m = span_marginals_autograd(y, model["terminal"], model["binary"], term_prob,
                                            n_components=args.k_eval, iterations=max(args.iterations, 3))
                spans = set(m) | set(ref["span_marginals"])
                err.append(max(abs(float(m.get(sp, 0.)) - float(ref["span_marginals"].get(sp, 0.))) for sp in spans))
            n_obs = sum(len(y) for y in data)
            key = name + ("_ref" if args.warp else "_exact")
            extra[key] = {"exact": ex / n_obs, "span_err": sum(err) / len(err)}
            if name == "pun":
                extra[key]["model"] = evaluate(model, data, args.k_eval, args.iterations, term_prob)
            print(f"{name}: {'reference (IS)' if args.warp else 'exact'} LL/obs {ex / n_obs:.3f}, span marginal error {sum(err) / len(err):.3f}"
                  + (f", model LL/obs {extra[key]['model']:.3f}" if "model" in extra[key] else ""), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "hist": hist, "test": test_ll, "test_is": test_is, **extra}, f, indent=1)
        torch.save(model.state_dict(), args.out.rsplit(".", 1)[0] + ".pt")


if __name__ == "__main__":
    main()
