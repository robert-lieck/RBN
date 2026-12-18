"""
Train a neural RBN (:mod:`rbnet.neural`, particle-based inside pass) on (projected) word embeddings of PTB sentences
and compare its trees with the gold trees.

Same data, projection and evaluation as ``train.py`` (Gaussian RBN), so the numbers are directly comparable. Default
configuration: latent dimension larger than the observation dimension, 2-component mixture encoders trained on the
sleep loss, decoders on the IWAE objective (batched inside pass), K=128 particles, batch size 16, lr 3e-3.

Trees are MBR trees: span marginals are estimated from the particle ancestry (the posterior mass of all root
particles is propagated down to the particles they were built from, averaged over several inside passes), then the
tree maximising the sum of span marginals is found by CKY (``common.mbr_tree``).

Example::

    python train_neural.py --ptb work/ptb.pkl --emb work/emb/glove.pkl --dim 20 --max-len 8 --device cuda \\
        --out work/runs/neural_glove_d20
"""
import argparse
import json
import math
import os
import pickle
import time
from collections import defaultdict

import numpy as np
import torch

from common import (DEV_SECTIONS, TEST_SECTIONS, load_sentences, training_sentences, Projection, BracketScore,
                    mbr_tree, right_branching, left_branching, binarize)
from train import tree_str, gold_str
from corrupt import SAME_LENGTH_KINDS, corrupt
from rbnet.neural import ParticleRBN, ConditionalMixtureDiagGaussian, batched_inside, tree_log_likelihood


def make_model(args, obs_dim):
    model = ParticleRBN.neural(dim=args.latent_dim, obs_dim=obs_dim, hidden=tuple(args.hidden),
                               init_std=args.init_std, n_particles=args.k_train)
    if args.encoder_components > 1:
        cell = model._cells[0]
        cell.terminal_transition.encoder = ConditionalMixtureDiagGaussian(
            obs_dim, args.latent_dim, args.encoder_components, hidden=tuple(args.hidden),
            residual=args.residual_encoders and (args.latent_dim % obs_dim == 0 or obs_dim % args.latent_dim == 0))
        cell.binary_transition.encoder = ConditionalMixtureDiagGaussian(
            2 * args.latent_dim, args.latent_dim, args.encoder_components, hidden=tuple(args.hidden),
            residual=args.residual_encoders)
    return model


def nested_tree(spans, n):
    """Binary tree given as a set of spans (incl. leaves and root) -> nested tuples as used by :mod:`rbnet.neural`
    (leaf ``(i, i + 1)``, internal node ``((s, e), left, right)``)."""
    def rec(s, e):
        if e - s == 1:
            return s, e
        for k in range(s + 1, e):
            if (s, k) in spans and (k, e) in spans:
                return (s, e), rec(s, k), rec(k, e)
        raise ValueError(f"no binary split of {(s, e)} in {sorted(spans)}")
    return rec(0, n)


def gold_tree(sent):
    """Binarized gold tree of a sentence (nested tuples)."""
    n = len(sent["words"])
    return nested_tree(binarize(sent["spans"], n), n)


def corrupted_copies(X, idx, n_corrupt, kinds, rng, pool, return_fallbacks=False):
    """
    ``n_corrupt`` same-length corruptions (kind uniform among ``kinds``) of each sequence ``X[i]``, ``i`` in ``idx``:
    array ``(len(idx), n_corrupt, n, D)`` (and the number of corruptions that fell back to substitution because no
    corruption of the requested kinds was possible, if ``return_fallbacks``).
    """
    out, fallbacks = [], 0
    kinds_requested_substitute = {"substitute"} & set(kinds)
    for i in idx:
        seq = list(X[i])
        if len(seq) < 2:
            raise ValueError("sentences of length 1 cannot be corrupted")
        cs, failures = [], 0
        while len(cs) < n_corrupt:
            # kinds that are not applicable to a sentence (e.g. a word swap of "w w") fall back to substitution
            kind = kinds[int(rng.integers(0, len(kinds)))] if failures < 20 else "substitute"
            c = corrupt(seq, rng, kind, pool, same_length=True)
            if c is None:
                failures += 1
            else:
                cs.append(np.stack(c))
                fallbacks += failures >= 20 and kind not in kinds_requested_substitute
        out.append(np.stack(cs))
    return (np.stack(out), fallbacks) if return_fallbacks else np.stack(out)


@torch.no_grad()
def contrastive_accuracy(model, X, k, kinds, rng, pool, reps=4, batch_size=16, device="cpu"):
    """
    For each corruption kind: fraction of sentences whose estimated log p(Y) (log-mean-exp of ``reps`` passes) is
    higher than that of a corrupted copy, and the mean difference per word.
    """
    set_particles(model, k)
    res = {}
    for kind in kinds:
        wins, diff, words, count, fallbacks = 0, 0., 0, 0, 0
        for batch in batches_by_length(X, batch_size):
            n = len(X[batch[0]])
            if n < 2:
                continue
            C, fb = corrupted_copies(X, batch, 1, [kind], rng, pool, return_fallbacks=True)
            C = C[:, 0]
            fallbacks += fb
            Y = torch.as_tensor(np.concatenate([np.stack([X[i] for i in batch]), C]), device=device)
            ll = torch.logsumexp(torch.stack([batched_inside(model, Y) for _ in range(reps)]), 0) - math.log(reps)
            real, fake = ll[:len(batch)], ll[len(batch):]
            wins += int((real > fake).sum())
            diff += float((real - fake).sum())
            words += n * len(batch)
            count += len(batch)
        res[kind] = dict(real_beats_corrupted=wins / count, ll_diff_per_word=diff / words, n=count,
                         n_fallback_to_substitute=fallbacks)
    return res


def set_particles(model, k):
    model._cells[0].variable.n_particles = k
    model._cells[0].terminal_transition.n_particles = k


def encoder_parameters(model):
    cell = model._cells[0]
    return list(cell.terminal_transition.encoder.parameters()) + list(cell.binary_transition.encoder.parameters())


def batches_by_length(X, batch_size, rng=None):
    """Group sentence indices by length and cut into batches (shuffled if rng is given)."""
    by_len = defaultdict(list)
    for i, x in enumerate(X):
        by_len[len(x)].append(i)
    batches = []
    for idx in by_len.values():
        idx = list(idx)
        if rng is not None:
            rng.shuffle(idx)
        batches += [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    if rng is not None:
        rng.shuffle(batches)
    return batches


@torch.no_grad()
def span_marginals(model, charts):
    """
    Span marginals from the particle ancestry of one batched inside pass: the posterior mass of the root particles
    (weights times prior, normalised) is propagated top-down to the child particles each particle was built from.

    :return: tensor ``(B, n + 1, n + 1)`` with the estimated posterior probability of each span ``(s, e)``
    """
    n = len(charts)
    root = charts[-1]
    B, _, K = root.log_w.shape
    dev = root.log_w.device
    mass = [torch.zeros(B, n - length + 1, K, dtype=root.log_w.dtype, device=dev) for length in range(1, n + 1)]
    mass[-1][:, 0] = (root.log_w[:, 0] + model.prior.distribution().log_prob(root.x[:, 0])).softmax(-1)
    for length in range(n, 1, -1):
        m, c = mass[length - 1], charts[length - 1]
        C = n - length + 1
        start = torch.arange(C, device=dev)[None, :, None]
        left_len = c.split - start                                  # (B, C, K), in 1 .. length - 1
        for a in range(1, length):
            sel = m * (left_len == a)
            if not sel.any():
                continue
            # left child: level a, cell start, particle c.left; right child: level length - a, cell start + a
            for lvl, cell_idx, part in ((a, start.expand_as(sel), c.left), (length - a, (start + a).expand_as(sel),
                                                                              c.right)):
                target = mass[lvl - 1]
                flat = (cell_idx * K + part).flatten(1)             # index into target.view(B, C_t * K)
                target.view(B, -1).scatter_add_(1, flat, sel.flatten(1))
    out = torch.zeros(B, n + 1, n + 1, dtype=root.log_w.dtype, device=dev)
    for length in range(1, n + 1):
        for s in range(n - length + 1):
            out[:, s, s + length] = mass[length - 1][:, s].sum(-1)
    return out


@torch.no_grad()
def evaluate(model, sents, X, k, reps=4, batch_size=16, device="cpu"):
    """
    Held-out log-likelihood per word (log-mean-exp of ``reps`` estimates per sentence) and bracket scores of the MBR
    trees (span marginals averaged over the ``reps`` passes).
    """
    set_particles(model, k)
    score, rb, lb = BracketScore(), BracketScore(), BracketScore()
    total_ll, total_words = 0., 0
    trees = [None] * len(sents)
    for batch in batches_by_length(X, batch_size):
        Y = torch.as_tensor(np.stack([X[i] for i in batch]), device=device)
        n = Y.shape[1]
        ests, marg = [], 0.
        for _ in range(reps):
            ll, charts = batched_inside(model, Y, return_charts=True)
            ests.append(ll)
            marg = marg + span_marginals(model, charts) / reps
        ll = torch.logsumexp(torch.stack(ests), 0) - math.log(reps)
        total_ll += float(ll.sum())
        total_words += Y.shape[0] * n
        log_marg = marg.clamp(min=1e-30).log().cpu().numpy()
        for i, lm in zip(batch, log_marg):
            trees[i] = mbr_tree(lm, n)
    for s, t in zip(sents, trees):
        n = len(s["words"])
        score.add(s["spans"], t, n, root_unary=s.get("root_unary", False))
        rb.add(right_branching(n), t, n)
        lb.add(left_branching(n), t, n)
    return dict(ll_per_word=total_ll / total_words, **score.result(), sim_right_branching=rb.result()["corpus_f1"],
                sim_left_branching=lb.result()["corpus_f1"]), trees


@torch.no_grad()
def tree_scores(model, sents, X, trees, k, reps=4, device="cpu"):
    """
    Average per-word log p(Y, T) (log-mean-exp of ``reps`` particle estimates) of the binarized gold trees and of the
    given (e.g. MBR) trees, and the fraction of sentences in which the gold tree scores higher, over the sentences
    whose predicted tree differs from the binarized gold tree.
    """
    set_particles(model, k)
    gold_ll, pred_ll, gold_wins, words, same = 0., 0., 0, 0, 0
    for s, x, t in zip(sents, X, trees):
        y = torch.as_tensor(x, device=device)
        n = len(x)
        if set(t) == binarize(s["spans"], n):  # predicted = binarized gold tree (always for n = 2): no comparison
            same += 1
            continue
        out = []
        for tree in (gold_tree(s), nested_tree(t, n)):
            ests = torch.stack([tree_log_likelihood(model, y, tree) for _ in range(reps)])
            out.append(float(torch.logsumexp(ests, 0)) - math.log(reps))
        gold_ll, pred_ll, words = gold_ll + out[0], pred_ll + out[1], words + n
        gold_wins += out[0] > out[1]
    m = len(sents) - same
    return dict(gold_tree_ll_per_word=gold_ll / words if m else None,
                pred_tree_ll_per_word=pred_ll / words if m else None,
                gold_beats_pred=gold_wins / m if m else None, n_compared=m, n_pred_equals_gold=same)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ptb", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--input", default="words", choices=["words", "tags"])
    p.add_argument("--dim", type=int, default=20, help="observation dimension (PCA of the embeddings)")
    p.add_argument("--latent-dim", type=int, default=None, help="latent dimension (default: dim + 4)")
    p.add_argument("--hidden", type=int, nargs="*", default=[128, 128], help="hidden layers of all MLPs")
    p.add_argument("--init-std", type=float, default=0.5,
                   help="initial std of decoders (and of encoders if --encoder-components 1)")
    p.add_argument("--encoder-components", type=int, default=2)
    p.add_argument("--residual-encoders", action="store_true",
                   help="mixture encoders with a fixed linear skip path (component means = copy/average of the input "
                        "+ MLP); the terminal encoder only gets one if the latent dimension is a multiple of --dim "
                        "or vice versa. Requires --encoder-components > 1")
    p.add_argument("--encoder-objective", default="sleep", choices=["iwae", "sleep", "both"],
                   help="sleep: encoders only trained on the sleep loss, decoders on IWAE")
    p.add_argument("--sleep-samples", type=int, default=4)
    p.add_argument("--whiten", action="store_true")
    p.add_argument("--min-len", type=int, default=2)
    p.add_argument("--max-len", type=int, default=8, help="maximum training sentence length")
    p.add_argument("--eval-max-len", type=int, default=None,
                   help="maximum evaluation sentence length (default: --max-len; train.py defaults to 10 = WSJ10)")
    p.add_argument("--max-train", type=int, default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr-final", type=float, default=None,
                   help="cosine decay of the learning rate from --lr (first epoch) to this value (last epoch)")
    p.add_argument("--k-train", type=int, default=128)
    p.add_argument("--k-eval", type=int, default=256)
    p.add_argument("--eval-reps", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--time-limit", type=float, default=None, help="stop training after this many hours")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--supervised", action="store_true",
                   help="diagnostic: train the decoders on log p(Y, T) of the binarized gold trees (per sentence, "
                        "rbnet.neural.tree_log_likelihood) instead of the marginal log p(Y)")
    p.add_argument("--init-from", default=None, help="initialise the model from a state dict (e.g. a best.pt)")
    p.add_argument("--contrastive", type=float, default=0.,
                   help="weight of the contrastive-estimation term log p(Y) - log(p(Y) + sum of p(corrupted Y)) "
                        "(corruptions keep the length: span swaps/moves, same-length substitutions, word swaps)")
    p.add_argument("--n-corrupt", type=int, default=2, help="corrupted copies per sentence for --contrastive")
    p.add_argument("--contrastive-loss", choices=("ce", "margin"), default="ce",
                   help="ce: contrastive estimation on per-sentence totals (above); margin: minimise the per-word hinge "
                        "mean_c max(0, m - (log p(Y) - log p(Y_c)) / n), so no single corruption dominates")
    p.add_argument("--margin", type=float, default=0.5, help="margin m in nats per word for --contrastive-loss margin")
    p.add_argument("--corrupt-kinds", nargs="*", default=list(SAME_LENGTH_KINDS))
    p.add_argument("--contrastive-eval", type=int, default=0,
                   help="final evaluation: real vs corrupted log p(Y) per corruption kind on this many dev sentences")
    p.add_argument("--tree-scores", type=int, default=0,
                   help="final evaluation: log p(Y, T) of gold vs predicted trees on this many dev sentences")
    args = p.parse_args()
    if args.latent_dim is None:
        args.latent_dim = args.dim + 4
    if args.contrastive and args.min_len < 2:
        p.error("--contrastive needs --min-len >= 2 (length-1 sentences cannot be corrupted)")
    if args.contrastive and args.supervised:
        p.error("--contrastive applies to unsupervised training")
    if not set(args.corrupt_kinds) <= set(SAME_LENGTH_KINDS):
        p.error(f"--corrupt-kinds must be among {SAME_LENGTH_KINDS}")
    if args.residual_encoders and args.encoder_components == 1:
        p.error("--residual-encoders applies to mixture encoders (--encoder-components > 1)")
    if args.encoder_components > 1 and args.encoder_objective != "sleep":
        p.error("--encoder-components > 1 requires --encoder-objective sleep (mixture samples are not "
                "reparameterised)")

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    t0 = time.time()

    eval_max = args.eval_max_len or args.max_len
    # the subsample is the first use of rng (analysis scripts reproduce it via common.training_sentences_of_run)
    train = training_sentences(args.ptb, args.min_len, args.max_len, max_train=args.max_train, rng=rng)
    dev = load_sentences(args.ptb, DEV_SECTIONS, 2, eval_max)
    test = load_sentences(args.ptb, TEST_SECTIONS, 2, eval_max)
    # Klein & Manning protocol: all WSJ sentences up to the length limit (incl. training sentences)
    wsj_all = load_sentences(args.ptb, [f"{i:02d}" for i in range(25)], 2, eval_max)
    with open(args.emb, "rb") as f:
        emb = pickle.load(f)
    proj = Projection(emb, train, args.dim, whiten=args.whiten, key=args.input)
    Xtr, Xdev, Xtest, Xall = ([proj.sentence(s) for s in ss] for ss in (train, dev, test, wsj_all))
    print(f"train {len(train)}, dev {len(dev)}, test {len(test)}, wsj_all {len(wsj_all)} sentences; PCA explains "
          f"{proj.explained:.1%} of variance", flush=True)

    model = make_model(args, args.dim).to(device)
    if args.init_from is not None:
        model.load_state_dict(torch.load(args.init_from, map_location=device))
    Ttr = [gold_tree(s) for s in train] if args.supervised else None
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    enc_params = set(encoder_parameters(model))
    ckpt = os.path.join(args.out, "checkpoint.pt")
    history, first, best = [], 1, (-math.inf, 0)
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu")
        # arguments added after a checkpoint was written count as having had their default value
        saved = {k: p.get_default(k) for k in ("contrastive_loss", "margin")} | state["args"]
        changed = {k: (v, vars(args).get(k)) for k, v in saved.items()
                   if k not in ("epochs", "time_limit", "tree_scores", "k_eval", "eval_reps", "out",
                                 "contrastive_eval") and vars(args).get(k) != v}
        if changed:
            raise RuntimeError(f"{ckpt} was written with different arguments (saved, now): {changed}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history, first, best = state["history"], state["epoch"] + 1, tuple(state["best"])
        best_state = (state["best_model"] if "best_model" in state else
                      torch.load(os.path.join(args.out, "best.pt"), map_location="cpu"))
        rng.bit_generator.state = state["np_rng"]
        torch.set_rng_state(state["rng"])
        if state.get("cuda_rng") is not None and device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        print(f"resumed at epoch {first}", flush=True)
    else:
        res, _ = evaluate(model, dev, Xdev, args.k_eval, args.eval_reps, args.batch_size, device)
        history.append(dict(epoch=0, **{f"dev_{k}": v for k, v in res.items()}))
        print(json.dumps(history[-1]), flush=True)
        best = (res["ll_per_word"], 0)
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sleep_max_len = args.max_len
    for epoch in range(first, args.epochs + 1):
        t = time.time()
        if args.lr_final is not None:
            frac = (epoch - 1) / max(args.epochs - 1, 1)
            for group in opt.param_groups:
                group["lr"] = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1 + math.cos(math.pi * frac))
        model.train()
        set_particles(model, args.k_train)
        total, words, total_ce, ce_wins = 0., 0, 0., 0
        for batch in batches_by_length(Xtr, args.batch_size, rng):
            Y = torch.as_tensor(np.stack([Xtr[i] for i in batch]), device=device)
            opt.zero_grad()
            ce = None
            if args.supervised:
                ll = torch.stack([tree_log_likelihood(model, Y[j], Ttr[i]) for j, i in enumerate(batch)])
            elif args.contrastive:
                C = corrupted_copies(Xtr, batch, args.n_corrupt, args.corrupt_kinds, rng, Xtr)
                ll_all = batched_inside(model, torch.cat([Y, torch.as_tensor(C, device=device).flatten(0, 1)]))
                ll, ll_c = ll_all[:len(batch)], ll_all[len(batch):].view(len(batch), args.n_corrupt)
                if args.contrastive_loss == "ce":
                    # contrastive estimation: log-probability of the real sentence within {real} + its corruptions
                    ce = ll - torch.logsumexp(torch.cat([ll[:, None], ll_c], 1), 1)
                else:
                    # per-word hinge, scaled by n so that the per-word normalisation of the loss below leaves it
                    # per word
                    n = Y.shape[1]
                    hinge = torch.relu(args.margin - (ll[:, None] - ll_c) / n).mean(1)
                    ce = -n * hinge
                total_ce += float(ce.sum()) if args.contrastive_loss == "ce" else float(hinge.sum())
                ce_wins += int((ll[:, None] > ll_c).all(1).sum())
            else:
                ll = batched_inside(model, Y)
            # average over sentences of the per-word log-likelihood, normalised by a full batch (smaller left-over
            # batches get proportionally smaller weight)
            objective = ll if ce is None else ll + args.contrastive * ce
            loss = -objective.sum() / args.batch_size / Y.shape[1]
            loss.backward()
            if args.encoder_objective != "iwae":
                if args.encoder_objective == "sleep":
                    for q in enc_params:
                        q.grad = None
                model.sleep_loss(n_samples=args.sleep_samples, max_len=sleep_max_len).backward()
            torch.nn.utils.clip_grad_norm_(params, 10.)
            opt.step()
            total += float(ll.sum())
            words += Y.shape[0] * Y.shape[1]
        train_time = time.time() - t
        res, _ = evaluate(model, dev, Xdev, args.k_eval, args.eval_reps, args.batch_size, device)
        history.append(dict(epoch=epoch, train_ll_per_word=total / words, epoch_time_s=train_time,
                            lr=opt.param_groups[0]["lr"],
                            **(dict(**{"train_ce" if args.contrastive_loss == "ce" else "train_margin_hinge_per_word":
                                         total_ce / len(Xtr)}, train_ce_real_beats_all=ce_wins / len(Xtr))
                               if args.contrastive else {}),
                            time_h=(time.time() - t0) / 3600, **{f"dev_{k}": v for k, v in res.items()}))
        print(json.dumps(history[-1]), flush=True)
        if res["ll_per_word"] > best[0]:
            best = (res["ll_per_word"], epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        # one atomic write per epoch: training state and the best model so far
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), history=history, epoch=epoch, best=list(best),
                        best_model=best_state,
                        args=vars(args), np_rng=rng.bit_generator.state, rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None), ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        if best[1] == epoch:  # convenience copy (the checkpoint is authoritative)
            torch.save(best_state, os.path.join(args.out, "best.pt"))
        if args.time_limit is not None and (time.time() - t0) / 3600 > args.time_limit:
            print("time limit reached", flush=True)
            break

    # final evaluation with the model of best dev likelihood (model selection without trees)
    torch.save(best_state, os.path.join(args.out, "best.pt"))
    model.load_state_dict(best_state)
    model.eval()
    torch.manual_seed(args.seed + 1)  # evaluation noise independent of how training ended
    final = dict(best_epoch=best[1])
    init = make_model(args, args.dim).to(device)  # untrained model with a fresh initialisation, as a reference
    final["wsj_all_init"], _ = evaluate(init, wsj_all, Xall, args.k_eval, args.eval_reps, args.batch_size, device)
    for name, ss, XX in [("dev", dev, Xdev), ("test", test, Xtest), ("wsj_all", wsj_all, Xall)]:
        res, trees = evaluate(model, ss, XX, args.k_eval, args.eval_reps, args.batch_size, device)
        final[name] = res
        print(name, json.dumps(res), flush=True)
        if name == "dev" and args.contrastive_eval:
            final["dev_contrastive"] = contrastive_accuracy(
                model, XX[:args.contrastive_eval], args.k_eval, list(SAME_LENGTH_KINDS),
                np.random.default_rng(args.seed + 2), Xtr, args.eval_reps, args.batch_size, device)
            print("dev contrastive", json.dumps(final["dev_contrastive"]), flush=True)
        if name == "dev" and args.tree_scores:
            final["dev_tree_scores"] = tree_scores(model, ss[:args.tree_scores], XX[:args.tree_scores],
                                                   trees[:args.tree_scores], args.k_eval, args.eval_reps, device)
            print("dev tree scores", json.dumps(final["dev_tree_scores"]), flush=True)
        if name == "dev":
            with open(os.path.join(args.out, "dev_trees.txt"), "w") as f:
                for s, tr in list(zip(ss, trees))[:200]:
                    f.write("GOLD " + gold_str(s["words"], s["spans"]) + "\n")
                    f.write("RBN  " + tree_str(s["words"], tr) + "\n\n")
    out = dict(args=vars(args), pca_explained=proj.explained, n_train=len(train), history=history, final=final,
               time_h=(time.time() - t0) / 3600)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("FINAL", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
