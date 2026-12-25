"""
Typed RBNs on ambiguous PP attachment in captions
=================================================

Each item is a caption ``X P1 Y P2 Z`` (noun phrases X, Y, Z; prepositions P1, P2), in the CSV format of Blackmore &
Stone's PP-ambiguity data (columns ``X, P1, Y, P2, Z, matters, attachment_or_justification``). The question is
whether ``P2 Z`` attaches to X or to Y. Items with ``matters = Y`` carry the attachment (``X`` or ``Y``); items with
``matters = N`` are ones where both readings are acceptable.

Each noun phrase is observed through the embedding of its head (its last word); the prepositions through their own
embeddings (the last word of a multi-word preposition). The typed RBN has the types NP, PP, P and the rules NP -> NP PP, PP -> P NP (root NP), so a caption has
exactly two analyses:

* X attachment ``[[X [P1 Y]] [P2 Z]]`` (spans (0, 3), (1, 3), (3, 5)),
* Y attachment ``[X [P1 [Y [P2 Z]]]]`` (spans (1, 5), (2, 5), (3, 5)).

Training maximises the importance-sampling bound on ``log p(y)`` for all items (unsupervised), plus ``log p(y, T)``
and optionally ``--cond-weight`` times ``log p(T | y)`` for the labelled items outside the held-out fold. Evaluation on
the held-out fold reports attachment accuracy and log loss; on the ``matters = N`` items it reports how uncertain the
model is (binary entropy of ``p(X | y)``), and how well that entropy separates them from the held-out ``matters = Y``
items (ROC AUC); and how different the two readings' meanings are (symmetrised KL between the root-latent posteriors
under either tree, see :func:`meaning_distance`), again with its AUC: where the attachment does not matter, both
readings should compose to similar meanings.

Run with ``PYTHONPATH=<repo>:<repo>/experiments/neural_rbn``.
"""
import argparse
import csv
import json
import math
import pickle
import re
import time

import numpy as np
import torch

from gaussian_mixture_inside import log_mass
from typed_gm import typed_gaussian_mixture_inside
from typed_pp_real import Embedder, bound
from typed_train import TypedModel

BS_TYPES = ("NP", "PP", "P")
X_SPANS = frozenset({(0, 3), (1, 3), (3, 5), (0, 5)})
Y_SPANS = frozenset({(1, 5), (2, 5), (3, 5), (0, 5)})


def bs_structure():
    idx = {t: i for i, t in enumerate(BS_TYPES)}
    rules = ((idx["NP"], idx["NP"], idx["PP"]), (idx["PP"], idx["P"], idx["NP"]))
    can_expand = [t in ("NP", "PP") for t in BS_TYPES]
    can_terminate = [t in ("NP", "P") for t in BS_TYPES]
    root = [t == "NP" for t in BS_TYPES]
    return rules, len(BS_TYPES), can_terminate, can_expand, root


def head(phrase):
    """Last alphanumeric word of a phrase, lower-cased (``""`` if there is none)."""
    words = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", phrase.lower())
    return words[-1] if words else ""


def load_bs(path):
    """List of ``(words, matters, attachment)``: ``words`` = (head X, P1, head Y, P2, head Z); ``matters`` ``True`` /
    ``False``; ``attachment`` ``"X"`` / ``"Y"`` for ``matters = Y`` items with an X/Y label, else ``None``. Rows with
    another ``matters`` value are skipped."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = row["matters"].strip()
            if m not in ("Y", "N"):
                continue
            words = tuple(head(row[c]) for c in ("X", "P1", "Y", "P2", "Z"))     # multi-word prepositions: last word
            att = row["attachment_or_justification"].strip()
            out.append((words, m == "Y", att if m == "Y" and att in ("X", "Y") else None))
    return out


def load_extra(path, limit=None, exclude=()):
    """Unlabelled 5-tuples, one per line: ``X P1 Y P2 Z`` as tab-separated phrases (reduced to heads as in
    :func:`load_bs`). Lines that do not have five fields or a head in each are skipped, as are tuples in ``exclude``
    (before counting towards ``limit``). Returns a list of word tuples."""
    out = []
    if limit is not None and limit <= 0:
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 5:
                continue
            words = tuple(head(x) for x in parts)
            if all(words) and words not in exclude:
                out.append(words)
                if limit is not None and len(out) >= limit:
                    break
    return out


def p_x(model, y, n_samples, k, iterations, gen):
    lx, _ = bound(model, y, n_samples, k, iterations, gen, X_SPANS, grad=False)
    ly, _ = bound(model, y, n_samples, k, iterations, gen, Y_SPANS, grad=False)
    return torch.sigmoid(lx - ly).item(), torch.logaddexp(lx, ly).item()


def root_posterior(model, y, allowed, k, iterations):
    """Moment-matched Gaussian ``(mean, cov)`` of the root latent's posterior given ``y`` and the tree fixed by
    ``allowed``, from the (deterministic) typed mixture chart with the standard normal prior of :func:`bound`."""
    g = model.grammar()
    _, chart = typed_gaussian_mixture_inside(y, g, model.terminal, model.binary, model.d, n_components=k,
                                             iterations=iterations, return_chart=True, batched=True,
                                             allowed_spans=allowed, binary_linearise=model.binary_linearise)
    m = chart[(0, y.shape[0])][BS_TYPES.index("NP")]
    eye = torch.eye(model.d, dtype=m.eta.dtype)
    w = torch.softmax(log_mass(m.c, m.eta, m.Lam, eye), 0)
    cov = torch.linalg.inv(m.Lam + eye)
    mean = (cov @ m.eta[..., None])[..., 0]
    mu = (w[:, None] * mean).sum(0)
    dev = mean - mu
    return mu, (w[:, None, None] * (cov + dev[:, :, None] * dev[:, None, :])).sum(0)


def sym_kl(a, b):
    """Symmetrised KL divergence between Gaussians ``a = (mean, cov)`` and ``b``."""
    def kl(p, q):
        (m0, S0), (m1, S1) = p, q
        S1_inv = torch.linalg.inv(S1)
        d = m1 - m0
        return 0.5 * (torch.trace(S1_inv @ S0) + d @ S1_inv @ d - len(m0) + torch.logdet(S1) - torch.logdet(S0))
    return 0.5 * (kl(a, b) + kl(b, a)).item()


def meaning_distance(model, y, k, iterations):
    """How different the two readings' meanings are: symmetrised KL between the root-latent posteriors under the X
    and the Y attachment. Where the attachment does not matter, both trees should compose to a similar meaning."""
    return sym_kl(root_posterior(model, y, X_SPANS, k, iterations), root_posterior(model, y, Y_SPANS, k, iterations))


def entropy(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


def auc(pos, neg):
    """ROC AUC of scores ``pos`` (positives) against ``neg`` (ties count one half)."""
    if not pos or not neg:
        return float("nan")
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def scores(px_test, labels, px_ambig):
    """Accuracy and log loss of ``p(X | y)`` on the labelled items; mean entropies and entropy AUC (ambiguous items
    as positives)."""
    acc = float(np.mean([(p > 0.5) == (a == "X") for p, a in zip(px_test, labels)]))
    ll = float(np.mean([-math.log(min(max(p if a == "X" else 1 - p, 1e-12), 1.)) for p, a in zip(px_test, labels)]))
    h_test, h_amb = [entropy(p) for p in px_test], [entropy(p) for p in px_ambig]
    return {"accuracy": acc, "log_loss": ll, "entropy_matters": float(np.mean(h_test)),
            "entropy_ambiguous": float(np.mean(h_amb)) if h_amb else float("nan"), "entropy_auc": auc(h_amb, h_test)}


def baseline(train, test, ambig, alpha=1.):
    """Per-P2 attachment frequencies from the training labels (add-``alpha`` smoothing; unseen P2: overall rate)."""
    counts, n_x = {}, sum(a == "X" for _, _, a in train)
    for w, _, a in train:
        c = counts.setdefault(w[3], [0, 0])
        c[a == "X"] += 1
    rate = (n_x + alpha) / (len(train) + 2 * alpha)

    def px(w):
        c = counts.get(w[3])
        return rate if c is None else (c[1] + alpha) / (c[0] + c[1] + 2 * alpha)

    res = scores([px(w) for w, _, _ in test], [a for _, _, a in test], [px(w) for w, _, _ in ambig])
    res["majority_accuracy"] = float(np.mean([(a == "X") == (rate > 0.5) for _, _, a in test]))
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--data", required=True, help="the 5-tuple CSV (dev_5tuples-withimages.csv)")
    p.add_argument("--embeddings", required=True, help="pickled {word: vector} dict")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--fold", type=int, default=0, help="held-out fold of the labelled items")
    p.add_argument("--fold-seed", type=int, default=0)
    p.add_argument("--obs-dim", type=int, default=25)
    p.add_argument("--latent-dim", type=int, default=25)
    p.add_argument("--cond-weight", type=float, default=0.)
    p.add_argument("--unlabelled", choices=["all", "none"], default="all",
                   help="also train the generative bound on all items without their labels")
    p.add_argument("--extra", default=None,
                   help="[optional] extra unlabelled 5-tuples (tab-separated phrases X P1 Y P2 Z per line) for the "
                        "generative bound, e.g. from a caption corpus; tuples equal to a labelled item are dropped")
    p.add_argument("--extra-limit", type=int, default=None, help="use at most this many extra tuples")
    p.add_argument("--components", type=int, default=2)
    p.add_argument("--hidden", type=int, nargs="*", default=[64, 64])
    p.add_argument("--emb-dim", type=int, default=8)
    p.add_argument("--init-std", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-final", type=float, default=1e-4)
    p.add_argument("--clip-norm", type=float, default=1.)
    p.add_argument("--is-samples", type=int, default=16)
    p.add_argument("--is-eval-samples", type=int, default=200)
    p.add_argument("--k-train", type=int, default=4)
    p.add_argument("--k-eval", type=int, default=8)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--model-seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if not 0 <= args.fold < args.n_folds:
        raise ValueError("--fold must be in [0, --n-folds)")
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)

    items = load_bs(args.data)
    labelled = [i for i, (_, _, a) in enumerate(items) if a is not None]
    perm = np.random.default_rng(args.fold_seed).permutation(len(labelled))
    test_idx = {labelled[j] for j in perm[args.fold::args.n_folds]}
    train_lab = [i for i in labelled if i not in test_idx]
    ambig = [i for i, (_, m, _) in enumerate(items) if not m]
    extra = []
    if args.extra:
        extra = load_extra(args.extra, args.extra_limit, exclude={ws for ws, _, _ in items})
    with open(args.embeddings, "rb") as f:
        vectors = pickle.load(f)
    emb = Embedder(vectors, [w for ws, _, _ in items for w in ws] + [w for ws in extra for w in ws], args.obs_dim)
    ys = [emb(ws) for ws, _, _ in items]
    oov = emb.oov / (5 * len(items))
    ys_extra = [emb(ws) for ws in extra]
    base = baseline([items[i] for i in train_lab], [items[i] for i in sorted(test_idx)], [items[i] for i in ambig])
    print(f"{len(items)} items, {len(labelled)} labelled ({len(train_lab)} train / {len(test_idx)} test), "
          f"{len(ambig)} ambiguous, {len(extra)} extra unlabelled; OOV token rate {oov:.3f}; P2 baseline {json.dumps(base)}", flush=True)

    # training set: (item index, allowed spans or None); labelled items enter with their gold tree
    train = [(i, X_SPANS if items[i][2] == "X" else Y_SPANS) for i in train_lab]
    if args.unlabelled == "all":
        train += [(i, None) for i in range(len(items))]
    train += [(len(items) + j, None) for j in range(len(extra))]           # indices past the items: extra tuples
    ys = ys + ys_extra
    torch.manual_seed(args.model_seed)
    model = TypedModel(*bs_structure(), d=args.latent_dim, obs_dim=args.obs_dim, components=args.components,
                       hidden=tuple(args.hidden), emb_dim=args.emb_dim, init_std=args.init_std)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.model_seed)
    hist, t0 = [], time.time()
    for epoch in range(args.epochs):
        frac = epoch / max(1, args.epochs - 1)
        for grp in opt.param_groups:
            grp["lr"] = args.lr_final + (args.lr - args.lr_final) * 0.5 * (1 + math.cos(math.pi * frac))
        order = torch.randperm(len(train), generator=gen).tolist()
        tot = 0.
        for b in range(0, len(order), args.batch_size):
            opt.zero_grad()
            loss = 0.
            batch = [train[j] for j in order[b:b + args.batch_size]]
            for i, allowed in batch:
                z, _ = bound(model, ys[i], args.is_samples, args.k_train, args.iterations, gen, allowed)
                loss = loss - z
                if allowed is not None and args.cond_weight > 0:
                    other = Y_SPANS if allowed is X_SPANS else X_SPANS
                    z_o, _ = bound(model, ys[i], args.is_samples, args.k_train, args.iterations, gen, other)
                    loss = loss - args.cond_weight * (z - torch.logaddexp(z, z_o))
            (loss / (5 * len(batch))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            opt.step()
            tot -= loss.item()
        hist.append(tot / (5 * len(train)))
        print(f"epoch {epoch}: train objective/word {hist[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)

    egen = torch.Generator().manual_seed(0)
    test_sorted = sorted(test_idx)
    with torch.no_grad():
        px_test = [p_x(model, ys[i], args.is_eval_samples, args.k_eval, args.iterations, egen)[0]
                   for i in test_sorted]
        px_amb = [p_x(model, ys[i], args.is_eval_samples, args.k_eval, args.iterations, egen)[0] for i in ambig]
        md_test = [meaning_distance(model, ys[i], args.k_eval, args.iterations) for i in test_sorted]
        md_amb = [meaning_distance(model, ys[i], args.k_eval, args.iterations) for i in ambig]
    res = scores(px_test, [items[i][2] for i in test_sorted], px_amb)
    res.update({"meaning_distance_matters": float(np.median(md_test)),
                "meaning_distance_ambiguous": float(np.median(md_amb)) if md_amb else float("nan"),
                "meaning_distance_auc": auc([-v for v in md_amb], [-v for v in md_test])})
    print(f"test: {json.dumps(res)}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "hist": hist, "test": res, "baseline": base,
                       "px_test": dict(zip(map(int, test_sorted), px_test)),
                       "px_ambiguous": dict(zip(map(int, ambig), px_amb)),
                       "md_test": dict(zip(map(int, test_sorted), md_test)),
                       "md_ambiguous": dict(zip(map(int, ambig), md_amb))}, f, indent=1)


if __name__ == "__main__":
    main()
