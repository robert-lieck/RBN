"""
Unsupervised grammar induction with the typed RBN with discrete nodes (:mod:`typed_discrete`), following the
training and evaluation protocol of Kim et al. (2019): batches of equal-length sentences, a length curriculum, Adam,
and unlabelled sentence-level F1 of the predicted binary tree against the gold constituents. The options also cover
the protocol of Liu et al. (2023) for many types with independent children (``--rules independent --batch-size 16
--lr 2e-3 --max-length 40 --decode mbr --dim 512 --epochs 30 --patience 5``).

Data (``--data``):

* ``synthetic``: sentences sampled from a small hand-written grammar with known trees;
* ``treebank``: a pickle ``section -> sentences`` (dicts with ``words``, ``spans`` and ``root_unary``), with the usual
  preprocessing: lower case, numbers replaced by ``N``, the 10,000 most frequent training words, the rest ``<unk>``.

Usage::

    PYTHONPATH=. python experiments/neural_rbn/induce.py --data synthetic --epochs 10
"""
import argparse
import math
import os
import pickle
import re
import time
from collections import Counter

import torch

from experiments.neural_rbn.typed_discrete import DiscreteTypedRBN, inside, mbr_trees, span_marginals

NUMBER = re.compile(r"[0-9]{1,}([,.]?[0-9]*)*")
UNK = "<unk>"


# --- synthetic grammar -------------------------------------------------------------------------------------------

PHRASAL = ["S", "NP", "NB", "VP", "PP", "RC"]
LEXICAL = {"Det": 4, "N": 30, "Adj": 15, "TV": 15, "IV": 10, "PN": 15, "P": 6, "Adv": 8, "Rel": 2, "SV": 5}
RULES = {
    "S": [("NP", "VP", .5), ("NP", "IV", .15), ("PN", "VP", .25), ("PN", "IV", .1)],
    "NP": [("Det", "N", .45), ("Det", "NB", .2), ("NP", "PP", .2), ("NP", "RC", .15)],
    "NB": [("Adj", "N", .7), ("Adj", "NB", .3)],
    "VP": [("TV", "NP", .4), ("TV", "PN", .15), ("VP", "PP", .2), ("VP", "Adv", .1), ("SV", "S", .15)],
    "PP": [("P", "NP", .7), ("P", "PN", .3)],
    "RC": [("Rel", "VP", .8), ("Rel", "IV", .2)],
}
#: lexical types sharing their first words (as English nouns and verbs do)
SHARED = [("N", "TV", 4), ("N", "IV", 3)]


def synthetic_grammar():
    """The hand-written grammar as log-probability tensors ``(emit, rules, root)`` in the layout of
    :func:`typed_discrete.inside`, and its vocabulary."""
    lexical = list(LEXICAL)
    index = {name: i for i, name in enumerate(PHRASAL + lexical)}
    n_nt, s = len(PHRASAL), len(index)
    rules = torch.zeros(n_nt, s, s, dtype=torch.double)
    for parent, expansions in RULES.items():
        for left, right, p in expansions:
            rules[index[parent], index[left], index[right]] = p
    assert torch.allclose(rules.sum((1, 2)), torch.ones(n_nt, dtype=torch.double))
    words = {name: [f"{name.lower()}{i}" for i in range(k)] for name, k in LEXICAL.items()}
    for a, b, k in SHARED:
        words[b][:k] = words[a][:k]
    vocab = sorted({w for ws in words.values() for w in ws})
    word_index = {w: i for i, w in enumerate(vocab)}
    emit = torch.zeros(len(lexical), len(vocab), dtype=torch.double)
    for t, name in enumerate(lexical):
        p = 1 / torch.arange(1, len(words[name]) + 1, dtype=torch.double)  # Zipf
        emit[t, [word_index[w] for w in words[name]]] = p / p.sum()
    root = torch.zeros(n_nt, dtype=torch.double)
    root[0] = 1
    return (emit.log().clamp_min(-1e9), rules.log().clamp_min(-1e9), root.log().clamp_min(-1e9)), vocab


def sample_synthetic(n, seed, min_len=2, max_len=25):
    """``n`` sentences (dicts with ``ids``, ``spans``, ``root_unary``) from the hand-written grammar, and the grammar."""
    (emit, rules, root), vocab = synthetic_grammar()
    gen = torch.Generator().manual_seed(seed)
    n_nt = rules.shape[0]
    flat = rules.exp().flatten(1)

    def expand(a, ids, spans, budget):
        if a >= n_nt:
            ids.append(int(torch.multinomial(emit[a - n_nt].exp(), 1, generator=gen)))
            return len(ids) <= budget
        start = len(ids)
        pair = int(torch.multinomial(flat[a], 1, generator=gen))
        for child in divmod(pair, rules.shape[1]):
            if not expand(child, ids, spans, budget):
                return False
        spans.add((start, len(ids)))
        return True

    out = []
    while len(out) < n:
        ids, spans = [], set()
        if expand(0, ids, spans, max_len) and len(ids) >= min_len:
            out.append(dict(ids=ids, spans=spans, root_unary=False))
    return out, (emit, rules, root), vocab


# --- treebank ----------------------------------------------------------------------------------------------------

def normalise(word):
    return NUMBER.sub("N", word.lower())


def load_treebank(path, train_sections, dev_sections, test_sections, vocab_size=10000):
    """Train, dev and test sentences (dicts with ``ids``, ``spans``, ``root_unary``) and the vocabulary."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    split = {name: [s for sec in sections for s in data[sec]]
             for name, sections in (("train", train_sections), ("dev", dev_sections), ("test", test_sections))}
    counts = Counter(normalise(w) for s in split["train"] for w in s["words"])
    vocab = [w for w, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:vocab_size]] + [UNK]
    index = {w: i for i, w in enumerate(vocab)}
    unk = index[UNK]
    out = [[dict(ids=[index.get(normalise(w), unk) for w in s["words"]], spans=set(s["spans"]),
                 root_unary=bool(s["root_unary"])) for s in split[name]]
           for name in ("train", "dev", "test")]
    return (*out, vocab)


# --- training and evaluation -------------------------------------------------------------------------------------

def batches(data, batch_size, max_len=None, generator=None):
    """Batches ``(word tensor, sentences)`` of equal-length sentences (length >= 2), in random order if a generator
    is given and sorted by length otherwise."""
    by_len = {}
    order = torch.randperm(len(data), generator=generator).tolist() if generator is not None else range(len(data))
    for i in order:
        n = len(data[i]["ids"])
        if n >= 2 and (max_len is None or n <= max_len):
            by_len.setdefault(n, []).append(data[i])
    out = [group[b:b + batch_size] for _, group in sorted(by_len.items()) for b in range(0, len(group), batch_size)]
    if generator is not None:
        out = [out[i] for i in torch.randperm(len(out), generator=generator).tolist()]
    return [(torch.tensor([s["ids"] for s in batch]), batch) for batch in out]


def gold_spans(sentence):
    """Gold spans scored in Kim et al.'s ``eval.py``: width >= 2 without the sentence span, unless the gold tree has a
    unary chain at the root (then the sentence span stays and can never be matched)."""
    n = len(sentence["ids"])
    return {(i, j) for i, j in sentence["spans"] if j - i >= 2 and (j - i < n or sentence["root_unary"])}


def sentence_f1(pred, gold):
    """Sentence-level F1 as in Kim et al.'s ``eval.py``: recall is 1 without gold spans, precision is then 1 without
    predicted spans."""
    tp = len(pred & gold)
    p = tp / len(pred) if pred else (0. if gold else 1.)
    r = tp / len(gold) if gold else 1.
    return 2 * p * r / (p + r) if p + r else 0.


def branching(n, right):
    return {(i, n) for i in range(1, n - 1)} if right else {(0, j) for j in range(2, n)}


class Score:
    def __init__(self):
        self.f1, self.tp, self.n_pred, self.n_gold = [], 0, 0, 0

    def add(self, pred, gold):
        self.f1.append(sentence_f1(pred, gold))
        self.tp += len(pred & gold)
        self.n_pred += len(pred)
        self.n_gold += len(gold)

    def result(self):
        p, r = self.tp / max(self.n_pred, 1), self.tp / max(self.n_gold, 1)
        return dict(sentence_f1=sum(self.f1) / max(len(self.f1), 1), corpus_f1=2 * p * r / (p + r) if p + r else 0.)


def evaluate(model, data, device, method="viterbi", batch_size=16, max_len=None):
    """Perplexity (counting an end-of-sentence token per sentence, as in Kim et al.), log likelihood per sentence and
    F1 of the predicted trees and of the left- and right-branching baselines. ``plain_*`` is the F1 of the predicted
    trees when the sentence span is never a gold span (see :func:`gold_spans`; the convention of Liu et al. 2023).

    For a model with a sentence latent, the trees use its posterior mean, ``ll`` and ``ppl`` are a single-sample
    evidence lower bound and the corresponding upper bound on perplexity, ``ppl_mean`` is the (unbounded) value with
    the latent at its posterior mean, and ``kl`` is the KL divergence per sentence."""
    model.eval()
    scores = {k: Score() for k in ("model", "left", "right", "plain")}
    latent = getattr(model, "latent_dim", 0)
    ll = ll_mean = kl_sum = words = count = 0
    for ids, batch in batches(data, batch_size, max_len):
        z, trees = model.parse(ids.to(device), method)
        ll_mean += z.sum().item()
        if latent:
            with torch.no_grad():
                term, rules, root, kl = model.charts(ids.to(device), sample=True)
                z = inside(term, rules, root) - kl
            kl_sum += kl.sum().item()
        ll += z.sum().item()
        words += ids.numel() + len(batch)
        count += len(batch)
        for sentence, tree in zip(batch, trees):
            n, gold = len(sentence["ids"]), gold_spans(sentence)
            scores["model"].add({s for s in tree if s != (0, n)}, gold)
            scores["plain"].add({s for s in tree if s != (0, n)}, gold - {(0, n)})
            scores["left"].add(branching(n, False), gold)
            scores["right"].add(branching(n, True), gold)
    model.train()
    out = dict(ll=ll / max(count, 1), ppl=math.exp(-ll / max(words, 1)), n=count)
    if latent:
        out.update(ppl_mean=math.exp(-ll_mean / max(words, 1)), kl=kl_sum / max(count, 1))
    for k, score in scores.items():
        out.update({f"{k}_{name}": value for name, value in score.result().items()})
    return out


class Reference:
    """A fixed grammar with the ``parse`` interface of the model."""

    def __init__(self, grammar):
        self.emit, self.rules, self.root = grammar

    def eval(self):
        pass

    def train(self):
        pass

    def parse(self, words, method="viterbi"):
        term = self.emit.T[words]
        z = inside(term, self.rules, self.root)
        if method == "mbr":
            return z, mbr_trees(span_marginals(term, self.rules, self.root)[1])
        best = span_marginals(term, self.rules, self.root, maximise=True)[1]
        return z, [{(i, j) for i, j in (best[b] > 0.5).nonzero().tolist()} for b in range(best.shape[0])]


def save(state, path):
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def fmt(result):
    latent = f" (at the mean {result['ppl_mean']:.2f}; KL {result['kl']:.3f})" if "kl" in result else ""
    return (f"ll {result['ll']:.3f} ppl {result['ppl']:.2f}{latent} F1 {100 * result['model_sentence_f1']:.1f} "
            f"(corpus {100 * result['model_corpus_f1']:.1f}; without root spans "
            f"{100 * result['plain_sentence_f1']:.1f}; left {100 * result['left_sentence_f1']:.1f}, "
            f"right {100 * result['right_sentence_f1']:.1f}; {result['n']} sentences)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=["synthetic", "treebank"], default="synthetic")
    parser.add_argument("--path", help="treebank pickle")
    parser.add_argument("--train-sections", nargs="+", default=[f"{i:02d}" for i in range(2, 22)])
    parser.add_argument("--dev-sections", nargs="+", default=["22"])
    parser.add_argument("--test-sections", nargs="+", default=["23"])
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--n-train", type=int, default=5000, help="synthetic training sentences")
    parser.add_argument("--n-test", type=int, default=500, help="synthetic dev and test sentences (each)")
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--n-phrasal", type=int, default=30)
    parser.add_argument("--n-lexical", type=int, default=60)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--rules", choices=["full", "independent"], default="full")
    parser.add_argument("--latent-dim", type=int, default=0, help="dimension of the sentence latent (0: none)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=0,
                        help="stop after this many epochs without a better dev perplexity (0: never)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--betas", type=float, nargs=2, default=[.75, .999])
    parser.add_argument("--clip-norm", type=float, default=3.)
    parser.add_argument("--max-length", type=int, default=30, help="longest training sentence in the first epoch")
    parser.add_argument("--length-increment", type=int, default=1, help="added to the maximum length after each epoch")
    parser.add_argument("--final-max-length", type=int, default=40)
    parser.add_argument("--eval-max-length", type=int, default=None, help="longest dev sentence (test uses all)")
    parser.add_argument("--decode", choices=["viterbi", "mbr"], default="viterbi")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", help="saved after every epoch and resumed from if it exists; the model with "
                                             "the best dev perplexity is kept in '<checkpoint>.best'")
    parser.add_argument("--print-every", type=int, default=1000)
    args = parser.parse_args()
    # subnormal numbers slow the matrix products down a lot and are not needed; the setting is per thread, so it has
    # to precede the first tensor operation (which starts the thread pool)
    torch.set_flush_denormal(True)

    reference = None
    if args.data == "synthetic":
        sentences, reference, vocab = sample_synthetic(args.n_train + 2 * args.n_test, args.data_seed)
        train, dev, test = (sentences[:args.n_train], sentences[args.n_train:args.n_train + args.n_test],
                            sentences[args.n_train + args.n_test:])
    else:
        train, dev, test, vocab = load_treebank(args.path, args.train_sections, args.dev_sections,
                                                args.test_sections, args.vocab_size)
    print(f"{len(train)} train / {len(dev)} dev / {len(test)} test sentences, vocabulary {len(vocab)}", flush=True)
    if reference is not None:
        # the likelihood is that of the unrestricted grammar, while the sentences are restricted in length
        for name, data in (("dev", dev), ("test", test)):
            print(f"generating grammar on {name}: {fmt(evaluate(Reference(reference), data, 'cpu', args.decode))}",
                  flush=True)

    torch.manual_seed(args.seed)
    model = DiscreteTypedRBN(len(vocab), args.n_phrasal, args.n_lexical, args.dim, args.rules,
                             args.latent_dim).to(args.device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, betas=tuple(args.betas))
    generator = torch.Generator().manual_seed(args.seed)
    epoch, best, since = 0, dict(ppl=float("inf")), 0
    if args.patience and not args.checkpoint:
        parser.error("--patience needs --checkpoint (the best model is reported)")
    state = None
    if args.checkpoint:
        try:
            state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        except FileNotFoundError:
            pass
    if state is not None:
        free = {"epochs", "patience", "checkpoint", "device", "print_every", "path"}
        changed = sorted(k for k, v in vars(args).items() if k not in free and state["args"].get(k, parser.get_default(k)) != v)
        if changed:
            raise ValueError(f"the checkpoint was written with different values of {changed}")
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        generator.set_state(state["generator"])
        if "rng" in state:
            torch.set_rng_state(state["rng"])
        if state.get("cuda_rng") is not None and len(state["cuda_rng"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        epoch, best = state["epoch"], state["best"]
        if "epoch" in best:  # the best model is written after the checkpoint and may be missing or older
            try:
                kept = torch.load(args.checkpoint + ".best", map_location="cpu", weights_only=False)["epoch"]
            except FileNotFoundError:
                kept = None
            if kept != best["epoch"]:
                print(f"no best model of epoch {best['epoch']} in '{args.checkpoint}.best': starting its "
                      f"selection again", flush=True)
                best, since = dict(ppl=float("inf")), epoch
        print(f"resumed after epoch {epoch}", flush=True)

    while epoch < args.epochs and not (args.patience and epoch - best.get("epoch", since) >= args.patience):
        max_len = min(args.final_max_length, args.max_length + epoch * args.length_increment)
        start, total, words, done = time.time(), 0., 0, 0
        for step, (ids, batch) in enumerate(batches(train, args.batch_size, max_len, generator), 1):
            optimiser.zero_grad()
            ll = model(ids.to(args.device))
            (-ll.mean()).backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)):
                raise FloatingPointError(f"non-finite gradient in epoch {epoch + 1}, step {step}")
            optimiser.step()
            total += ll.sum().item()
            words += ids.numel() + len(batch)
            done += len(batch)
            if step % args.print_every == 0:
                print(f"  epoch {epoch + 1} step {step}: train ppl {math.exp(-total / words):.2f}, "
                      f"{done / (time.time() - start):.1f} sentences/s", flush=True)
        epoch += 1
        result = evaluate(model, dev, args.device, args.decode, max_len=args.eval_max_length)
        print(f"epoch {epoch} (max length {max_len}, {time.time() - start:.0f} s): "
              f"train ppl {math.exp(-total / max(words, 1)):.2f} | dev {fmt(result)}", flush=True)
        improved = result["ppl"] < best["ppl"]
        if improved:
            best = dict(result, epoch=epoch)
        if args.checkpoint:
            save(dict(model=model.state_dict(), optimiser=optimiser.state_dict(), generator=generator.get_state(),
                      rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                      epoch=epoch, best=best, args=vars(args), vocab=vocab), args.checkpoint)
            if improved:
                save(dict(model=model.state_dict(), args=vars(args), vocab=vocab, dev=result, epoch=epoch),
                     args.checkpoint + ".best")

    print(f"final model on test: {fmt(evaluate(model, test, args.device, args.decode))}", flush=True)
    if args.checkpoint and "epoch" in best:
        state = torch.load(args.checkpoint + ".best", map_location=args.device, weights_only=False)
        if state["epoch"] != best["epoch"]:
            raise RuntimeError(f"'{args.checkpoint}.best' is from epoch {state['epoch']}, not {best['epoch']}")
        model.load_state_dict(state["model"])
        print(f"best-dev model (epoch {best['epoch']}) on test: "
              f"{fmt(evaluate(model, test, args.device, args.decode))}", flush=True)


if __name__ == "__main__":
    main()
