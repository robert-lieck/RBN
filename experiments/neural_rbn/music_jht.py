"""
Jazz chord sequences with expert tree analyses (Jazz Harmony Treebank)
======================================================================

Loads the Jazz Harmony Treebank (Harasim et al., ISMIR 2020; ``treebank.json`` from
https://github.com/DCMLab/JazzHarmonyTreebank, CC BY-NC-SA 4.0, not part of this repository) as continuous
observation sequences with gold binary trees, for training and evaluating RBNs on a second domain.

Only tunes with at least one analysis are used (150 of 1170). A tune's sequence is the leaves of its first
``complete_constituent_tree``, which ends at the final tonic (the ``turnaround`` annotation), so sequence and tree
always agree. Tunes with two analyses keep both trees (``trees``), for evaluation against several readings.

Chord features (concatenated):

- ``root``: the root relative to the key's tonic on the circle of fifths, as a cosine and sine (transposition
  invariant),
- ``form``: one-hot basic form (major, minor, dominant seventh, half-diminished, diminished, augmented, suspended),
- ``ext``: one-hot extension (none, sixth, seventh, major seventh); the seventh of diminished and half-diminished
  chords counts as ``7``, their form tells them apart.

Dominant seventh chords (``7`` on a major triad) get the form ``dom``, so that the form carries the functional
distinction; the extension still records the seventh. ``jitter`` adds fixed Gaussian noise (seeded per tune), so that
a density model cannot gain unbounded likelihood on the lattice of feature values.

Train and test are split by a stable hash of the title.
"""
import json
import re
import zlib

import torch

PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FORMS = ["maj", "min", "dom", "hdim", "dim", "aug", "sus"]
EXTS = ["", "6", "7", "^7"]
DIM = 2 + len(FORMS) + len(EXTS)
_CHORD = re.compile(r"^([A-G])([#b]?)(m|\+|%|o|sus)?(6|7|\^7|\^)?$")


def pitch_class(letter, accidentals=""):
    """Pitch class of a note name, with accidentals given as ``#``, ``b`` or ``-`` (the treebank's key flat)."""
    return (PITCH[letter] + accidentals.count("#") - accidentals.count("b") - accidentals.count("-")) % 12


def parse_key(key):
    """Tonic pitch class and mode of a treebank key such as ``"B-"`` (B flat major) or ``"c"`` (C minor)."""
    return pitch_class(key[0].upper(), key[1:]), ("minor" if key[0].islower() else "major")


def parse_chord(symbol):
    """Root pitch class, basic form and extension of a treebank chord symbol."""
    m = _CHORD.match(symbol)
    if m is None:
        raise ValueError(f"unknown chord symbol {symbol!r}")
    letter, acc, form, ext = m.groups()
    ext = "^7" if ext == "^" else (ext or "")
    form = {None: "maj", "m": "min", "+": "aug", "%": "hdim", "o": "dim", "sus": "sus"}[form]
    if form == "maj" and ext == "7":
        form = "dom"
    return pitch_class(letter, acc), form, ext


def chord_features(symbol, tonic):
    """Feature vector (length ``DIM``) of a chord in a key with the given tonic pitch class."""
    root, form, ext = parse_chord(symbol)
    fifths = (7 * (root - tonic)) % 12  # steps on the circle of fifths
    angle = torch.tensor(2 * torch.pi * fifths / 12)
    x = torch.zeros(DIM)
    x[0], x[1] = torch.cos(angle), torch.sin(angle)
    x[2 + FORMS.index(form)] = 1.
    x[2 + len(FORMS) + EXTS.index(ext)] = 1.
    return x


def leaves(tree):
    """Leaf labels of a treebank tree, left to right."""
    if not tree["children"]:
        return [tree["label"]]
    return [leaf for child in tree["children"] for leaf in leaves(child)]


def spans(tree, start=0):
    """Set of ``(i, j)`` leaf ranges (``j`` exclusive) of all nodes covering at least two leaves."""
    if not tree["children"]:
        return set()
    out, pos = set(), start
    for child in tree["children"]:
        n = len(leaves(child))
        out |= spans(child, pos)
        pos += n
    if pos - start >= 2:  # a unary node over a leaf (one occurs in the data) adds no span
        out.add((start, pos))
    return out


def load(path, test_fraction=0.2, jitter=0., seed=0):
    """
    Load the treebank as ``(train, test)``, lists of dicts with ``title``, ``chords``, ``y`` (tensor of shape
    ``(n, DIM)``) and ``trees`` (list of gold span sets, one per analysis).
    """
    with open(path) as f:
        tunes = [t for t in json.load(f) if "trees" in t]
    train, test = [], []
    for t in tunes:
        chords = leaves(t["trees"][0]["complete_constituent_tree"])
        tonic, _ = parse_key(t["key"])
        y = torch.stack([chord_features(c, tonic) for c in chords])
        if jitter > 0:
            g = torch.Generator().manual_seed(seed * 1000003 + zlib.crc32(t["title"].encode()))
            y = y + jitter * torch.randn(y.shape, generator=g)
        trees = [spans(a["complete_constituent_tree"]) for a in t["trees"]]
        rec = {"title": t["title"], "chords": chords, "y": y, "trees": trees}
        h = zlib.crc32(t["title"].encode()) % 1000 / 1000
        (test if h < test_fraction else train).append(rec)
    return train, test


def span_f1(pred, gold, n):
    """Unlabelled span F1 of two span sets of a length-``n`` sequence, ignoring the whole-sequence span."""
    pred = {s for s in pred if s != (0, n)}
    gold = {s for s in gold if s != (0, n)}
    if not gold and not pred:
        return 1.
    tp = len(pred & gold)
    if tp == 0:
        return 0.
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def branching_spans(n, side):
    """Spans of the fully left- or right-branching binary tree over ``n`` leaves."""
    if side == "right":
        return {(i, n) for i in range(n - 1)}
    return {(0, j) for j in range(2, n + 1)}


if __name__ == "__main__":
    import argparse
    import random

    parser = argparse.ArgumentParser(description="Jazz Harmony Treebank statistics and trivial baselines")
    parser.add_argument("path", help="treebank.json")
    a = parser.parse_args()
    train, test = load(a.path)
    print(f"train {len(train)}, test {len(test)} tunes")
    rng = random.Random(0)

    def random_spans(i, j):
        if j - i < 2:
            return set()
        k = rng.randint(i + 1, j - 1)
        return {(i, j)} | random_spans(i, k) | random_spans(k, j)

    for name, split in [("train", train), ("test", test)]:
        for base in ["left", "right", "random"]:
            f1 = []
            for t in split:
                n = len(t["chords"])
                pred = random_spans(0, n) if base == "random" else branching_spans(n, base)
                f1.append(max(span_f1(pred, g, n) for g in t["trees"]))
            print(f"{name} {base}-branching mean span F1 {sum(f1) / len(f1):.3f}")
