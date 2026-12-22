"""
Melody phrases as continuous observation sequences
==================================================

Loads melodic phrases from a JSON-lines file (one phrase per line) and turns each note into a feature vector, for
training RBNs on music. Each line holds the phrase's metadata (at least ``title``) and its notes, either as
``"notes": [{"midi": ..., "dur": ..., ...}, ...]`` or as parallel lists per field (``"midi": [...]``, ...).

Note features (``features`` argument, concatenated in the given order):

- ``pitch``: ``(midi - 67) / 7`` (height, roughly unit scale over a soprano range),
- ``fifths``: position of the pitch class relative to the tonic (``rel_pitch``) on the circle of fifths, as a cosine
  and sine (tonal function, invariant to octave),
- ``dur``: ``log2`` of the duration in quarter notes,
- ``beat``: metric weight (``beat_strength``, in [0, 1]).

All features take values on a lattice (integer pitches, twelve pitch classes, dyadic durations, a few metric
weights), on which a density model can gain unbounded likelihood by sharp components. ``jitter`` dequantises the
features with fixed Gaussian noise of standard deviation ``jitter`` times each feature's lattice spacing (seeded per phrase by ``jitter_seed``, its line number and its notes, so a
phrase gets the same noise whatever the length filter), so that likelihoods measure structure,
not the lattice; use the same jitter for baselines.

Train and test are split by a stable hash of each phrase's notes (pitch and duration), so that a phrase recurring in
several settings of a tune (possibly under different titles) never straddles the split; ``split_by="title"`` splits
by title instead.
"""
import json
import math
import zlib

import torch

FEATURE_DIMS = {"pitch": 1, "fifths": 2, "dur": 1, "beat": 1}
# typical lattice spacing of each feature (pitch: a semitone; fifths: neighbouring points on the circle; dur: log2 of
# dotted vs plain values; beat: metric weights), the unit of the dequantisation noise
SPACING = {"pitch": 1 / 7, "fifths": 2 * math.sin(math.pi / 12), "dur": 0.5, "beat": 0.25}


def _notes(rec):
    if "notes" in rec:
        return rec["notes"]
    n = len(rec["midi"])
    return [{k: rec[k][i] for k in ("midi", "dur", "rel_pitch", "beat_strength") if k in rec} for i in range(n)]


def note_features(note, features):
    """Feature vector of one note (a dict with ``midi``, ``dur``, ``rel_pitch``, ``beat_strength`` as needed)."""
    out = []
    for f in features:
        if f == "pitch":
            out.append((note["midi"] - 67) / 7)
        elif f == "fifths":
            a = 2 * math.pi * ((7 * int(note["rel_pitch"])) % 12) / 12
            out += [math.cos(a), math.sin(a)]
        elif f == "dur":
            if note["dur"] <= 0:
                raise ValueError(f"non-positive duration {note['dur']}")
            out.append(math.log2(note["dur"]))
        elif f == "beat":
            out.append(float(note["beat_strength"]))
        else:
            raise ValueError(f"unknown feature {f} (known: {', '.join(FEATURE_DIMS)})")
    return out


def load_phrases(path, features=("pitch", "fifths", "dur", "beat"), min_len=2, max_len=10, test_fraction=0.15,
                 split_seed=0, split_by="notes", jitter=0.3, jitter_seed=0, dtype=None):
    """
    :param path: JSON-lines file of phrases
    :param features: note features (see module docstring)
    :param min_len: shortest phrase to keep (in notes)
    :param max_len: longest phrase to keep (in notes; inference cost grows with the cube of the length)
    :param test_fraction: approximate share of distinct phrases (or titles) held out for testing
    :param split_seed: seed of the split
    :param split_by: "notes" (phrase content: identical phrases stay together) or "title"
    :param jitter: std of the Gaussian dequantisation noise, in units of each feature's lattice spacing (0: none)
    :param jitter_seed: seed of the dequantisation noise
    :return: ``(train, test)``: lists of ``(n, D)`` tensors
    """
    dtype = dtype or torch.get_default_dtype()
    feature_dim(features)        # validates the feature names
    train, test = [], []
    scale = torch.tensor([SPACING[f] for f in features for _ in range(FEATURE_DIMS[f])], dtype=torch.float64)
    with open(path) as f:
        for line_no, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            notes = [nt for nt in _notes(rec) if nt["dur"] > 0]       # drop grace notes
            if not min_len <= len(notes) <= max_len:
                continue
            y = torch.tensor([note_features(nt, features) for nt in notes], dtype=torch.float64)
            content = [(int(nt["midi"]), round(float(nt["dur"]), 4)) for nt in notes]
            gen = torch.Generator().manual_seed(zlib.crc32(f"{jitter_seed}:{line_no}:{content}".encode()))
            y = (y + jitter * scale * torch.randn(y.shape, generator=gen, dtype=torch.float64)).to(dtype)
            # stable hash: the same key always lands on the same side
            key = rec["title"] if split_by == "title" else content
            h = zlib.crc32(f"{split_seed}:{key}".encode()) / 2 ** 32
            (test if h < test_fraction else train).append(y)
    if not train or not test:
        raise ValueError(f"empty split ({len(train)} train, {len(test)} test phrases): check lengths and test_fraction")
    return train, test


def feature_dim(features):
    if not features:
        raise ValueError("no features given")
    unknown = [f for f in features if f not in FEATURE_DIMS]
    if unknown:
        raise ValueError(f"unknown features {unknown} (known: {', '.join(FEATURE_DIMS)})")
    return sum(FEATURE_DIMS[f] for f in features)
