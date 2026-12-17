"""
Corruptions of sentences (as lists of items: words or embedding vectors) for discriminative constituency tests, and
the span transformations used to score candidate constituents.
"""
import numpy as np

#: corruption kinds (see :func:`corrupt`)
KINDS = ("swap", "move", "drop", "substitute", "word_swap")
#: kinds that keep the sentence length
SAME_LENGTH_KINDS = ("swap", "move", "substitute", "word_swap")


def _random_span(n, rng, max_len=None):
    """Uniform span length in [1, max_len] (default n - 1), then uniform start."""
    max_len = n - 1 if max_len is None else min(max_len, n)
    length = int(rng.integers(1, max_len + 1))
    start = int(rng.integers(0, n - length + 1))
    return start, start + length


def move(seq, i, j, k):
    """Move span ``[i, j)`` so that it starts at position ``k`` of the remaining sequence."""
    span, rest = seq[i:j], seq[:i] + seq[j:]
    return rest[:k] + span + rest[k:]


def corrupt(seq, rng, kind, pool=None, same_length=False):
    """
    A corrupted copy of ``seq`` (a list) that differs from it in order or content, or ``None`` if ``kind`` is not
    applicable (e.g. sequences that are too short).

    - ``swap``: exchange two non-overlapping spans
    - ``move``: move a span to another position
    - ``drop``: delete a span (not the whole sequence)
    - ``substitute``: replace a span (not the whole sequence) by a span from another sequence of ``pool`` (of the same
      length if ``same_length``, otherwise of random length)
    - ``word_swap``: exchange two adjacent items

    Corruptions that leave the sequence unchanged (e.g. swapping identical words) are retried a few times.
    """
    n = len(seq)
    for _ in range(10):
        if kind == "word_swap":
            if n < 2:
                return None
            k = int(rng.integers(0, n - 1))
            out = seq[:k] + [seq[k + 1], seq[k]] + seq[k + 2:]
        elif kind == "swap":
            if n < 2:
                return None
            # two non-overlapping spans [a, b) and [c, d) with a < b <= c < d
            length = int(rng.integers(1, n))
            a = int(rng.integers(0, n - length))
            b = a + length
            c = int(rng.integers(b, n))
            d = int(rng.integers(c + 1, n + 1))
            out = seq[:a] + seq[c:d] + seq[b:c] + seq[a:b] + seq[d:]
        elif kind == "move":
            if n < 2:
                return None
            i, j = _random_span(n, rng)
            k = int(rng.integers(0, n - (j - i)))  # new start among the other n - (j - i) positions
            k += k >= i
            out = move(seq, i, j, k)
        elif kind == "drop":
            if n < 2:
                return None
            i, j = _random_span(n, rng)
            out = seq[:i] + seq[j:]
        elif kind == "substitute":
            if not pool:
                return None
            if n < 2:
                return None
            i, j = _random_span(n, rng)  # at most n - 1 items, so that part of the original remains
            other = pool[int(rng.integers(0, len(pool)))]
            m = len(other)
            length = j - i if same_length else int(rng.integers(1, max(m, 1) + 1))
            if m < length:
                continue
            s = int(rng.integers(0, m - length + 1))
            out = seq[:i] + list(other[s:s + length]) + seq[j:]
        else:
            raise ValueError(f"unknown corruption kind {kind}")
        if len(out) != n or any(not _same(x, y) for x, y in zip(out, seq)):
            return out
    return None


def _same(x, y):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return np.array_equal(np.asarray(x), np.asarray(y))
    return x == y


def span_transforms(seq, i, j, rng, pool=None, n_substitutes=2):
    """
    Transformed sentences for scoring span ``[i, j)`` (``j - i < n``) as a constituent: move it to the front, move it
    to the end, drop it, substitute it by same-length spans from other sentences, and swap its two children at every
    split point (returned as a separate list, as only the best split counts).

    The set of transforms is the same for every span: moving a span that already is at the front (end) to the front
    (end) returns the unchanged sentence, so that spans at the edges are not scored on fewer transforms.

    :return: ``(transforms, child_swaps)``, two lists of sequences
    """
    n = len(seq)
    out = [move(seq, i, j, 0), move(seq, i, j, n - (j - i))]
    out.append(seq[:i] + seq[j:])
    if pool:
        length = j - i
        candidates = [p for p in pool if len(p) >= length]
        for _ in range(n_substitutes if candidates else 0):
            other = candidates[int(rng.integers(0, len(candidates)))]
            s = int(rng.integers(0, len(other) - length + 1))
            out.append(seq[:i] + list(other[s:s + length]) + seq[j:])
    swaps = [seq[:i] + seq[k:j] + seq[i:k] + seq[j:] for k in range(i + 1, j)]
    return out, swaps
