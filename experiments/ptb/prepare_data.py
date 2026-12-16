"""
Prepare Penn Treebank (WSJ) sentences with gold unlabelled constituency spans, following the usual setup for
unsupervised parsing (e.g. WSJ10 in Klein & Manning 2002): remove empty elements (-NONE-) and punctuation, drop
constituents that become empty, and collect the spans of all remaining constituents.

Usage::

    python prepare_data.py <treebank2/combined/wsj> <out.pkl>

The output is a pickled dict ``section -> list of sentences`` where each sentence is a dict with ``words`` (original
case), ``tags`` (POS tags), and ``spans`` (set of gold constituent spans ``(start, end)``, including trivial ones;
evaluation code removes those).

The treebank is licensed (LDC), so neither the data nor derived files are committed to the repository.
"""
import os
import pickle
import re
import sys

#: POS tags treated as punctuation (removed), as in the standard WSJ10 setup
PUNCT_TAGS = {"''", "``", ",", ".", ":", "-LRB-", "-RRB-", "#", "$"}


def tokenize(text):
    return re.findall(r"\(|\)|[^\s()]+", text)


def parse_trees(text):
    """Parse an .mrg file into nested lists ``[label, child, ...]``, leaves are ``[tag, word]``."""
    tokens = tokenize(text)
    pos = 0

    def parse():
        nonlocal pos
        assert tokens[pos] == "("
        pos += 1
        label = ""
        if tokens[pos] not in "()":
            label = tokens[pos]
            pos += 1
        children = []
        while tokens[pos] != ")":
            if tokens[pos] == "(":
                children.append(parse())
            else:
                children.append(tokens[pos])
                pos += 1
        pos += 1
        return [label] + children

    trees = []
    while pos < len(tokens):
        trees.append(parse())
    return trees


def extract(tree):
    """Return (words, tags, spans) after removing empty elements and punctuation."""
    words, tags, spans = [], [], set()
    covering = []  # spans of all constituents (with duplicates from unary chains)

    def visit(node):
        label, children = node[0], node[1:]
        if len(children) == 1 and isinstance(children[0], str):  # pre-terminal
            if label == "-NONE-" or label in PUNCT_TAGS:
                return
            words.append(children[0])
            tags.append(label)
            return
        start = len(words)
        for c in children:
            visit(c)
        end = len(words)
        if end > start:
            spans.add((start, end))
            covering.append((start, end))

    # the outer bracket has an empty label
    root = tree if tree[0] else tree[1]
    visit(root)
    # unary chain at the root (e.g. an S whose empty subject or punctuation was removed): Kim et al.'s eval.py keeps
    # the sentence span in the gold spans of such sentences (see common.BracketScore)
    root_unary = covering.count((0, len(words))) > 1
    return words, tags, spans, root_unary


def main(wsj_dir, out_file):
    data = {}
    for section in sorted(os.listdir(wsj_dir)):
        sec_dir = os.path.join(wsj_dir, section)
        if not os.path.isdir(sec_dir):
            continue
        sents = []
        for fname in sorted(os.listdir(sec_dir)):
            if not fname.endswith(".mrg"):
                continue
            with open(os.path.join(sec_dir, fname)) as f:
                for tree in parse_trees(f.read()):
                    words, tags, spans, root_unary = extract(tree)
                    if words:
                        sents.append(dict(words=words, tags=tags, spans=spans, root_unary=root_unary, file=fname))
        data[section] = sents
        print(section, len(sents))
    with open(out_file, "wb") as f:
        pickle.dump(data, f)
    total = sum(len(s) for s in data.values())
    n10 = sum(1 for s in data.values() for x in s if len(x["words"]) <= 10)
    print(f"total: {total} sentences, {n10} with length <= 10")


if __name__ == "__main__":
    main(*sys.argv[1:])
