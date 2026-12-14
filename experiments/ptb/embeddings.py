"""
Continuous word embeddings for the PTB sentences.

- ``w2v``: skip-gram word2vec (gensim) trained on all WSJ sentences of the treebank (lowercased, punctuation kept,
  no tree information is used).
- ``tags_w2v``: word2vec (20 dims) on gold POS-tag sequences (use with ``train.py --input tags``).
- ``glove``: pretrained GloVe (Wikipedia + Gigaword, 50 dimensions) from ``gensim-data``.

Usage::

    python embeddings.py <ptb.pkl> <out_dir> [w2v|glove ...]

Writes ``<out_dir>/<name>.pkl`` holding a dict ``word (lowercased) -> vector`` restricted to words that occur in the
treebank. Out-of-vocabulary words (GloVe only) are reported; they are handled at load time.
"""
import os
import pickle
import sys

import numpy as np


def load_sentences(ptb_file):
    with open(ptb_file, "rb") as f:
        data = pickle.load(f)
    return [[w.lower() for w in s["words"]] for sents in data.values() for s in sents]


def load_tag_sequences(ptb_file):
    with open(ptb_file, "rb") as f:
        data = pickle.load(f)
    return [[t.lower() for t in s["tags"]] for sents in data.values() for s in sents]


def train_w2v(sentences, dim=100, seed=0, window=5, epochs=20):
    from gensim.models import Word2Vec
    model = Word2Vec(sentences=sentences, vector_size=dim, window=window, min_count=1, sg=1, negative=10,
                     epochs=epochs, workers=4, seed=seed)
    return {w: model.wv[w].astype(np.float32) for w in model.wv.index_to_key}


def load_glove(vocab):
    import gensim.downloader as api
    kv = api.load("glove-wiki-gigaword-50")
    emb = {w: kv[w].astype(np.float32) for w in vocab if w in kv}
    return emb


def main(ptb_file, out_dir, *names):
    names = names or ("w2v", "glove")
    os.makedirs(out_dir, exist_ok=True)
    sentences = load_sentences(ptb_file)
    vocab = sorted(set(w for s in sentences for w in s))
    print(f"{len(sentences)} sentences, {len(vocab)} word types")
    for name in names:
        if name == "tags_w2v":
            # embeddings of gold POS tags (word2vec on tag sequences), the classic input for grammar induction
            tag_seqs = load_tag_sequences(ptb_file)
            emb = train_w2v(tag_seqs, dim=20, window=2, epochs=5)
            with open(os.path.join(out_dir, f"{name}.pkl"), "wb") as f:
                pickle.dump(emb, f)
            print(f"{name}: {len(emb)} tags")
            continue
        emb = train_w2v(sentences) if name == "w2v" else load_glove(vocab)
        n_oov = sum(1 for w in vocab if w not in emb)
        tok_oov = sum(1 for s in sentences for w in s if w not in emb)
        print(f"{name}: {len(emb)} words, dim {len(next(iter(emb.values())))}, "
              f"OOV types {n_oov}, OOV tokens {tok_oov}/{sum(len(s) for s in sentences)}")
        with open(os.path.join(out_dir, f"{name}.pkl"), "wb") as f:
            pickle.dump(emb, f)


if __name__ == "__main__":
    main(*sys.argv[1:])
