# RBNs on Penn Treebank word embeddings

Exploratory experiment: train a Gaussian RBN (`rbnet.gaussian.GaussianRBN`, `train.py`) or a neural RBN
(`rbnet.neural`, `train_neural.py`) on continuous word embeddings of
WSJ sentences and compare its trees with the gold trees (unlabelled bracket F1, as in unsupervised parsing).
The write-up of the results is a separate document; this file describes the code.

The Penn Treebank is licensed (LDC); neither it nor anything derived from it is committed.

## Files

| file | what |
|---|---|
| `prepare_data.py` | WSJ `.mrg` files -> sentences with gold spans (punctuation and empty elements removed; 7422 sentences of length <= 10 = WSJ10) |
| `embeddings.py` | word2vec on the PTB text, pretrained GloVe-50 (gensim-data), word2vec on POS-tag sequences |
| `common.py` | data loading, PCA projection, trees as span sets, baselines' trees, MBR tree, bracket scores |
| `model.py` | `make_rbn`: GaussianRBN with single-word terminals, learnable linear maps (`LearnableMapsTransition`), `SoftmaxLogProb` (replaces `LogProb`, see below) |
| `fast_inside.py` | batched inside pass + max tree, identical to rbnet's (checked to 1e-13, incl. gradients); optional `span_mask` for the exact likelihood of a single tree |
| `exact.py` | exact likelihood by enumerating all binary trees with a DP that keeps every subtree's component (M = 1, n <= 10); exact MAP and MBR trees |
| `train.py` | training (approximate or `--exact`) and evaluation; writes `results.json`, checkpoints, example trees |
| `train_neural.py` | neural RBN (`rbnet.neural`, particle inside pass, batched) on the same data and evaluation; MBR trees from span marginals of the particle ancestry; resumable |
| `baselines.py` | right/left-branching, random, greedy adjacent clustering, binary upper bound |
| `diagnose.py`, `gold_rank.py` | log p(Y, T) of gold vs other trees; percentile of the gold tree among all trees |
| `mbr_eval.py` | MBR trees from rbnet's (approximate) outside pass |
| `summarize.py` | results table |
| `*.sbatch` | Slurm scripts for NCC (paths are for the NCC account) |

## Reproduce

```bash
python prepare_data.py treebank2/combined/wsj work/ptb.pkl
python embeddings.py work/ptb.pkl work/emb w2v glove tags_w2v
python baselines.py work/ptb.pkl work/emb work/baselines_len10.json 10
python train.py --ptb work/ptb.pkl --emb work/emb/glove.pkl --dim 10 --components 1 --exact --max-len 8 --out work/runs/glove_exact
python fast_inside.py   # checks against rbnet
python exact.py         # checks the exact DP against masked inside passes
python train_neural.py --ptb work/ptb.pkl --emb work/emb/glove.pkl --dim 20 --max-len 8 --device cuda --out work/runs/neural_glove_d20
```

## Evaluation caveats

- Bracket scores remove trivial spans (single words, whole sentence). Sentences without non-trivial gold spans count
  towards corpus precision. `sentence_f1` excludes them; `sentence_f1_kim` follows Kim et al. (2019)'s `eval.py`,
  which most recent work reports (such a sentence scores 1 if n = 2 and 0 if its gold tree is flat with n >= 3;
  a gold tree with a unary chain at the root keeps the sentence span, which can never be predicted). This needs the
  `root_unary` flag written by the current `prepare_data.py`.
  Compare with published numbers only via `sentence_f1_kim`.
- Recent papers test on all of section 23 (all lengths), not on WSJ10: `baselines.py ... all` gives the baselines for
  that test set.
- MBR scores (`--mbr`, `mbr_eval.py`) skip sentences whose (approximate) outside pass fails numerically and report
  their number as `failed`; the scores then refer to a possibly biased subset.
- `diagnose.py`'s `log p(Y, T)` is exact only for M = 1 (for M > 1 the mixture components of each cell are
  moment-matched).
- The word2vec embeddings (`embeddings.py`) are trained on the text of all WSJ sections, including dev and test (no
  trees are used). `wsj_all` evaluates on all sections including training (Klein & Manning protocol).
- Analysis scripts rebuild the PCA projection from the run's stored arguments, including the `--max-train` subsample.

## Notes on rbnet

- `LogProb` projects gradients by subtracting their mean, which is not the tangent space of the normalisation
  constraint; probabilities then drift under gradient descent (e.g. p_term -> 1). `model.SoftmaxLogProb` is used
  instead.
- `GaussianRBN.outside()` fails (non-positive-definite covariances in `MultivariateNormal` validation) for many
  sentences once maps are learned.
- `GaussianRBN.max_tree()` chooses per cell independently and is not the MAP tree.
