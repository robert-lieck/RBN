# Neural RBN experiments

Scripts for training and evaluating neural RBNs (`rbnet.neural`) on synthetic data. They are not part of the
documentation gallery.

- `neural_rbn_toy.py`: train a neural RBN on sequences from a non-linear RBN and compare log-likelihood and tree
  recovery with the ground truth (and optionally a Gaussian RBN).
- `neural_rbn_disambiguation.py`: coverage test with ambiguous (sign-flipped) observations and exact likelihoods.
- `neural_rbn_proposals.py`: compare encoder training objectives (sleep phase vs IWAE) for a fixed model.
- `neural_rbn_synthetic.py`: the paper's synthetic data (single-observation terminals); neural RBN vs the true
  model (as Gaussian RBN and as particle RBN).
- `neural_rbn_benchmark.py`: timing of the batched inside pass (`--device cuda` for GPU).

Install the package first (`pip install -e .`) or run from the repository root with `PYTHONPATH=.`, e.g.
`PYTHONPATH=. python experiments/neural_rbn/neural_rbn_toy.py --quick`.
