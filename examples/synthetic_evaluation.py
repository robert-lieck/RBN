"""
Synthetic data: quantitative evaluation (paper Figure 6a)
=========================================================

This script reproduces the quantitative evaluation on synthetic data from Section 3.1 of the paper (`Lieck &
Rohrmeier, 2021 <https://arxiv.org/abs/2111.01853>`_; details in Appendix C.1): precision, recall, and F1 score of
the inferred trees w.r.t. the ground-truth trees for 500 test sequences per noise level, comparing

- **HC/CPD**: change point detection followed by hierarchical clustering (baseline),
- **RBN max**: the tree estimate of the Gaussian RBN (:meth:`~rbnet.gaussian.GaussianRBN.max_tree`),
- **RBN marginal**: the marginal node probabilities from the explicit outside pass
  (:meth:`GaussianRBN.outside(method="explicit") <rbnet.gaussian.GaussianRBN.outside>`), as in the paper,
- **RBN marginal (gradient)**: marginal node probabilities computed as derivatives of the (approximate) marginal
  log-likelihood (:meth:`~rbnet.base.RBN.marginals`; not in the paper).

It uses the *original* test data and the RBN parameters trained in the paper (:data:`rbnet.synthetic.PRETRAINED_PARAMS`)
and also compares every single result to the per-sequence results stored with the paper code. With the new
implementation, all tree estimates and scores are identical to the paper: running the script prints

.. code-block:: text

          HC/CPD: 3000/3000 sequences identical to paper (max abs difference: 0)
    RBN marginal: 2999/3000 sequences identical to paper (max abs difference: 0.00018)
         RBN max: 3000/3000 sequences identical to paper (max abs difference: 0)

(the one marginal score differing by more than 1e-4 is due to floating point precision).

Running the full evaluation takes a while (about 1.5 hours on 4 CPUs), so this script is not
executed when building the documentation. Run it with ``python examples/synthetic_evaluation.py [n_per_noise_level]``.
These are the results (500 sequences per noise level; error bars are 95% bootstrap confidence intervals), which
are the same as in Figure 6a of the paper:

.. image:: /images/synthetic_evaluation.png
   :alt: Precision, recall, and F1 score for the different methods and noise levels

See :doc:`plot_synthetic_data` for a detailed look at single sequences (Figure 8 in the paper).
"""

import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from rbnet.gaussian import GaussianRBN
from rbnet.synthetic import PRETRAINED_PARAMS, cpd_hc_tree, tree_scores, load_paper_data


def evaluate_sequence(args):
    idx, ((data, tree, _, _), data_kwargs) = args
    torch.set_num_threads(1)
    noise = data_kwargs['terminal_std'][0]
    n = data.shape[0]
    # baseline
    cpd_tree, _ = cpd_hc_tree(data, noise)
    rows = [(idx, "HC/CPD", *tree_scores(tree, cpd_tree), noise)]
    # RBN with parameters trained in the paper
    rbn = GaussianRBN(dim=data.shape[1], **PRETRAINED_PARAMS[noise])
    # inside pass with gradients, so that outside(method="gradient") below can reuse it instead of repeating it
    rbn.inside(torch.as_tensor(data, dtype=torch.get_default_dtype()))
    with torch.no_grad():
        node_probs = rbn.outside(method="explicit").exp().numpy()
    rbn_tree, _ = rbn.max_tree()
    rows.append((idx, "RBN max", *tree_scores(tree, rbn_tree), noise))
    # as in the paper, node probabilities are normalised to a maximum of 1 (because of approximation errors)
    rows.append((idx, "RBN marginal", *tree_scores(tree, node_probs / node_probs.max(), n=n), noise))
    # marginal node probabilities as derivatives of the approximate log-likelihood (not in the paper); these are
    # already (almost) normalised: the root has probability one, and tiny negative values are clipped
    grad_probs = rbn.outside(method="gradient").exp().nan_to_num(0.).detach().numpy()
    rows.append((idx, "RBN marginal (gradient)", *tree_scores(tree, grad_probs, n=n), noise))
    return rows


def main(n_per_noise_level=500, n_processes=None):
    data = load_paper_data("data_l50_n500_m5.pkl")
    # data are ordered by sequence, cycling through noise levels --> select first n per noise level
    data = list(enumerate(data))[:6 * n_per_noise_level]
    with Pool(processes=n_processes) as pool:
        rows = [r for rs in pool.imap(evaluate_sequence, data, chunksize=4) for r in rs]
    scores = pd.DataFrame(rows, columns=["sequence", "method", "precision", "recall", "F1", "noise"])
    scores.to_csv("synthetic_evaluation.csv", index=False)

    # compare to results from the paper (stored per sequence in the same order)
    paper = pd.concat([load_paper_data("CPD_scores_l50_n500_m5.pkl").assign(sequence=lambda df: df.index),
                       load_paper_data("RBN_scores_l50_n500_m5.pkl").assign(sequence=lambda df: df.index // 2)])
    paper = paper[paper.sequence < len(data)]
    merged = scores.merge(paper, on=["sequence", "method"], suffixes=("", " (paper)"))
    for method, df in merged.groupby("method"):
        diff = np.abs(df[["precision", "recall", "F1"]].values -
                      df[["precision (paper)", "recall (paper)", "F1 (paper)"]].values).max(axis=1)
        print(f"{method:>13}: {np.sum(diff < 1e-4)}/{len(df)} sequences identical to paper "
              f"(max abs difference: {diff.max():.2g})")
    print(scores.groupby(["method", "noise"])[["precision", "recall", "F1"]].mean().round(3))

    # plot as in Figure 6a of the paper
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["precision", "recall", "F1"]):
        sns.lineplot(data=scores, x="noise", y=metric, hue="method", err_style="bars", marker="o", ax=ax)
    fig.tight_layout()
    fig.savefig("synthetic_evaluation.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
