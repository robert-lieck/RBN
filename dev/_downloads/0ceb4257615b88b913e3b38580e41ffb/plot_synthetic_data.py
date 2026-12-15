"""
Synthetic data: tree induction (paper Figure 8)
===============================================

This example reproduces the qualitative results on synthetic data from the paper (`Lieck & Rohrmeier, 2021
<https://arxiv.org/abs/2111.01853>`_, Figure 8 in Appendix C.1): we sample noisy time series from a hierarchical
model, and infer the tree structure with a Gaussian RBN and with a baseline based on change point detection and
hierarchical clustering (HC/CPD).

The data are three-dimensional and consist of piecewise constant segments. They are generated top-down: each latent
variable either splits into two children (the left child being *transposed*, i.e. its dimensions cyclically
permuted, with probability 1/2) or generates a segment of :math:`1 + \\mathrm{Poisson}(5)` noisy observations.
Transpositions are what makes the problem hard for the baseline: two segments can be closely related in the tree but
far apart in Euclidean space.

The quantitative evaluation over 3000 sequences (Figure 6a in the paper) is in :doc:`synthetic_evaluation`.
"""

# %%
# Sampling data
# -------------
# :func:`~rbnet.synthetic.sample_sequence` implements the data-generating model from the paper. We sample one
# sequence with low noise (standard deviation 0.01) and one with high noise (0.15), as in Figure 8.

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm

from rbnet.gaussian import GaussianRBN
from rbnet.synthetic import sample_sequence, cpd_hc_tree, tree_scores, PRETRAINED_PARAMS

rng = np.random.default_rng(42)
noise_levels = [0.01, 0.15]
sequences = {noise: sample_sequence(noise, rng=rng) for noise in noise_levels}
for noise, (data, tree) in sequences.items():
    print(f"noise {noise}: {len(data)} observations, {sum(1 for c in tree.values() if c)} non-terminal nodes")

# %%
# Inferring trees
# ---------------
# For the RBN we use the parameters that were *learned* in the paper from only 10 unlabelled sequences per noise
# level (:data:`~rbnet.synthetic.PRETRAINED_PARAMS`). The model has two mixture components for the non-terminal
# transition: no transposition, or transposing the left child by one step. After computing the inside probabilities,
#
# - :meth:`~rbnet.gaussian.GaussianRBN.max_tree` gives the tree estimate and
# - :meth:`~rbnet.gaussian.GaussianRBN.outside` computes the outside probabilities and the marginal probability for
#   every possible node.
#
# The baseline first segments the sequence with change point detection and then hierarchically merges adjacent
# segments with the closest means (:func:`~rbnet.synthetic.cpd_hc_tree`).

results = {}
for noise, (data, tree) in sequences.items():
    rbn = GaussianRBN(dim=3, **PRETRAINED_PARAMS[noise])
    with torch.no_grad():
        rbn.inside(torch.as_tensor(data, dtype=torch.get_default_dtype()))
        node_probs = rbn.outside(method="explicit").exp().numpy()
    rbn_tree, _ = rbn.max_tree()
    hc_tree, change_points = cpd_hc_tree(data, noise)
    results[noise] = dict(rbn_tree=rbn_tree, node_probs=node_probs / node_probs.max(),
                          hc_tree=hc_tree, change_points=change_points)
    for name, estimate in [("HC/CPD", hc_tree), ("RBN max", rbn_tree),
                           ("RBN marginal", results[noise]['node_probs'])]:
        precision, recall, f1 = tree_scores(tree, estimate, n=len(data))
        print(f"noise {noise:4} {name:>13}: precision={precision:.2f} recall={recall:.2f} F1={f1:.2f}")

# %%
# Plotting
# --------
# Nodes :math:`x_{i:k}` are drawn at horizontal position :math:`(i+k)/2` and height :math:`k-i` (the number of
# observations they span), so that each node sits above the observations it generates. The grey scale shows the
# marginal node probabilities from the RBN (log scale). Vertical dashed lines in the lower plots show the change
# points found by the baseline.


def scape_plot(probs, ax):
    n = probs.shape[0] - 1
    polys, values = [], []
    for start in range(n):
        for end in range(start + 1, n + 1):
            x, y = (start + end) / 2, end - start
            polys.append([(x - 0.5, y), (x, y + 1), (x + 0.5, y), (x, y - 1)])
            values.append(probs[start, end])
    coll = PolyCollection(polys, array=np.clip(values, 1e-4, 1), cmap='Greys', norm=LogNorm(1e-4, 1),
                          edgecolors='none')
    ax.add_collection(coll)
    return coll


def plot_tree(tree, ax, **kwargs):
    label = kwargs.pop('label', None)
    for (start, end), children in tree.items():
        for child_start, child_end in children:
            ax.plot([(start + end) / 2, (child_start + child_end) / 2], [end - start, child_end - child_start],
                    **kwargs, label=label)
            label = None
        ax.plot((start + end) / 2, end - start, 'o', ms=3, color=kwargs.get('color'))


fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex='col', gridspec_kw=dict(height_ratios=[3, 1]))
for col, noise in enumerate(noise_levels):
    data, tree = sequences[noise]
    res = results[noise]
    n = len(data)
    ax = axes[0, col]
    coll = scape_plot(res['node_probs'], ax)
    plot_tree(tree, ax, color=(0, 0.7, 0), lw=4, alpha=0.6, label='ground truth')
    plot_tree(res['hc_tree'], ax, color='tab:blue', lw=1.5, label='HC/CPD')
    plot_tree(res['rbn_tree'], ax, color='tab:orange', lw=1.5, ls='--', label='RBN')
    ax.set_xlim(0, n)
    ax.set_ylim(0, n + 1)
    ax.set_title(f"noise level {noise}")
    ax.legend(loc='upper left')
    ax = axes[1, col]
    ax.plot(np.arange(n) + 0.5, data, '-o', ms=3)
    for cp in res['change_points']:
        ax.axvline(cp, color='grey', ls='--', lw=1)
    ax.set_xlabel("time")
fig.colorbar(coll, ax=axes[0, :], label="marginal node probability", fraction=0.02)
plt.show()

# %%
# With low noise, the RBN recovers the tree almost perfectly. The baseline segments the sequence well, but merges
# segments based on their Euclidean distance and therefore misses parts of the hierarchical structure created by the
# transpositions. With higher noise, the segmentation itself becomes harder and both methods make more mistakes.
# The marginal node probabilities have high precision but low recall, because probability mass is spread over many
# plausible node locations (see Section 3.1 in the paper for a discussion).
