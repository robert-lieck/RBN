Gaussian RBNs
=============

This page describes how the Gaussian RBN from the paper
(`Lieck & Rohrmeier, 2021 <https://arxiv.org/abs/2111.01853>`_) is expressed in terms of the general building blocks
described in :doc:`recursive_bayesian_networks`, and how it relates to the original implementation on the
``NeurIPS_2021_*`` branches (``src/rbnbase.py``, class ``RBNBase``). The implementation lives in :mod:`rbnet.gaussian`;
see :doc:`/auto_examples/plot_gaussian_RBN` for a usage example.

Model
-----

A Gaussian RBN has a single real-valued non-terminal template variable :math:`x\in\mathbb{R}^D` and

- a Gaussian **prior** :math:`p_P(x_{0:n}) = \mathcal{N}(x_{0:n}; \mu_P, \Sigma_P)`,
- a **structural distribution** :math:`p_S(z)` with probability :math:`p_T` of terminating and :math:`1-p_T` of
  splitting (independent of the value of :math:`x`),
- a binary **non-terminal transition**, which is a mixture of linear-Gaussian transitions (in the paper, the linear
  maps :math:`A_m` are transpositions)

  .. math::
      p_N(x_{i:j}, x_{j:k} \mid x_{i:k}) = \sum_{m} w_m \,
      \mathcal{N}(x_{i:j}; A^{(L)}_m x_{i:k}, \Sigma_L) \, \mathcal{N}(x_{j:k}; A^{(R)}_m x_{i:k}, \Sigma_R)~,

- a Gaussian **terminal transition** :math:`p_T(y \mid x) = \mathcal{N}(y; x, \Sigma_T)`, which optionally generates
  all :math:`n=k-i` observations of a span at once (i.i.d.), with :math:`n-1 \sim \mbox{Poisson}(\lambda)`
  ("multi-terminal" transitions, used for the results in the paper).

Inside probabilities are represented as scaled Gaussians :math:`\beta(x_{i:k}) \approx c_{i:k}\,
\mathcal{N}(x_{i:k}; \mu_{i:k}, \Sigma_{i:k})`. Marginalising out children and multiplying the resulting factors is
exact; the only approximation is that every mixture (over splitting points, mixture components and transitions) is
replaced by a single Gaussian with matched moments.

Mapping to the generic interface
--------------------------------

The paper code computes everything in one monolithic ``RBNBase.compute_inside`` method. The table below shows where
each part ended up.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Concept
     - Paper code (``RBNBase``)
     - :mod:`rbnet.gaussian`
   * - Non-terminal variable, chart, mixture approximation
     - ``inside_mean/cov/log_coef`` TMaps, ``ApproximateMixture`` calls in ``compute_inside``
     - :class:`~rbnet.gaussian.GaussianNonTermVar` (:meth:`~rbnet.base.NonTermVar.get_chart`,
       :meth:`~rbnet.base.NonTermVar.mixture`)
   * - Binary non-terminal transition (marginalising children, transpositions)
     - ``else`` branch of the level loop in ``compute_inside`` (``left_T``, ``right_T``, ``split_*``)
     - :meth:`GaussianBinaryNonTerminalTransition.inside_marginals()
       <rbnet.gaussian.GaussianBinaryNonTerminalTransition.inside_marginals>`
   * - Terminal transition (single or multi-terminal with Poisson count)
     - ``level == 1`` branch and ``multi_terminal`` block (``PairwiseProduct`` over observations,
       ``_n_term_log_prob``)
     - :meth:`GaussianTerminalTransition.inside_marginals()
       <rbnet.gaussian.GaussianTerminalTransition.inside_marginals>`
   * - Structural distribution (terminate vs. split)
     - ``terminal_log_prob`` and ``log(1 - exp(terminal_log_prob))`` added to coefficients
     - :class:`~rbnet.gaussian.GaussianCell` (:meth:`~rbnet.base.Cell.inside_mixture`)
   * - Prior and marginal likelihood
     - ``PairwiseProduct`` of root inside and prior at the end of ``compute_inside``
     - :meth:`GaussianPrior.marginal_likelihood() <rbnet.gaussian.GaussianPrior.marginal_likelihood>`
   * - Covariance parameterisation :math:`SS^\top + \mbox{diag}(r)^2`
     - ``_create_covariance_matrices``
     - :class:`~rbnet.gaussian.Covariance`
   * - Parsing schedule (bottom-up CYK)
     - level loop, vectorised over all spans of a level via ``sblock``/``eblock``
     - :class:`~rbnet.sequential.SequentialRBN` (one span at a time)
   * - Parameters / constructor
     - ``RBNBase.__init__``
     - :class:`~rbnet.gaussian.GaussianRBN` (same keyword arguments, plus ``dim``)
   * - Tree estimate
     - ``_best_split``/``_best_term`` during ``compute_inside``, ``max_tree``
     - :meth:`GaussianRBN.max_tree() <rbnet.gaussian.GaussianRBN.max_tree>` (selects best components top-down
       after the inside pass)
   * - Outside probabilities and marginal node probabilities
     - ``compute_outside(_grad)``, ``_outside_product``, ``_update_nodes`` (``node_log_coef``)
     - :meth:`GaussianRBN.outside(method="explicit") <rbnet.gaussian.GaussianRBN.outside>` (``node_log_probs``,
       ``outside_chart``); the default ``method="gradient"`` instead computes marginals as derivatives of the
       approximate log-likelihood (:meth:`RBN.marginals() <rbnet.base.RBN.marginals>`)

Two mixture approximations in the paper code are done in stages (first over transpositions, then over splits, then
together with the multi-terminal component). Since moment matching of a mixture of moment-matched sub-mixtures gives
the same result as moment matching the full mixture, :class:`~rbnet.gaussian.GaussianCell` performs a single
approximation over all components; results agree with the paper code up to floating point precision (see
``tests/test_gaussian.py``).

The implementation also reproduces the hand-worked example in Appendix B of the paper (inside values for every span
and the marginal likelihood :math:`p(Y) \approx 4.63 \cdot 10^{-5}`); see the "Worked example from the paper" section of
the :ref:`Gaussian RBN example <sphx_glr_auto_examples_plot_gaussian_RBN.py>` and
``test_paper_appendix_example`` in ``tests/test_gaussian.py``.

The quantitative evaluation on synthetic data (Section 3.1 and Appendix C.1 of the paper) is reproduced in
:doc:`auto_examples/plot_synthetic_data` (Figure 8) and :doc:`auto_examples/synthetic_evaluation` (Figure 6a), using
the data model, baseline, and evaluation metrics in :mod:`rbnet.synthetic`. On the original 3000 test sequences and
with the parameters trained in the paper, tree estimates, marginal node probabilities, and all scores are identical to
the results of the paper code.

Differences and generalisations
-------------------------------

- **Log-space:** :meth:`GaussianRBN.inside() <rbnet.base.RBN.inside>` returns the marginal *log*-likelihood (the paper
  code returns the *negative* log-likelihood).
- **General linear maps:** besides transpositions (``left_transpositions``/``right_transpositions``), arbitrary
  invertible matrices can be passed as ``left_maps``/``right_maps``.
- **Multiple variables:** the building blocks support several non-terminal variables (``left_idx``/``right_idx``,
  ``term_idx``, prior weights) in the same way as the discrete case, although :class:`~rbnet.gaussian.GaussianRBN`
  only builds the single-variable model from the paper.
- **Structural probabilities** are stored via :class:`~rbnet.util.LogProb` (normalised and projected gradients) instead
  of a raw ``terminal_log_prob`` parameter.

Not (yet) ported
----------------

- greedy approximations (``greedy_inside``, ``greedy_outside``)
- categorical observations via a Laplace-approximated Dirichlet (``log_prior_counts``) and the
  transposition-invariant prior (``trans_inv_prior``)
- batches of sequences processed in parallel (``n_batch``)
- vectorisation over all spans of a level: the generic :meth:`~rbnet.base.RBN.inside` loop currently processes one
  span at a time, which is several times slower than the paper code for longer sequences
