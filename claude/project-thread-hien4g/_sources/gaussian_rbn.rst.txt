Gaussian RBNs
=============

This page describes the Gaussian RBN from the paper
(`Lieck & Rohrmeier, 2021 <https://arxiv.org/abs/2111.01853>`_) and how it is expressed in terms of the general
building blocks described in :doc:`recursive_bayesian_networks`. The implementation lives in :mod:`rbnet.gaussian`;
see :doc:`/auto_examples/plot_gaussian_RBN` for a usage example and :doc:`/auto_examples/plot_synthetic_data` for
tree induction on synthetic data.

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

Building blocks
---------------

The table shows which class or method implements each part of the model (the components derive from the generic
building blocks in :mod:`rbnet.base`):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Concept
     - Implementation
   * - Non-terminal variable, chart, mixture approximation
     - :class:`~rbnet.gaussian.GaussianNonTermVar` (:meth:`~rbnet.base.NonTermVar.get_chart`,
       :meth:`~rbnet.base.NonTermVar.mixture`)
   * - Binary non-terminal transition (marginalising children, transpositions)
     - :meth:`GaussianBinaryNonTerminalTransition.inside_marginals()
       <rbnet.gaussian.GaussianBinaryNonTerminalTransition.inside_marginals>`
   * - Terminal transition (single or multi-terminal with Poisson count)
     - :meth:`GaussianTerminalTransition.inside_marginals()
       <rbnet.gaussian.GaussianTerminalTransition.inside_marginals>`
   * - Structural distribution (terminate vs. split)
     - :class:`~rbnet.gaussian.GaussianCell` (:meth:`~rbnet.base.Cell.inside_mixture`)
   * - Prior and marginal likelihood
     - :meth:`GaussianPrior.log_marginal_likelihood() <rbnet.gaussian.GaussianPrior.log_marginal_likelihood>`
   * - Covariance parameterisation :math:`SS^\top + \mbox{diag}(r)^2`
     - :class:`~rbnet.gaussian.Covariance`
   * - Parsing schedule (bottom-up CYK)
     - :class:`~rbnet.sequential.SequentialRBN`
   * - Complete model
     - :class:`~rbnet.gaussian.GaussianRBN`
   * - Tree estimate
     - :meth:`GaussianRBN.max_tree() <rbnet.gaussian.GaussianRBN.max_tree>` (selects the best components top-down
       after the inside pass)
   * - Outside probabilities and marginal node probabilities
     - :meth:`GaussianRBN.outside(method="explicit") <rbnet.gaussian.GaussianRBN.outside>` (``node_log_probs``,
       ``outside_chart``); the default ``method="gradient"`` instead computes marginals as derivatives of the
       approximate log-likelihood (:meth:`RBN.marginals() <rbnet.base.RBN.marginals>`)

:class:`~rbnet.gaussian.GaussianCell` approximates the mixture over all splitting points, mixture components and
transitions of a cell by a single moment-matched Gaussian.

The :ref:`Gaussian RBN example <sphx_glr_auto_examples_plot_gaussian_RBN.py>` also works through the hand-computed
example from Appendix B of the paper (inside values for every span and the marginal likelihood
:math:`p(Y) \approx 4.63 \cdot 10^{-5}`).

Notes
-----

- **Log-space:** as for all models, :meth:`GaussianRBN.inside() <rbnet.base.RBN.inside>` returns the marginal *log*-likelihood.
- **General linear maps:** besides transpositions (``left_transpositions``/``right_transpositions``), arbitrary
  invertible matrices can be passed as ``left_maps``/``right_maps``.
- **Multiple variables:** the building blocks support several non-terminal variables (``left_idx``/``right_idx``,
  ``term_idx``, prior weights) in the same way as the discrete case, although :class:`~rbnet.gaussian.GaussianRBN`
  itself builds the single-variable model.
- **Structural probabilities** are parameterised via :class:`~rbnet.util.LogProb`.

Limitations
-----------

- Observations are real-valued; categorical observations are not supported.
- Sequences are processed one at a time, and :meth:`~rbnet.base.RBN.inside` processes one span at a time, so
  long sequences are comparatively slow.
