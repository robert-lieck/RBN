Neural RBNs
===========

This page describes the particle-based inside algorithm in :mod:`rbnet.neural`. It allows RBNs with arbitrary
transition densities, e.g. small MLPs, instead of the linear-Gaussian transitions of :doc:`gaussian_rbn`. Inside
probabilities cannot be computed in closed form for such transitions, so they are approximated by weighted samples
(particles). The structure (the sum over trees) is still marginalised exactly with the CYK-style inside recursion.
Only the continuous variables are sampled.

Model
-----

There is a single continuous non-terminal variable type :math:`x \in \mathbb{R}^D`. Every node either terminates
(probability :math:`p_S(\mathrm{term})`) and generates an observation :math:`y \sim p_T(y \mid x)`, or splits into
two children :math:`(x_L, x_R) \sim p_N(x_L, x_R \mid x)`. The root has prior :math:`p_P(x)`. In a neural RBN, the
*decoders* :math:`p_T` and :math:`p_N` are diagonal Gaussians whose means (and optionally standard deviations) are
MLPs (:class:`~rbnet.neural.ConditionalDiagGaussian`). Each decoder is paired with an *encoder*, an amortised
proposal in the reverse direction: :math:`q_T(x \mid y)` and :math:`q_N(x \mid x_L, x_R)`.

Particle inside algorithm
-------------------------

Each chart cell :math:`(i, k)` holds :math:`K` weighted particles that represent the inside probability as a
(non-normalised) measure, :math:`\beta(x_{i:k})\,dx_{i:k} \approx \sum_m w^{(m)}_{i:k}\,\delta(x_{i:k} - x^{(m)}_{i:k})`.
They are computed bottom-up by backward importance sampling:

1. **Terminal cells**: draw :math:`x^{(m)} \sim q_T(x \mid y_{i+1})` with
   :math:`w^{(m)} = p_S(\mathrm{term})\,p_T(y_{i+1} \mid x^{(m)}) / (K\,q_T(x^{(m)} \mid y_{i+1}))`.
2. **Non-terminal cells**, for every split point :math:`j`: pair up child particles, propose a parent for each pair and
   weight it:

   .. math::
      w = p_S(\mathrm{non\text{-}term})\,
          \frac{p_N(x^{(a)}_{i:j}, x^{(b)}_{j:k} \mid x)}{q_N(x \mid x^{(a)}_{i:j}, x^{(b)}_{j:k})}\,
          w^{(a)}_{i:j}\,w^{(b)}_{j:k}\,\frac{K_{i:j}K_{j:k}}{P}.

   Instead of all :math:`K^2` pairs, :math:`P` pairs are taken from random matchings (``pairs_factor`` matchings of
   :math:`K` pairs each). Every pair is equally likely to be picked, so the factor :math:`K_{i:j}K_{j:k}/P` keeps the
   estimate unbiased. ``all_pairs=True`` uses all combinations.
3. **Sum over split points**: the particle sets of all split points (and both transitions) are pooled. Adding
   measures is exactly the sum in the inside recursion; this is stratified multiple importance sampling.
4. **Reduction to K particles** (:func:`~rbnet.neural.resample`), see below.
5. **Root**: :math:`\hat p(Y) = \sum_m w^{(m)}_{0:n}\,p_P(x^{(m)}_{0:n})`.

:math:`\hat p(Y)` is an unbiased estimate of the marginal likelihood. So :math:`\mathbb{E}[\log \hat p(Y)] \le \log
p(Y)` is an IWAE-style lower bound, and the model is trained end-to-end by maximising :math:`\log\hat p(Y)`. Proposals
are reparameterised. Resampling indices are treated as constants, but gradients still flow through the weights of the
selected particles. Dropping the score-function terms of these discrete choices makes the gradient a *biased* estimate
of the gradient of the bound (as usual for differentiable particle methods). Mixture encoders are not reparameterised,
so they get no gradient from this objective and have to be trained with the sleep loss
(:meth:`~rbnet.neural.ParticleRBN.sleep_loss`).

Every particle records its split point and the indices of its two child particles. Tracing this ancestry back from a
root particle (drawn proportional to weight × prior) gives an approximate posterior tree sample
(:meth:`~rbnet.neural.ParticleRBN.sample_tree`). For a given tree, :func:`~rbnet.neural.tree_log_likelihood`
estimates the joint probability :math:`p(Y, T)` with the same scheme restricted to the spans of that tree, e.g. to
compare how much the model prefers one tree over another.
Node marginals are available through :meth:`~rbnet.base.RBN.marginals` (as gradients of the estimated
log-likelihood, so they are estimates as well).

Encoders can be multi-modal (:class:`~rbnet.neural.ConditionalMixtureDiagGaussian`). With ``residual=True``, their
means are relative to the average of their inputs (e.g. of the two children), so proposals extrapolate beyond the
range seen in training. Encoders are trained with the sleep loss (samples from the model) and optionally with
:func:`~rbnet.neural.batched_wake_loss`, which uses the weighted particles of real data.

Keeping coverage
................

Exact dynamic programming never loses a partial solution that looks bad locally but later turns out to be the only
good one. With sampling, two things could be lost:

- **Structure: never lost.** Every span still gets its own cell with :math:`K` particles, however small its inside
  probability is. The reduction step also stratifies over split points: each split point keeps at least
  ``min_per_group`` particles, and the remaining budget is shared in proportion to (tempered) mass. This needs
  :math:`K` to be at least the number of split points (times ``min_per_group``); for longer spans with small
  :math:`K`, stratification is weakened or switched off and split points can be lost.
- **Regions of the continuous space: can be lost.** Within a split point, particles are selected with probability
  :math:`\pi_m \propto w_m^\alpha` and reweighted by :math:`w_m/(K_g\pi_m)`. :math:`\alpha=1` is standard
  importance resampling, :math:`\alpha<1` keeps more low-weight particles alive, and :math:`\alpha=0` is uniform
  subsampling. Systematic resampling is used within groups.

All of these choices are unbiased, because they only change *which* particles are kept, and the weights correct for
that. They differ in variance.

Batched inside pass
-------------------

:func:`~rbnet.neural.batched_inside` computes the same estimator as :meth:`ParticleRBN.inside()
<rbnet.base.RBN.inside>`, vectorised over a batch of sequences of equal length and over all cells and split
points of a span length. It makes one encoder and one decoder call per span length and uses a vectorised version of
the stratified, tempered systematic resampling (:func:`~rbnet.neural.batched_resample`).
:func:`~rbnet.neural.batched_sample_trees` traces back trees.
