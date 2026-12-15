Neural RBNs (proof of concept)
==============================

This page describes the particle-based inside algorithm in :mod:`rbnet.neural`. It allows RBNs with arbitrary
transition densities, e.g. small MLPs, instead of the linear-Gaussian transitions of :doc:`gaussian_rbn`. Inside
probabilities cannot be computed in closed form for such transitions, so they are approximated by weighted samples
(particles). The structure (the sum over trees) is still marginalised exactly with the CYK-style inside recursion.
Only the continuous variables are sampled.

This is a first prototype to check that the basic principle works. Status: the estimator is unbiased and matches exact
results; a neural RBN learns a non-linear toy grammar that the Gaussian RBN cannot represent (see results below).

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
They are computed bottom-up by backward importance sampling, as in the *Autoencoding RBNs* notes:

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
   measures is exactly the sum in the inside recursion; this is the stratified multiple importance sampling from the
   notes.
4. **Reduction to K particles** (:func:`~rbnet.neural.resample`), see below.
5. **Root**: :math:`\hat p(Y) = \sum_m w^{(m)}_{0:n}\,p_P(x^{(m)}_{0:n})`.

:math:`\hat p(Y)` is an unbiased estimate of the marginal likelihood. So :math:`\mathbb{E}[\log \hat p(Y)] \le \log
p(Y)` is an IWAE-style lower bound, and the model is trained end-to-end by maximising :math:`\log\hat p(Y)`. Proposals
are reparameterised. Resampling indices are treated as constants, but gradients still flow through the weights of the
selected particles.

Every particle records its split point and the indices of its two child particles. Tracing this ancestry back from a
root particle (drawn proportional to weight × prior) gives an approximate posterior tree sample
(:meth:`~rbnet.neural.ParticleRBN.sample_tree`).

Keeping coverage
................

Exact dynamic programming never loses a partial solution that looks bad locally but later turns out to be the only
good one. With sampling, two things could be lost:

- **Structure: never lost.** Every span still gets its own cell with :math:`K` particles, however small its inside
  probability is. The reduction step also stratifies over split points: each split point keeps at least
  ``min_per_group`` particles, and the remaining budget is shared in proportion to (tempered) mass.
- **Regions of the continuous space: can be lost.** Within a split point, particles are selected with probability
  :math:`\pi_m \propto w_m^\alpha` and reweighted by :math:`w_m/(K_g\pi_m)`. :math:`\alpha=1` is standard
  importance resampling, :math:`\alpha<1` keeps more low-weight particles alive, and :math:`\alpha=0` is uniform
  subsampling. Systematic resampling is used within groups.

All of these choices are unbiased, because they only change *which* particles are kept, and the weights correct for
that. They differ in variance.

Validation against exact results
--------------------------------

:meth:`ParticleRBN.linear_gaussian() <rbnet.neural.ParticleRBN.linear_gaussian>` builds a linear-Gaussian RBN with
identity maps (the same model as :class:`~rbnet.gaussian.GaussianRBN`). Its exact marginal likelihood can be computed
by enumerating all trees (:func:`~rbnet.neural.exact_linear_gaussian_log_likelihood`). For :math:`n \le 2` this
agrees with the Gaussian RBN to numerical precision; for longer sequences the Gaussian RBN is approximate because it
uses moment matching.

The table below uses 5 sequences of length 8 sampled from the model (:math:`D=2`, :math:`\sigma_T=0.3,
\sigma_L=0.5, \sigma_R=0.4`). The proposals are the analytic local posteriors and each estimate is repeated 20 times.
"Bias" is :math:`\mathbb{E}[\log\hat p] - \log p`, which is negative by Jensen's inequality and goes to zero as
:math:`K` grows.

==========  ======  =============  =========  ==========  =================
:math:`K`   alpha   min per split  pairs      bias (log)  sd of log p-hat
==========  ======  =============  =========  ==========  =================
16          1       1              1×K        -0.40       0.83
64          1       1              1×K        -0.14       0.37
64          0.5     1              1×K        -0.14       0.41
64          1       4              1×K        -0.07       0.35
64          0       1              1×K        -1.08       1.26
64          1       1              4×K        -0.05       0.34
256         1       1              1×K        -0.05       0.18
==========  ======  =============  =========  ==========  =================

The next table deliberately degrades the proposals (:math:`K=64`, 6 sequences of length 8). In this unimodal
setting, *proposal quality dominates*: tempering and split quotas hardly matter. Overconfident proposals (too narrow)
are the worst case, which is the usual importance sampling lesson that proposals should be broader than the target.

==========================  ===========================  =================
proposal                    bias (log), α=1 / α=0.5      sd, α=1 / α=0.5
==========================  ===========================  =================
analytic                    -0.02 / -0.01                0.30 / 0.34
overconfident (std × 0.5)   -2.94 / -3.15                1.46 / 1.55
overdispersed (std × 2)     -0.54 / -0.52                0.98 / 1.27
biased mean (+0.3)          -1.48 / -1.66                1.56 / 1.52
==========================  ===========================  =================

Toy experiment: non-linear grammar
----------------------------------

``examples/neural_rbn_toy.py`` generates sequences of length 4 to 8 from a *non-linear* RBN with 2D latent variables.
Its split function is :math:`x_L = 1.5\tanh(R_{70^\circ}x + 0.3)` and :math:`x_R = 1.5\tanh(R_{-110^\circ}x - 0.3)`
with noise 0.15, observations are :math:`y = x + 0.1\,\epsilon`, and :math:`p_S(\mathrm{term}) = 0.5`. It uses 1000
training and 100 test sequences. Tree F1 is computed over internal spans (excluding the root) against the true tree.
For the particle models this uses one sampled tree; for the Gaussian RBN it uses ``max_tree``.

Test log-likelihoods are per observation. Particle models are evaluated with :math:`K=256`, as the log-mean-exp
over 4 repetitions. The neural RBN uses 2 hidden layers of 64 tanh units in every encoder and decoder, a learned
constant noise level, :math:`K=32` during training, Adam (lr 1e-3), and 30 epochs (40 for seed 0).

==============================================  ================  =======================
model                                           test LL / obs     tree F1 (internal spans)
==============================================  ================  =======================
ground truth (true decoders, trained encoders)  -1.74             0.997
Gaussian RBN (paper model, learned)             -3.56             0.19
neural RBN, seed 1                              -1.97             1.00
neural RBN, seed 3                              -1.98             1.00
neural RBN, seed 4                              -1.89             0.99
neural RBN, seed 2 (stuck)                      -2.96             0.49
neural RBN, seed 0 (stuck)                      -2.91             0.40
==============================================  ================  =======================

Three of five initialisations learn the grammar: they get within about 0.2 nats/observation of the ground truth and
recover the true trees almost perfectly, while the Gaussian RBN cannot represent the non-linear splits. Two
initialisations get stuck in a "blurry" local optimum where all noise levels are 2 to 3 times larger (terminal
std 0.23 instead of 0.11, split std 0.5 to 0.8 instead of 0.24) and the noise explains much of the data.

Training costs about 25 s per epoch for 1000 sequences of length 4 to 8 on one CPU thread. The run takes
about 15 minutes per seed.

Next steps
----------

- **Coverage under multi-modality.** The validation above is unimodal. A targeted test case would be one where a
  locally unlikely mode is needed higher up. Candidate fixes: k-means reduction (as in the notes; biased but keeps
  distant modes), a second, outside-informed pass (twisted proposals using outside estimates), or annealing
  :math:`\alpha` over training.
- **Local optima.** Two of five initialisations converge to a high-noise solution. Starting the decoders with a
  small noise level (``--decoder-init-std 0.1`` instead of 0.5) does *not* fix it: seeds 1, 3 and 4 then reach
  -1.88, -1.86 and -1.83 (tree F1 ≈ 1.0, slightly better than above), but seed 2 still gets stuck (-2.93, F1 0.40).
  So the problem is the initialisation of the networks rather than of the noise. Next candidates are keeping the
  noise *fixed* and small during a warm-up phase, more particles early in training, or restarts.
- **Encoder training signal.** The IWAE gradient for the encoder gets weaker as :math:`K` grows (Rainforth et al.,
  2018). Options are doubly-reparameterised gradients (DReG), or training the encoder on a separate local/wake-phase
  objective with stop-gradients as described in the notes.
- **Heteroscedastic decoders.** Particles represent :math:`\beta(x)\,dx` with Lebesgue base measure, which is fine for
  Gaussian decoders with fixed variance (:math:`\int p(y\mid x)\,dx = 1`). If the decoder variance depends on
  :math:`x`, this integral can diverge, giving heavy-tailed weights; using a reference density as base measure would
  avoid that.
- **Speed.** The implementation is sequence-at-a-time with one batched network call per cell and transition. Batching
  across sequences and chart levels is the obvious next step.
- **Gaussian RBN observation.** Learning the terminal probability of :class:`~rbnet.gaussian.GaussianRBN` together
  with the covariances (Adam, lr 1e-2) made training diverge on this toy data, so the baseline keeps it fixed at 0.5.
  This is worth checking separately.
