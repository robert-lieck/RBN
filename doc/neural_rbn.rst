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
selected particles. Dropping the score-function terms of these discrete choices makes the gradient a *biased* estimate
of the gradient of the bound (as usual for differentiable particle methods). Mixture encoders are not reparameterised,
so they get no gradient from this objective and have to be trained with the sleep loss.

Every particle records its split point and the indices of its two child particles. Tracing this ancestry back from a
root particle (drawn proportional to weight × prior) gives an approximate posterior tree sample
(:meth:`~rbnet.neural.ParticleRBN.sample_tree`).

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

Diagnostics
-----------

The following short experiments test specific hypotheses about the problems found above.

Stuck runs are a bad optimum, not a weak estimator
..................................................

Evaluating the stuck model (seed 2) with more particles does not change its likelihood (-2.99, -2.93, -2.94
nats/obs at :math:`K` = 32, 256, 2048). The good model (seed 4) gains 0.2 nats/obs
(-2.16, -1.99, -1.96). During training with :math:`K=32`, the bound is therefore about 0.2 nats/obs looser for the
good (sharp) model than for the stuck (blurry) one. That is a systematic pull of the IWAE objective towards
high-noise solutions.

Proposals must be able to represent multi-modality (delayed disambiguation)
...........................................................................

``examples/neural_rbn_disambiguation.py``: a linear-Gaussian RBN where each observation is generated from the
sign-flipped latent (first dimension negated) with probability :math:`\rho`
(:class:`~rbnet.neural.SignFlipGaussian`). Locally, the latent behind an observation is bimodal, with the flipped
mode being the *minority* mode for small :math:`\rho`. Only the context (siblings, ancestors) can decide which mode
is correct. The exact likelihood sums over trees and all :math:`2^n` flip patterns. The setup uses :math:`n=6` and
20 sequences per :math:`\rho`, half of which contain flipped observations, with 10 repetitions each. The table shows
the bias of :math:`\log\hat p` on sequences *with* flips (sequences without flips are fine in all settings).
These numbers were produced before a fix to the script (training a learned proposal used to reset the global random
seed mid-run); re-running it now gives different data and noise for later settings, so expect small differences.

=========================  =============  =============  =============  =============
proposal                   rho = 0.5      rho = 0.2      rho = 0.05     K
=========================  =============  =============  =============  =============
unimodal (ignores flips)   -34.3          -13.8          -12.1          64
unimodal (ignores flips)   -33.6          -13.2          -11.7          256
exact local (bimodal)      -0.05          -0.16          -0.29          64
exact local (bimodal)      +0.00          -0.01          +0.00          256
defensive 50/50 mixture    -0.11          -0.12          -0.35          64
learned 2-comp. mixture    n/a            -1.90          -0.51          64
learned 2-comp. mixture    n/a            -0.60          -0.21          256
=========================  =============  =============  =============  =============

- A unimodal proposal never proposes the flipped mode, so the affected sequences lose 12 to 34 nats (worst cases up
  to 200). Neither tempering (:math:`\alpha=0.5`), nor quotas per split point (8), nor more particles change this
  (all within 1 nat of the first row, see the script output).
- With a proposal of the right *shape*, the particle algorithm keeps even a 5 % minority mode alive at
  :math:`K=64`: resampling does **not** lose locally unlikely modes here. The tempering and quota knobs again make
  little difference (quotas of 8 per split were slightly worse at :math:`\rho=0.05`, -0.63, because they take budget
  away from the important splits).
- A mixture density network encoder (:class:`~rbnet.neural.ConditionalMixtureDiagGaussian`, 2 components) trained
  with the sleep-phase loss learns the right bimodal shape (weights 0.81/0.19 for :math:`\rho=0.2`) and recovers
  most of the gap. Its remaining error comes from imperfect fit (5000 steps).

So the coverage problem is primarily a **proposal** problem: encoders must be able to express multiple modes.
Making them do that (mixture encoders) matters much more than the resampling scheme.

Training encoders: sleep phase beats IWAE
.........................................

``examples/neural_rbn_proposals.py``: for a fixed linear-Gaussian RBN, MLP encoders are trained from scratch. The
table shows the gap :math:`\mathbb{E}[\log\hat p] - \log p` on 15 test sequences of length 8 (:math:`K=32`; analytic
proposals: +0.01).

=================================================  =========  ==========  ==========  ===========
objective                                          500 steps  1500 steps  3000 steps  time / step
=================================================  =========  ==========  ==========  ===========
IWAE (end-to-end)                                  -3.75      -1.06       -0.26       33 ms
sleep phase                                        -2.10      -0.09       -0.07       10 ms
sleep + IWAE                                       -3.10      -0.35       -0.14       40 ms
=================================================  =========  ==========  ==========  ===========

The sleep-phase loss is plain maximum likelihood of the true parent under the encoder, on samples from the
generative model. It converges about 10 times faster in wall-clock time and gets closer to the analytic proposals.

Stuck runs on the toy data: what does not help
..............................................

Short runs (10 epochs; stuck runs are visible after 2 to 3 epochs as a train log-likelihood around -3.0 instead of
-2.5). A run counts as stuck if its test log-likelihood is about -3.0 nats/obs (tree F1 about 0.4) instead of about
-2.0 (tree F1 about 0.98).

==================================================  ==============  ========================================
training variant                                    stuck / runs    stuck seeds
==================================================  ==============  ========================================
baseline (K=32)                                     3 / 13          2, 9, and the seed-0 run above
length curriculum (first 5 epochs on n=2..4)        4 / 4           1, 2, 3, 4
decoder noise fixed at 0.1 for 5 epochs             1 / 1           2
encoders trained on sleep loss only                 2 / 3           1, 2
encoders trained on sleep + IWAE                    1 / 1           2
K=128 throughout                                    1 / 2           5 (seed 2 not stuck)
K=128 for the first 3 epochs                        3 / 6           1, 4, 5 (seeds 2 and 9 not stuck)
==================================================  ==============  ========================================

- Getting stuck is **not a property of the seed** (see the next section for the explanation): larger K "fixes" the two seeds that get stuck at baseline but
  makes three others stuck. The rate is roughly 20 to 50 % for everything except the curriculum, which makes it
  worse (likely because on short sequences the structure explains little, so the high-noise solution is relatively
  more attractive).
- The bound-gap argument above (the IWAE bound is looser for sharp models) is consistent with the stuck solution
  existing, but larger K alone does not avoid it.
- What works in practice: detect it early and restart. After 3 epochs (about 1.5 minutes here), stuck runs have
  a train log-likelihood below -3.0, healthy ones above -2.6. Running 2 or 3 short starts and continuing the best is
  cheap.

The stuck solution is a reflection trap
.......................................

Fitting a linear map to the learned split decoders shows that stuck models use *reflections*: their left and right
maps have negative determinant (about -0.6). All healthy models use *rotations*, like the true maps: determinants
about +1. The latent space is only identified up to an invertible transformation, which preserves the sign of the
determinant. In 2D, a reflection cannot be continuously deformed into a rotation without passing through a singular
map, which is very costly. So the orientation picked in the first epochs is locked in, which explains why getting
stuck is random and why K, warm-ups or curricula do not help. A reflection-based model reproduces the low-order
statistics of the data (marginal std, lag-1 correlation) but not the true splits, and it compensates with noise.

**Fix: one extra latent dimension.** In 3D, the reflection of a 2D subspace can be rotated into its mirror image
through the third dimension, so the trap disappears. Toy data, 10 epochs, latent dimension 3 (observations stay 2D):

=================================================  ===========  ==================  ==================
neural RBN variant                                 stuck/runs   test LL / obs       tree F1
=================================================  ===========  ==================  ==================
2D latent, IWAE (baseline)                         3 / 13       -1.9 to -2.1 (ok)   0.97 to 1.0 (ok)
3D latent, IWAE                                    0 / 9        -2.17 to -2.36      0.96 to 0.99
3D latent, IWAE, 30 epochs (seeds 2, 4)            0 / 2        -2.01, -2.06        0.98, 0.97
3D latent, 2-comp. mixture encoders, sleep loss    0 / 4        -1.99 to -2.09      0.99 to 1.0
=================================================  ===========  ==================  ==================

The seeds that get stuck in 2D (2 and 9) are healthy in 3D. The last row combines the two findings: decoders are
trained on the IWAE objective, and encoders are mixture density networks trained only on the sleep-phase loss
(``--latent-dim 3 --encoder-components 2 --encoder-objective sleep``). After 10 epochs it matches the 30-epoch 3D
IWAE runs and comes close to the 2D runs that did not get stuck. This is the recommended default configuration for
now.

Batched inside pass
-------------------

:func:`~rbnet.neural.batched_inside` computes the same estimator as :meth:`ParticleRBN.inside()
<rbnet.neural.ParticleRBN.inside>`, vectorised over a batch of sequences of equal length and over all cells and split
points of a span length. It makes one encoder and one decoder call per span length and uses a vectorised version of
the stratified, tempered systematic resampling (:func:`~rbnet.neural.batched_resample`). Against the exact
linear-Gaussian likelihood, its bias and spread match the reference implementation for :math:`n = 1` to 8.
:func:`~rbnet.neural.batched_sample_trees` traces back trees.

Forward plus backward pass on CPU (4 threads, :math:`K=32`, MLPs with 2×64 hidden units), per sequence:

==========  ===========  ==========  =================
length n    batch size   latent 3D   latent 16D
==========  ===========  ==========  =================
8           128          2.9 ms      3.7 ms
16          32           22 ms       29 ms
25          16           75 ms       118 ms
40          4            305 ms      521 ms
==========  ===========  ==========  =================

The unbatched implementation needs about 30 ms per sequence at :math:`n=8`. On the toy data, batched training
(``--batch-size 16 --lr 3e-3``, sequences grouped by length) takes 3 s per epoch instead of 25 to 30 s. With the
recommended configuration (3D latent, mixture encoders trained on the sleep loss), 100 epochs (about 5 minutes on one
CPU thread) give test log-likelihoods of -1.95 to -1.98 nats/obs and tree F1 of 0.98 to 1.0 for all 4 seeds. That is
better than the 10-epoch unbatched runs (-1.99 to -2.09) at the same wall-clock time. Batch size 32 and lr 1e-2
were worse after 20 epochs.

**Longer sequences.** The same grammar with sequences of length 8 to 16 (1000 training sequences, batch 16, 50
epochs, about 10 s per epoch with 2 threads):

=====================================  ==============  ========
model                                  test LL / obs   tree F1
=====================================  ==============  ========
ground truth (trained encoders)        -1.58           0.999
neural RBN, seed 1                     -1.83           0.96
neural RBN, seed 2                     -1.91           0.96
=====================================  ==============  ========

The gap to the ground truth is larger than for length 4 to 8 (about 0.3 instead of 0.2 nats/obs). Part of it is the
estimator: evaluating on 40 test sequences with K = 64, 256 and 1024 gives -1.97, -1.84 and -1.82 (seed 1), and
-2.01, -1.96 and -1.91 (seed 2). So the bound is still tightening at K = 1024, and longer sequences need more
particles, or better proposals, for the same accuracy.

**More particles close part of the gap (GPU).** Same setup (length 8 to 16, 50 epochs, batch 16), trained on one
RTX 2080 Ti (about 6 s per epoch, 6 minutes per run), evaluated with :math:`K=1024`:

====================================================  ==============  ========
model                                                 test LL / obs   tree F1
====================================================  ==============  ========
ground truth (trained encoders)                       -1.56           0.997
neural RBN, K=32 for training, seed 1                 -1.85           0.97
neural RBN, K=32, 4-component encoders, seed 1        -1.86           0.97
neural RBN, K=128 for training, seed 1                -1.74           0.995
neural RBN, K=128 for training, seed 2                -1.77           0.99
====================================================  ==============  ========

Training with 128 instead of 32 particles gains about 0.1 nats/obs and recovers the trees almost perfectly. More
encoder components do not help here. The remaining gap is about 0.2 nats/obs. GPU timings (RTX 2080 Ti vs 4 CPU
cores): 9 to 26 times faster at :math:`n=16`; with :math:`K=128`, sequences of length 25 or more do not fit into
11 GB at batch sizes 16 to 32, because the activations stored for the backward pass grow like
:math:`n^3 K B`.

Next steps
----------

- **Confirm the default configuration** (3D latent, mixture encoders trained on the sleep loss) on the harder
  datasets below, and with latent dimension = observation dimension + 1 in general.
- **Outside-informed second pass.** Lower priority now, because resampling kept minority modes in the
  disambiguation test once proposals had the right shape. It becomes relevant when the context dependence is
  stronger than a 2-mode ambiguity.
- **Heteroscedastic decoders.** Particles represent :math:`\beta(x)\,dx` with Lebesgue base measure, which is fine
  for Gaussian decoders with fixed variance (:math:`\int p(y\mid x)\,dx = 1`). If the decoder variance depends on
  :math:`x`, this integral can diverge, giving heavy-tailed weights; using a reference density as base measure would
  avoid that.
- **Further datasets**: a PCFG with noisy embedded terminals (exact reference from the discrete RBN), and the paper's
  synthetic data (the Gaussian RBN is the truth there, so the neural RBN should match it, not beat it).
- **Memory for long sequences.** Gradient checkpointing per CYK level (recompute instead of storing activations),
  or smaller batches.
- **Gaussian RBN observation.** Learning the terminal probability of :class:`~rbnet.gaussian.GaussianRBN` together
  with the covariances (Adam, lr 1e-2) made training diverge on this toy data, so the baseline keeps it fixed at 0.5.
