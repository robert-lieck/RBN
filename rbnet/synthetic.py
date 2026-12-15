"""
Synthetic data and evaluation of tree induction from the paper (`Lieck & Rohrmeier, 2021
<https://arxiv.org/abs/2111.01853>`_, Section 3.1 and Appendix C.1).

- :func:`sample_sequence` samples noisy three-dimensional time series with their ground-truth trees.
- :data:`PRETRAINED_PARAMS` holds the parameters of the :class:`~rbnet.gaussian.GaussianRBN` models trained in the
  paper (one per noise level) and :data:`CPD_PENALTIES` the calibrated penalties for the change point detection
  baseline.
- :func:`hierarchical_clustering` and :func:`cpd_hc_tree` implement the HC/CPD baseline.
- :func:`tree_scores` computes precision, recall, and F1 score of an estimated tree (or of marginal node
  probabilities) w.r.t. the ground-truth tree.
- :func:`load_paper_data` loads the original data sets and results from the ``NeurIPS_2021_with_data`` branch.
"""
import math
import os
import pickle
import urllib.request

import numpy as np

#: Noise levels (standard deviation of the terminal transition) used in the paper.
NOISE_LEVELS = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25)

#: Parameters of the data-generating model (Appendix C.1); ``terminal_std`` is the noise level.
DATA_PARAMS = dict(dim=3, prior_mean=0., prior_std=1., non_terminal_std=0.1, terminal_prob=0.6,
                   left_transpositions=(0, 1), right_transpositions=(0, 0), transposition_weights=(0.5, 0.5),
                   multi_terminal_lambda=5, min_length=50, max_length=55)

#: Parameters of the RBNs trained in the paper (on 10 sequences per noise level); use as
#: ``GaussianRBN(dim=3, **PRETRAINED_PARAMS[noise])``.
PRETRAINED_PARAMS = {
    noise: dict(left_transpositions=(0, 1), right_transpositions=(0, 0), **params) for noise, params in {
        0.01: dict(prior_mean=0.007442277856171131, prior_sqrt_cov=0.8436552882194519,
                   terminal_log_prob=-0.63204116, term_trans_sqrt_cov=-0.001687273383140564,
                   non_term_sqrt_cov=0.103497713804245, multi_terminal_lambda=math.exp(1.6104984283447266),
                   log_mixture_weights=[0.03780382, -0.03780382]),
        0.05: dict(prior_mean=-0.007745358161628246, prior_sqrt_cov=1.0408804416656494,
                   terminal_log_prob=-0.63135666, term_trans_sqrt_cov=0.04814087226986885,
                   non_term_sqrt_cov=-0.1028837338089943, multi_terminal_lambda=math.exp(1.6156957149505615),
                   log_mixture_weights=[0.03307785, -0.03307785]),
        0.1: dict(prior_mean=0.5250821709632874, prior_sqrt_cov=0.8863024115562439,
                  terminal_log_prob=-0.6337793, term_trans_sqrt_cov=0.09903469681739807,
                  non_term_sqrt_cov=0.09550739824771881, multi_terminal_lambda=math.exp(1.6011087894439697),
                  log_mixture_weights=[-0.02768178, 0.02768178]),
        0.15: dict(prior_mean=-0.16925080120563507, prior_sqrt_cov=1.0164692401885986,
                   terminal_log_prob=-0.62174577, term_trans_sqrt_cov=0.1511688530445099,
                   non_term_sqrt_cov=0.10323083400726318, multi_terminal_lambda=math.exp(1.8528882265090942),
                   log_mixture_weights=[-0.0497127, 0.0497127]),
        0.2: dict(prior_mean=-0.14549808204174042, prior_sqrt_cov=0.9265695214271545,
                  terminal_log_prob=-0.6340247, term_trans_sqrt_cov=0.2024099975824356,
                  non_term_sqrt_cov=0.10538198798894882, multi_terminal_lambda=math.exp(1.6627657413482666),
                  log_mixture_weights=[-0.17434898, 0.17434898]),
        0.25: dict(prior_mean=0.06523402780294418, prior_sqrt_cov=1.0010186433792114,
                   terminal_log_prob=-0.6319719, term_trans_sqrt_cov=0.24559417366981506,
                   non_term_sqrt_cov=0.11163070797920227, multi_terminal_lambda=math.exp(1.6337534189224243),
                   log_mixture_weights=[-0.3180804, 0.3180804]),
    }.items()
}

#: Penalties for the Pelt change point detection with L2 cost (calibrated on 100 sequences per noise level).
CPD_PENALTIES = {0.01: 1e-2, 0.05: 3.2e-2, 0.1: 1.8e-1, 0.15: 3.2e-1, 0.2: 3.2e-1, 0.25: 5.6e-1}

PAPER_DATA_URL = "https://raw.githubusercontent.com/robert-lieck/RBN/NeurIPS_2021_with_data/src/"


def _sample_tree(rng, noise, dim, prior_mean, prior_std, non_terminal_std, terminal_prob,
                 left_transpositions, right_transpositions, transposition_weights, multi_terminal_lambda, **kwargs):
    """Sample one sequence top-down; returns observations and a nested list representation of the tree."""
    def generate(value, is_root):
        if not is_root and rng.uniform() < terminal_prob:
            n = 1 + rng.poisson(multi_terminal_lambda)
            return value + noise * rng.standard_normal((n, dim))
        m = rng.choice(len(transposition_weights), p=np.asarray(transposition_weights) / np.sum(transposition_weights))
        left = np.roll(value + non_terminal_std * rng.standard_normal(dim), left_transpositions[m])
        right = np.roll(value + non_terminal_std * rng.standard_normal(dim), right_transpositions[m])
        return [generate(left, False), generate(right, False)]

    return generate(prior_mean + prior_std * rng.standard_normal(dim), True)


def _flatten_tree(tree, start=0):
    """Turn the nested representation into observations and a dict ``(start, end) --> [children]``."""
    if isinstance(tree, np.ndarray):
        end = start + len(tree)
        return tree, {(start, end): []}, end
    left_obs, left_nodes, split = _flatten_tree(tree[0], start)
    right_obs, right_nodes, end = _flatten_tree(tree[1], split)
    nodes = {(start, end): [(start, split), (split, end)], **left_nodes, **right_nodes}
    return np.concatenate([left_obs, right_obs]), nodes, end


def sample_sequence(noise, rng=None, max_tries=10 ** 4, **kwargs):
    """
    Sample a sequence from the data-generating model of the paper (Appendix C.1): a Gaussian RBN with zero prior mean,
    unit prior covariance, non-terminal standard deviation 0.1, the left child transposed (rolled) by zero or one
    step with equal probability, terminal probability 0.6 (the root always splits), and multi-terminal transitions
    generating :math:`1 + \\mathrm{Poisson}(5)` observations with standard deviation ``noise``. Sequences with a length
    outside 50--55 are rejected.

    :param noise: noise level (standard deviation of the terminal transition)
    :param rng: [optional] numpy random generator or seed
    :param kwargs: overwrite parameters in :data:`DATA_PARAMS`
    :return: tuple ``(observations, tree)`` with observations of shape ``(n, dim)`` and the ground-truth tree as a dict
     mapping nodes ``(start, end)`` to a list of children (empty for nodes that generated observations)
    """
    rng = np.random.default_rng(rng)
    params = {**DATA_PARAMS, **kwargs}
    for _ in range(max_tries):
        obs, tree, n = _flatten_tree(_sample_tree(rng=rng, noise=noise, **params))
        if params['min_length'] <= n <= params['max_length']:
            return obs, tree
    raise RuntimeError(f"Could not generate sequence of required length in {max_tries} tries")


def hierarchical_clustering(data, change_points=None):
    """
    Bottom-up hierarchical clustering of adjacent segments: starting from the segments defined by the change points
    (or single observations), successively merge the adjacent pair with the smallest Euclidean distance between their
    means.

    :param data: array of shape ``(n, dim)``
    :param change_points: [optional] change points (not including 0 and n)
    :return: tree as dict mapping nodes ``(start, end)`` to a list of children
    """
    n = data.shape[0]
    bounds = [0] + list(change_points if change_points is not None else range(1, n)) + [n]
    spans = list(zip(bounds[:-1], bounds[1:]))
    means = [data[s:e].mean(axis=0) for s, e in spans]
    tree = {span: [] for span in spans}
    while len(spans) > 1:
        i = int(np.argmin([np.linalg.norm(means[j] - means[j + 1]) for j in range(len(means) - 1)]))
        (ls, le), (rs, re) = spans[i], spans[i + 1]
        parent = (ls, re)
        tree[parent] = [spans[i], spans[i + 1]]
        means[i:i + 2] = [((le - ls) * means[i] + (re - rs) * means[i + 1]) / (re - ls)]
        spans[i:i + 2] = [parent]
    return tree


def cpd_hc_tree(data, noise):
    """
    The HC/CPD baseline: change point detection (Pelt with L2 cost from the ``ruptures`` library, minimum segment
    length 2, penalty from :data:`CPD_PENALTIES`) followed by :func:`hierarchical_clustering`.
    """
    import ruptures as rpt
    change_points = rpt.Pelt(min_size=2, jump=1, custom_cost=rpt.costs.CostL2()).fit(data).predict(
        pen=CPD_PENALTIES[noise])[:-1]
    return hierarchical_clustering(data, change_points), change_points


def tree_scores(actual, estimated, n=None):
    """
    Precision, recall, and F1 score of an estimated tree w.r.t. the ground-truth tree, treating each possible node
    ``(start, end)`` as a binary classification problem.

    :param actual: ground-truth tree (iterable over nodes ``(start, end)``, e.g. a dict as returned by
     :func:`sample_sequence`)
    :param estimated: estimated tree (iterable over nodes) or array of shape ``(n + 1, n + 1)`` with node probabilities
     at ``[start, end]`` (as returned by :meth:`~rbnet.gaussian.GaussianRBN.outside` after exponentiation); in the
     latter case, true and estimated positives are counted in expectation.
    :param n: length of the sequence (only used for node probabilities to restrict to valid nodes)
    :return: tuple ``(precision, recall, f1)``
    """
    actual = set((int(s), int(e)) for s, e in actual)
    if isinstance(estimated, np.ndarray):
        n = estimated.shape[0] - 1 if n is None else n
        valid = np.triu(np.ones((n + 1, n + 1), dtype=bool), k=1)
        true_positives = sum(estimated[s, e] for s, e in actual)
        estimated_positives = estimated[valid].sum()
    else:
        estimated = set((int(s), int(e)) for s, e in estimated)
        true_positives = len(actual & estimated)
        estimated_positives = len(estimated)
    recall = true_positives / len(actual) if actual else 0
    precision = true_positives / estimated_positives if estimated_positives else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return float(precision), float(recall), float(f1)


def load_paper_data(name="data_l50_n500_m5.pkl", cache_dir=None):
    """
    Download (and cache) a file from the ``src`` folder of the ``NeurIPS_2021_with_data`` branch. For instance,
    ``data_l50_n500_m5.pkl`` is a list of 500 test sequences per noise level, each entry of the form
    ``((observations, tree, values, change_points), data_kwargs)``; ``RBN_scores_l50_n500_m5.pkl`` and
    ``CPD_scores_l50_n500_m5.pkl`` contain the per-sequence results reported in the paper (as pandas data frames).

    .. warning::
        The files are Python pickles, and unpickling runs arbitrary code. Only use this with the official repository
        URL in :data:`PAPER_DATA_URL`.
    """
    cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "rbnet") if cache_dir is None else cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, name)
    if not os.path.exists(path):
        # download to a temporary file and rename, so an interrupted download does not leave a corrupt cache entry
        tmp_path = path + f".{os.getpid()}.part"
        try:
            urllib.request.urlretrieve(PAPER_DATA_URL + name, tmp_path)
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    with open(path, "rb") as file:
        return pickle.load(file)
