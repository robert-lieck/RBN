import math
import warnings
import sys
from functools import wraps

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataset import random_split
import pytorch_lightning as pl
import matplotlib.pyplot as plt

from triangularmap import TMap

_no_value = object()

# always use strict zip if available
_buildin_zip = zip
if np.all([int(i) for i in sys.version.split(".")[:2]] >= [3, 10]):
    @wraps(zip)
    def zip(*args, **kwargs):
        kwargs = dict(strict=True) | kwargs
        yield from _buildin_zip(*args, **kwargs)
else:
    @wraps(zip)
    def zip(*args, **kwargs):
        yield from _buildin_zip(*args, **kwargs)


class TupleTMap(TMap):
    """
    A tuple of :class:`~TMap` objects. All getters/setters of attributes and items return/take tuples of values.
    Internally, a :class:`~TupleTMap` object actually maintains a tuple of :class:`~TMap` objects and delegates all
    calls to these objects.
    """

    def __init__(self, arrs, *args, **kwargs):
        # do NOT call super().__init__
        l = np.array([len(a) for a in arrs])
        if not np.all(l == l[0]):
            raise ValueError(f"Input arrays have different lengths: {l}")
        self._tmaps = tuple(TMap(a, *args, **kwargs) for a in arrs)

    def __getattribute__(self, item):
        if item in ['_tmaps']:
            return super().__getattribute__(item)
        ret = tuple(getattr(t, item) for t in self._tmaps)
        if callable(ret[0]):
            return lambda *args, **kwargs: tuple(r(*args, **kwargs) for r in ret)
        else:
            return ret

    def __setattr__(self, key, value):
        if key == '_tmaps':
            super().__setattr__(key, value)
        for t, v in zip(self._tmaps, value):
            setattr(t, key, v)

    def __getitem__(self, item):
        return tuple(t.__getitem__(item) for t in self._tmaps)

    def __setitem__(self, key, value):
        for t, v in zip(self._tmaps, value):
            t.__setitem__(key, v)


class ConstrainedModuleMixin:
    """
    A mixin class for modules with constraints to work cooperatively. Calling :meth:`~enforce_constraints` will
    recursively try to call this method on child modules.

    Typical usage would be to call :meth:`~enforce_constraints` on the top-level parent module before the forward pass
    and/or after an optimisation step.

    See :class:`~Probability` for an example.
    """

    def enforce_constraints(self, recurse=True):
        """
        Enforce constraints for module parameters and child modules.

        If modules have constrained parameters, they should override this method to enforce these constraints. If
        they also have child modules and ``recurse=True``, they should additionally call
        ``super().enforce_constraints()`` to recursively propagate the call.
        """
        if recurse:
            for module in self.children():
                try:
                    module.enforce_constraints()
                except AttributeError:
                    pass

    def remap(self, param, _top_level=True, prefix=None):
        for module in self.children():
            try:
                # try to use child for remapping
                rm = module.remap(param, _top_level=False)
            except (AttributeError, KeyError):
                # either has no remap function or could not find param
                pass
            else:
                if prefix is not None:
                    return f"{prefix}{rm}"
                else:
                    return rm
        if _top_level:
            # top-level call should return non-remapped param as fallback
            if prefix is not None:
                return str(param)
            else:
                return param
        else:
            # nested calls should signal they could not find param
            raise KeyError


class ConstrainedModuleList(torch.nn.ModuleList, ConstrainedModuleMixin):
    """A plain ModuleList with :class:`~ConstrainedModuleMixin` to be cooperative and not break recursive calls."""
    pass


class Probability(torch.nn.Module, ConstrainedModuleMixin):
    r"""
    A learnable (conditional) probability distribution, available both as probabilities :attr:`p` and as
    log-probabilities :attr:`log_p`, whichever is more convenient for the computation at hand.

    Internally, the distribution is stored as a parameter and normalised *inside* the computational graph, so
    gradients are always correct and the normalisation cannot drift, no matter how many optimisation steps are taken.
    Two parameterisations are available:

    - ``log_space=True`` (default, see :class:`LogProb`): free (unconstrained) logits :math:`\theta` with
      :math:`\log p = \theta - \log\sum\exp\theta` (a log-softmax). Ordinary optimisers work without calling
      :meth:`enforce_constraints`. All probabilities stay positive unless they are initialised to exactly zero
      (logit :math:`-\infty`), in which case they stay zero (note that weight decay turns :math:`-\infty` logits into
      NaN, so do not apply weight decay to them).
    - ``log_space=False`` (see :class:`Prob`): weights :math:`w` with :math:`p = w / \sum w`. Normalisation is
      in-graph, but *non-negativity is not*: :meth:`enforce_constraints` has to be called after each optimisation
      step to clip negative weights to zero (projected gradient descent). This way, probabilities can also *become*
      exactly zero (their log-probabilities then have zero gradient).

    In both cases, normalisation is applied along the dimensions ``dim`` (all dimensions by default), i.e., the
    probabilities sum to one along ``dim`` for every index of the remaining dimensions.

    :ivar dim: dimensions along which normalisation is applied
    :ivar log_space: whether the logits (``True``) or the weights (``False``) are the parameter
    """

    #: names of the parameter in state dicts saved before the in-graph normalisation was introduced
    _legacy_names = {True: "log_p", False: "p"}

    def __init__(self, p=None, log_p=None, dim=None, log_space=True, raise_zero_norms=True, *args, **kwargs):
        """
        :param p: initial probabilities (or unnormalised weights)
        :param log_p: initial log-probabilities (or unnormalised log-weights); provide exactly one of ``p`` and
         ``log_p``
        :param dim: dimension(s) along which normalisation is to be applied or ``None`` for all dimensions
        :param log_space: parameterise via logits (``True``) or non-negative weights (``False``)
        :param raise_zero_norms: raise an error if some distributions have zero total weight (otherwise, their
         probabilities are all zero)
        """
        super().__init__(*args, **kwargs)
        if (p is None) == (log_p is None):
            raise ValueError("Have to provide exactly one of 'p' and 'log_p'")
        value = torch.as_tensor(p if p is not None else log_p).clone().detach()
        if not torch.is_floating_point(value):
            value = value.to(torch.get_default_dtype())
        if p is not None and torch.any(value < 0):
            raise ValueError("Probabilities 'p' must be non-negative")
        if dim is None:
            dim = tuple(range(value.dim()))
        elif isinstance(dim, int):
            dim = (dim,)
        self.dim = tuple(dim)
        self.log_space = log_space
        self.raise_zero_norms = raise_zero_norms
        if log_space:
            value = torch.log(value) if p is not None else value
            self.logits = torch.nn.Parameter(value)
        else:
            value = value if p is not None else torch.exp(value)
            self.weights = torch.nn.Parameter(value)
        self._check_norms()
        self.enforce_constraints()

    @property
    def parameter(self):
        """The underlying unconstrained parameter (logits or weights)."""
        return self.logits if self.log_space else self.weights

    @property
    def log_p(self):
        """Normalised log-probabilities (differentiable; zero probabilities give -inf with zero gradient)."""
        if self.log_space:
            # all-zero distributions (only possible with raise_zero_norms=False) stay -inf instead of becoming NaN;
            # their logits are replaced by zeros *before* logsumexp, whose gradient would otherwise be NaN
            all_zero = torch.isneginf(self.logits).all(dim=self.dim, keepdim=True)
            safe_logits = torch.where(all_zero, torch.zeros_like(self.logits), self.logits)
            log_norm = torch.logsumexp(safe_logits, dim=self.dim, keepdim=True)
            return self.logits - torch.where(all_zero, torch.zeros_like(log_norm), log_norm)
        else:
            p = self.p
            positive = p > 0
            # avoid log(0) in the graph: its infinite derivative times a zero upstream gradient would give NaN
            return torch.where(positive, torch.log(torch.where(positive, p, torch.ones_like(p))),
                               torch.full_like(p, -math.inf))

    @property
    def p(self):
        """Normalised probabilities (differentiable)."""
        if self.log_space:
            return torch.exp(self.log_p)
        else:
            norm = self.weights.sum(dim=self.dim, keepdim=True)
            # all-zero distributions (only possible with raise_zero_norms=False) stay zero instead of becoming NaN
            return self.weights / torch.where(norm == 0, torch.ones_like(norm), norm)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # accept state dicts saved before the in-graph normalisation ('p' for Prob, 'log_p' for LogProb)
        legacy, current = prefix + self._legacy_names[self.log_space], prefix + ("logits" if self.log_space
                                                                                  else "weights")
        if legacy in state_dict and current not in state_dict:
            state_dict[current] = state_dict.pop(legacy)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _check_norms(self):
        if not self.raise_zero_norms:
            return
        with torch.no_grad():
            if self.log_space:
                zero = torch.isneginf(torch.logsumexp(self.logits, dim=self.dim))
            else:
                zero = self.weights.clip(0).sum(dim=self.dim) == 0
            if torch.any(zero):
                raise RuntimeError("Some normalisation constants are zero")

    def enforce_constraints(self, recurse=True):  # noqa: ARG002 (interface; no sub-modules)
        """
        Keep the parameter in a canonical range. This does not change the represented distribution, except for
        clipping negative weights to zero in linear space (``log_space=False``) after an optimisation step.
        """
        with torch.no_grad():
            if self.log_space:
                s = torch.logsumexp(self.logits, dim=self.dim, keepdim=True)
                if self.raise_zero_norms and torch.any(torch.isinf(s)):
                    raise RuntimeError("Some normalisation constants are zero")
                self.logits.sub_(torch.where(torch.isinf(s), torch.zeros_like(s), s))
            else:
                self.weights.clip_(0)
                s = self.weights.sum(dim=self.dim, keepdim=True)
                if self.raise_zero_norms and torch.any(s == 0):
                    raise RuntimeError("Some normalisation constants are zero")
                self.weights.div_(torch.where(s == 0, torch.ones_like(s), s))

    def remap(self, param, _top_level=True, prefix=None):  # noqa: ARG002 (interface)
        if param is self.parameter:
            return self.p
        else:
            raise KeyError


class Prob(Probability):
    """
    A :class:`Probability` parameterised by non-negative weights (linear space). Probabilities may become exactly
    zero through the clipping in :meth:`~Probability.enforce_constraints`.
    """

    def __init__(self, p=None, dim=None, raise_zero_norms=True, *args, log_p=None, **kwargs):
        # positional order (p, dim, raise_zero_norms) as before the in-graph normalisation
        super().__init__(p=p, log_p=log_p, dim=dim, log_space=False, raise_zero_norms=raise_zero_norms,
                         *args, **kwargs)


class LogProb(Probability):
    """
    A :class:`Probability` parameterised by free logits (log space). Probabilities stay positive unless initialised
    to exactly zero.
    """

    def __init__(self, p=None, log_p=None, dim=None, raise_zero_norms=True, *args, **kwargs):
        super().__init__(p=p, log_p=log_p, dim=dim, log_space=True, raise_zero_norms=raise_zero_norms,
                         *args, **kwargs)


class SequenceDataModule(pl.LightningDataModule):
    def __init__(self, sequences, val_split=0.2, test_split=0.1):
        super().__init__()
        self.sequences = [as_detached_tensor(s) for s in sequences]
        self.val_split = val_split
        self.test_split = test_split

    def setup(self, stage=None):  # noqa: ARG002 (LightningDataModule interface)
        total_samples = len(self.sequences)
        val_size = int(total_samples * self.val_split)
        test_size = int(total_samples * self.test_split)
        train_size = total_samples - val_size - test_size

        train_data, val_data, test_data = random_split(
            self.sequences, [train_size, val_size, test_size]
        )
        self.train_dataset = train_data
        self.val_dataset = val_data
        self.test_dataset = test_data

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=1, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=1)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=1)


# from https://github.com/robert-lieck/pyulib
def normalize_non_zero(a, axis=_no_value, make_zeros_uniform=False, skip_type_check=False, check_positivity=True):
    """
    For the given ND array (NumPy or PyTorch), normalise each 1D array obtained by indexing the 'axis' dimension if
    the sum along the other dimensions (for that entry) is non-zero. Normalisation is performed in place.
    """
    # check array type (NumPy/PyTorch)
    if isinstance(a, np.ndarray):
        lib = "numpy"
        any = np.any
        all = np.all
        logical_not = np.logical_not
        ones_like = np.ones_like
    elif isinstance(a, torch.Tensor):
        lib = "pytorch"
        any = torch.any
        all = torch.all
        logical_not = torch.logical_not  # noqa: F841 (kept identical to pyulib, see tests/test_util.py)
        ones_like = torch.ones_like
    else:
        raise TypeError(f"Not implemented for arrays of type {type(a)}")
    # check that dtype is float (in place division of integer arrays silently rounds)
    if not skip_type_check:
        if ((lib == "numpy" and not np.issubdtype(a.dtype, np.floating)) or
                (lib == "pytorch" and not torch.is_floating_point(a))):
            raise TypeError(f"Cannot guarantee that normalisation works as expected on array of type '{a.dtype}'. "
                            f"Use 'skip_type_check=True' to skip this check.")
    # check positivity
    if check_positivity and any(a < 0):
        raise ValueError("Some elements are negative")
    # normalise over everything is axis is not provided
    if axis is _no_value:
        # if axis is not specified, keep old behaviour for compatibility
        warnings.warn("Not passing an explicit value to 'axis' is deprecated and will result in an error in the "
                      "future. The old behaviour of implicitly assuming the last axis is currently kept for "
                      "compatibility. The former default value of 'None' now results in normalising over "
                      "everything.", DeprecationWarning)
        axis = a.ndim - 1
    elif axis is None:
        # None normalises over everything
        axis = tuple(range(len(a.shape)))
    # make axis a tuple if it isn't
    if not isinstance(axis, tuple):
        axis = (axis,)

    # helper function to compute sum and non-zero entries
    def get_sum(a):
        if lib == "numpy":
            s = a.sum(axis=axis, keepdims=True)
        if lib == "pytorch":
            s = a.sum(dim=axis, keepdim=True)
        non_zero = (s != 0)
        # construct an index tuple to select the appropriate entries for normalisation (the dimensions specified by axis
        # have to be replaced by full slices ':' to broadcast normalisation along these dimensions)
        kwargs = dict(as_tuple=True) if lib == "pytorch" else {}
        non_zero_arr = tuple(slice(None) if idx in axis else n for idx, n in enumerate(non_zero.nonzero(**kwargs)))
        return s, non_zero, non_zero_arr

    # compute sum and non-zero entries
    s, non_zero, non_zero_arr = get_sum(a)

    # handle zero entries
    if not any(non_zero):
        # all entries are zero
        if make_zeros_uniform:
            # replace a with uniform array
            a = ones_like(a)
            s = get_sum(a)
        else:
            # nothing to normalise: directly return
            return a
    elif not all(non_zero):
        # some entries are zero
        if make_zeros_uniform:
            # create a uniform array, fill non-zero entries with those from a
            new_a = ones_like(a)
            new_a[non_zero_arr] = a[non_zero_arr]
            a = new_a
            s, non_zero, non_zero_arr = get_sum(a)

    # in-place replace non-zero entries by their normalised values
    a[non_zero_arr] = a[non_zero_arr] / s[non_zero_arr]
    # return array
    return a


def ensure_is_floating_point(t, msg=None):
    t = torch.tensor(t)
    if not torch.is_floating_point(t):
        if msg is None:
            msg = "Values must be of floating point type"
        raise TypeError(msg)
    return t


def as_detached_tensor(t):
    """
    Create a detached copy of tensor. If ``t`` already is a tensor, clone and detach it, otherwise create a new tensor.

    :param t: tensor to detach and copy
    :return: detached and copied tensor
    """
    if torch.is_tensor(t):
        return t.clone().detach()
    else:
        return torch.tensor(np.array(t))


def log_normalize(t, *args, **kwargs):
    r"""
    Normalise tensor ``t`` in log representation by computing :math:`t - \log \sum \exp t` using PyTorch logsumexp.

    :param t:
    :param args: positional arguments passed on to logsumexp
    :param kwargs: key-word arguments passed on to logsumexp
    :return: normalised tensor
    """
    return t - torch.logsumexp(t, *args, **kwargs)


def log_sum_exp(t, dim):
    """
    ``torch.logsumexp`` for log-probabilities that may be exactly zero: where all entries are ``-inf``, the result is
    ``-inf`` with zero (instead of NaN) gradient.
    """
    dim = (dim,) if isinstance(dim, int) else tuple(dim)
    all_zero = torch.isneginf(t).all(dim=dim, keepdim=True)
    out = torch.logsumexp(torch.where(all_zero, torch.zeros_like(t), t), dim=dim, keepdim=True)
    return torch.where(all_zero, torch.full_like(out, -math.inf), out).squeeze(dim)


def log1mexp(log_p):
    r"""
    :math:`\log(1 - p)` from :math:`\log p`, numerically stable for :math:`p` close to 0 and to 1.
    """
    c = -math.log(2)  # clamp both branches so that the unused one gives no NaN gradient
    return torch.where(log_p > c, torch.log(-torch.expm1(log_p.clamp(min=c))),
                       torch.log1p(-torch.exp(log_p.clamp(max=c))))


def plot_vec(func, x_min=0, y_min=0, x_max=1, y_max=1, nx=10, ny=10):
    x, y = np.meshgrid(np.linspace(x_min, x_max, nx), np.linspace(y_min, y_max, ny))
    x_vec, y_vec = func(x, y)
    plt.quiver(x, y, x_vec, y_vec)
    plt.show()


def plot_grad(func, x_min=0, y_min=0, x_max=1, y_max=1, nx=10, ny=10):
    x, y = np.meshgrid(np.linspace(x_min, x_max, nx), np.linspace(y_min, y_max, ny))
    x = torch.tensor(x, requires_grad=True)
    y = torch.tensor(y, requires_grad=True)
    loss = func(x, y)
    loss.backward(torch.ones((nx, ny)))
    plt.quiver(x.detach().numpy(), y.detach().numpy(), x.grad, y.grad)
    plt.show()
