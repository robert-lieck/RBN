from typing import Iterable
from abc import ABC, abstractmethod

import torch


class RBN(ABC):
    """Base class for RBNs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @abstractmethod
    def inside_schedule(self, *args, **kwargs):
        r"""
        Iterate through (batches of) non-terminal locations for computing inside probabilities. The iteration order
        has to respect dependencies, i.e., non-terminals :math:`x'` that depend on another non-terminal :math:`x` (in
        the generative direction, i.e. :math:`x` generates :math:`x'`: :math:`x \rightarrow x'`) have to be iterated
        BEFORE the non-terminals they depend on (:math:`x'` has to be visited before :math:`x`).

        :return: location or batch of locations
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def root_location(self):
        """
        Return the location of the root variables. This is typically the value returned in the last iteration of
        :meth:`inside_schedule`

        :return: location of the root variables
        """
        raise NotImplementedError

    @abstractmethod
    def cells(self):
        """
        Return iterable over cells (corresponding to the non-terminal variables).
        """
        raise NotImplementedError

    def init_inside(self, *args, **kwargs):
        """
        Initialise for parsing a new input. This function is called by :meth:`inside` with all provided parameters.
        Derived classes may override it to implement tasks such as initialising charts for the non-terminal variables.
        """
        pass

    @abstractmethod
    def update_inside_chart(self, var_idx, locations, values):
        """
        For the specified variable, update the chart for inside probabilities with given values at given locations.

        :param var_idx: specifies the variable
        :param locations: locations to update
        :param values: values to store in chart
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def inside_chart(self):
        """
        Return the chart with inside probabilities for all variables.

        :return: inside chart
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def terminal_chart(self):
        """
        Return the chart with terminal variables.

        :return: terminal chart
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def prior(self):
        """
        Return the prior transition (typically an instance of :class:`Prior`), which has to implement
        :meth:`Prior.log_marginal_likelihood`.

        :return: prior
        """

        raise NotImplementedError

    def inside(self, *args, **kwargs):
        """
        Compute the inside probabilities and return the marginal *log*-likelihood :math:`\\log p(\\mathbf{Y})` of the
        data. All models represent probabilities in log space; use ``inside(...).exp()`` to obtain the likelihood.
        Data with zero probability under the model gives ``-inf`` (and zero gradients, i.e. it does not contribute to
        training).

        :return: marginal log-likelihood
        """
        # remember the inputs (so that :meth:`marginals` can repeat the pass if needed) and, if gradients are enabled,
        # record the log-scales for computing marginals (see :meth:`marginals`); scaling by exp(0) leaves all values
        # unchanged
        self._inside_args = (args, kwargs)
        self._marginal_log_scales = {} if torch.is_grad_enabled() else None
        self._inside_param_versions = self._param_versions()
        # perform any initialisations
        self.init_inside(*args, **kwargs)
        # get the next batch of non-terminal locations (e.g. level in CYK)
        for non_term_loc in self.inside_schedule():
            # go through all variables and associated cells (which contain the allowed transitions) at these locations
            for non_term_idx, cell in enumerate(self.cells()):
                # go through the possible transitions allowed for this non-terminal and collect inside marginals
                inside_marginals = []
                for transition in cell.transitions():
                    inside_marginals.append(
                        transition.inside_marginals(location=non_term_loc,
                                                    inside_chart=self.inside_chart,
                                                    terminal_chart=self.terminal_chart)
                    )
                # compute the mixture over inside marginals
                inside_mixture = cell.inside_mixture(inside_marginals)
                # scale by exp(s) with s=0 to later get marginals as d log Z / d s (see :meth:`marginals`)
                if self._marginal_log_scales is not None:
                    log_scale = cell.variable.zero_log_scale(inside_mixture).requires_grad_(True)
                    self._marginal_log_scales[(non_term_idx, non_term_loc)] = log_scale
                    inside_mixture = cell.variable.scale(inside_mixture, log_scale)
                # update chart for variable(s)
                self.update_inside_chart(var_idx=non_term_idx,
                                         locations=non_term_loc,
                                         values=inside_mixture)
        # add the prior likelihood for the root location
        return self.log_likelihood()

    def log_likelihood(self):
        """
        The marginal log-likelihood of the data from the current inside chart (requires a preceding call to
        :meth:`inside`, which returns the same value); see :meth:`Prior.log_marginal_likelihood`.
        """
        return self.prior.log_marginal_likelihood(root_location=self.root_location, inside_chart=self.inside_chart)

    def marginals(self, *args, create_graph=False, **kwargs):
        r"""
        Compute the posterior marginals of all non-terminal variables as gradients of the log partition function
        (i.e. the marginal log-likelihood), following Eisner (2016) "Inside-Outside and Forward-Backward Algorithms Are
        Just Backprop" and Rush (2020) "Torch-Struct". During the inside pass, the inside value
        :math:`\beta(x_{i:k})` of each variable at each location is multiplied by :math:`\exp(s_{i:k})` with
        :math:`s_{i:k}=0`. Since every derivation that uses the variable at that location contains the factor exactly
        once, the derivative

        .. math::
            \frac{\partial \log p(Y)}{\partial s_{i:k}}
            = \frac{1}{p(Y)} \int \alpha(x_{i:k}) \, \beta(x_{i:k}) \, dx_{i:k}

        is the marginal probability that the variable exists at that location, without any explicit outside pass.
        Variables can define the shape of :math:`s_{i:k}` (see :meth:`NonTermVar.zero_log_scale`), e.g. a discrete
        variable uses one scale per value and thereby obtains the marginal probability of each value.

        .. warning::
            For approximate inside computations (e.g. moment-matched Gaussian RBNs), the marginals are the exact
            derivatives of the *approximate* log-likelihood. They are **not guaranteed to lie in** :math:`[0, 1]` and
            can be slightly negative or larger than one. They are therefore returned as plain (linear-space) tensors,
            not as log-probabilities. Only for exact inside computations (e.g. discrete RBNs/PCFGs) are they proper
            probabilities; for particle-based (neural) RBNs, they are stochastic estimates.

        Called without arguments, the marginals are computed from the preceding inside pass, which is not repeated
        if it was run with gradients enabled (e.g. during training; the graph is retained, so the training loss can
        still be backpropagated afterwards). It is repeated once with gradients enabled and the same inputs if it was
        run without gradients (e.g. under ``torch.no_grad()``) or if its graph cannot be reused (it was freed by
        ``backward()`` or parameters were changed in place, e.g. by an optimiser step); in the latter case, the
        marginals are those of the current parameters. Called with arguments, a new inside pass is run on
        these inputs.

        :param args: passed on to :meth:`inside` (if not provided, the preceding inside pass is used)
        :param create_graph: keep the graph of the gradient computation (to differentiate the marginals)
        :param kwargs: passed on to :meth:`inside` (if not provided, the preceding inside pass is used)
        :return: tuple ``(log_likelihood, marginals)`` where ``marginals`` is a dict mapping
         ``(variable_index, location)`` to the marginal (a tensor with the shape returned by
         :meth:`NonTermVar.zero_log_scale`)
        """
        if not args and not kwargs:
            if getattr(self, "_inside_args", None) is None:
                raise RuntimeError("No preceding inside pass: call 'inside' first or provide its arguments")
            if self._marginal_log_scales is None or self._param_versions() != self._inside_param_versions:
                # preceding pass was run without gradients or parameters were changed in place since (e.g. by an
                # optimiser step): repeat it with the same inputs
                args, kwargs = self._inside_args
        if args or kwargs:
            with torch.enable_grad():
                self.inside(*args, **kwargs)
            log_likelihood, grads, keys, scales = self._marginal_grads(create_graph=create_graph)
        else:
            try:
                log_likelihood, grads, keys, scales = self._marginal_grads(create_graph=create_graph)
            except RuntimeError as error:
                # the graph of the preceding pass cannot be reused, because it was freed by a backward pass (without
                # retain_graph) or tensors in it were modified in place: repeat the pass (other errors are raised)
                if not any(msg in str(error) for msg in ("backward through the graph a second time",
                                                         "modified by an inplace operation")):
                    raise
                args, kwargs = self._inside_args
                with torch.enable_grad():
                    self.inside(*args, **kwargs)
                log_likelihood, grads, keys, scales = self._marginal_grads(create_graph=create_graph)
        marginals = {k: torch.zeros_like(s) if g is None else g for k, s, g in zip(keys, scales, grads)}
        if not create_graph:
            log_likelihood = log_likelihood.detach()
        return log_likelihood, marginals

    def _param_versions(self):
        """in-place modification counters of all parameters (to detect parameter updates after an inside pass)"""
        if isinstance(self, torch.nn.Module):
            return [p._version for p in self.parameters()]
        return []

    def _marginal_grads(self, create_graph):
        """gradients of the log-likelihood w.r.t. the log-scales of the preceding inside pass"""
        keys = list(self._marginal_log_scales.keys())
        scales = [self._marginal_log_scales[k] for k in keys]
        with torch.enable_grad():
            log_likelihood = self.log_likelihood()
            grads = torch.autograd.grad(log_likelihood, scales, allow_unused=True, retain_graph=True,
                                        create_graph=create_graph)
        return log_likelihood, grads, keys, scales


class Transition(ABC, torch.nn.Module):
    """
    Base class for RBN transitions, which have to implement :meth:`~Transition.inside_marginals`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @abstractmethod
    def inside_marginals(self, location, inside_chart, terminal_chart, **kwargs):
        r"""
        Compute the marginals over inside probabilities

        .. math::
            \widetilde{\beta}_{i:\ldots:k}(x_{i:k})
            =
            {\int\cdots\int}_{\{v_{j:j^\prime}\in\mathcal{X}\}}
            p_{\tau}(v_{i:j_1}, \ldots, v_{j_{\eta-1}:k} \mid x_{i:k})
            \prod_{\{v_{j:j^\prime}\in\mathcal{X}\}}
            \beta(v_{j:j^\prime}),

        for all possible splitting points (also see :ref:`here <general inside probabilities>`). In particular,
        ``location`` specifies the variable's location in the parse chart (the indices :math:`i` and :math:`k` in the
        equation above), from which the possible splitting points follow (:math:`\eta` splitting points :math:`j_1,
        \ldots,j_{\eta-1}` for transitions of arity :math:`\eta`). The marginals should always be returned in an
        array or iterable where the first dimension corresponds to all possible combinations of splitting points,
        even for transitions with arity :math:`\eta\neq2` (i.e. for :math:`\eta=1`, where there are no splits,
        the first dimension should be of size 1 and for :math:`\eta>1` all possible combinations of the
        :math:`\eta-1` splitting points should be listed in a flattened form in the first dimension). Additional
        dimensions, may be used to represent the dependency of the marginal on the variable :math:`x_{i:k}` (e.g. for
        a discrete variable, the second dimension may list the marginal for each possible value :math:`x_{i:k}` can
        take; and for a continuous variable, the marginal may be represented by a set of parameters).

        The output of this function is typically handled by a custom implementation of
        :meth:`Cell.inside_mixture() <rbnet.base.Cell.inside_mixture>`.

        :param location: location of the variable for which to compute the inside marginals
        :param inside_chart: a lookup chart with inside probabilities for other variables
        :param terminal_chart: a lookup chart with values of the terminal variables
        :return: array-like or iterable with inside probabilities
        """
        raise NotImplementedError


class Prior(ABC, torch.nn.Module):
    """
    Base class for prior transitions. Prior transitions are similar to normal Transition's, but cannot directly generate
    terminal variables and have no parent variables.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @abstractmethod
    def log_marginal_likelihood(self, root_location, inside_chart, **kwargs):
        r"""
        Compute the marginal data log-likelihood :math:`\log p(\mathbf{Y})` with

            .. math::
                p(\mathbf{Y}) = \sum_{x\in\mathcal{X}} w_x \int \beta(x_{0:n}) \ p_P(x_{0:n}) \ dx_{0:n},

        as described in more detail :ref:`here <marginal likelihood>`.

        :param root_location: location of the root variables
        :param inside_chart: chart of (log) inside probabilities
        :return: marginal log-likelihood
        """
        raise NotImplementedError

    def marginal_likelihood(self, root_location, inside_chart, **kwargs):
        """
        The marginal likelihood :math:`p(\\mathbf{Y})`, i.e. the exponential of :meth:`log_marginal_likelihood` (may
        underflow for long sequences; prefer the log-likelihood).
        """
        return torch.exp(self.log_marginal_likelihood(root_location=root_location, inside_chart=inside_chart,
                                                      **kwargs))


class NonTermVar(ABC):
    """
    Base class for non-terminal variables. Instances of :class:`NonTermVar` represent a specific type of template
    variable. A parse chart for that variable for specific input data can be requested via :meth:`get_chart`. Mixtures
    over this variable type can be computed via :meth:`mixture`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @abstractmethod
    def get_chart(self, *args, **kwargs):
        """
        Return a parse chart to store this variable type in. The specific arguments depend on the implementation but
        typically include information about the input data for which the parse chart is requested (e.g. the length of
        the sequence for sequential input data).
        """
        raise NotImplementedError

    @abstractmethod
    def mixture(self, *args, **kwargs):
        """
        Compute a mixture over this variable type. The specific arguments depend on the implementation but typically
        include iterables over the mixture components and possibly their weights.
        """
        raise NotImplementedError

    def zero_log_scale(self, value):
        r"""
        Return a zero tensor :math:`s` for scaling an inside probability ``value`` of this variable by
        :math:`\exp(s)` (see :meth:`scale` and :meth:`RBN.marginals`). The shape of :math:`s` determines the shape of
        the marginals: a scalar gives the marginal probability that the variable exists at a location; for discrete
        variables, one entry per value gives the marginal probabilities of the values. The default is a scalar with
        the dtype and device of ``value`` (if ``value`` is a tensor; otherwise derived classes should override this
        method to match the dtype and device of their inside values).
        """
        if isinstance(value, torch.Tensor):
            return torch.zeros((), dtype=value.dtype, device=value.device)
        return torch.zeros(())

    def scale(self, value, log_scale):
        r"""
        Multiply the inside probability ``value`` of this variable by :math:`\exp(\mbox{log\_scale})` (see
        :meth:`RBN.marginals`); for values represented in log space, this means adding ``log_scale``. Has to be
        implemented by derived classes to support computing marginals.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement 'scale', which is required for computing "
                                  f"marginals via gradients")


class Cell(ABC, torch.nn.Module):
    """
    Base class for RBN cells associated to a non-terminal template variable. Cells hold all transitions that are
    possible from that variable, accessible via :meth:`transitions`, and implement computation of the mixture of
    inside probabilities over that variable in :meth:`inside_mixture`.
    """

    def __init__(self, variable, *args, **kwargs):
        """
        A cell for a given non-terminal variable

        :param variable: non-terminal variable
        """
        super().__init__(*args, **kwargs)
        self.variable = variable

    @abstractmethod
    def transitions(self) -> Iterable[Transition]:
        """
        Iterate through all possible transitions.
        """
        raise NotImplementedError

    @abstractmethod
    def inside_mixture(self, inside_marginals):
        r"""
        For a list of inside marginals :math:`\widetilde{\beta}_{i:\ldots:k}(x_{i:k})`, compute the mixture

        .. math::
            \beta(x_{i:k})
            =
            \sum_{\tau \in \mathcal{T}_x}
            p_S(z_{i:k}=\tau \mid x_{i:k})
            {\sum\cdots\sum}_{i<j_1<\ldots<j_{\eta-1}<k} \ \widetilde{\beta}_{i:\ldots:k}(x_{i:k})

        as described in more detail :ref:`here <general inside probabilities>`.

        The inside marginals are typically computed by a custom implementation of
        :meth:`Transition.inside_marginals() <rbnet.base.Transition.inside_marginals>`

        :param inside_marginals: iterable over inside marginals (as returned by :meth:`Transition.inside_marginals`)
        :return: representation of the inside probability :math:`\beta(x_{i:k})`
        """
        raise NotImplementedError


def main():
    pass


if __name__ == "__main__":
    main()
