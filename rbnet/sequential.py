import torch

from rbnet.base import RBN, Transition
from rbnet.util import ConstrainedModuleList


class SequentialRBN(RBN, torch.nn.Module):

    def __init__(self, cells, prior, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cells = ConstrainedModuleList(cells)
        self._prior = prior
        self.n = None
        self._terminal_chart = None
        self._inside_chart = None
        self._outside_chart = None

    def _factory_kwargs(self):
        """
        dtype and device of the model's parameters, used for charts (empty if the model has no parameters, in which
        case torch's defaults are used)
        """
        param = next(self.parameters(), None)
        return {} if param is None else dict(dtype=param.dtype, device=param.device)

    def init_inside(self, sequence):
        self.n = len(sequence)
        self._terminal_chart = sequence
        self._inside_chart = [c.variable.get_chart(self.n, **self._factory_kwargs()) for c in self._cells]

    def inside_schedule(self, *args, **kwargs):
        for span in range(1, self.n + 1):
            for start in range(self.n - span + 1):
                yield start, start + span

    @RBN.root_location.getter
    def root_location(self):
        return 0, self.n

    def cells(self):
        return self._cells

    def update_inside_chart(self, var_idx, locations, values):
        self._inside_chart[var_idx][locations] = values

    @RBN.inside_chart.getter
    def inside_chart(self):
        return self._inside_chart

    @RBN.terminal_chart.getter
    def terminal_chart(self):
        return self._terminal_chart

    @RBN.prior.getter
    def prior(self):
        return self._prior

    def marginal_chart(self, marginals, var_idx=0):
        """
        Arrange marginals from :meth:`~rbnet.base.RBN.marginals` for one variable in a dense chart (linear space; for
        approximate models, values may lie outside :math:`[0, 1]`, see :meth:`~rbnet.base.RBN.marginals`).

        :param marginals: dict returned by :meth:`~rbnet.base.RBN.marginals`
        :param var_idx: index of the variable
        :return: tensor of shape ``(n + 1, n + 1, ...)`` with the marginal for span ``(start, end)`` at
         ``[start, end]`` (zero elsewhere); trailing dimensions are those of the marginals (e.g. one per value for
         discrete variables)
        """
        entries = {loc: m for (idx, loc), m in marginals.items() if idx == var_idx}
        if not entries:
            raise ValueError(f"No marginals for variable {var_idx}")
        first = next(iter(entries.values()))
        chart = torch.zeros((self.n + 1, self.n + 1) + tuple(first.shape), dtype=first.dtype, device=first.device)
        for (start, end), m in entries.items():
            chart[start, end] = m
        return chart


class SequentialBinaryTransition(Transition):

    def iterate_inside_splits(self, location):
        start, end = location
        if end - start <= 1:
            # no splitting possible
            return
        else:
            for split in range(start + 1, end):
                yield start, split, end


class SequentialTerminalTransition(Transition):

    def iterate_inside_splits(self, location):
        start, end = location
        if end - start > 1:
            # no terminal transition possible
            return
        else:
            yield start
