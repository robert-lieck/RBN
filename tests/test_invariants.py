"""
Invariant and behaviour tests that apply across variable types (discrete PCFG, Gaussian):

- dtype and device: results follow the dtype/device of the model (not torch's default dtype), and float32 and float64
  give the same results up to precision
- call counts: no redundant computation (e.g. inside marginals computed once per location and transition, no hidden
  inside pass in methods that reuse a preceding one)
- optimisation sanity: fitting a known distribution by gradient descent converges to the right parameters and the
  gradient vanishes there
"""
from contextlib import contextmanager
from unittest import TestCase, mock, skipUnless

import numpy as np
import torch

from rbnet.gaussian import GaussianRBN
from rbnet.pcfg import AbstractedPCFG
from rbnet.util import Prob, LogProb


@contextmanager
def default_dtype(dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def make_pcfg(prob_rep=LogProb):
    return AbstractedPCFG(non_terminals="SAB", terminals="ab", start="S", prob_rep=prob_rep, rules=[
        ("S --> A B", 1), ("S --> B A", 1),
        ("A --> B A", 1), ("B --> A B", 1), ("A --> A A", 1),
        ("A --> a", 1), ("B --> b", 1),
    ])


def make_gaussian():
    return GaussianRBN(dim=2, left_transpositions=[0, 1], right_transpositions=[0, 0], log_mixture_weights=[0., 0.],
                       multi_terminal_lambda=1.)


def gaussian_sequence(n=5):
    return torch.as_tensor(np.random.default_rng(0).normal(size=(n, 2)))


class TestDtypeDevice(TestCase):

    def check_dtype(self, make_model, run, sequence):
        """``run(model, sequence)`` returns a dict of tensors; check dtypes and float32/float64 agreement"""
        results = {}
        for dtype in [torch.float32, torch.float64]:
            model = make_model().to(dtype)
            # a different default dtype at run time must not matter
            other = torch.float64 if dtype == torch.float32 else torch.float32
            with default_dtype(other):
                out = run(model, sequence)
            for key, val in out.items():
                self.assertEqual(val.dtype, dtype, msg=f"{key} with model in {dtype}")
            results[dtype] = out
        for key in results[torch.float32]:
            v32, v64 = results[torch.float32][key], results[torch.float64][key]
            finite = torch.isfinite(v64)
            self.assertTrue(torch.equal(finite, torch.isfinite(v32)), msg=key)
            np.testing.assert_allclose(v32[finite].detach().numpy(), v64[finite].detach().numpy(),
                                       rtol=1e-4, atol=1e-4, err_msg=key)

    def test_gaussian(self):
        def run(model, sequence):
            ll = model.inside(sequence)
            explicit = model.outside(method="explicit")
            gradient = model.outside(method="gradient")
            log_likelihood, marginals = model.marginals()
            return dict(log_likelihood=ll, explicit=explicit, gradient=gradient,
                        marginal_chart=model.marginal_chart(marginals))
        self.check_dtype(make_gaussian, run, gaussian_sequence())

    def test_gaussian_float64_construction(self):
        """a model constructed under a float64 default runs on float32 inputs (inputs follow the model)"""
        with default_dtype(torch.float64):
            model = make_gaussian()
        ll = model.inside(gaussian_sequence().float())
        self.assertEqual(ll.dtype, torch.float64)

    def test_pcfg(self):
        for prob_rep in [Prob, LogProb]:
            with self.subTest(prob_rep=prob_rep.__name__):
                def run(model, sequence):
                    likelihood = model.inside(sequence=sequence)
                    _, marginals = model.marginals()
                    return dict(likelihood=likelihood, marginal_chart=model.marginal_chart(marginals))
                self.check_dtype(lambda: make_pcfg(prob_rep), run, "aaab")

    @skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda(self):
        model = make_gaussian().cuda()
        ll = model.inside(gaussian_sequence())
        self.assertEqual(ll.device.type, "cuda")
        self.assertEqual(model.outside().device.type, "cuda")
        pcfg = make_pcfg().cuda()
        self.assertEqual(pcfg.inside(sequence="aaab").device.type, "cuda")


class TestCallCounts(TestCase):

    @staticmethod
    def spy(obj, name):
        """wrap method ``name`` of ``obj`` in a mock that counts calls but still calls the original"""
        return mock.patch.object(obj, name, wraps=getattr(obj, name))

    def check_inside_marginals_once(self, model, sequence, n):
        """each transition's inside marginals are computed exactly once per chart location"""
        spies = [self.spy(t, "inside_marginals") for c in model.cells() for t in c.transitions()]
        mocks = [s.__enter__() for s in spies]
        try:
            model.inside(sequence)
        finally:
            for s in spies:
                s.__exit__(None, None, None)
        for m in mocks:
            self.assertEqual(m.call_count, n * (n + 1) // 2)
            locations = [c.kwargs["location"] for c in m.call_args_list]
            self.assertEqual(len(set(locations)), len(locations), msg="location computed twice")

    def test_gaussian_inside(self):
        self.check_inside_marginals_once(make_gaussian(), gaussian_sequence(6), 6)

    def test_pcfg_inside(self):
        self.check_inside_marginals_once(make_pcfg(), "aaab", 4)

    def test_gaussian_no_hidden_inside(self):
        """outside() and max_tree() reuse the preceding inside pass instead of re-running it"""
        model = make_gaussian()
        model.inside(gaussian_sequence())
        with self.spy(model, "inside") as inside, self.spy(model, "init_inside") as init_inside:
            model.outside(method="explicit")
            model.max_tree()
        self.assertEqual(inside.call_count, 0)
        self.assertEqual(init_inside.call_count, 0)


    def test_marginals_reuse_inside(self):
        """gradient marginals / outside(method="gradient") reuse a preceding inside pass run with gradients"""
        for model, sequence in [(make_gaussian(), gaussian_sequence()), (make_pcfg(), "aaab")]:
            with self.subTest(type(model).__name__):
                model.inside(sequence)
                with self.spy(model, "inside") as inside:
                    model.marginals()
                    if isinstance(model, GaussianRBN):
                        model.outside(method="gradient")
                self.assertEqual(inside.call_count, 0)


class TestOptimisation(TestCase):

    def test_gaussian_fit(self):
        """
        Fit the prior mean of a Gaussian RBN to single observations (n=1, so p(y) is Gaussian with mean = prior mean):
        training through inside() converges to the sample mean and the gradient vanishes there.
        """
        torch.manual_seed(0)
        data = torch.randn(10, 1, 2, dtype=torch.float64) * 0.5 + torch.tensor([1., -2.], dtype=torch.float64)
        model = GaussianRBN(dim=2, prior_mean=0., scale=1.).double()
        param = model.prior.means[0]
        opt = torch.optim.LBFGS([param], lr=1, max_iter=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = -torch.stack([model.inside(y) for y in data]).mean()
            loss.backward()
            return loss

        opt.step(closure)
        closure()
        np.testing.assert_allclose(param.detach().numpy(), data.mean(dim=(0, 1)).numpy(), atol=1e-5)
        self.assertLess(param.grad.abs().max().item(), 1e-5)


class TestState(TestCase):

    def test_gaussian_requires_inside(self):
        model = make_gaussian()
        for method in [model.outside, model.max_tree]:
            with self.assertRaises(RuntimeError):
                method()

    def test_gaussian_no_stale_results(self):
        """outside results of a previous sequence are cleared by a new inside pass (also if it fails)"""
        model = make_gaussian()
        model.inside(gaussian_sequence(5))
        model.outside()
        self.assertIsNotNone(model.node_log_probs)
        model.inside(gaussian_sequence(3))
        self.assertIsNone(model.node_log_probs)
        self.assertIsNone(model.outside_chart)
        self.assertEqual(model.outside().shape, (4, 4))
        with self.assertRaises(ValueError):
            model.inside(torch.zeros(3, 5))
        self.assertIsNone(model.node_log_probs)
        with self.assertRaises(RuntimeError):
            model.outside()

    def test_numpy_integer_transpositions(self):
        model = GaussianRBN(dim=3, left_transpositions=np.array([0, 1]), right_transpositions=[np.int64(0)] * 2,
                            log_mixture_weights=[0., 0.])
        self.assertEqual(tuple(model._cell._transitions[1].left_inv_maps.shape), (2, 3, 3))
