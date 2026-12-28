"""Sanity checks of the typed RBN machinery on the PP test bed, against exact likelihoods of linear models."""
import math
import os
import sys
from unittest import TestCase

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "neural_rbn"))
from pp_testbed import make_pp_spec, sample_pp, exact_pp, reference_pp
from typed_train import TypedModel, pp_structure, parse_rules, is_bound
from typed_exact import exact_model, set_true_params

SATT = "S>NP VP, S>S PP, VP>V NP, NP>NP PP, PP>P NP"
UNION = "S>NP VP, S>S PP, VP>V NP, VP>VP PP, NP>NP PP, PP>P NP"


class TestTypedSanity(TestCase):

    def setUp(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        self.spec = make_pp_spec(dim=4, noise=0.3, pp_coupling=0.4)
        rng = np.random.default_rng(1)
        self.ys, ambiguous = [sample_pp(self.spec, 3, 3, rng)[0]], 0
        while ambiguous < 3:           # plus three longer sentences (lengths 5-7) with competing analyses
            y = sample_pp(self.spec, 5, 7, rng)[0]
            if max(math.exp(v) for v in exact_pp(self.spec, y)["tree_log_posterior"].values()) < 0.9:
                self.ys.append(y)
                ambiguous += 1

    def is_grad(self, m, n_seeds=3, n_samples=8000):
        m.zero_grad()
        for s in range(n_seeds):
            gen = torch.Generator().manual_seed(s)
            (sum(is_bound(m, y, n_samples, 8, 2, gen)[0] for y in self.ys) / n_seeds).backward()

    def exact_total(self, m):
        return sum(exact_model(m, y)[0] for y in self.ys)

    def model(self, rules=None, perturb=0., components=2, rule_param="free"):
        state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, state)
        torch.manual_seed(0)
        m = TypedModel(*pp_structure(parse_rules(rules) if rules else None), d=4, obs_dim=4, hidden=(),
                       components=components, rule_param=rule_param)
        if rules is None:
            set_true_params(m, self.spec)
        if perturb:
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(perturb * torch.randn_like(p))
        return m

    def test_true_parameters_give_true_likelihood(self):
        from ambiguity_testbeds import tree_spans
        m = self.model(components=1)
        for y in self.ys:
            ll, post = exact_model(m, y)
            ref = exact_pp(self.spec, y)
            self.assertAlmostEqual(ll, ref["log_likelihood"], places=6)
            ref_post = {}
            for tr, lp in ref["tree_log_posterior"].items():
                key = frozenset(s for s in tree_spans(tr) if s[1] - s[0] > 1)
                ref_post[key] = ref_post.get(key, 0.) + math.exp(lp)
            self.assertEqual(set(post), set(ref_post))
            for k, p in post.items():
                self.assertAlmostEqual(p, ref_post[k], places=6)

    def test_importance_sampling_matches_exact(self):
        for m in (self.model(), self.model(perturb=0.1), self.model(SATT),
                  self.model(UNION, perturb=0.1, rule_param="neural")):
            gen = torch.Generator().manual_seed(0)
            for y in self.ys:
                with torch.no_grad():
                    z = is_bound(m, y, 8000, 8, 2, gen, grad=False)[0].item()
                self.assertAlmostEqual(z, exact_model(m, y)[0], delta=0.04)

    def test_gradients_match_exact_finite_differences(self):
        # per parameter: finite differences of the exact likelihood along the IS gradient must equal its norm (a zero,
        # wrongly scaled or wrongly signed gradient fails), and along random directions must match the projected
        # gradient (missing or extra components fail)
        gen = torch.Generator().manual_seed(1)
        for m in (self.model(perturb=0.1), self.model(UNION, perturb=0.1, rule_param="neural")):
            self.is_grad(m)
            for name, p in m.named_parameters():
                if name == "root_logits" or name.startswith("root_head"):   # one root type: no gradient
                    continue
                if name == "child_net.2.bias":         # adds a per-parent constant to the rule logits: no gradient
                    continue
                if m.rule_param == "neural" and name in ("rule_logits", "term_logits"):    # unused
                    continue
                g = p.grad.clone()
                self.assertGreater(g.norm().item(), 1e-3, msg=name)
                for v in [g / g.norm()] + [torch.randn(p.shape, generator=gen) for _ in range(2)]:
                    v, eps = v / v.norm(), 1e-5
                    with torch.no_grad():
                        p.add_(eps * v)
                        fp = self.exact_total(m)
                        p.sub_(2 * eps * v)
                        fm = self.exact_total(m)
                        p.add_(eps * v)
                    fd = (fp - fm) / (2 * eps)
                    self.assertAlmostEqual(fd, float((g * v).sum()), delta=0.15 * g.norm().item(), msg=name)

    def test_expected_rule_counts(self):
        # gradient of the IS estimate wrt the log rule probabilities = expected rule counts c_r; the exact
        # likelihood's gradient wrt the free rule logits is c_r - p_r c_parent(r); the union rule set gives S and VP
        # each a real choice
        m = self.model(UNION, perturb=0.1)
        counts = torch.zeros(len(m.rules))
        for s in range(3):
            for y in self.ys:
                g = m.grammar()
                z, _ = is_bound(m, y, 8000, 8, 2, torch.Generator().manual_seed(s), grammar=g)
                counts += torch.autograd.grad(z, g.rule_logp)[0] / 3
        self.assertAlmostEqual(counts.sum().item(), sum(len(y) - 1 for y in self.ys), places=6)
        p = m.grammar().rule_logp.exp().detach()
        parent = m.rule_parent
        per_parent = torch.zeros(m.K).index_add(0, parent, counts)
        pred = counts - p * per_parent[parent]
        for r in range(len(m.rules)):
            eps = 1e-5
            with torch.no_grad():
                m.rule_logits[r] += eps
                fp = self.exact_total(m)
                m.rule_logits[r] -= 2 * eps
                fm = self.exact_total(m)
                m.rule_logits[r] += eps
            self.assertAlmostEqual(pred[r].item(), (fp - fm) / (2 * eps), delta=0.05, msg=str(m.rules[r]))


class TestWarpedTestbed(TestCase):
    """The nonlinear (warped) PP test bed: generator, true decoders and the importance-sampling reference agree."""

    G = dict(dim=4, noise=0.9, head_noise=0.9, obj_noise=0.9, pp_coupling=0.9)

    def setUp(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)

    def test_linear_default_unchanged(self):
        a, b = make_pp_spec(**self.G), make_pp_spec(**self.G, warp=0.45)
        self.assertEqual(a.warps, {})
        for r in a.maps:                    # warps are drawn after the maps
            for i in (0, 1):
                self.assertTrue(torch.equal(a.maps[r][i], b.maps[r][i]))
        self.assertEqual([w[0] is None for _, w in sorted(b.warps.items())], [False, False, True, True, False])
        with self.assertRaises(ValueError):
            exact_pp(b, sample_pp(b, 3, 3, np.random.default_rng(0))[0])
        with self.assertRaises(ValueError):
            make_pp_spec(**self.G, warp=0.5, warp_scale=2.)     # not invertible
        with self.assertRaises(ValueError):
            make_pp_spec(**self.G, warp=0.45, warp_scale=-5.)
        with self.assertRaises(ValueError):
            make_pp_spec(**self.G, warp=0.45, pp_align=True)

    def test_reference_matches_exact_on_linear(self):
        spec = make_pp_spec(**self.G)
        rng, gen = np.random.default_rng(0), torch.Generator().manual_seed(0)
        for _ in range(3):
            y = sample_pp(spec, 3, 7, rng)[0]
            ex, ref = exact_pp(spec, y), reference_pp(spec, y, 4000, gen)
            self.assertAlmostEqual(ref["log_likelihood"], ex["log_likelihood"], delta=0.05)
            for s, p in ex["span_marginals"].items():
                self.assertAlmostEqual(ref["span_marginals"].get(s, 0.), p, delta=0.05)

    def test_true_decoders_match_generator(self):
        from typed_gm import pp_typed_model
        spec = make_pp_spec(**self.G, warp=0.45)
        _, _, binary, _, _ = pp_typed_model(spec)
        x = torch.randn(7, 4)
        for r in range(5):
            mean = binary(x, r).mean
            for side in (0, 1):
                W = spec.warps[r][side]
                phi = x if W is None else x + 0.45 * torch.tanh(x @ W.T)
                self.assertTrue(torch.allclose(mean[:, 4 * side:4 * side + 4], phi @ spec.maps[r][side].T))
        self.assertTrue(torch.allclose(binary(x, 2).mean[:, :4], x))          # VP head keeps the meaning

    def test_sampler_applies_warps(self):
        # nearly noiseless N V N sentences: recover the root latent from the subject, predict verb and object
        spec = make_pp_spec(dim=4, noise=1e-6, head_noise=1e-6, term_std=1e-6, pp_coupling=0.9, warp=0.45)
        rng = np.random.default_rng(0)

        def phi(r, side, x):
            W = spec.warps[r][side]
            return x + 0.45 * torch.tanh(x @ W.T)

        for _ in range(3):
            y = sample_pp(spec, 3, 3, rng)[0]
            z = spec.maps[0][0].T @ (y[0] - spec.offsets["NP"])     # = phi_{S->NP, left}(x)
            x = z.clone()
            for _ in range(200):                                    # invert the contraction x + 0.45 tanh(W x)
                x = z - 0.45 * torch.tanh(spec.warps[0][0] @ x)
            vp = spec.maps[0][1] @ phi(0, 1, x)
            v = spec.maps[1][0] @ phi(1, 0, vp) + spec.offsets["V"]
            obj = spec.maps[1][1] @ phi(1, 1, vp) + spec.offsets["NP"]
            self.assertTrue(torch.allclose(y[1], v, atol=1e-4))
            self.assertTrue(torch.allclose(y[2], obj, atol=1e-4))
