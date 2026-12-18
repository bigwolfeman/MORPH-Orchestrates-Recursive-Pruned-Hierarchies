"""Executable contracts for the Raven recurrence and the separate pruning rule."""

import unittest

import torch
from torch.nn.functional import softplus

from lab.tul_stores.associative import RavenStore, UsageState


def reference(store, records, initial):
    """Literal record loop, no calls into the block scan or step implementation."""
    b = records.shape[0]
    bank = initial
    results = []
    for x in records.unbind(1):
        q, k, v = store.qkv(x).view(b, store.heads, 3, store.width).unbind(2)
        raw = store.route_decay(x).view(b, store.heads, store.slots + 1)
        scores = raw[..., :-1].sigmoid()
        chosen = scores.topk(store.topk, dim=-1)
        masked = torch.zeros_like(scores).scatter(-1, chosen.indices, chosen.values)
        r = masked / (store.alpha * masked.sum(-1, keepdim=True))
        a = -softplus(raw[..., -1]) * store.log_scale.exp()
        retention = (a[..., None] * r).exp()[..., None]
        new = torch.cat((k, v), dim=-1).unsqueeze(2)
        bank = bank * retention + (1 - retention) * new
        keys, values = bank.chunk(2, dim=-1)
        attention = (keys * q[:, :, None]).sum(-1).softmax(-1)
        results.append(store.out((attention[..., None] * values).sum(-2).flatten(1)))
    return torch.stack(results, dim=1), bank


class TestRavenStore(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(479)

    def test_recurrence_and_gradients(self):
        model = RavenStore(12, 3, 8, 3, 1.7, chunk_size=5)
        records = torch.randn(2, 16, 12, requires_grad=True)
        state = torch.randn(2, 3, 8, 8, requires_grad=True)
        snapshot = state.detach().clone()
        y, kv = model(records, state)
        expected, final = reference(model, records, state)
        torch.testing.assert_close(y, expected, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(kv, final, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(snapshot, state, atol=0, rtol=0)
        variables = records, state, *model.parameters()
        gradients = torch.autograd.grad(y.square().sum() + kv.square().sum(), variables)
        baseline = torch.autograd.grad(expected.square().sum() + final.square().sum(), variables)
        for dx, gold in zip(gradients, baseline):
            self.assertGreater(dx.abs().sum().item(), 0)
            torch.testing.assert_close(dx, gold, atol=1e-5, rtol=1e-5)
        route_gradient = next(g for p, g in zip(variables, gradients) if p is model.route_decay.weight)
        routing_rows = route_gradient.reshape(model.heads, model.slots + 1, model.dim)[:, :-1]
        self.assertGreater(routing_rows.abs().sum().item(), 0)

    def test_untouched_slots_and_selected_decay(self):
        # Two equally strong writes. log retention = -log(2) and update = 1/2.
        model = RavenStore(4, 1, 4, 2, 0.5, chunk_size=3)
        with torch.no_grad():
            model.route_decay.weight.zero_()
            model.route_decay.weight[1, 0] = 1
            model.route_decay.weight[3, 0] = 1
            model.qkv.weight.zero_()
        state = torch.arange(1., 33.).reshape(1, 1, 4, 8)
        _, final = model(torch.ones(1, 7, 4), state)
        expected = state.clone()
        expected[:, :, [1, 3]] *= 0.5 ** 7
        torch.testing.assert_close(final, expected, atol=2e-7, rtol=1e-6)
        torch.testing.assert_close(final[:, :, ::2], state[:, :, ::2], atol=0, rtol=0)

    def test_cached_scores_causality_and_state_size(self):
        for policy in ({}, {"prune_interval": 7, "prune_count": 1}):
            with self.subTest(policy=policy), torch.no_grad():
                model = RavenStore(16, 2, 8, 3, 1., chunk_size=5, **policy)
                x = torch.randn(2, 23, 16)
                y, state = model(x)
                changed = x.clone()
                changed[:, 12:] *= -7
                altered, _ = model(changed)
                torch.testing.assert_close(y[:, :12], altered[:, :12], atol=0, rtol=0)
                self.assertGreater((altered[:, 12:] - y[:, 12:]).abs().max().item(), 1e-3)
                streamed = []
                cached = None
                for event in x.unbind(1):
                    read, cached = model.step(event, cached)
                    streamed.append(read)
                torch.testing.assert_close(y, torch.stack(streamed, dim=1), atol=2e-6, rtol=1e-5)
                torch.testing.assert_close(state, cached, atol=2e-6, rtol=1e-5)
                if policy:
                    self.assertEqual(cached.phase, 2)
                    self.assertEqual(cached.kv.numel(), 2 * 2 * 8 * 16)
                else:
                    self.assertEqual(cached.numel(), 2 * 2 * 8 * 16)

    def test_eviction_uses_read_mass_at_interval_end(self):
        model = RavenStore(2, 1, 3, 2, 1., prune_interval=2, prune_count=1)
        with torch.no_grad():
            model.qkv.weight.zero_()
            model.qkv.weight[0, 0] = 1
            model.out.weight.copy_(torch.eye(2))
            model.route_decay.weight.zero_()
            model.route_decay.weight[-1, 0] = -80
        kv = torch.tensor([[[[2., 0., 3., 2.], [-4., 0., 8., 1.], [1., 0., 5., 2.]]]])
        usage = torch.zeros(1, 1, 3)
        state = UsageState(kv, usage, usage.bool().logical_not(), 0)
        event = torch.tensor([[1., 0.]])
        first, mid = model.step(event, state)
        self.assertEqual(mid.phase, 1)
        self.assertEqual(mid.usage.argmin(-1).item(), 1)
        torch.testing.assert_close(mid.kv, kv)
        second, final = model.step(event, mid)
        torch.testing.assert_close(first, second)
        self.assertEqual(final.phase, 0)
        self.assertEqual(final.live.tolist(), [[[True, False, True]]])
        torch.testing.assert_close(final.usage, usage)
        torch.testing.assert_close(final.kv[:, :, 1], torch.zeros_like(kv[:, :, 1]))
        torch.testing.assert_close(final.kv[:, :, ::2], kv[:, :, ::2])

    def test_bfloat16_and_extreme_decay(self):
        model = RavenStore(8, 2, 8, 3, 1., chunk_size=9)
        with torch.no_grad():
            model.log_scale.fill_(8)
            x = torch.randn(2, 27, 8)
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                y, state = model(x)
                online = None
                reads = []
                for event in x.unbind(1):
                    read, online = model.step(event, online)
                    reads.append(read)
        self.assertEqual(state.dtype, torch.float32)
        self.assertTrue(torch.isfinite(y).all() and torch.isfinite(state).all())
        torch.testing.assert_close(y, torch.stack(reads, dim=1), atol=.002, rtol=.02)
        torch.testing.assert_close(state, online, atol=1e-6, rtol=1e-5)

    def test_bad_configuration(self):
        with self.assertRaises(ValueError):
            RavenStore(16, 4, 4, 5, 1.)
        with self.assertRaises(ValueError):
            RavenStore(16, 4, 4, 2, 1., prune_count=1)
        with self.assertRaises(ValueError):
            RavenStore(16, 3, 8, 2, 1.)


if __name__ == "__main__":
    unittest.main()
