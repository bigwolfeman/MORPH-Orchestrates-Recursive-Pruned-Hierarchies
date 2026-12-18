"""Absolute checks of duplex visibility, independent attention and cache parity."""
import unittest

import torch

from lab.tul_stores.duplex import DuplexStore


def reference(store, x, thought, present):
    """Enumerate legal writes in Python, rotating projected pairs as complex numbers."""
    h, d = store.heads, store.head_dim

    def rope(tensor, step, stream):
        width = d // (2 if store.position == "shared" else 4)
        omega = store.theta ** (-torch.arange(width).float() / width)
        phase = omega * step
        if store.position == "axial":
            phase = torch.cat((phase, omega * store.stream_scale * stream))
        z = torch.view_as_complex(tensor.reshape(h, -1, 2))
        return torch.view_as_real(z * torch.polar(torch.ones_like(phase), phase)).flatten(1)

    outputs = []
    for batch in range(len(x)):
        count = [0, 0]
        history = []
        rows = []
        for tick in range(x.shape[1]):
            keys, values = [], []
            for lane, rank, writes in history:
                same_pass = rank % store.groups < count[1] % store.groups
                z = writes[-1] if len(writes) == 1 or same_pass else writes[-2]
                k, v = store.kv(z + store.stream[lane]).chunk(2)
                keys.append(rope(k, rank, lane))
                values.append(v.view(h, d))
            thoughts = thought[batch, tick].reshape(-1, h * d)
            tokens = x[batch, tick].unsqueeze(0)
            lanes = []
            for stream, records in enumerate((tokens, thoughts)):
                result = x.new_zeros(h, d)
                if present[batch, tick, stream]:
                    if keys:
                        q = store.q(records[-1] + store.stream[stream])
                        q = rope(q, count[stream], stream)
                        logits = (q * torch.stack(keys)).sum(-1) / d**0.5
                        result = (logits.softmax(0)[..., None] * torch.stack(values)).sum(0)
                    history.append((stream, count[stream], records))
                    count[stream] += 1
                lanes.append(result.flatten())
            rows.append(store.merge(torch.cat(lanes)))
        outputs.append(torch.stack(rows))
    return torch.stack(outputs)


class TestDuplexStore(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(117)

    def test_reference_read_and_gradient(self):
        present = torch.tensor([[[1, 0], [1, 1], [0, 0], [0, 1], [1, 1], [1, 0], [0, 1]],
                                [[0, 0], [0, 1], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1]]],
                               dtype=torch.bool)
        for pos in ("shared", "axial"):
            for versioned in (False, True):
                with self.subTest(position=pos, versioned=versioned):
                    model = DuplexStore(16, 2, groups=3, position=pos)
                    x = torch.randn(2, 7, 16, requires_grad=True)
                    shape = (2, 7, 7, 16) if versioned else x.shape
                    z = torch.randn(shape, requires_grad=True)
                    actual, cache = model(x, z, present=present)
                    expected = reference(model, x, z, present)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(cache.counts, present.sum(1))
                    self.assertEqual(actual[:, 0].count_nonzero(), 0)
                    self.assertEqual(actual[~present.any(-1)].count_nonzero(), 0)
                    params = (x, z, *model.parameters())
                    da = torch.autograd.grad(actual.square().sum(), params)
                    de = torch.autograd.grad(expected.square().sum(), params)
                    for got, want in zip(da, de):
                        self.assertGreater(want.abs().sum().item(), 0)
                        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)

    def test_absolute_version_and_strict_mask(self):
        # Uniform attention and identity values make each visible version observable.
        model = DuplexStore(4, 1, groups=2)
        with torch.no_grad():
            model.q.weight.zero_()
            model.stream.zero_()
            model.kv.weight[4:].copy_(torch.eye(4))
            model.merge.weight.copy_(torch.cat((torch.eye(4), torch.eye(4)), 1))
        x = torch.zeros(1, 4, 4)
        z = torch.zeros(1, 4, 7, 4)
        z[:, :, :-2] = 5000
        z[:, :, -2] = torch.tensor([1., 2., 4., 8.])[:, None]
        z[:, :, -1] = 10 * z[:, :, -2]
        out, _ = model(x, z)
        # At tick 2 the group wraps, so both earlier entries are stale.
        # At tick 3 records 0 and 2 are fresh, 1 is stale.
        expected = torch.tensor([0., 10., 1.5, (10 + 2 + 40) / 3])
        torch.testing.assert_close(out, expected[None, :, None].expand_as(out))

    def test_appends_do_not_change_prefix(self):
        for autocast in (False, True):
            with self.subTest(autocast=autocast), torch.autocast("cpu", torch.bfloat16, enabled=autocast):
                model = DuplexStore(32, 2, groups=3, position="axial")
                x = torch.randn(2, 10, 32, requires_grad=True)
                z = torch.randn(2, 10, 7, 32, requires_grad=True)
                mask = torch.rand(2, 10, 2) > 0.2
                mask[:, 0] = mask[:, -1] = True
                whole, end = model(x, z, present=mask)
                prefix, cache = model(x[:, :3], z[:, :3], present=mask[:, :3])
                prior = [t.detach().clone() for t in cache[:-1]]
                state = cache
                rows = [prefix]
                for i in range(3, 10):
                    row, state = model.step(x[:, i], z[:, i], state, present=mask[:, i])
                    rows.append(row[:, None])
                assembled = torch.cat(rows, 1)
                tol = 0.012 if autocast else 2e-6
                torch.testing.assert_close(assembled, whole, atol=tol, rtol=tol)
                for got, want in zip(state[:-1], end[:-1]):
                    torch.testing.assert_close(got, want, atol=tol, rtol=tol)
                for after, old in zip(cache[:-1], prior):
                    torch.testing.assert_close(after, old, atol=0, rtol=0)
                self.assertEqual(state.cache_bytes(), sum(t.untyped_storage().nbytes() for t in state[:-1]))
                changed, _ = model(x[:, 3:] + 1, z[:, 3:] + 1, cache, present=mask[:, 3:])
                self.assertFalse(torch.equal(changed, whole[:, 3:]))
                dx, dz = torch.autograd.grad(assembled[:, -1].float().square().sum(), (x, z))
                for grad in (dx, dz):
                    self.assertGreater(grad[:, :3].abs().sum().item(), 0)
                self.assertEqual(dz[:, :, :-2].count_nonzero(), 0)

    def test_reject_invalid_cache_or_clock(self):
        model = DuplexStore(8, 2)
        x = torch.randn(2, 3, 8)
        _, cache = model(x, x)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            model(x, torch.randn(2, 3, 2, 8), cache)
        with self.assertRaisesRegex(ValueError, "Boolean"):
            model(x, x, present=torch.ones(2, 3, 2))


if __name__ == "__main__":
    unittest.main()
