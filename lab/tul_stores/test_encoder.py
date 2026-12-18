"""Contracts for the contextual token encoder before any boundary sampling."""
import unittest

import torch

from lab.tul_stores.encoder import ContextEncoder


def _serial(model, tokens, state):
    """Token recurrence independent of the parallel scan and step method."""
    contexts, logits = [], []
    for token in tokens.unbind(1):
        scale = (token.square().mean(-1, keepdim=True) + model.eps).sqrt()
        value, gate = model.project(token / scale).chunk(2, dim=-1)
        candidate = value.tanh()
        state = state + gate.sigmoid() * (candidate - state)
        unit = state * (state.square().mean(-1, keepdim=True) + model.eps).rsqrt()
        contexts.append(token + model.residual_scale * scale * model.output(unit))
        logits.append(model.boundary(torch.cat([state, candidate - state], dim=-1)))
    return torch.stack(contexts, dim=1), torch.cat(logits, dim=1), state


class EncoderTests(unittest.TestCase):
    def setUp(self):
        # Keep CPU tests off the CUDA runtime and leave the parent's RNG alone.
        self.rng = torch.Generator().manual_seed(1973)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1974)
            self.encoder = ContextEncoder(12, 7)

    def assert_matches(self, actual, expected):
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(result, reference, rtol=0, atol=1e-5)

    def test_scan_and_derivatives_against_independent_serial_recurrence(self):
        x = torch.randn(3, 37, 12, generator=self.rng, requires_grad=True)
        h = torch.randn(3, 7, generator=self.rng, requires_grad=True)
        packed = self.encoder(x, h)
        expected = _serial(self.encoder, x, h)
        self.assert_matches(packed, expected)
        weights = [torch.randn(t.shape, generator=self.rng) / 37 for t in packed]
        wrt = (x, h, *self.encoder.parameters())
        grads = torch.autograd.grad(packed, wrt, weights)
        self.assert_matches(grads, torch.autograd.grad(expected, wrt, weights))
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0)

    @torch.no_grad()
    def test_prompt_and_irregular_updates(self):
        x = torch.randn(2, 1024, 12, generator=self.rng)
        packed = self.encoder(x)
        state = None
        contexts, logits = [], []
        for block in x.split([768, 1, 2, 63, 128, 62], dim=1):
            context, score, state = self.encoder(block, state)
            contexts.append(context)
            logits.append(score)
        self.assert_matches((torch.cat(contexts, 1), torch.cat(logits, 1), state), packed)
        self.assertEqual(state.untyped_storage().nbytes(), 2 * 7 * 4)
        context, logits, state = self.encoder(x[:, :991])
        for i in range(991, x.size(1)):
            context, logits, state = self.encoder.step(x[:, i], state)
            self.assert_matches((context, logits), (packed[0][:, i], packed[1][:, i]))
        self.assert_matches((state,), (packed[2],))

    @torch.no_grad()
    def test_past_matters_and_future_is_invisible(self):
        x = torch.randn(2, 33, 12, generator=self.rng)
        context, scores, _ = self.encoder(x)
        changed = x.clone()
        changed[:, 15:] = -changed[:, 15:]
        altered, actions, _ = self.encoder(changed)
        self.assertTrue(torch.equal(context[:, :15], altered[:, :15]))
        self.assertTrue(torch.equal(scores[:, :15], actions[:, :15]))
        changed = x.clone()
        changed[:, 12] = -changed[:, 12]
        altered, actions, _ = self.encoder(changed)
        # The former adjacent-embedding controller sees identical tokens 13 and 14.
        self.assertGreater((context[:, 14] - altered[:, 14]).abs().max().item(), 1e-5)
        self.assertGreater((scores[:, 14] - actions[:, 14]).abs().max().item(), 1e-5)

    def test_invalid_cache_rejected(self):
        token = torch.randn(2, 12, generator=self.rng)
        with self.assertRaises(ValueError):
            self.encoder.step(token, torch.zeros(1, 7))
        with self.assertRaises(ValueError):
            self.encoder.step(token, torch.zeros(2, 7, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            self.encoder(token[:, :0, None])


if __name__ == "__main__":
    unittest.main()
