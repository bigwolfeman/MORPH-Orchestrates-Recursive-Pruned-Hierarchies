"""CPU contracts on the actual mixed parent. Use the stage runner's PYTHONPATH."""
from pathlib import Path
import unittest

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F

from lab.tul_stages import model
from lxtul.pcalm.cached_feedback import FeedbackCache
from lxtul.pcalm.cached_mouth import MouthCache
from placement import detail_read


class _SerialHistory(FeedbackCache):
    """Use the original versioned appends with independent token-detail reads."""

    def _finish(self, states, start):
        m = self.model
        raw = F.pad(m.embed(self.ids), (0, 0, 0, -self.ids.size(1) % 4))
        end = self.ids.new_full((1, 1), self.ids.size(1))
        result = detail_read(m.detail, states, *m.detail.project(raw), end)
        return m.mouth.cond(self.backbone.ln_f(self._blind(result, self._coda))[:, 0])


def _serial(m, ids, draws):
    """Literal token clock. Never look at a second word before the first commits."""
    cache = _SerialHistory(m.backbone, 1, ids.size(1), passes=6, groups=16)
    cache.model = m
    mouth = MouthCache(m.mouth)
    low = high = modulation = None
    groups, pending, output = [], [], []
    decisions, rank = [], 0
    for i in range(ids.size(1)):
        t = i + 1
        token = ids[:, i]
        context, logit, low = m.lower.step(m.embed(token), low)
        pending.append(context)
        local = (t % 2 == 0 if t <= 8 or m.variant.local == "fixed"
                 else bool(draws[:, i, 0] < model.probability(logit, m.design.logit_bound)))
        full = False
        if local:
            rank += 1
            cells = torch.stack(pending, 1)
            summary = cells.mean(1)
            upper, logit, high = m.upper.step(summary, high)
            groups.append(cells + (upper - summary)[:, None])
            pending = []
            full = (rank % 2 == 0 if t <= 8 or m.variant.upper == "fixed"
                    else bool(draws[:, i, 1] < model.probability(logit, m.design.logit_bound)))
            if full:
                x = torch.cat(groups, 1)
                n = x.size(1)
                bins = []
                for j in range(4):
                    left = j * n // 4
                    right = max(left + 1, (j + 1) * n // 4)
                    bins.append(x[:, left:right].mean(1))
                u = m.chunk_in(torch.cat(bins, -1))[:, None]
                cache.ids = ids[:, :t]
                condition = base = cache.append(u)
                groups, modulation, age = [], None, 0
            else:
                gain, modulation = m.correction.step(upper, modulation)
                if t > 8:
                    condition = base * (1 + gain)
        decisions.append((local, full))
        if 8 <= t < ids.size(1):
            if full:
                output.append(mouth.begin(condition, ids[:, :0]))
            else:
                age += 1
                x = condition + m.mouth.place_embedding[age % 4] + m.mouth.in_proj(m.embed(token))
                output.append(mouth._apply(x[:, None], first=False))
    return torch.stack(output, 1), torch.tensor(decisions), len(pending), len(groups)


class TestStages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root = Path(__file__).parent
        cls.cfg = OmegaConf.merge(OmegaConf.load(root / "stages.yaml"), OmegaConf.load(root / "model.yaml"))
        cls.cfg.device = "cpu"
        cls.m = model.build(cls.cfg, "twice_learned").eval()
        source = np.load(Path(cls.cfg.parent).parent / "tul-policy-stream/tokens.npy", mmap_mode="r")
        cls.ids = torch.tensor(source[0, :2].astype(np.int64))

    def setUp(self):
        self.m.eval()
        self.m.variant = self.cfg.variants.twice_learned
        self.rng = torch.Generator().manual_seed(self.cfg.seed)

    def draws(self, x):
        return torch.rand(*x.shape, 2, generator=self.rng)

    @torch.no_grad()
    def test_seed_extremes_exchange_and_endpoints(self):
        x = self.ids
        u = torch.zeros(*x.shape, 2)
        u[1].fill_(0.99999)
        for t in (768, 1024):
            cut = x[:, :t]
            route = model.plan(self.m, cut, u[:, :t])
            self.assertEqual(route.local[0].sum(), t - 4)
            self.assertEqual(route.full[0].sum(), t - 6)
            self.assertEqual(route.local[1].sum(), 4)
            self.assertEqual(route.full[1].sum(), 2)
            self.assertEqual(route.stats["open_tokens"], t - 8)
            self.assertEqual(route.ends[0, t-7], t)
            self.assertEqual(route.ends[1, 2:].count_nonzero(), 0)
            self.assertEqual(route.stats["padded_full"] + route.full.sum(), route.ends.numel())
            swap = model.plan(self.m, cut, u[:, :t], local_override=route.local.flip(0))
            self.assertTrue(torch.equal(swap.local, route.local.flip(0)))
            self.assertTrue(torch.equal(swap.full[1, 8:], torch.zeros(t-8, dtype=torch.bool)))
        for name, arm in self.cfg.variants.items():
            self.m.variant = arm
            t = 87
            route = model.plan(self.m, x[:, :t], u[:, :t])
            for row in range(2):
                low = (torch.arange(1, t+1) % 2 == 0)
                if arm.local == "learned":
                    low[8:] = row == 0
                high = low & (low.long().cumsum(0) % 2 == 0)
                if arm.upper == "learned":
                    high[8:] = low[8:] & (row == 0)
                self.assertTrue(torch.equal(route.local[row], low), name)
                self.assertTrue(torch.equal(route.full[row], high), name)

    @torch.no_grad()
    def test_cache_and_partial_records(self):
        x = self.ids[:1, :51]
        u = self.draws(x)
        # Consecutive closes, a long open thought, a final open group, and
        # enough records to cross a 16-group cyclic wrap.
        u[:, 8:26] = 0.
        u[:, 26:41, 0], u[:, 26:41, 1] = 0., 0.99999
        u[:, 41] = 0.
        u[:, 42:, 1] = 0.99999
        u[:, 46:, 0] = 0.99999
        u[:, 45, 0] = 0.
        actual, trace = model.hidden(self.m, x, u, return_plan=True)
        expected, flags, pending, groups = _serial(self.m, x, u)
        self.assertTrue(torch.equal(flags[:, 0], trace.local[0]))
        self.assertTrue(torch.equal(flags[:, 1], trace.full[0]))
        self.assertEqual(trace.stats["open_tokens"], pending)
        self.assertEqual(trace.stats["open_groups"], groups)
        table = self.m.embed.weight[:self.m.cfg.vocab_size].T
        first, second = actual @ table, expected @ table
        error = (first - second).abs().max().item()
        print("Serial versus packed max fp32 logit error", error, flush=True)
        self.assertLess(error, self.cfg.tol)
        self.assertTrue(torch.equal(first.argmax(-1), second.argmax(-1)))

    @torch.no_grad()
    def test_padding_and_unseen_words(self):
        x = self.ids[:, :96]
        u = self.draws(x)
        lengths = torch.tensor([96, 41])
        keep = torch.arange(8, 96)[None] < lengths[:, None]
        # Test a non-constant policy and force a long gap that changes width
        # when the second request continues. Restore the original parameters.
        params = [stage.boundary.weight for stage in (self.m.lower, self.m.upper)]
        old = [p.clone() for p in params]
        try:
            for param in params:
                param.normal_(generator=self.rng, std=0.03)
            u[:, 24:, 1] = 0.99999
            h, route = model.hidden(self.m, x, u, keep, return_plan=True)
            self.assertEqual(h[~keep].count_nonzero(), 0)
            self.assertEqual(route.local[1, 41:].count_nonzero(), 0)
            self.assertEqual(route.stats["n_tokens"], lengths.sum())
            cut = 36
            short, other = model.hidden(self.m, x[:, :cut], u[:, :cut], return_plan=True)
            self.assertTrue(torch.equal(route.full[:, :cut], other.full))
            self.assertTrue(torch.equal(route.local[:, :cut], other.local))
            table = self.m.embed.weight[:self.m.cfg.vocab_size].T
            expected, got = h[:, :cut-8] @ table, short @ table
            self.assertTrue(torch.equal(expected.argmax(-1), got.argmax(-1)))
            self.assertLess((expected - got).abs().max().item(), self.cfg.tol)
            changed = x.clone()
            changed[:, cut:] = (x[:, cut:] + 87) % self.m.cfg.vocab_size
            altered, rerouted = model.hidden(self.m, changed, u, keep, return_plan=True)
            self.assertTrue(torch.equal(route.local[:, :cut], rerouted.local[:, :cut]))
            self.assertTrue(torch.equal(route.full[:, :cut], rerouted.full[:, :cut]))
            torch.testing.assert_close(h[:, :cut-7], altered[:, :cut-7], atol=1e-5, rtol=1e-5)
        finally:
            for p, saved in zip(params, old, strict=True):
                p.copy_(saved)

    def test_masked_objective_and_updates(self):
        self.m.train().zero_grad(set_to_none=True)
        x = self.ids[:, :64]
        u = self.draws(x)
        keep = torch.arange(8, 64)[None] < torch.tensor([64, 51])[:, None]
        loss, ce, stats = model.objective(self.m, x, u, keep)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(ce[~keep].count_nonzero(), 0)
        self.assertEqual(stats["n_scored"], int(keep.sum()))
        torch.testing.assert_close(loss.detach(), ce.sum()/keep.sum() + stats["policy"] + stats["rate"])
        loss.backward()
        for key, param in model.watch(self.m).items():
            self.assertIsNotNone(param.grad, key)
            self.assertTrue(torch.isfinite(param.grad).all(), key)
            self.assertGreater(param.grad.abs().sum().item(), 0, key)
        self.m.zero_grad(set_to_none=True)


if __name__ == "__main__":
    unittest.main()
