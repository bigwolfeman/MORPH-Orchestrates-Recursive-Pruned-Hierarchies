"""CPU regressions and the checkpoint acceptance checks for persistent reset feedback."""
from pathlib import Path
import unittest

from omegaconf import OmegaConf
import torch

from lab.tul_stages import model as stages
from lxtul.pcalm.feedback import CyclicSchedule
from lxtul.tests.test_pcalm_detail import _model
from lxtul.tests.test_pcalm_mouth import _fill
from unpack import check
from . import forecast as fc, reset


def _live(m, x, u, *, cls=reset.ResetDecoder, disable=False, prefix=8):
    d = cls(m, prefix, x.size(1)-prefix, capture=True, disable=disable)
    words, logits, low, high = d.generate(x[:, :prefix], draws=u, forced=x[:, prefix:], record=True)
    check(torch.equal(words, x[:, prefix:]) and d.length == int(high.sum()) and d.cursor == x.size(1),
          "incomplete terminal commit")
    return d, logits, low, high


@torch.no_grad()
def check_live(model, ids, draws, keep, *, tol, matched=None):
    """Compare all valid positions, including a terminal close, against the live cache."""
    check(not model.training and not torch.is_autocast_enabled(ids.device.type),
          "fp32 evaluation required")
    capture = {}
    h, trace = reset.hidden(model, ids, draws, keep, matched=matched, capture=capture)
    source = capture["source"]
    check(not source[trace.ends <= 8].count_nonzero(), "seed or padding carried a reset signal")
    maximum = feature = 0.
    resets = 0
    for row, length in enumerate((keep.sum(1)+8).tolist()):
        x, u = ids[row:row+1, :length], draws[row:row+1, :length]
        d, logits, low, high = _live(model, x, u)
        for observed, expected in ((trace.full, high), (trace.local, low)):
            check(torch.equal(observed[row:row+1, :length], expected)
                  and not observed[row, length:].any(), "action mismatch")
        valid = trace.ends[row] > 8
        index = trace.ends[row, valid] - 1
        resets += index.numel()
        if index.numel():
            error = float((source[row, valid] - d.features[0, index]).abs().max())
            check(error < tol, f"wrong incoming source on row {row}: {error}")
            feature = max(feature, error)
        packed = h[row:row+1, :length-8] @ model.embed.weight[:model.cfg.vocab_size].T
        error = float((packed - logits).abs().max())
        check(error < tol and torch.equal(packed.argmax(-1), logits.argmax(-1)),
              f"packed/live reset mismatch in row {row}, logit error {error}")
        maximum = max(maximum, error)
    check(resets == int(trace.stats["n_resets"]), "incorrect reset accounting")
    return dict(max_error=maximum, feature_error=feature, resets=resets,
                teacher_passes=int(trace.stats["teacher_passes"]),
                teacher_tokens=int(trace.stats["teacher_tokens"]), targets=int(keep.sum()))


@torch.no_grad()
def check_persistence(model, ids, draws, *, tol):
    """Reset after word 10, correct locally after 12. Change the suffix from word 14."""
    x = ids[:1, :21]
    u = draws[:1, :21].clone()
    check(x.shape == (1, 21), "need 21 real tokens for controlled reset checks")
    keep = torch.ones_like(x[:, 8:], dtype=torch.bool)
    u[:, 9::4, 1] = 0
    u[:, 11::4, 1] = 1
    _, on, low, high = _live(model, x, u)
    _, off, low_off, high_off = _live(model, x, u, disable=True)
    check(torch.equal(low, low_off) and torch.equal(high, high_off)
          and high[0, 9] and low[0, 11] and not high[0, 11], "unexpected intervention schedule")
    check(torch.equal(on[:, :2], off[:, :2]), "the reset affected the word that selected it")
    effect = float((on[:, 2] - off[:, 2]).abs().max())
    retained = float((on[:, 4] - off[:, 4]).abs().max())
    check(effect > 0 and retained > 0, "no reset effect or effect lost at local correction")

    cut = 13
    other = x.clone()
    other[:, cut:] = (x[:, cut:]+1) % model.cfg.vocab_size
    _, alt, alt_low, alt_high = _live(model, other, u)
    visible = slice(None, cut-8+1)
    check(torch.equal(alt_low[:, :cut], low[:, :cut]) and torch.equal(alt_high[:, :cut], high[:, :cut])
          and torch.equal(on[:, visible], alt[:, visible]), "future input changed cached prefix")
    h, _ = reset.hidden(model, x, u, keep)
    h2, _ = reset.hidden(model, other, u, keep)
    table = model.embed.weight[:model.cfg.vocab_size]
    a, b = (v[:, visible] @ table.T for v in (h, h2))
    drift = float((a-b).abs().max())
    check(drift < tol and torch.equal(a.argmax(-1), b.argmax(-1)), "future input changed packed prefix")
    return dict(after_reset=effect, after_correction=retained, suffix_error=drift)


class TestResets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root = Path(__file__).parent
        cls.cfg = OmegaConf.load(root / "reset.yaml")
        settings = OmegaConf.load(root.parent / "tul_stages/model.yaml")
        model = _model("full")
        model.backbone.schedule = CyclicSchedule(16, 6, 2, 16, 6)
        settings.design.input_width = model.cfg.d
        cls.m = stages.attach(model, settings, "learned_revision")
        _fill(cls.m)

    def setUp(self):
        torch.manual_seed(6241)
        # The packed token width exceeds the greatest actual local pair index.
        self.x = torch.randint(self.m.cfg.vocab_size, (4, 93))
        self.u = torch.rand(*self.x.shape, 2)
        self.keep = torch.arange(8, 93)[None] < torch.tensor([56, 51, 43, 25])[:, None]
        self.u[0, :, 1] = 0           # cross 16 groups and charge the last close
        self.u[1:3, :, 1] = 1        # leave an entire segment open
        self.u[2, [11, 17, 19, 31, 41], 1] = 0

    def attach(self, arm):
        if hasattr(self.m, "forecast"):
            del self.m.forecast
        torch.manual_seed(self.cfg.adapter_seed)
        return reset.attach(self.m, arm, self.cfg.adapter).eval()

    @torch.no_grad()
    def test_full_replay_heterogeneous_widths_and_wrap(self):
        matched = {}
        for arm in reset.ARMS:
            with self.subTest(arm=arm):
                m = self.attach(arm)
                report = check_live(m, self.x, self.u, self.keep, tol=self.cfg.fp32_tol, matched=matched)
                self.assertGreaterEqual(report["resets"], 29)
                if arm == fc.PERSIST:
                    self.assertGreater(report["teacher_passes"], 2)
                else:
                    self.assertEqual(report["teacher_passes"], 0)
                report = check_live(m, self.x[1:2], self.u[1:2], self.keep[1:2], tol=self.cfg.fp32_tol)
                self.assertEqual(report["resets"], 0)
                self.assertEqual(report["teacher_tokens"], 0)

    @torch.no_grad()
    def test_live_cache_agrees_with_smoke_path(self):
        x, u = self.x[2:3, :43], self.u[2:3, :43]
        m = self.attach(fc.PERSIST)
        old = _live(m, x, u, cls=fc.ForecastDecoder, prefix=13)
        new = _live(m, x, u, prefix=13)
        for left, right in zip(old[1:], new[1:], strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)

    @torch.no_grad()
    def test_sources_persist_and_do_not_leak(self):
        for arm in reset.ARMS:
            with self.subTest(arm=arm):
                m = self.attach(arm)
                check_persistence(m, self.x, self.u, tol=self.cfg.fp32_tol)
                capture = {}
                h, trace = reset.hidden(m, self.x, self.u, self.keep, capture=capture)
                expected = h[0, 1] if arm == fc.PERSIST else trace.group_means[0, 4]
                torch.testing.assert_close(capture["source"][0, 2], expected, atol=0, rtol=0)

    def test_detached_teacher_and_bf16_gradients(self):
        from .reset_job import Resets
        self.assertEqual(tuple(self.cfg.arms), reset.ARMS)
        shared = {}
        for arm in reset.ARMS:
            with self.subTest(arm=arm):
                m = self.attach(arm).train()
                m.zero_grad(set_to_none=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss, ce, stats, low, full = Resets.objective(self.cfg, m, self.x, self.u, self.keep, shared)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(int(ce[~self.keep].count_nonzero()), 0)
                self.assertTrue(torch.equal(shared["local"], low) and torch.equal(shared["full"], full))
                self.assertEqual(int(stats["n_scored"]), int(self.keep.sum()))
                loss.backward()
                for mod in (m.lower, m.upper, m.embed, m.mouth.embed):
                    for p in mod.parameters():
                        self.assertFalse(p.requires_grad)
                        self.assertIsNone(p.grad)
                for p in (m.forecast.input.weight, m.forecast.out.weight, m.correction.out.weight,
                          m.backbone.blocks[0].q_proj.weight, m.mouth.cond_proj.weight):
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(float(p.grad.abs().max()), 0)
                capture = {}
                reset.hidden(m, self.x, self.u, self.keep, capture=capture)
                self.assertFalse(capture["source"].requires_grad)

    def test_mismatched_routes_rejected(self):
        matched = {}
        reset.route(self.attach(fc.PERSIST), self.x, self.u, self.keep, matched=matched)
        other = self.u.clone()
        other[0, 9, 1] = 1
        with self.assertRaisesRegex(ValueError, "different local or full boundaries"):
            reset.route(self.attach(reset.ENCODER), self.x, other, self.keep, matched=matched)


if __name__ == "__main__":
    unittest.main()
