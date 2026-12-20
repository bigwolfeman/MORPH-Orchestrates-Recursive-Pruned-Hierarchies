"""Independent incremental checks for the three frozen-route local corrections."""
from pathlib import Path
import unittest

from omegaconf import OmegaConf
import torch

from lab.tul_stages import model as stages
from lxtul.pcalm.feedback import CyclicSchedule
from lxtul.tests.test_pcalm_detail import _model
from lxtul.tests.test_pcalm_mouth import _fill

from . import forecast as fc, local


def _live(m, x, u, *, decoder=local.LocalDecoder, disable=False, prefix=8):
    d = decoder(m, prefix, x.size(1)-prefix, capture=True, disable=disable)
    words, logits, low, high = d.generate(x[:, :prefix], draws=u, forced=x[:, prefix:], record=True)
    torch.testing.assert_close(words, x[:, prefix:], atol=0, rtol=0)
    if d.length != int(high.sum()) or d.cursor != x.size(1):
        raise AssertionError("live decoder did not commit its terminal token")
    return d, logits, low, high


@torch.no_grad()
def check_live(model, ids, draws, keep, *, tol, matched=None, packed_forward=local.hidden):
    """Run once per arm with a shared matched={} on the exact same batch and draws."""
    if model.training or torch.is_autocast_enabled(ids.device.type):
        raise ValueError("compare the local corrections in fp32 eval mode")
    capture = {}
    h, trace = packed_forward(model, ids, draws, keep, matched=matched, capture=capture)
    features = capture["features"]
    max_error = feature_error = 0.
    depth = pairs = 0
    for row, length in enumerate((keep.sum(1) + 8).tolist()):
        x = ids[row:row+1, :length]
        u = draws[row:row+1, :length]
        d, logits, low, high = _live(model, x, u)
        for source, target in ((trace.full, high), (trace.local, low)):
            torch.testing.assert_close(source[row:row+1, :length], target, atol=0, rtol=0)
            if source[row, length:].any():
                raise AssertionError("decision after last real token")
        if features[row, length:].count_nonzero():
            raise AssertionError("teacher wrote into padding")
        run = 0
        for close in high[0, 9::2].tolist():
            run = 0 if close else run + 1
            depth = max(depth, run)
            pairs += int(not close)
        error = float((features[row:row+1, :length] - d.features).abs().max())
        if not error < tol:
            raise AssertionError(f"teacher source mismatch in row {row}: {error}")
        feature_error = max(feature_error, error)
        packed = h[row:row+1, :length-8] @ model.embed.weight[:model.cfg.vocab_size].T
        torch.testing.assert_close(packed.argmax(-1), logits.argmax(-1), atol=0, rtol=0)
        error = float((packed - logits).abs().max())
        if not error < tol:
            raise AssertionError(f"packed/live mismatch in row {row}: {error}")
        max_error = max(max_error, error)
    active = model.forecast.arm != local.ENCODER
    if (int(trace.stats["teacher_passes"]) != depth * active
            or int(trace.stats["teacher_pairs"]) != pairs * active):
        raise AssertionError("teacher did not charge all local corrections")
    return dict(max_error=max_error, feature_error=feature_error, local_corrections=pairs,
                teacher_passes=depth * active, teacher_pairs=pairs * active)


class TestLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root = Path(__file__).parent
        cls.cfg = OmegaConf.load(root / "smoke.yaml")
        settings = OmegaConf.load(root.parent / "tul_stages/model.yaml")
        model = _model("full")
        model.backbone.schedule = CyclicSchedule(16, 6, 2, 16, 6)
        settings.design.input_width = model.cfg.d
        cls.m = stages.attach(model, settings, "learned_revision")
        _fill(cls.m)

    def setUp(self):
        torch.manual_seed(self.cfg.test.draw_seed)
        self.x = torch.randint(self.m.cfg.vocab_size, (4, 57))
        self.u = torch.rand(*self.x.shape, 2)
        self.keep = torch.arange(8, 57)[None] < torch.tensor([57, 50, 43, 36])[:, None]
        self.u[0, :, 1] = 0                 # cross 16 cyclic positions
        self.u[1:3, :, 1] = 1              # row 1 ends on a local close
        self.u[2, [11, 17, 19, 31, 41], 1] = 0

    def attach(self, arm):
        if hasattr(self.m, "forecast"):
            del self.m.forecast
        torch.manual_seed(self.cfg.test.adapter_seed)
        return local.attach(self.m, arm, self.cfg.adapter).eval()

    @torch.no_grad()
    def test_uneven_depths_cyclic_wrap_and_terminal_events(self):
        matched = {}
        for arm in local.ARMS:
            with self.subTest(arm=arm):
                m = self.attach(arm)
                result = check_live(m, self.x, self.u, self.keep,
                                    tol=self.cfg.test.fp32_tol, matched=matched)
                self.assertEqual(result["teacher_passes"], 0 if arm == local.ENCODER else 21)
                self.assertGreater(result["local_corrections"], 21)
                # An all-full batch has no teacher work, even at the last token.
                zero = check_live(m, self.x[:1, :14], self.u[:1, :14], self.keep[:1, :6],
                                  tol=self.cfg.test.fp32_tol)
                self.assertEqual(zero["local_corrections"], 0)

    @torch.no_grad()
    def test_cache_agrees_with_original_local_arms(self):
        x, u = self.x[2:3, :41], self.u[2:3, :41]
        for arm in fc.LOCAL:
            with self.subTest(arm=arm):
                m = self.attach(arm)
                old = _live(m, x, u, decoder=fc.ForecastDecoder, prefix=13)
                new = _live(m, x, u, prefix=13)
                for left, right in zip(old[1:], new[1:], strict=True):
                    torch.testing.assert_close(left, right, atol=0, rtol=0)

    @torch.no_grad()
    def test_source_definition_causality_and_reset(self):
        x, u, keep = self.x[:1, :19], self.u[:1, :19].clone(), self.keep[:1, :11]
        u[:, [9, 11], 1] = 1
        for arm in local.ARMS:
            with self.subTest(arm=arm):
                m = self.attach(arm)
                d, logits, _, _ = _live(m, x, u)
                _, off, _, _ = _live(m, x, u, disable=True)
                self.assertTrue(torch.equal(logits[:, :2], off[:, :2]))
                self.assertFalse(torch.equal(logits[:, 2], off[:, 2]))
                self.assertTrue(torch.equal(logits[:, 6:], off[:, 6:]))
                h, trace = local.hidden(m, x, u, keep)
                if arm == local.ENCODER:
                    source = trace.group_means[:, 4]
                elif arm == "commitment_residual":
                    table = m.embed.weight[:m.cfg.vocab_size]
                    p = (logits[:, 1] / m.forecast.temperature).softmax(-1)
                    source = m.embed(x[:, 9]) - p @ table
                else:
                    source = h[:, 1]
                torch.testing.assert_close(d.features[:, 9], source, atol=1e-5, rtol=1e-5)
                changed = x.clone()
                changed[:, 11:] = (x[:, 11:] + 1) % m.cfg.vocab_size
                alt, _ = local.hidden(m, changed, u, keep)
                torch.testing.assert_close(h[:, :4], alt[:, :4], atol=1e-5, rtol=0)

    def test_bf16_step_has_only_expected_gradients(self):
        matched = {}
        for arm in local.ARMS:
            with self.subTest(arm=arm):
                m = self.attach(arm).train()
                m.zero_grad(set_to_none=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss, ce, _ = local.objective(m, self.x, self.u, self.keep, matched=matched)
                loss.backward()
                self.assertTrue(m.mouth.training)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(int(ce[~self.keep].count_nonzero()), 0)
                for mod in (m.lower, m.upper, m.embed, m.mouth.embed):
                    for p in mod.parameters():
                        self.assertFalse(p.requires_grad)
                        self.assertIsNone(p.grad)
                for p in (m.forecast.input.weight, m.forecast.out.weight, m.correction.out.weight,
                          m.backbone.blocks[0].q_proj.weight, m.mouth.cond_proj.weight):
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(float(p.grad.abs().max()), 0)
                captured = {}
                local.hidden(m, self.x, self.u, self.keep, capture=captured)
                self.assertFalse(captured["features"].requires_grad)

    def test_route_mismatch_fails(self):
        matched = {}
        m = self.attach("hidden_correction")
        local.route(m, self.x, self.u, self.keep, matched=matched)
        other = self.u.clone()
        other[0, 9, 1] = 1
        with self.assertRaisesRegex(ValueError, "different local or full boundaries"):
            local.route(self.attach(local.ENCODER), self.x, other, self.keep, matched=matched)


if __name__ == "__main__":
    unittest.main()
