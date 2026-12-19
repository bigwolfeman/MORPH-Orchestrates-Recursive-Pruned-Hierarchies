"""CPU equivalence against the incremental decoder with real cyclic and GDN2 blocks."""
from pathlib import Path
import unittest

from omegaconf import OmegaConf
import torch

from lab.tul_stages import model as stages
from lxtul.pcalm.feedback import CyclicSchedule
from lxtul.tests.test_pcalm_detail import _model
from lxtul.tests.test_pcalm_mouth import _fill

from . import batched, checks, forecast as fc


@torch.no_grad()
def check_live(model, ids, draws, keep, *, tol):
    """Check both gate arms individually. Also usable on the trained CUDA parent."""
    if model.training or torch.is_autocast_enabled(ids.device.type):
        raise ValueError("compare the gates in fp32 eval mode")
    stats = {}
    evidence = batched.observe(model, ids, draws, keep, stats=stats)
    hidden, trace = fc.hidden(model, ids, draws, keep, evidence)
    table = model.embed.weight[:model.cfg.vocab_size]
    errors = []
    for row, length in enumerate((keep.sum(1) + 8).tolist()):
        sample = ids[row:row+1, :length]
        tape = draws[row:row+1, :length]
        decoder, words, logits, local, full = checks.live(model, sample, tape, 8)
        torch.testing.assert_close(words, sample[:, 8:], rtol=0, atol=0)
        for source, target in ((evidence.local, local), (evidence.full, full),
                               (evidence.features, decoder.features)):
            torch.testing.assert_close(source[row:row+1, :length], target, rtol=0, atol=tol)
            if source[row, length:].count_nonzero():
                raise AssertionError("teacher leaked a feature or action into padding")
        valid = trace.local_ends[row] > 8
        end = trace.local_ends[row, valid] - 1
        prob = trace.upper_logp[row, valid].exp()
        prob = torch.where(trace.upper_full[row, valid], prob, 1 - prob)
        torch.testing.assert_close(prob, decoder.adjusted[end], atol=tol, rtol=0)
        torch.testing.assert_close(tape[0, end, 1] < prob, full[0, end], rtol=0, atol=0)
        observed = hidden[row:row+1, :length-8] @ table.T
        torch.testing.assert_close(observed.argmax(-1), logits.argmax(-1), atol=0, rtol=0)
        error = float((observed - logits).abs().max())
        if not error < tol:
            raise AssertionError(f"row {row} exceeded logit tolerance: {error}")
        errors.append(error)
    return dict(max_error=max(errors), teacher_passes=int(stats["teacher_passes"]))


class TestBatchedReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root = Path(__file__).parent
        cls.cfg = OmegaConf.load(root / "smoke.yaml")
        settings = OmegaConf.load(root.parent / "tul_stages/model.yaml")
        model = _model("full")
        model.backbone.schedule = CyclicSchedule(16, 6, 2, 16, 6)
        settings.design.input_width = model.cfg.d
        cls.model = stages.attach(model, settings, "learned_revision")
        _fill(cls.model)

    def setUp(self):
        m = self.model
        if hasattr(m, "forecast"):
            del m.forecast
        torch.manual_seed(self.cfg.test.adapter_seed)
        self.ids = torch.randint(m.cfg.vocab_size, (3, 49))
        self.draws = torch.rand(*self.ids.shape, 2)
        lengths = torch.tensor([49, 42, 19])
        self.keep = torch.arange(8, 49)[None] < lengths[:, None]
        m.eval()

    def test_cache_heterogeneous_rows_across_wrap_and_open_tail(self):
        # Row 0 crosses 16 full records. Row 1 leaves every post-seed
        # group open. Row 2 uses sampled closes and ends mid-pair.
        self.draws[0, :, 1] = 0
        self.draws[1, :, 1] = 1
        for arm in fc.GATES:
            with self.subTest(arm=arm):
                m = fc.attach(self.model, arm, self.cfg.adapter).eval()
                stats = check_live(m, self.ids, self.draws, self.keep,
                                   tol=self.cfg.test.fp32_tol)
                self.assertEqual(stats["teacher_passes"] == 0, arm == "encoder_gate")
                del m.forecast

    @torch.no_grad()
    def test_recompute_after_two_dependent_flips(self):
        # Put one draw strictly between the original and adjusted gates.
        # Then place the next draw between the outcomes conditional on the
        # two possible first decisions. A single extra pass cannot solve this.
        m = fc.attach(self.model, "forecast_aware", self.cfg.adapter).eval()
        x, u = self.ids[:2, :17], self.draws[:2, :17].clone()
        u[:, 9, 1] = 0
        on = checks.live(m, x[:1], u[:1], 8)[0]
        u[:, 9, 1] = 1
        off = checks.live(m, x[:1], u[:1], 8)[0]
        self.assertGreater(float((on.original[9] - on.adjusted[9]).abs()), 1e-5)
        self.assertGreater(float((on.adjusted[11] - off.adjusted[11]).abs()), 1e-5)
        u[0, 9, 1] = (on.original[9] + on.adjusted[9]) / 2
        u[0, 11, 1] = (on.adjusted[11] + off.adjusted[11]) / 2
        stats = check_live(m, x, u, self.keep[:2, :9], tol=self.cfg.test.fp32_tol)
        self.assertGreaterEqual(stats["teacher_passes"], 3)

    def test_suffix_mutation_and_training_gradients(self):
        m = fc.attach(self.model, "forecast_aware", self.cfg.adapter).eval()
        x, u, keep = self.ids[:, :19], self.draws[:, :19], self.keep[:, :11]
        with torch.no_grad():
            original, trace = batched.hidden(m, x, u, keep)
            changed = x.clone()
            changed[:, 13:] = (changed[:, 13:] + 1) % m.cfg.vocab_size
            alternate, after = batched.hidden(m, changed, u, keep)
            torch.testing.assert_close(original[:, :6], alternate[:, :6], atol=1e-5, rtol=0)
            self.assertTrue(torch.equal(trace.full[:, :13], after.full[:, :13]))
        m.train().zero_grad(set_to_none=True)
        evidence = batched.observe(m, x, u, keep)
        self.assertTrue(m.training)
        self.assertFalse(evidence.features.requires_grad)
        params = (m.forecast.input.weight, m.forecast.out.weight,
                  m.upper.boundary.weight, m.backbone.blocks[0].q_proj.weight)
        reference, ce, _ = fc.objective(m, x, u, keep)
        old = torch.autograd.grad(reference, params)
        loss, costs, _ = batched.objective(m, x, u, keep)
        torch.testing.assert_close(costs, ce, atol=0, rtol=0)
        torch.testing.assert_close(loss, reference, atol=1e-5, rtol=0)
        for grad, expected in zip(torch.autograd.grad(loss, params), old, strict=True):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().max()), 0)
            torch.testing.assert_close(grad, expected, rtol=1e-4, atol=1e-5)

    def test_training_autocast_does_not_detach_parameters(self):
        for arm in fc.GATES:
            with self.subTest(arm=arm):
                m = fc.attach(self.model, arm, self.cfg.adapter).train()
                m.zero_grad(set_to_none=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss, ce, _ = batched.objective(m, self.ids, self.draws, self.keep)
                self.assertTrue(torch.isfinite(ce).all())
                self.assertEqual(int(ce[~self.keep].count_nonzero()), 0)
                loss.backward()
                for p in (m.forecast.input.weight, m.forecast.out.weight,
                          m.upper.boundary.weight, m.backbone.blocks[0].q_proj.weight):
                    self.assertTrue(torch.isfinite(p.grad).all())
                    self.assertGreater(float(p.grad.abs().max()), 0)
                del m.forecast

    def test_refuses_other_interventions(self):
        m = fc.attach(self.model, "persistent_forecast", self.cfg.adapter).train()
        with self.assertRaisesRegex(ValueError, "forecast gate"):
            batched.observe(m, self.ids, self.draws, self.keep)
        self.assertTrue(m.training)


if __name__ == "__main__":
    unittest.main()
