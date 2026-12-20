"""Exercise the exact CUDA graph bodies eagerly on a single CPU thread.

These tests prove state-transition equivalence on CPU, not CUDA capture.
"""
from pathlib import Path
from types import SimpleNamespace
import unittest

from omegaconf import OmegaConf
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from lab.tul_stages import model as stages
from lab.tul_stages.cache import StageDecoder
from lxtul.pcalm.feedback import CyclicSchedule
from lxtul.tests.test_pcalm_detail import _model
from lxtul.tests.test_pcalm_mouth import _fill
from .stage_graph import StageGraph, _Bounds, _StageBodies


class TestStageBodies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        prev = torch.are_deterministic_algorithms_enabled()
        cls.addClassCleanup(torch.use_deterministic_algorithms, prev)
        torch.use_deterministic_algorithms(True)
        root = Path(__file__).resolve().parents[1]
        cls.settings = OmegaConf.load(root / "tul_stages/model.yaml")
        m = _model("full")
        m.backbone.schedule = CyclicSchedule(16, 6, 2, 16, 6)
        cls.settings.design.input_width = m.cfg.d
        cls.m = stages.attach(m, cls.settings, "twice_learned")
        _fill(cls.m)
        cls.m.eval()
        with torch.no_grad():
            rng = torch.Generator().manual_seed(423)
            for layer in (m.lower, m.upper):
                layer.boundary.weight.normal_(generator=rng, std=.045)

    def data(self, variant, p, n, rows=3):
        self.m.variant = self.settings.variants[variant]
        rng = torch.Generator().manual_seed(419)
        prompts = torch.randint(self.m.cfg.vocab_size, (rows,p), generator=rng)
        tapes = torch.rand(rows,p+n,2,generator=rng)
        return prompts, tapes

    @staticmethod
    def equal(left, right):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    def compare(self, state, prompt, draws, n, seed=1621):
        p = state.prefix
        dec = StageDecoder(self.m, p, n)
        expected = dec.generate(prompt, draws=draws[:,:p+n], rng=torch.Generator().manual_seed(seed))
        state.prompt.copy_(prompt)
        state.draws.copy_(draws)
        state.rng.manual_seed(seed)
        actual = state._generate(n)
        self.equal(actual, expected)
        self.equal(state.local, dec.local)
        self.equal(state.full, dec.full)
        self.assertEqual(state.length, int(state.full.sum()))
        self.assertEqual(state.local_count, int(state.local.sum()))
        for key in ("length","local_count","cursor","last_local","last_full_rank","open_tokens","open_groups"):
            self.assertEqual(getattr(state,key), getattr(dec,key))
        self.assertEqual(state.bb.end, dec.bb.end)
        self.assertEqual(state.bb.detail.length, dec.bb.detail.length)
        self.assertEqual(state.mouth._place, dec.mouth._place)
        expected_reads = int(dec.learn_local)*n + int(dec.learn_full)*int(dec.local[:,p:].sum())
        self.assertEqual(state.host_branches, expected_reads)
        self.assertGreaterEqual(state.cache_bytes(), dec.bb.cache_bytes()+dec.bb.detail.cache_bytes())
        # The final observation matters even if the caller requests no
        # more words. Compare all published versions and live state.
        self.equal(state.bb._kv[..., :dec.length, :], dec.bb._kv[..., :dec.length, :])
        self.equal(state.bb.detail.storage[:, :, :dec.bb.end], dec.bb.detail.storage[:, :, :dec.bb.end])
        self.equal(state.bb.detail.tail, dec.bb.detail.tail)
        for key in ("lower_state","upper_state","modulation","base","condition"):
            self.equal(getattr(state.decoder,key),getattr(dec,key))
        pending = dec.cursor-dec.bb.end
        self.equal(state.decoder.pending[:,:pending], dec.pending[:,:pending])
        if dec.mouth._place >= 0:
            for left,right in zip(state.mouth.layers, dec.mouth.layers, strict=True):
                self.equal(left.state,right.state)
                self.equal(left.history,right.history)
        return actual.clone()

    def state(self, prompts, tapes):
        p = prompts.size(1)
        n = tapes.size(1)-p
        state = _StageBodies(self.m,p,n,prompts[:1],None,draws=tapes[:1],
                             rng=torch.Generator(),panel=prompts,panel_draws=tapes[:,:p])
        StageGraph._prime(state)
        return state

    @torch.no_grad()
    def test_graph_boundaries_keep_addresses_and_have_no_scalar_reads(self):
        class NoHostRead(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.nonzero.default):
                    raise AssertionError(f"host synchronization in graph body: {func}")
                return func(*args, **(kwargs or {}))

        class Watched(_StageBodies):
            def _body(self, operation, key):
                with NoHostRead():
                    super()._body(operation, key)

        def addresses(s):
            d, bb, mouth = s.decoder, s.bb, s.mouth
            tensors = [d.ids, d.pending, d.local, d.full, bb._kv, bb._live, bb.final_state,
                       bb.detail.storage, bb.detail.tail, mouth.cond]
            for layer in mouth.layers:
                tensors += [layer.state, layer.history]
            tensors += [v for v in vars(s).values() if torch.is_tensor(v)]
            return [t.data_ptr() for t in tensors]

        with torch.autocast("cpu",dtype=torch.bfloat16):
            x, u = self.data("twice_learned", 25, 11)
            u[0].zero_()
            u[1].fill_(1.)
            u[2,:,0].zero_()
            u[2,:,1].fill_(1.)
            u[2,13::5,1].zero_()
            s = Watched(self.m,25,11,x[:1],None,draws=u[:1],rng=torch.Generator(),
                        panel=x,panel_draws=u[:,:25])
            StageGraph._prime(s)
            before = addresses(s)
            for i in (0,1,2,0):
                self.compare(s,x[i:i+1],u[i:i+1],11)
                self.assertEqual(before,addresses(s))

    @torch.no_grad()
    def test_each_policy_seeded_sampling_and_reuse(self):
        for precision in (False,True):
            for arm in ("learned_revision","twice_learned","fixed_pair","learned_group"):
                with self.subTest(arm=arm,bf16=precision), torch.autocast("cpu",dtype=torch.bfloat16,enabled=precision):
                    prompts,tapes = self.data(arm, 27, 13)
                    state = self.state(prompts,tapes)
                    row = 1
                    first = self.compare(state,prompts[row:row+1],tapes[row:row+1],7)
                    self.compare(state,prompts[:1],tapes[:1],13,seed=18)
                    longer = self.compare(state,prompts[row:row+1],tapes[row:row+1],13)
                    self.equal(first,longer[:,:7])

    @torch.no_grad()
    def test_terminal_append_mixed_prefix_and_wrap(self):
        # Prompt ends 1, 2 or 3 words into a detail tile. Its final
        # record rank is already beyond one cyclic sweep.
        for p in (25,26,27):
            prompts,u = self.data("twice_learned",p,19)
            u[0].zero_()
            u[1].fill_(1.)
            u[1,-1].zero_()
            u[2,:p-2].zero_()
            u[2,p-2:,0].zero_()
            u[2,p-2:,1].fill_(1.)
            state = self.state(prompts,u)
            for i in (0,1,2,0):
                self.compare(state,prompts[i:i+1],u[i:i+1],19)
            self.assertTrue(state.full[0,-1])
            self.assertEqual(state.bb.end,p+19)

    @torch.no_grad()
    def test_long_open_tail_and_first_word(self):
        prompts,u = self.data("twice_learned",8,37)
        u.fill_(1.)
        u[1,:,0].zero_()
        u[2,8].zero_()
        u[2,10:22].zero_()
        u[2,22:31,0].zero_()
        state = self.state(prompts,u)
        for i in (2,1,0):
            for n in (1,37):
                self.compare(state,prompts[i:i+1],u[i:i+1],n)
        self.assertEqual(state.open_tokens,37)
        self.assertEqual(state.length,2)

    @torch.no_grad()
    def test_prefix_bounds_reject_unseen_shape(self):
        prompt,u = self.data("twice_learned",31,4,1)
        u.zero_()
        state = self.state(prompt,u)
        state.draws[:,:31].fill_(1.)
        with self.assertRaisesRegex(ValueError,"outside captured bank"):
            state._generate()

    @torch.no_grad()
    def test_4k_request_narrow_blocks(self):
        with torch.autocast("cpu",dtype=torch.bfloat16):
            prompts, draws = self.data("twice_learned", 3840, 256, rows=1)
            state = self.state(prompts,draws)
            short = self.compare(state,prompts,draws,128)
            long = self.compare(state,prompts,draws,256)
            self.equal(short,long[:,:128])
            self.assertEqual(state.cursor,4096)
            self.assertEqual(state.capture_counts["core"],256)
            self.assertGreater(state.length,16)

    def test_long_context_shape_bound(self):
        # 4K input plus 256 emitted. Full rank is unrelated to raw
        # token position. A known prefix need not reserve 4352 ranks.
        obj = SimpleNamespace(prefix=4096,outputs=256,
                              decoder=SimpleNamespace(total=4352,learn_local=True,learn_full=True),
                              bounds=_Bounds(970,1030,18,9))
        shapes = _StageBodies._families(obj)
        self.assertEqual(shapes["core"],range(970,1286))
        self.assertEqual(shapes["finish"],range(4097,4353))
        self.assertIn(274,shapes["pack"])
        self.assertIn(265,shapes["upper"])
        self.assertIn(276,shapes["detail"])


if __name__ == "__main__":
    unittest.main()
