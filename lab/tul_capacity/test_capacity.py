"""Single-thread CPU checks of layout, position extension and the actual training math."""
import unittest

import numpy as np
from omegaconf import OmegaConf
import parcae_lm
import torch

from lab.tul_stages import model as stages
from lxtul.pcalm import ar_train
from lxtul.pcalm.ar_cache import FlatDecoder
from lxtul.pcalm.feedback import CyclicSchedule
from lxtul.tests.test_pcalm_detail import _model
from lxtul.tests.test_pcalm_mouth import _fill

from . import compare, data, fork, step, train


class TestCapacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = OmegaConf.load(fork.HERE/"data.yaml")
        torch.manual_seed(12)
        m = _model("full")
        m.backbone.schedule = CyclicSchedule(16,6,2,16,6)
        settings = OmegaConf.load(fork.HERE.parent/"tul_stages/model.yaml")
        settings.design.input_width = m.cfg.d
        cls.model = stages.attach(m, settings, "twice_learned")
        _fill(cls.model)

    def test_period_and_partial_period(self):
        src = data.schedule(self.cfg)
        self.assertEqual(int((src == -1).sum()), 768)
        self.assertTrue((src[1::2] == -1).all())
        actual = src[src >= 0]
        for group in actual[:-4].reshape(-1, 14):
            np.testing.assert_array_equal(np.bincount(group), [4,4,2,4])
        rng = np.random.default_rng(self.cfg.schedule_seed)
        pattern = np.repeat(np.arange(4), [4,4,2,4])
        for _ in range(19):
            final = rng.permutation(pattern)
        np.testing.assert_array_equal(actual[-4:], final[:4])

    def test_same_words_labels_draws_and_no_reset_on_compacted_padding(self):
        words = np.arange(8192, dtype=np.uint16).reshape(1,2,4096)
        lengths = np.array([[[1024]*4,[12,27,512,1023]]],dtype=np.uint16)
        source = np.array([[-1,2]],dtype=np.int8)
        stream = words, lengths, source
        expected = data.exposure(*stream)
        self.assertEqual(expected["scored"], int(lengths.sum())-64)
        self.assertEqual(expected["web_scored"], 4064)
        recipe = OmegaConf.create(dict(training=dict(length=1024),device="cpu",policy=dict(seed=7)))
        short = step.batch(recipe,stream,0)
        recipe.training.length = 4096
        long = step.batch(recipe,stream,0)
        self.assertTrue(torch.equal(short.ids[:,8:][short.score], long.ids[:,8:][long.score]))
        self.assertTrue(torch.equal(short.tape[:,8:][short.score], long.tape[:,8:][long.score]))
        self.assertEqual(int(long.ids[1,12]), 4096+1024)
        self.assertTrue(long.valid[1,4:12].all())
        self.assertFalse(long.score[1,4:12].any())
        self.assertTrue(long.score[1,12])
        self.assertTrue(torch.equal(long.ids[0], torch.arange(4096)))
        self.assertTrue(long.valid[0].all())
        self.assertEqual(int((long.valid & ~long.score).sum()), 48)
        self.assertFalse(long.valid[1, int(lengths[0,1].sum())-8:].any())

    def test_real_tul_gradients_actions_and_causal_unscored_context(self):
        m = self.model.train()
        fork.extend(m, "twice_learned", 4096)
        x = torch.randint(m.cfg.vocab_size, (2, 45))
        keep = torch.arange(8,45)[None] < torch.tensor([45,29])[:,None]
        draws = torch.rand(*x.shape,2)
        b = step.Batch(x, keep, keep, torch.tensor([True,False]), draws)
        with torch.compiler.set_stance("force_eager"):
            m.zero_grad(set_to_none=True)
            ref, ce, _ = stages.objective(m,x,draws,keep)
            ref.backward()
            expected = step._gradients(m)
            m.zero_grad(set_to_none=True)
            actual, values, trace = step.forward("twice_learned",m,b)
            actual.backward()
            self.assertEqual(step._gradients(m), expected)
            torch.testing.assert_close(ce,values,rtol=0,atol=0)
            torch.testing.assert_close(ref,actual,rtol=0,atol=0)
            score = keep.clone()
            score[:, 8:16] = False
            cost,masked,other = step.forward("twice_learned",m,b._replace(score=score))
            self.assertTrue(torch.equal(trace.local,other.local) and torch.equal(trace.full,other.full))
            self.assertTrue(torch.equal(masked[score],ce[score]))
            self.assertFalse(masked[~score].count_nonzero())
            self.assertTrue(torch.isfinite(cost))
            self.assertEqual(int(other.stats["n_scored"]), int(score.sum()))

    @torch.no_grad()
    def test_max_legal_records_and_open_tail(self):
        m = self.model.eval()
        ids = torch.randint(m.cfg.vocab_size, (2,4096))
        draws = torch.zeros(*ids.shape,2)
        draws[1].fill_(1)
        plan = stages.plan(m,ids,draws)
        self.assertEqual(int(plan.full[0].sum()),4090)
        self.assertEqual(int(plan.ends[0,4089]),4096)
        self.assertEqual(plan.ends.size(1),4096)
        self.assertEqual(int(plan.full[1].sum()),2)
        self.assertFalse(plan.ends[1,2:].count_nonzero())

    def test_flat_rotary_table_cache_and_gradients(self):
        cfg = parcae_lm.create_config("gpt-small-140m", n_embd=64, num_attention_heads=2,
                num_key_value_heads=2, intermediate_size=128, n_layer=2,
                vocab_size=50, block_size=1280, use_fused_head=False)
        model = cfg.construct_model(gradient_checkpointing=False)
        ids = torch.randint(50,(2,39))
        valid = torch.ones_like(ids[:,8:],dtype=torch.bool)
        b = step.Batch(ids,valid,valid,torch.tensor([True,False]),torch.rand(*ids.shape,2))
        before = model.freqs_cis.clone()
        ref = ar_train.hidden(model,ids)
        loss, costs, _ = step.forward("flat14",model,b)
        loss.backward()
        original = step._gradients(model)
        model.zero_grad(set_to_none=True)
        fork.extend(model,"flat14",4096)
        self.assertTrue(torch.equal(model.freqs_cis[:,:1280],before))
        self.assertEqual(model.freqs_cis.size(1),4096)
        self.assertFalse(torch.equal(model.freqs_cis[:,4095],before[:,0]))
        self.assertTrue(torch.equal(ref, ar_train.hidden(model,ids)))
        new, after, _ = step.forward("flat14",model,b)
        new.backward()
        self.assertEqual(step._gradients(model),original)
        self.assertTrue(torch.equal(costs,after))
        with torch.no_grad():
            cache = FlatDecoder(model.eval(),1,4096,50)
            self.assertEqual(cache.capacity, 4096)
            self.assertTrue(torch.isfinite(ar_train.hidden(model,torch.randint(50,(1,4096)))[:,-1]).all())

    def test_pair_uses_same_retained_updates(self):
        short = [dict(seconds=1., paused=i==43, warmup=i<32, step=12001+i,
                      targets=8056, web_targets=4064) for i in range(512)]
        long = [dict(r, seconds=2., paused=i==87) for i,r in enumerate(short)]
        short[87]["seconds"] = 1e5
        summary = compare.throughput(short,long)
        self.assertEqual(summary["included"],478)
        self.assertEqual(summary["ratio"],0.5)
        self.assertFalse(summary["meets_target"])
        for row in long[:400]:
            row["paused"] = True
        self.assertIsNone(compare.throughput(short,long)["ratio"])
        long[-1]["targets"] -= 1
        with self.assertRaisesRegex(ValueError,"exposure"):
            compare.throughput(short,long)

    def test_warmup_and_pause_exclusions(self):
        cfg = OmegaConf.load(fork.HERE/"train.yaml")
        rows = [dict(seconds=2., region_ms=dict(decoder=30.), paused=i==43, warmup=i<32,
                     targets=8056, web_targets=4064) for i in range(512)]
        history = dict(memory=[dict(peak_allocated=500,peak_reserved=512,min_free=1024)])
        result = train.summarize(cfg,rows,history)
        self.assertEqual(result["retained"],479)
        self.assertEqual(result["pause_excluded"],1)
        self.assertEqual(result["steady_tps"],4096.)
        self.assertAlmostEqual(result["mean_region_ms"]["decoder"],30.)


if __name__ == "__main__":
    unittest.main()
