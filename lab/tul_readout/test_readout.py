"""CPU tests with real Parcae attention, GDN2 and versioned cyclic feedback."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import unittest

from omegaconf import OmegaConf
import torch

from lxtul.pcalm.feedback import CyclicSchedule
from lxtul.tests.test_pcalm_detail import _model
from lxtul.tests.test_pcalm_mouth import _fill
from lab.tul_stages import model as stages
from . import model, checks, evaluate
from .cache import ReadoutDecoder


class TestReadout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        root = Path(__file__).parent
        cls.cfg = OmegaConf.merge(OmegaConf.load(root.parent/"tul_stages/stages.yaml"),
                                  OmegaConf.load(root.parent/"tul_stages/model.yaml"),
                                  OmegaConf.load(root/"readout.yaml"))
        cls.machines = {}
        d = cls.cfg.readout
        for arm in model.ARMS:
            m = _model("full")
            m.backbone.schedule = CyclicSchedule(16,6,2,16,6)
            d.key_dim, d.input_dim, d.mouth_dim = m.detail.head_dim, m.cfg.d, m.mouth.place_embedding.size(1)
            d.width = d.selector_width = 16
            cls.cfg.design.input_width = m.cfg.d
            stages.attach(m,cls.cfg,"fixed_pair")
            _fill(m)
            cls.machines[arm] = model.attach(m,arm,d).eval()

    def setUp(self):
        torch.manual_seed(4242)
        m = self.machines[model.POSITION]
        self.x = torch.randint(m.cfg.vocab_size,(3,81))
        self.u = torch.rand(*self.x.shape,2)
        self.keep = torch.arange(8,81)[None] < torch.tensor([81,65,38])[:,None]
        for m in self.machines.values():
            m.eval()

    def test_contract_counts_and_selection(self):
        cfg = OmegaConf.load(Path(__file__).with_name("readout.yaml")).readout
        costs = model.counts(cfg)
        self.assertEqual(costs["parameters"],cfg.added_params)
        self.assertEqual(cfg.parent_params+cfg.added_params,cfg.total_params)
        checks.paired(self.machines,self.x[:1],self.u[:1],self.cfg,initial=True)

    @torch.no_grad()
    def test_cross_wrap_all_positions_padding_and_short_prompt(self):
        for arm,m in self.machines.items():
            with self.subTest(arm=arm):
                capture = {}
                h,trace = model.hidden(m,self.x,self.u,self.keep,capture=capture)
                self.assertFalse(h[~self.keep].count_nonzero())
                for i,limit in enumerate((81,65,38)):
                    case = self.x[i:i+1,:limit]
                    draws = self.u[i:i+1,:limit]
                    _,logits,low,high,weights = checks.live(m,case,draws,8)
                    expected = h[i:i+1,:limit-8] @ m.embed.weight[:m.cfg.vocab_size].T
                    torch.testing.assert_close(logits,expected,rtol=0,atol=1e-4)
                    torch.testing.assert_close(weights,capture["weights"][i:i+1,:limit-8],rtol=0,atol=1e-5)
                    self.assertTrue(torch.equal(low,trace.local[i:i+1,:limit]))
                    self.assertTrue(torch.equal(high,trace.full[i:i+1,:limit]))
                # No row reaches the nominal input width. The last real
                # position starts a partial span after exactly 32 groups.
                short_keep = torch.arange(8,81)[None] < torch.tensor([65,42,28])[:,None]
                other,_ = model.hidden(m,self.x,self.u,short_keep)
                torch.testing.assert_close(other[short_keep],h[short_keep],atol=1e-4,rtol=0)
                self.assertFalse(other[~short_keep].count_nonzero())

    @torch.no_grad()
    def test_zero_output_exactly_recovers_original_decoder(self):
        for m in self.machines.values():
            original = m.readout.output.weight.clone()
            try:
                m.readout.output.weight.zero_()
                h, _ = model.hidden(m,self.x,self.u,self.keep)
                parent = stages.hidden(m,self.x,self.u,keep=self.keep)
                torch.testing.assert_close(h,parent,rtol=0,atol=1e-4)
            finally:
                m.readout.output.weight.copy_(original)

    @torch.no_grad()
    def test_expiry_and_public_cache(self):
        m = self.machines[model.COMMITMENT]
        x,u = self.x[:1,:16],self.u[:1,:16]
        decoder = ReadoutDecoder(m,8,8,capture=True)
        decoder.prefill(x[:,:8],u[:,:8])
        first = decoder.bb.prepared.clone()
        table = m.embed.weight[:m.cfg.vocab_size]
        for pos in range(8,12):
            decoder._decode(u[:,pos:pos+1],x[:,pos:pos+1],None,None,False,table)
            self.assertEqual(decoder.bb.length,(pos+1)//4)
            self.assertEqual(torch.equal(first,decoder.bb.prepared),pos != 11)
        self.assertGreater(decoder.cache_bytes(), decoder.bb.prepared.nbytes)
        self.assertTrue(torch.equal(decoder.weights[:,8:12].sum(-1).round(),torch.ones((1,4))))

    @torch.no_grad()
    def test_panel_has_correct_targets_and_slots(self):
        cfg = deepcopy(self.cfg)
        cfg.validation.prefix, cfg.validation.targets = 48,32
        cfg.validation.eval_batch = 2
        cfg.windows = 3
        key = model.COMMITMENT
        m = self.machines[key]
        x,u = self.x[:,:80],self.u[:,:80]
        arrays = {}
        def verify_mode():
            self.assertFalse(m.training)
        evaluate._domain(cfg,m,x,u,arrays,"web",verify_mode)
        keep = torch.ones_like(x[:,8:],dtype=torch.bool)
        h,_ = model.hidden(m,x,u,keep)
        logits = h[:,40:] @ m.embed.weight[:m.cfg.vocab_size].T
        expected = torch.nn.functional.cross_entropy(logits.flatten(0,1),x[:,48:].reshape(-1),
                                                     reduction="none")
        np.testing.assert_allclose(arrays["web_"+key].reshape(-1),expected.numpy(),atol=1e-5)
        self.assertEqual(arrays["web_"+key].shape,(3,4,8))
        cfg.documents = 1
        q = torch.tensor([34,34,38,38])
        indices = torch.tensor([0,1,2,0])
        evaluate._domain(cfg,m,x[indices],u[indices],arrays,"chain",verify_mode,q)
        expected = h[indices,q-8] @ m.embed.weight[:m.cfg.vocab_size].T
        np.testing.assert_array_equal(arrays["chain_"+key+"_ok"].reshape(-1),
                                      expected.argmax(-1)==x[indices,q])

    def test_after_midpoint_saved_loss_sign_and_repeats(self):
        cfg = deepcopy(self.cfg)
        cfg.windows,cfg.documents,cfg.validation.draws = 4,4,128
        arrays = {"web_bucket":np.tile([0,1,2,0],(4,8))}
        saving = np.tile([0.01,0.02,0.03,0.04],(4,4,2))
        arrays["web_"+model.POSITION] = 3+saving
        arrays["web_"+model.COMMITMENT] = np.full_like(saving,3.)
        for family in cfg.families:
            arrays[family+"_q"] = np.array([10,14,18,22])
            for name in model.ARMS:
                arrays[family+"_"+name] = np.ones((4,2,2))
                arrays[family+"_"+name+"_ok"] = np.ones((4,2,2),dtype=bool)
        result = evaluate.contrast(cfg,arrays,model.COMMITMENT,model.POSITION)
        np.testing.assert_allclose(result["web_loss_saved"],[.025]*3)
        np.testing.assert_allclose(result["after_midpoint"],[.035]*3)
        for i in range(4):
            slot = result["positions"][str(i+1)]
            np.testing.assert_allclose(slot["web_loss_saved"],[(i+1)/100]*3)
            self.assertEqual(slot["repeated_pair_frequency"],float(i in (0,3)))

    def test_all_new_projections_receive_gradients(self):
        for key,m in self.machines.items():
            with self.subTest(arm=key):
                m.train().zero_grad(set_to_none=True)
                with torch.autocast("cpu",dtype=torch.bfloat16):
                    loss,ce,stats = model.objective(m,self.x,self.u,self.keep)
                self.assertFalse(ce[~self.keep].count_nonzero())
                self.assertEqual(int(stats["n_scored"]),int(self.keep.sum()))
                loss.backward()
                for name,p in checks.watch(m).items():
                    self.assertIsNotNone(p.grad,name)
                    self.assertTrue(torch.isfinite(p.grad).all(),name)
                    self.assertGreater(float(p.grad.abs().amax()),0,name)


if __name__ == "__main__":
    unittest.main()
