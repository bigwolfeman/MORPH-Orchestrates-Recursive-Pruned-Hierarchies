"""CPU contracts for rejecting frozen optimizer rows and preserving live ones."""
import copy
import unittest

import torch
from torch import nn
from omegaconf import OmegaConf
from lxtul.build import make_optimizer
from .local_inherit import freeze, inherit


class LocalInheritance(unittest.TestCase):
    def setUp(self):
        self.recipe = OmegaConf.create({"optimizer": {"lr": 0.002, "muon_lr": 0.002}})
        m = nn.Module()
        m.embed = nn.Embedding(7, 3)
        m.mouth = nn.Module()
        m.mouth.embed = m.embed
        # One Muon stack loses its owner and an interior row. Another
        # vanishes entirely. Two new rows share shapes with old matrices.
        m.lower = nn.Sequential(nn.Linear(4, 3), nn.Linear(2, 6))
        m.first = nn.Linear(4, 3)
        m.upper = nn.Sequential(nn.Linear(4, 3), nn.Linear(5, 4))
        m.second = nn.Linear(4, 3)
        opt = make_optimizer(m, self.recipe)
        for i, p in enumerate(m.parameters(), 1):
            p.grad = torch.arange(1, p.numel()+1).view_as(p).float() * i
        with torch.compiler.set_stance("force_eager"):
            opt.step()
        self.parent = opt.state_dict()
        self.m = m
        m.forecast = nn.Sequential(nn.Linear(4, 3), nn.Linear(5, 4), nn.Linear(3, 2))

    def test_preserve_and_resume(self):
        parent = copy.deepcopy(self.parent)
        m = freeze(self.m)
        old = {p: p.detach().clone() for mod in (m.embed, m.lower, m.upper) for p in mod.parameters()}
        opt = inherit(m, self.recipe, self.parent)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in old))
        self.assertEqual({p for g in opt.param_groups for p in g["params"]}, set(m.parameters())-old.keys())
        stack = parent["state"][parent["param_groups"][1]["params"][0]]
        for key in ("m", "v"):
            actual = opt.state[m.first.weight][key]
            self.assertTrue(torch.equal(actual[:2], stack[key][[1, 3]]))
            self.assertEqual(actual[2].count_nonzero().item(), 0)
            self.assertEqual(opt.state[m.forecast[1].weight][key].count_nonzero().item(), 0)
        self.assertNotIn(m.forecast[2].weight, opt.state)
        self.assertNotIn(m.forecast[0].bias, opt.state)
        self.assertEqual(opt.state[m.first.bias]["step"], 1)

        def step(model, optimizer):
            optimizer.zero_grad(set_to_none=True)
            sum(p.sum() for p in model.parameters()).backward()
            with torch.compiler.set_stance("force_eager"):
                optimizer.step()

        before = m.forecast[0].weight.detach().clone()
        step(m, opt)
        self.assertFalse(torch.equal(before, m.forecast[0].weight))
        self.assertEqual(opt.state[m.first.bias]["step"], 2)
        self.assertEqual(opt.state[m.forecast[0].bias]["step"], 1)
        child = freeze(copy.deepcopy(m))
        resumed = make_optimizer(child, self.recipe)
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        step(child, resumed)
        step(m, opt)
        torch.testing.assert_close(m.state_dict(), child.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(opt.state_dict()["state"], resumed.state_dict()["state"], rtol=0, atol=0)
        self.assertTrue(all(torch.equal(p, old[p]) and p.grad is None for p in old))
        torch.testing.assert_close(parent["state"], self.parent["state"], rtol=0, atol=0)

    def test_bad_checkpoint_keeps_model_frozen(self):
        freeze(self.m)
        del self.parent["state"][self.parent["param_groups"][1]["params"][0]]
        with self.assertRaisesRegex(ValueError, "invalid Muon group"):
            inherit(self.m, self.recipe, self.parent)
        for mod in (self.m.embed, self.m.lower, self.m.upper):
            self.assertTrue(all(not p.requires_grad for p in mod.parameters()))

    def test_wrong_freeze(self):
        with self.assertRaisesRegex(ValueError, "call freeze"):
            inherit(self.m, self.recipe, self.parent)
        self.m.first.weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "unexpected frozen"):
            freeze(self.m)

    def test_untied_embedding(self):
        self.m.mouth.embed = copy.deepcopy(self.m.embed)
        with self.assertRaisesRegex(ValueError, "shared"):
            freeze(self.m)
