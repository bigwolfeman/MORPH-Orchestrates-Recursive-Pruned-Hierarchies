"""Functional checks for the pinned MuonAdamW state transfer on CPU."""
import copy
import unittest

import torch
from torch import nn
from omegaconf import OmegaConf
from lxtul.build import make_optimizer
from .inherit import inherit


class TestInheritance(unittest.TestCase):
    def setUp(self):
        self.recipe = OmegaConf.create({"optimizer": {"lr": 0.002, "muon_lr": 0.002}})
        self.model = nn.Sequential(nn.Linear(4, 3), nn.Linear(4, 3), nn.Linear(3, 4))
        self.opt = make_optimizer(self.model, self.recipe)
        # Distinct gradients give same-shaped parameters distinguishable histories.
        for index,p in enumerate(self.model.parameters(), 1):
            p.grad = torch.arange(1, p.numel()+1).view(p.shape).float() * index
        for group in self.opt.param_groups:
            group["lr"] = 0.0003
        with torch.compiler.set_stance("force_eager"):
            self.opt.step()
        self.saved = self.opt.state_dict()
        self.child = copy.deepcopy(self.model)
        self.child.forecast = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 4), nn.Linear(5, 2))

    def test_transfer_and_step(self):
        reference = copy.deepcopy(self.saved)
        opt = inherit(self.child,self.recipe,self.saved)
        for parent,group in zip(self.opt.param_groups,opt.param_groups):
            self.assertEqual(group["lr"],parent["lr"])
            n = len(parent["params"])
            if parent["kind"] == "muon":
                old = self.opt.state[parent["params"][0]]
                new = opt.state[group["params"][0]]
                for key in ("m","v"):
                    torch.testing.assert_close(new[key][:n],old[key],rtol=0,atol=0)
                    self.assertEqual(new[key].size(0), n+1)
                    self.assertEqual(new[key][n:].count_nonzero().item(),0)
            else:
                for p,q in zip(parent["params"], group["params"]):
                    torch.testing.assert_close(self.opt.state[p], opt.state[q], rtol=0,atol=0)
                for q in group["params"][n:]:
                    self.assertNotIn(q,opt.state)
        self.assertNotIn(self.child.forecast[2].weight,opt.state)
        before = [p.detach().clone() for p in self.child.forecast.parameters()]
        for p in self.child.parameters():
            p.grad = torch.ones_like(p)
        with torch.compiler.set_stance("force_eager"):
            opt.step()
        self.assertEqual(self.saved["param_groups"],reference["param_groups"])
        torch.testing.assert_close(self.saved["state"],reference["state"],rtol=0,atol=0)
        self.assertEqual(opt.state[self.child[0].bias]["step"],2)
        self.assertEqual(opt.state[self.child.forecast[0].bias]["step"],1)
        for p,old in zip(self.child.forecast.parameters(),before,strict=True):
            self.assertFalse(torch.equal(old,p))
        for p in self.model.parameters():
            p.grad = torch.ones_like(p)
        with torch.compiler.set_stance("force_eager"):
            self.opt.step()
        for name,p in self.model.named_parameters():
            torch.testing.assert_close(self.child.get_parameter(name),p,rtol=0,atol=0)

    def test_reject_swapped_ids(self):
        order = self.saved["param_groups"][1]["params"]
        order.reverse()
        with self.assertRaisesRegex(ValueError, "order"):
            inherit(self.child,self.recipe,self.saved)

    def test_reject_bad_stack(self):
        owner = self.saved["param_groups"][1]["params"][0]
        self.saved["state"][owner]["v"] = self.saved["state"][owner]["v"][:1]
        with self.assertRaisesRegex(ValueError,"moment mismatch"):
            inherit(self.child,self.recipe,self.saved)

    def test_reject_missing_counter(self):
        owner = self.saved["param_groups"][0]["params"][0]
        del self.saved["state"][owner]["step"]
        with self.assertRaisesRegex(ValueError,"AdamW"):
            inherit(self.child,self.recipe,self.saved)
