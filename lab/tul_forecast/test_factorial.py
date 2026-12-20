"""The same local correction must expose exactly the requested gradient paths."""
import unittest
import torch
from . import factorial, test_local


class TestFreeze(unittest.TestCase):
    def test_effective_gradient_paths(self):
        frozen_ref = None
        for name in factorial.ARMS:
            case = test_local.TestLocal
            torch.manual_seed(103)
            case.setUpClass()
            fixture = case()
            fixture.setUp()
            m = factorial.attach(fixture.m, name, fixture.cfg.adapter).train()
            loss, costs, _, low, high = factorial.Factorial.objective(
                None, m, fixture.x, fixture.u, fixture.keep, {})
            if frozen_ref is None:
                frozen_ref = (costs,low,high)
            for ref,actual in zip(frozen_ref,(costs,low,high),strict=True):
                torch.testing.assert_close(actual,ref,atol=0,rtol=0)
            loss.backward()
            for key,module in (("table",m.embed),("encoders",m.lower),("encoders",m.upper)):
                params = list(module.parameters())
                active = name in ("train_both","train_"+key)
                self.assertTrue(all(p.requires_grad==active for p in params))
                if active:
                    self.assertTrue(any(p.grad is not None and p.grad.abs().max()>0 for p in params))
                else:
                    self.assertTrue(all(p.grad is None for p in params))
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(m.forecast.out.weight.grad.abs().max()),0.)

    def test_reject_unknown_arm(self):
        with self.assertRaisesRegex(ValueError, "unknown freeze"):
            factorial.attach(None,"wrong",None)
