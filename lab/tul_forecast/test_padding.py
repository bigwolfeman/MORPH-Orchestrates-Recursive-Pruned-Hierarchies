"""Verify all encoder controls on a batch with no full-width row."""
import unittest
import torch
from torch.nn.functional import pad
from . import batched, bounded, forecast, local, test_batched, test_local


class PaddedEncoders(unittest.TestCase):
    @torch.no_grad()
    def test_unavailable_group_slots(self):
        fixture = test_batched.TestBatchedReplay
        fixture.setUpClass()
        data = fixture()
        data.setUp()
        m = data.model
        ids = pad(data.ids, (0, 328-data.ids.shape[1]))
        u = pad(data.draws, (0,0,0,328-data.ids.shape[1]))
        keep = pad(data.keep, (0,328-data.ids.shape[1]),value=False)
        forecast.attach(m, "encoder_gate", data.cfg.adapter).eval()
        # Compare all valid predictions to independent incremental execution.
        test_batched.check_live(m, ids, u, keep, tol=data.cfg.test.fp32_tol)
        for observe in (batched.observe, lambda *args:bounded.observe(*args,limit=4)[0]):
            short = observe(m,data.ids,data.draws,data.keep)
            long = observe(m,ids,u,keep)
            for a,b in zip(short,long,strict=True):
                torch.testing.assert_close(a,b[:,:a.size(1)],rtol=0,atol=0)
                self.assertEqual(int(b[:,a.size(1):].count_nonzero()),0)
        del m.forecast
        local.attach(m,local.ENCODER,data.cfg.adapter).eval()
        test_local.check_live(m,ids,u,keep,tol=data.cfg.test.fp32_tol)
