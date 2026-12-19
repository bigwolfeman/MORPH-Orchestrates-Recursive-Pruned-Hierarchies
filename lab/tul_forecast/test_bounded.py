"""Exercise the production pass cap and the numerical-audit branch together."""
import unittest

import torch

from . import bounded, forecast, test_batched


class BoundedReplay(unittest.TestCase):
    @torch.no_grad()
    def test_one_pass_and_independent_measurement(self):
        fixture = test_batched.TestBatchedReplay
        fixture.setUpClass()
        data = fixture()
        data.setUp()
        m = forecast.attach(data.model, "forecast_aware", data.cfg.adapter).eval()
        ids, u, keep = data.ids, data.draws, data.keep
        # Flip a real decision on the first forecast pass. The second
        # pass must run to count disagreements even with a cap of one.
        d = test_batched.checks.live(m,ids[:1],u[:1],8)[0]
        u[0,9,1] = (d.original[9]+d.adjusted[9])/2
        short, report = bounded.observe(m,ids,u,keep,limit=1)
        audit, longer = bounded.observe(m,ids,u,keep,limit=1,diagnose=True)
        self.assertGreater(report["changes"][0], 0)
        self.assertEqual(report["observed_passes"],2)
        self.assertEqual(report["passes"],1)
        self.assertEqual(report["residual"],longer["changes"][1])
        self.assertEqual(report["eligible"],int((keep.sum(1)//2).sum()))
        self.assertEqual(report["residual_rate"],report["residual"]/report["eligible"])
        for a,b in zip(short,audit,strict=True):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
