"""Independent checks for the document-paired policy gradient estimator."""
import itertools
from types import SimpleNamespace
import unittest

import torch

from lab.tul_forecast.paired import advantages, policy_loss


class TestPairedCredit(unittest.TestCase):
    def setUp(self):
        # Scored targets 8, 9 and 10. The second document ends at target 9.
        self.keep = torch.tensor([[True, True, True], [True, True, False]])
        self.ce = torch.tensor([[[1., 4., 8.], [2., 7., 3.]],
                                [[3., 9., 999.], [1., 5., 888.]]], requires_grad=True)

    def test_future_cost_and_padding(self):
        # At token 8 the first sibling costs 4+8 and the other 7+3.
        # At token 9, only the difference between 8 and 3 is in the future.
        expected = {
            True: [[[2., 5., 0.], [-2., -5., 0.]], [[4., 0., 0.], [-4., 0., 0.]]],
            # At token 8 the other document's second-target mean is 7.
            # There are no peers left at target 10, so use a zero baseline.
            False: [[[5., 8., 0.], [3., 3., 0.]], [[3.5, 0., 0.], [-0.5, 0., 0.]]],
        }
        for sibling, values in expected.items():
            got = advantages(self.ce, self.keep, sibling=sibling)
            self.assertFalse(got.requires_grad)
            self.assertEqual(got[:, :, :8].count_nonzero().item(), 0)
            torch.testing.assert_close(got[:, :, 8:], torch.tensor(values), rtol=0, atol=0)

    def test_baseline_isolation(self):
        same = self.ce[:, :1].expand_as(self.ce)
        self.assertEqual(advantages(same, self.keep, sibling=True).count_nonzero().item(), 0)
        changed = self.ce.detach().clone()
        changed[0, 1, 1] += 20
        for sibling in (False, True):
            diff = (advantages(changed, self.keep, sibling=sibling)
                    - advantages(self.ce, self.keep, sibling=sibling))
            expected = torch.zeros_like(diff)
            expected[0, 1, 8] = 20
            if sibling:
                expected[0, 0, 8] = -20
            else:
                expected[1, :, 8] = -10
            torch.testing.assert_close(diff, expected, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            advantages(self.ce[:1], self.keep[:1], sibling=False)

    def test_two_policy_clocks_and_detached_rewards(self):
        design = SimpleNamespace(policy_weight=0.25, return_scale=2.)
        low = torch.zeros(4, 11, requires_grad=True)
        high = torch.zeros(4, 4, requires_grad=True)
        ends = torch.tensor([[8, 9, 10, 11], [8, 10, 0, 0], [8, 9, 0, 0], [8, 10, 0, 0]])
        trace = SimpleNamespace(local_ends=ends, local_logp=low, upper_logp=high)
        policy_loss(trace, self.ce, self.keep, design, sibling=True).backward()
        # Scale by 0.25 / (2 * 10 valid targets across both trajectories).
        coeff = 0.25 / 20
        expected = torch.zeros_like(low)
        expected[:, 8:10] = torch.tensor([[2., 5.], [-2., -5.], [4., 0.], [-4., 0.]])
        torch.testing.assert_close(low.grad, expected * coeff)
        torch.testing.assert_close(high.grad, torch.tensor(
            [[0., 2., 5., 0.], [0., -5., 0., 0.], [0., 4., 0., 0.], [0., 0., 0., 0.]]) * coeff)
        self.assertIsNone(self.ce.grad)

    def test_both_estimators_match_exact_bernoulli_gradient(self):
        # One action at token 8, with distinct costs at target 9. Enumerate
        # all sixteen possible combinations of four independent draws.
        design = SimpleNamespace(policy_weight=1., return_scale=1.)
        logit = torch.tensor([-0.4, 0.8], dtype=torch.float64, requires_grad=True)
        costs = torch.tensor([[3., 1.], [1., 5.]], dtype=torch.float64)
        p = logit.sigmoid()
        expected = p * (1-p) * (costs[:, 1] - costs[:, 0]) / 4
        keep = torch.ones(2, 2, dtype=torch.bool)
        for sibling in (False, True):
            mean = torch.zeros_like(logit)
            for pattern in itertools.product((0, 1), repeat=4):
                bits = torch.tensor(pattern).reshape(2, 2)
                prob = torch.where(bits.bool(), p[:, None], 1 - p[:, None])
                ce = torch.stack((torch.zeros_like(prob), costs.gather(1, bits)), dim=-1)
                low = torch.nn.functional.pad(prob.log().reshape(4, 1), (8, 1))
                trace = SimpleNamespace(local_logp=low, upper_logp=low[:, :1],
                                        local_ends=torch.zeros(4, 1, dtype=torch.long))
                loss = policy_loss(trace, ce, keep, design, sibling=sibling)
                grad, = torch.autograd.grad(loss, logit, retain_graph=True)
                mean += prob.detach().prod() * grad
            torch.testing.assert_close(mean, expected, atol=1e-14, rtol=1e-14)


if __name__ == "__main__":
    unittest.main()
