import unittest

import torch

from utils.view_uncertainty import estimate_dc_variance, predictive_score


class DiagonalUncertaintyTests(unittest.TestCase):
    def test_known_jacobian_and_additional_observation(self):
        dc = torch.tensor([0.3, 0.4], requires_grad=True)

        def render(weights):
            return dc * torch.tensor(weights)

        observed = [(2.0, 1.0)]
        with torch.no_grad():
            variance = estimate_dc_variance(render, observed, dc, probes=2, damping=1.0, seed=0)
            more_views = estimate_dc_variance(render, observed * 2, dc, probes=2, damping=1.0, seed=0)
            strong = predictive_score(render, (1., 0.), dc, variance, probes=2, seed=1)
            weak = predictive_score(render, (0., 1.), dc, variance, probes=2, seed=1)

        # J=diag(2,1), so both Rademacher probes recover the exact diagonal.
        torch.testing.assert_close(variance, torch.tensor([1/5, 1/2]))
        torch.testing.assert_close(more_views, torch.tensor([1/9, 1/3]))
        self.assertAlmostEqual(strong, 0.1)
        self.assertAlmostEqual(weak, 0.25)
        self.assertIsNone(dc.grad)


if __name__ == "__main__":
    unittest.main()
