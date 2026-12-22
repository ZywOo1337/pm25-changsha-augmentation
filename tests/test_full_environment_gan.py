"""Checks for shared PM bounds and complete environmental identities."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import full_environment_gan as joint
import numpy as np
import pandas as pd
import torch


class FullEnvironmentChecks(unittest.TestCase):
    def make_generator(self):
        maximum = 265.7
        cfg = dict(class_conditioning=True, n_classes=2, noise_dim=2,
                   hidden_size=4, dropout=0., pm_minimum=2.,
                   pm_span=maximum-2., pm_maximum=maximum)
        means = np.full((2, len(joint.PRIMITIVES)), .3, dtype=np.float32)
        means[:, 0] = (np.array([20., 180.])-cfg["pm_minimum"])/cfg["pm_span"]
        generator = joint.BoundedGenerator(len(joint.PRIMITIVES), cfg, means)
        # Remove the residual only; the class anchor must carry the means.
        for parameter in generator.output.parameters():
            torch.nn.init.zeros_(parameter)
        generator.eval()
        return generator, cfg, means

    def test_float32_upper_never_rounds_above_true_maximum(self):
        for maximum in [0.1, 1., 75., 150., 265.7, 999.99]:
            with self.subTest(maximum=maximum):
                upper = joint.float32_upper_bound(maximum)
                self.assertLessEqual(upper, maximum)
                self.assertEqual(float(np.float32(upper)), upper)
                # It is the largest representable float32 below the true max.
                self.assertGreater(float(np.nextafter(np.float32(upper),
                                                       np.float32(np.inf))), maximum)
        for maximum in [0., -1., float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                joint.float32_upper_bound(maximum)

    def test_zero_residual_preserves_class_pm_means_and_has_gradient(self):
        generator, cfg, means = self.make_generator()
        context = torch.zeros(2, 3, len(joint.PRIMITIVES))
        primitive = generator(context, torch.zeros(2, 2), torch.tensor([0, 1]))
        pm = primitive[:, 0]*cfg["pm_span"]+cfg["pm_minimum"]
        np.testing.assert_allclose(pm.detach().numpy(), [20., 180.], rtol=0., atol=3e-5)
        np.testing.assert_array_equal(primitive[:, 1:].detach().numpy(), means[:, 1:])
        pm.sum().backward()
        gradient = generator.output[-1].bias.grad[0]
        self.assertTrue(torch.isfinite(gradient))
        self.assertGreater(float(gradient), 0.)

    def test_extreme_pm_logit_remains_bounded_in_generated_physical_units(self):
        generator, cfg, _ = self.make_generator()
        minimum = np.zeros(len(joint.FULL_NAMES), dtype=np.float32)
        span = np.ones(len(joint.FULL_NAMES), dtype=np.float32)
        minimum[0], span[0] = cfg["pm_minimum"], cfg["pm_span"]
        mapping = joint.FullEnvironmentalMap(minimum, span, cfg["pm_maximum"])
        context = torch.zeros(2, 3, len(joint.PRIMITIVES))
        for residual in [-1e4, 1e4]:
            with self.subTest(residual=residual), torch.no_grad():
                generator.output[-1].bias[0] = residual
                primitive = generator(context, torch.zeros(2, 2), torch.tensor([0, 1]))
                _, raw = mapping(primitive)
                self.assertTrue(torch.isfinite(raw).all())
                # Compare in float64; float32 conversion of the threshold can
                # accidentally allow 265.70001220703125 > 265.7.
                self.assertTrue(np.all(raw[:, 0].numpy().astype(np.float64) <= cfg["pm_maximum"]))
                self.assertTrue(np.all(raw[:, 0].numpy() >= 0.))

    def test_full_map_closes_identities_including_exact_zero_wind(self):
        self.assertEqual(len(joint.PRIMITIVES), 18)
        self.assertEqual(len(joint.FULL_NAMES), 21)
        mapping = joint.FullEnvironmentalMap(np.zeros(21), np.ones(21), 265.7)
        values = np.zeros((3, 18), dtype=np.float32)
        positions = {name: i for i, name in enumerate(joint.PRIMITIVES)}
        for name, entries in {"PM25": [40., 50., 60.], "MDA8": [80., 30., 50.],
                              "NO2": [20., 10., 20.], "BLH": [500., 1000., 200.],
                              "U10": [3., 0., -3.], "V10": [4., 0., -4.],
                              "RH": [110., -10., 50.], "TCC": [1.5, -.1, .25],
                              "T2m": [290., 280., 285.]}.items():
            values[:, positions[name]] = entries
        primitive = torch.tensor(values, requires_grad=True)
        scaled, raw = mapping(primitive)
        self.assertEqual(tuple(raw.shape), (3, 21))
        torch.testing.assert_close(scaled, raw)
        np.testing.assert_allclose(raw[:, -3:].detach().numpy(),
                                   [[5., 2500., 100.], [0., 0., 40.], [5., 1000., 70.]],
                                   rtol=0., atol=0.)
        np.testing.assert_array_equal(raw[:, positions["RH"]].detach().numpy(), [100., 0., 50.])
        np.testing.assert_array_equal(raw[:, positions["TCC"]].detach().numpy(), [1., 0., .25])
        raw[:, -3:].sum().backward()
        self.assertTrue(torch.isfinite(primitive.grad).all())
        self.assertGreater(float(primitive.grad[0, positions["BLH"]]), 0.)
        self.assertGreater(float(primitive.grad[0, positions["NO2"]]), 0.)

    def test_float64_acceptance_rejects_float32_roundup_above_peak(self):
        frame = pd.DataFrame(np.zeros((4, 21)), columns=joint.FULL_NAMES)
        frame["PM25"] = [10., 30., 60., 265.7]
        frame["NO2"] = [5., 10., 15., 30.]
        frame["MDA8"] = [5., 20., 35., 100.]
        frame["U10"] = 1.
        frame["BLH"] = [1000., 500., 200., 100.]
        frame["WS"] = 1.
        frame["DI"] = frame.BLH
        frame["RI_proxy"] = frame.NO2+frame.MDA8
        frame["RH"] = 50.
        frame["TCC"] = .5
        frame["T2m"] = 290.
        frame["requested_cluster"] = 0
        frame["assigned_cluster"] = 0
        train = pd.DataFrame({"PM25": [10., 265.7]})
        self.assertTrue(joint.accepted_physics(frame, train, 4)["passed"])
        frame.loc[3, "PM25"] = float(np.float32(265.7))
        self.assertGreater(frame.loc[3, "PM25"], 265.7)
        result = joint.accepted_physics(frame, train, 4)
        self.assertFalse(result["passed"])
        self.assertEqual(result["peak_exceedance_rate"], .25)


if __name__ == "__main__":
    unittest.main()
