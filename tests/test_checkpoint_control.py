"""Small checks for frozen checkpoints and observational training probes.

These checks use only four invented training endpoints, not experiment data or
training. The two classes have clear PM/environmental separation.
"""
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gan_checkpoint_control as control
import full_environment_gan as joint
import numpy as np
import pandas as pd
import torch
from torch import nn


class ProbeGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.noise_net = nn.Sequential(nn.Linear(3, len(joint.PRIMITIVES)), nn.Dropout(.2))
        self.register_buffer("scale", torch.tensor(.001))
        with torch.no_grad():
            self.noise_net[0].weight.fill_(.01)
            self.noise_net[0].bias.zero_()

    def forward(self, context, noise, labels):
        return context[:, -1] + self.scale*self.noise_net(noise)


def training_fold(device, reconstruction_weight=10.):
    """Expose only attributes of the training interface consumed by the probe."""
    primitive = np.zeros((4, len(joint.PRIMITIVES)), dtype=np.float32)
    pos = {name: i for i, name in enumerate(joint.PRIMITIVES)}
    entries = {"PM25": [20., 40., 110., 140.], "NO2": [10., 20., 55., 70.],
               "MDA8": [20., 40., 110., 140.], "BLH": [800., 600., 200., 100.],
               "U10": [1., 1., 1., 1.], "RH": [50., 50., 50., 50.],
               "SLP": [1000., 1000., 1000., 1000.], "SSR": [50., 50., 50., 50.],
               "T2m": [280., 280., 280., 280.], "TCC": [.5, .5, .5, .5],
               "TP": [1., 1., 1., 1.]}
    for name, values in entries.items():
        primitive[:, pos[name]] = values
    mapping = joint.FullEnvironmentalMap(np.zeros(len(joint.FULL_NAMES)),
                                         np.ones(len(joint.FULL_NAMES)), 150.).to(device)
    with torch.no_grad():
        actual, _ = mapping(torch.as_tensor(primitive, device=device))
    real = actual.cpu().numpy()
    labels = np.array([0, 0, 1, 1])
    centers = pd.DataFrame(np.stack([real[labels == c].mean(0) for c in range(2)]),
                           columns=joint.FULL_NAMES)
    selected = ["DI", "RI_proxy"]
    frame = pd.DataFrame(real, columns=joint.FULL_NAMES)
    return SimpleNamespace(device=device, mapping=mapping, context=np.repeat(primitive[:, None], 3, axis=1),
                           real=real, labels=labels, ids=np.array([3, 4, 5, 6]),
                           selected=selected, centers=centers,
                           cluster={"feature_minimum": frame[selected].min().tolist(),
                                    "feature_span": (frame[selected].max()-frame[selected].min()).tolist(),
                                    "sigma_y": 25.},
                           cfg={"noise_dim": 3, "pm_maximum": 150.,
                                "reconstruction_weight": reconstruction_weight})


class CheckpointControlChecks(unittest.TestCase):
    def test_qualification_precedes_score_and_all_fail_returns_none(self):
        records = [{"epoch": 40, "qualified": False, "score": 0.},
                   {"epoch": 60, "qualified": True, "score": 3.},
                   {"epoch": 80, "qualified": True, "score": 4.},
                   {"epoch": 100, "qualified": True, "score": None}]
        self.assertEqual(control.choose_checkpoint(records)["epoch"], 60)
        self.assertIsNone(control.choose_checkpoint([]))
        self.assertIsNone(control.choose_checkpoint([r for r in records if not r["qualified"]]))
        self.assertIsNone(control.choose_checkpoint([records[-1]]))

    def test_equal_scores_choose_earliest_epoch_regardless_of_input_order(self):
        records = [{"epoch": epoch, "qualified": True, "score": 2.}
                   for epoch in [100, 80, 40, 60]]
        self.assertEqual(control.choose_checkpoint(records)["epoch"], 40)
        self.assertEqual(control.choose_checkpoint(records[::-1])["epoch"], 40)

    def test_cpu_frozen_state_does_not_alias_parameters_or_buffers(self):
        generator = ProbeGenerator()
        frozen = control.frozen_state(generator)
        reference = {name: value.clone() for name, value in frozen.items()}
        live = generator.state_dict()
        for name in live:
            self.assertEqual(frozen[name].device.type, "cpu")
            self.assertFalse(frozen[name].requires_grad)
            self.assertNotEqual(frozen[name].data_ptr(), live[name].data_ptr())
        with torch.no_grad():
            for value in live.values():
                value.add_(1.)
        for name in frozen:
            torch.testing.assert_close(frozen[name], reference[name], rtol=0., atol=0.)
        # Mutation in the other direction must not alter a live parameter.
        current = generator.noise_net[0].weight.detach().clone()
        frozen["noise_net.0.weight"].zero_()
        torch.testing.assert_close(generator.noise_net[0].weight, current, rtol=0., atol=0.)

    def assert_probe_is_observational(self, device):
        fold = training_fold(device)
        probe = control.TrainingProbe(fold, np.array([3, 5]), 42, "A")
        generator = ProbeGenerator().to(device)
        generator.train()
        generator.noise_net.eval()
        generator.noise_net[1].train()  # Deliberately mixed descendant modes.
        modes = [module.training for module in generator.modules()]
        parameters = control.frozen_state(generator)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        cpu_state = torch.get_rng_state().clone()
        cuda_state = [state.clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
        result = probe.evaluate(generator, 40)
        self.assertTrue(result["finite"])
        self.assertEqual(result["covered_active_classes"], 2)
        self.assertIsNotNone(result["score"])
        self.assertEqual(random.getstate(), python_state)
        current_numpy = np.random.get_state()
        self.assertEqual(current_numpy[0], numpy_state[0])
        np.testing.assert_array_equal(current_numpy[1], numpy_state[1])
        self.assertEqual(current_numpy[2:], numpy_state[2:])
        torch.testing.assert_close(torch.get_rng_state(), cpu_state, rtol=0., atol=0.)
        if cuda_state:
            for before, after in zip(cuda_state, torch.cuda.get_rng_state_all()):
                torch.testing.assert_close(before, after, rtol=0., atol=0.)
        self.assertEqual([module.training for module in generator.modules()], modes)
        for name, value in generator.state_dict().items():
            torch.testing.assert_close(value.cpu(), parameters[name], rtol=0., atol=0.)

    def test_cpu_probe_preserves_rng_parameters_and_each_module_mode(self):
        self.assert_probe_is_observational(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_probe_preserves_rng_parameters_and_each_module_mode(self):
        self.assert_probe_is_observational(torch.device("cuda"))

    def test_fixed_score_coefficients_do_not_follow_training_reconstruction_weight(self):
        generator = ProbeGenerator()
        for bank in ["A", "B"]:
            results = []
            for reconstruction_weight in [10., 2.]:
                fold = training_fold(torch.device("cpu"), reconstruction_weight)
                probe = control.TrainingProbe(fold, np.array([3, 5]), 42, bank)
                metadata = probe.metadata()
                self.assertEqual(metadata["selection_score_reconstruction_weight"], 1.)
                self.assertEqual(metadata["selection_score_moment_weight"], 5.)
                result = probe.evaluate(generator, 60)
                self.assertIsNotNone(result["score"])
                self.assertAlmostEqual(result["score"], result["reconstruction"]+5.*result["moments"], delta=1e-7)
                results.append(result)
            self.assertEqual(results[0], results[1])

    def test_private_noise_is_reproducible_and_banks_differ(self):
        fold = training_fold(torch.device("cpu"))
        before = torch.get_rng_state().clone()
        a = control.TrainingProbe(fold, np.array([3, 5]), 42, "A")
        b = control.TrainingProbe(fold, np.array([3, 5]), 42, "B")
        again = control.TrainingProbe(fold, np.array([3, 5]), 42, "A")
        torch.testing.assert_close(torch.get_rng_state(), before, rtol=0., atol=0.)
        torch.testing.assert_close(a.noise, again.noise, rtol=0., atol=0.)
        np.testing.assert_array_equal(a.endpoint_ids, again.endpoint_ids)
        self.assertFalse(torch.equal(a.noise[:len(b.noise)], b.noise))
        self.assertTrue(set(a.endpoint_ids) <= set(fold.ids))
        self.assertTrue(set(b.endpoint_ids) <= set(fold.ids))
        self.assertFalse(hasattr(fold, "validation"))
        self.assertFalse(hasattr(fold, "test"))


if __name__ == "__main__":
    unittest.main()
