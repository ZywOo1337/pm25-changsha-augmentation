"""Checks for training-only AP gradients and empirical class moment targets."""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import class_consistency_losses as losses
import class_consistency_training as training
import gan_checkpoint_control as control
import full_environment_gan as joint
import run_experiment as ex
import numpy as np
import pandas as pd
import torch
from test_checkpoint_control import training_fold


def ap_fixture(dtype=torch.float64):
    selected = ["DI", "RI_proxy", "NO2"]
    minimum, span = np.array([5., 20., 0.]), np.array([100., 200., 50.])
    centers = pd.DataFrame(np.zeros((3, len(joint.FULL_NAMES))), columns=joint.FULL_NAMES)
    centers["PM25"] = [20., 80., 160.]
    centers[selected] = minimum+span*np.array([[.9, .2, .1], [.5, .5, .5], [.1, .9, .9]])
    info = {"feature_minimum": minimum.tolist(), "feature_span": span.tolist(), "sigma_y": 50.}
    module = losses.APClassConsistency(selected, centers, info, dtype=dtype)
    return module, selected, centers, info


def numpy_ap_scores(frame, selected, centers, info):
    environment = (frame[selected].to_numpy(float)-np.array(info["feature_minimum"]))/np.array(info["feature_span"])
    center_environment = (centers[selected].to_numpy(float)-np.array(info["feature_minimum"]))/np.array(info["feature_span"])
    environment /= np.maximum(np.linalg.norm(environment, axis=1, keepdims=True), 1e-8)
    center_environment /= np.maximum(np.linalg.norm(center_environment, axis=1, keepdims=True), 1e-8)
    scores = np.exp(-.5*((frame.PM25.to_numpy(float)[:, None]-centers.PM25.to_numpy(float))/info["sigma_y"])**2)
    return scores*(environment@center_environment.T)


def moment_fixture(dtype=torch.float64):
    # All 21 dimensions vary, with different means/variances and one tiny class.
    dimensions = len(joint.FULL_NAMES)
    scale = np.linspace(.01, .1, dimensions)
    grid = np.linspace(-1., 1., 12)[:, None]
    class_zero = .3+grid*scale
    class_one = .7+grid*scale*1.7
    tiny = np.tile(np.linspace(.1, .2, dimensions), (3, 1))
    real = np.concatenate([class_zero, class_one, tiny])
    labels = np.repeat([0, 1, 2], [12, 12, 3]).astype(np.int64)
    quotas = np.array([2., 6., 50.])
    return losses.ClassMomentTargets(real, labels, quotas, dtype=dtype), real, labels, quotas


class APClassConsistencyChecks(unittest.TestCase):
    def test_float64_scores_and_labels_match_existing_generation_gate(self):
        module, selected, centers, info = ap_fixture()
        rng = np.random.default_rng(839)
        frame = pd.DataFrame(rng.normal(size=(256, len(joint.FULL_NAMES))), columns=joint.FULL_NAMES)
        frame["PM25"] = rng.uniform(0., 220., len(frame))
        frame[selected] = rng.uniform(-.1, 1.1, (len(frame), len(selected)))*np.array(info["feature_span"])+info["feature_minimum"]
        result = module.similarity(torch.tensor(frame.to_numpy(), dtype=torch.float64))
        np.testing.assert_allclose(result.numpy(), numpy_ap_scores(frame, selected, centers, info), rtol=2e-14, atol=2e-14)
        np.testing.assert_array_equal(result.argmax(1).numpy(), ex.classify_generated(frame, selected, centers, info))

    def test_float32_gate_parity_with_float64_reference(self):
        module, selected, centers, info = ap_fixture(torch.float32)
        rng = np.random.default_rng(901)
        frame = pd.DataFrame(rng.uniform(0., 1., (128, len(joint.FULL_NAMES))), columns=joint.FULL_NAMES)
        frame["PM25"] *= 220.
        frame[selected] = frame[selected].to_numpy()*info["feature_span"]+info["feature_minimum"]
        frame = frame.astype(np.float32)
        scores = module.similarity(torch.tensor(frame.to_numpy()))
        np.testing.assert_allclose(scores.numpy(), numpy_ap_scores(frame, selected, centers, info), rtol=2e-6, atol=2e-7)
        np.testing.assert_array_equal(scores.argmax(1).numpy(), ex.classify_generated(frame, selected, centers, info))

    def test_zero_and_tiny_environment_use_existing_1e_minus_8_norm_floor(self):
        selected = ["DI", "RI_proxy"]
        centers = pd.DataFrame(np.zeros((2, 21)), columns=joint.FULL_NAMES)
        centers["PM25"] = [40., 90.]
        centers[selected] = [[0., 0.], [3., 4.]]
        info = {"feature_minimum": [0., 0.], "feature_span": [1., 1.], "sigma_y": 50.}
        module = losses.APClassConsistency(selected, centers, info, dtype=torch.float64)
        frame = centers.iloc[[0, 0, 1]].reset_index(drop=True)
        frame.loc[1, selected] = [3e-9, 4e-9]
        raw = torch.tensor(frame.to_numpy(), dtype=torch.float64, requires_grad=True)
        scores = module.similarity(raw)
        np.testing.assert_allclose(scores.detach().numpy(), numpy_ap_scores(frame, selected, centers, info), rtol=1e-14, atol=1e-14)
        self.assertEqual(float(scores[0].sum()), 0.)
        self.assertEqual(float(module.class_margins[0]), 0.)
        # Norm=5e-9 divides by 1e-8, so the tiny row has half unit length.
        expected = .5*np.exp(-.5*((40.-90.)/50.)**2)
        self.assertAlmostEqual(float(scores[1, 1]), expected, places=14)
        scores.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())

    def test_gaussian_target_distance_changes_assignment_for_equal_environment(self):
        selected = ["DI", "RI_proxy"]
        centers = pd.DataFrame(np.zeros((2, 21)), columns=joint.FULL_NAMES)
        centers["PM25"] = [40., 140.]
        centers[selected] = [[2., 3.], [2., 3.]]
        info = {"feature_minimum": [0., 0.], "feature_span": [1., 1.], "sigma_y": 20.}
        module = losses.APClassConsistency(selected, centers, info, dtype=torch.float64)
        raw = torch.tensor(centers.iloc[[0]].to_numpy(), dtype=torch.float64)
        raw[:, 0] = 130.
        self.assertEqual(int(module.similarity(raw).argmax(1)[0]), 1)

    def test_correct_exemplars_have_zero_loss_wrong_labels_backpropagate(self):
        module, _, centers, _ = ap_fixture()
        raw = torch.tensor(centers.to_numpy(), dtype=torch.float64, requires_grad=True)
        correct_labels = torch.arange(3)
        self.assertEqual(float(module(raw, correct_labels)), 0.)
        wrong_labels = torch.tensor([1, 2, 0])
        penalty = module(raw, wrong_labels)
        self.assertGreater(float(penalty), 0.)
        penalty.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertGreater(float(raw.grad.abs().sum()), 0.)
        self.assertGreater(float(raw.grad[:, 0].abs().sum()), 0.)

    def test_requested_class_margin_cap_is_achievable_and_can_be_overridden(self):
        module, selected, centers, info = ap_fixture()
        expected = torch.minimum(torch.full((3,), .01, dtype=torch.float64), .25*module.center_separation)
        torch.testing.assert_close(module.class_margins, expected)
        tight = losses.APClassConsistency(selected, centers, info, margin=.002, dtype=torch.float64)
        torch.testing.assert_close(tight.class_margins, torch.full((3,), .002, dtype=torch.float64))
        explicit = losses.APClassConsistency(selected, centers, info, class_margins=[.001, 0., .003], dtype=torch.float64)
        torch.testing.assert_close(explicit.class_margins, torch.tensor([.001, 0., .003], dtype=torch.float64))
        with self.assertRaises(ValueError):
            losses.APClassConsistency(selected, centers, info, class_margins=[.001])

    def test_composed_physical_map_zero_wind_has_finite_ap_loss_gradient(self):
        module, _, _, _ = ap_fixture(torch.float32)
        mapping = joint.FullEnvironmentalMap(np.zeros(21), np.ones(21), 265.7)
        primitive = torch.zeros(2, len(joint.PRIMITIVES))
        positions = {name: i for i, name in enumerate(joint.PRIMITIVES)}
        primitive[:, positions["PM25"]] = 70.
        primitive[:, positions["BLH"]] = 500.
        primitive[:, positions["NO2"]] = 25.
        primitive[:, positions["MDA8"]] = 70.
        primitive.requires_grad_()
        _, raw = mapping(primitive)
        loss = module(raw, torch.tensor([0, 0]))
        self.assertGreater(float(loss), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(primitive.grad).all())
        self.assertGreater(float(primitive.grad.abs().sum()), 0.)

    def test_single_class_and_empty_batch_return_differentiable_zero(self):
        _, selected, centers, info = ap_fixture()
        module = losses.APClassConsistency(selected, centers.iloc[:1], info, dtype=torch.float64)
        for n in (0, 2):
            raw = torch.ones(n, 21, dtype=torch.float64, requires_grad=True)
            penalty = module(raw, torch.zeros(n, dtype=torch.long))
            self.assertEqual(float(penalty), 0.)
            penalty.backward()
            self.assertTrue(torch.isfinite(raw.grad).all())


class ClassMomentTargetChecks(unittest.TestCase):
    def test_targets_use_only_supplied_real_population_and_fixed_relative_scales(self):
        module, real, labels, _ = moment_fixture()
        for c in range(3):
            rows = real[labels == c]
            np.testing.assert_allclose(module.class_means[c].numpy(), rows.mean(0), rtol=0., atol=1e-14)
            np.testing.assert_allclose(module.class_variances[c].numpy(), rows.var(0, ddof=0), rtol=0., atol=1e-14)
        global_std = real.std(0, ddof=0)
        np.testing.assert_allclose(module.mean_scale.numpy(), np.maximum(global_std, 1e-5), rtol=0., atol=1e-14)
        expected = np.maximum(np.sqrt(module.class_variances.numpy()), np.maximum(.1*global_std, 1e-5))
        np.testing.assert_allclose(module.std_scale.numpy(), expected, rtol=0., atol=1e-14)
        self.assertAlmostEqual(float(module.target_weights[0]), .5)
        np.testing.assert_allclose(module.target_weights[1:].numpy(), .5/20, rtol=0., atol=0.)
        self.assertAlmostEqual(float(module.target_weights.sum()), 1.)

    def test_unbiased_minibatch_variance_matches_n_over_n_minus_one_correction(self):
        module, real, labels, _ = moment_fixture()
        fake = torch.tensor(real, dtype=torch.float64, requires_grad=True)
        parts = module.components(fake, torch.tensor(labels))
        for c in range(3):
            np.testing.assert_allclose(parts["batch_variances"][c].detach().numpy(), real[labels == c].var(0, ddof=1), rtol=1e-13, atol=1e-14)
        self.assertAlmostEqual(float(parts["mean"]), 0., places=26)
        # Population targets differ from unbiased minibatch std by sqrt(n/(n-1)).
        relative_std = module.class_standard_deviations[:2].numpy()/module.std_scale[:2].numpy()
        class_error = (relative_std**2*module.target_weights.numpy()).sum(1)
        expected = np.dot([.25, .75], class_error)*(np.sqrt(12./11.)-1.)**2
        self.assertAlmostEqual(float(parts["std"]), expected, places=14)
        parts["loss"].backward()
        self.assertTrue(torch.isfinite(fake.grad).all())
        np.testing.assert_array_equal(fake.grad[labels == 2].numpy(), np.zeros((3, 21)))

    def test_mean_and_std_standardization_are_invariant_to_positive_unit_rescaling(self):
        module, real, labels, quotas = moment_fixture()
        fake = real.copy()
        fake[labels == 0] += .04
        fake[labels == 1] = module.class_means[1].numpy()+.6*(fake[labels == 1]-module.class_means[1].numpy())
        before = module.components(torch.tensor(fake), torch.tensor(labels))
        unit_scale = np.linspace(10., 1000., 21)
        offset = np.linspace(-10., 10., 21)
        converted = losses.ClassMomentTargets(real*unit_scale+offset, labels, quotas, dtype=torch.float64)
        after = converted.components(torch.tensor(fake*unit_scale+offset), torch.tensor(labels))
        for key in ("loss", "mean", "std"):
            torch.testing.assert_close(before[key], after[key], rtol=2e-13, atol=2e-13)

    def test_class_eligibility_and_quota_weights_renormalize_current_minibatch(self):
        module, real, labels, _ = moment_fixture()
        chosen = np.r_[np.flatnonzero(labels == 0)[:4], np.flatnonzero(labels == 1)[:5], np.flatnonzero(labels == 2)]
        parts = module.components(torch.tensor(real[chosen]), torch.tensor(labels[chosen]))
        np.testing.assert_array_equal(parts["represented_mask"].numpy(), [True, True, False])
        np.testing.assert_allclose(parts["class_weights"].numpy(), [.25, .75, 0.], rtol=0., atol=0.)
        self.assertEqual(int(parts["represented_classes"]), 2)
        self.assertEqual(float(parts["quota_mass"]), 8.)
        chosen = np.r_[np.flatnonzero(labels == 0)[:3], np.flatnonzero(labels == 1)[:4]]
        parts = module.components(torch.tensor(real[chosen]), torch.tensor(labels[chosen]))
        np.testing.assert_array_equal(parts["represented_mask"].numpy(), [False, True, False])
        np.testing.assert_allclose(parts["class_weights"].numpy(), [0., 1., 0.], rtol=0., atol=0.)

    def test_no_eligible_batch_and_empty_batch_return_finite_differentiable_zero(self):
        module, real, labels, _ = moment_fixture()
        for chosen in (np.array([], dtype=int), np.flatnonzero(labels == 2), np.flatnonzero(labels == 0)[:3]):
            fake = torch.tensor(real[chosen], dtype=torch.float64, requires_grad=True)
            parts = module.components(fake, torch.tensor(labels[chosen]))
            self.assertEqual(float(parts["loss"]), 0.)
            self.assertEqual(int(parts["represented_classes"]), 0)
            parts["loss"].backward()
            self.assertTrue(torch.isfinite(fake.grad).all())
            self.assertEqual(float(fake.grad.abs().sum()), 0.)

    def test_fully_collapsed_generated_class_has_finite_gradients_and_nonzero_std_error(self):
        module, real, labels, _ = moment_fixture()
        fake = torch.tensor(np.vstack([np.tile(module.class_means[c].numpy(), (12, 1)) for c in [0, 1]]), requires_grad=True)
        parts = module.components(fake, torch.tensor(np.repeat([0, 1], 12), dtype=torch.long))
        expected = (((module.class_standard_deviations[:2]/module.std_scale[:2]).square()*module.target_weights).sum(1)*torch.tensor([.25, .75])).sum()
        torch.testing.assert_close(parts["std"], expected, rtol=1e-12, atol=1e-12)
        self.assertGreater(float(parts["std"]), .1)
        self.assertLess(float(parts["mean"]), 1e-26)
        parts["loss"].backward()
        self.assertTrue(torch.isfinite(fake.grad).all())
        # The exact zero-variance point has no arbitrary directional std gradient.
        self.assertTrue(torch.isfinite(parts["batch_variances"]).all())

    def test_constant_real_dimensions_use_scale_floor_and_zero_variance_is_safe(self):
        real = np.full((12, 21), .4)
        labels = np.zeros(12, dtype=int)
        module = losses.ClassMomentTargets(real, labels, [5.], dtype=torch.float64)
        np.testing.assert_allclose(module.mean_scale.numpy(), 1e-5, rtol=0., atol=0.)
        np.testing.assert_allclose(module.std_scale.numpy(), 1e-5, rtol=0., atol=0.)
        fake = torch.full((4, 21), .4, dtype=torch.float64, requires_grad=True)
        loss = module(fake, torch.zeros(4, dtype=torch.long))
        self.assertLess(float(loss), 1e-20)
        loss.backward()
        self.assertTrue(torch.isfinite(fake.grad).all())

    def test_buffers_are_frozen_training_copies_and_construction_does_not_consume_rng(self):
        torch_state = torch.get_rng_state().clone()
        module, real, labels, quotas = moment_fixture(torch.float32)
        before_mean = module.class_means.clone()
        before_quota = module.quotas.clone()
        real[:] = 100.
        quotas[:] = 0.
        torch.testing.assert_close(before_mean, module.class_means, rtol=0., atol=0.)
        torch.testing.assert_close(before_quota, module.quotas, rtol=0., atol=0.)
        torch.testing.assert_close(torch_state, torch.get_rng_state(), rtol=0., atol=0.)
        self.assertEqual(len(list(module.parameters())), 0)
        self.assertTrue(all(not buffer.requires_grad for buffer in module.buffers()))

    def test_invalid_training_targets_and_quotas_fail_explicitly(self):
        _, real, labels, quotas = moment_fixture()
        for data, target_labels, allocation in ((real*np.nan, labels, quotas),
                                                 (real, labels, [-1., 2., 3.]),
                                                 (real, labels+2, quotas),
                                                 (real, labels.astype(float), quotas)):
            with self.assertRaises(ValueError):
                losses.ClassMomentTargets(data, target_labels, allocation)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_gradients_match_cpu_for_class_losses(self):
        ap, _, centers, _ = ap_fixture(torch.float32)
        raw_cpu = torch.tensor(centers.to_numpy(), dtype=torch.float32, requires_grad=True)
        labels = torch.tensor([1, 2, 0])
        ap_cpu = ap(raw_cpu, labels)
        ap_cpu.backward()
        raw_cuda = raw_cpu.detach().cuda().requires_grad_()
        ap_cuda = ap.cuda()(raw_cuda, labels.cuda())
        ap_cuda.backward()
        torch.testing.assert_close(ap_cpu, ap_cuda.cpu(), rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(raw_cpu.grad, raw_cuda.grad.cpu(), rtol=2e-6, atol=2e-7)
        moment, real, endpoint_labels, _ = moment_fixture(torch.float32)
        fake_cpu = torch.tensor(real, dtype=torch.float32, requires_grad=True)
        moment_cpu = moment(fake_cpu, torch.tensor(endpoint_labels))
        moment_cpu.backward()
        fake_cuda = fake_cpu.detach().cuda().requires_grad_()
        moment_cuda = moment.cuda()(fake_cuda, torch.tensor(endpoint_labels, device="cuda"))
        moment_cuda.backward()
        torch.testing.assert_close(moment_cpu, moment_cuda.cpu(), rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(fake_cpu.grad, fake_cuda.grad.cpu(), rtol=2e-5, atol=2e-5)


class ClassTrainerParityChecks(unittest.TestCase):
    def setup_training(self):
        fold = training_fold(torch.device("cpu"))
        cfg = dict(class_conditioning=True, n_classes=2, noise_dim=3, hidden_size=4,
                   critic_hidden=[4, 4, 4], dropout=.1, pm_minimum=0., pm_span=1.,
                   pm_maximum=150., lr=.0002, pretrain_epochs=2, epochs=2,
                   batch_size=4, critic_steps=3, gradient_penalty=10.,
                   gan_class_probabilities=[.375, .625], covariance_tolerance=.01,
                   peak_weight=.2, physics_weight=.2, reconstruction_weight=2.,
                   moment_weight=5., class_margin_cap=.002, class_margin_fraction=.25,
                   class_consistency_weight=0., within_class_weight=0.,
                   class_moment_min_real_count=2, class_moment_min_batch_count=2)
        return fold, cfg, np.array([3, 5])

    def test_zero_new_weights_preserve_original_training_and_checkpoints_exactly(self):
        fold, cfg, quotas = self.setup_training()
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(control, "CANDIDATE_EPOCHS", [2, 4]), \
                    patch.object(training, "DENSE_CANDIDATE_EPOCHS", [2, 4]):
                base, changed = Path(temporary)/"base", Path(temporary)/"new"
                original_choice = control.train_with_checkpoints(fold, quotas, cfg, 42, base)
                new_choice = training.train_with_consistency(fold, quotas, cfg, 42, changed)
                self.assertEqual(original_choice, new_choice)
                original = pd.read_csv(base/"training_losses.csv")
                new = pd.read_csv(changed/"training_losses.csv")
                np.testing.assert_array_equal(original[training.OLD_LOSS_COLUMNS], new[training.OLD_LOSS_COLUMNS])
                np.testing.assert_array_equal(new[training.NEW_LOSS_COLUMNS], np.zeros((4, 5)))
                for epoch in (2, 4):
                    original_state = torch.load(base/"checkpoints"/f"epoch_{epoch:03d}.pt", weights_only=True)
                    new_state = torch.load(changed/"checkpoints"/f"epoch_{epoch:03d}.pt", weights_only=True)
                    for module in ("generator", "critic", "mapping"):
                        for name, value in original_state[module].items():
                            torch.testing.assert_close(value, new_state[module][name], rtol=0., atol=0.)
        finally:
            torch.set_num_threads(previous_threads)

    def test_active_new_losses_preserve_warmup_and_enter_only_adversarial_stage(self):
        fold, cfg, quotas = self.setup_training()
        active_cfg = dict(cfg, class_consistency_weight=100., within_class_weight=.1)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(control, "CANDIDATE_EPOCHS", [2, 4]), \
                    patch.object(training, "DENSE_CANDIDATE_EPOCHS", [2, 4]):
                base, changed = Path(temporary)/"base", Path(temporary)/"new"
                control.train_with_checkpoints(fold, quotas, cfg, 42, base)
                training.train_with_consistency(fold, quotas, active_cfg, 42, changed)
                original = pd.read_csv(base/"training_losses.csv")
                new = pd.read_csv(changed/"training_losses.csv")
                np.testing.assert_array_equal(original.loc[:1, training.OLD_LOSS_COLUMNS], new.loc[:1, training.OLD_LOSS_COLUMNS])
                np.testing.assert_array_equal(new.loc[:1, training.NEW_LOSS_COLUMNS], np.zeros((2, 5)))
                self.assertTrue(np.isfinite(new.loc[:, training.OLD_LOSS_COLUMNS+training.NEW_LOSS_COLUMNS]).all().all())
                self.assertGreater(float(new.loc[2:, "within_class_moments"].sum()), 0.)
                self.assertGreater(float(new.loc[2:, "within_represented_classes"].sum()), 0.)
                for columns in ("generator", "critic"):
                    old = torch.load(base/"checkpoints"/"epoch_002.pt", weights_only=True)[columns]
                    new_state = torch.load(changed/"checkpoints"/"epoch_002.pt", weights_only=True)[columns]
                    for name in old:
                        torch.testing.assert_close(old[name], new_state[name], rtol=0., atol=0.)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
