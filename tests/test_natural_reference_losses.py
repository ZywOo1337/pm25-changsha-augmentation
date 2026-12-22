"""Scientific checks for natural-frequency RI and sparse chemical preservation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import natural_reference_losses as losses  # Initializes sklearn before torch.
import numpy as np
import torch


def natural_fixture(dtype=torch.float64):
    # Natural rows: class frequencies 80%, 20%; inverse-like proposal 20%, 80%.
    labels = np.repeat([0, 1], [8, 2]).astype(np.int64)
    quotas = np.array([2., 8.])
    std = np.array([2., 3., 4.])
    module = losses.NaturalReferenceRI(labels, quotas, std, pm_index=0,
                                       ri_index=2, dtype=dtype)
    proposal_labels = np.repeat([0, 1], quotas.astype(int)).astype(np.int64)
    rows = np.array([[1., 7., 5.], [6., 9., 2.]])[proposal_labels]
    return module, labels, quotas, rows, proposal_labels


def sparse_fixture(dtype=torch.float64):
    # Singleton excluded, two sparse classes eligible, threshold-sized excluded.
    labels = np.repeat([0, 1, 2, 3], [1, 2, 5, 10]).astype(np.int64)
    class_values = np.array([[.1, .2, .3, .4], [.2, .3, .5, .4],
                             [.4, .7, .2, .9], [.9, .6, .7, .8]])
    real = class_values[labels]
    quotas = np.array([2., 3., 6., 8.])
    module = losses.SparseChemicalMeanTargets(real, labels, quotas, dtype=dtype)
    return module, real, labels, quotas


class NaturalReferenceChecks(unittest.TestCase):
    def test_quota_complete_sampling_restores_natural_class_distribution_and_covariance(self):
        module, real_labels, quotas, rows, labels = natural_fixture()
        weights = losses.natural_reference_weights(labels, [8, 2], quotas)
        self.assertAlmostEqual(weights[labels == 0].sum(), .8)
        self.assertAlmostEqual(weights[labels == 1].sum(), .2)
        natural_rows = np.array([[1., 7., 5.], [6., 9., 2.]])[real_labels]
        audit = losses.natural_reference_covariance(rows, labels, [8, 2], quotas, 0, 2)
        expected = np.cov(natural_rows[:, [0, 2]], rowvar=False, ddof=0)[0, 1]
        self.assertAlmostEqual(audit["covariance"], expected, places=14)
        parts = module.components(torch.tensor(rows), torch.tensor(labels))
        self.assertAlmostEqual(float(parts["covariance"]), expected, places=14)
        self.assertAlmostEqual(float(parts["represented_natural_mass"]), 1.)
        np.testing.assert_allclose(parts["weights"].numpy(), weights, rtol=0., atol=1e-16)
        self.assertAlmostEqual(float(parts["effective_sample_size"]), 1./np.dot(weights, weights))

    def test_minibatch_missing_class_exposes_partial_reference_mass(self):
        module, _, _, rows, labels = natural_fixture()
        chosen = labels == 1
        parts = module.components(torch.tensor(rows[chosen]), torch.tensor(labels[chosen]))
        self.assertEqual(int(parts["represented_classes"]), 1)
        self.assertAlmostEqual(float(parts["represented_natural_mass"]), .2)
        self.assertAlmostEqual(float(parts["effective_sample_size"]), 8.)
        self.assertEqual(float(parts["covariance"]), 0.)

    def test_fixed_train_scale_and_tolerance_are_used_instead_of_fake_correlation(self):
        module, _, _, rows, labels = natural_fixture()
        parts = module.components(torch.tensor(rows), torch.tensor(labels))
        covariance = float(parts["covariance"])
        self.assertAlmostEqual(float(parts["scaled_covariance"]), covariance/8.)
        self.assertAlmostEqual(float(parts["loss"]), max(-covariance/8.-.01, 0.))
        # Positive covariance is never penalized.
        rows[:, 2] *= -1.
        self.assertEqual(float(module(torch.tensor(rows), torch.tensor(labels))), 0.)

    def test_negative_covariance_has_finite_nonzero_gradients(self):
        module, _, _, rows, labels = natural_fixture()
        fake = torch.tensor(rows, requires_grad=True)
        penalty = module(fake, torch.tensor(labels))
        penalty.backward()
        self.assertTrue(torch.isfinite(fake.grad).all())
        self.assertGreater(float(fake.grad.abs().sum()), 0.)
        np.testing.assert_array_equal(fake.grad[:, 1].numpy(), np.zeros(len(fake)))

    def test_collapsed_and_empty_fake_batches_have_finite_gradients(self):
        module, _, _, _, _ = natural_fixture()
        for size in (0, 5):
            fake = torch.full((size, 3), 2., dtype=torch.float64, requires_grad=True)
            labels = torch.zeros(size, dtype=torch.long)
            parts = module.components(fake, labels)
            self.assertEqual(float(parts["loss"]), 0.)
            self.assertEqual(float(parts["covariance"]), 0.)
            parts["loss"].backward()
            self.assertTrue(torch.isfinite(fake.grad).all())

    def test_zero_real_std_uses_fixed_floor_without_fake_variance_division(self):
        module = losses.NaturalReferenceRI([0, 0], [2.], [0., 0.],
                                           pm_index=0, ri_index=1, dtype=torch.float64)
        self.assertAlmostEqual(float(module.fixed_covariance_scale), 1e-10, places=20)
        fake = torch.zeros(2, 2, dtype=torch.float64, requires_grad=True)
        module(fake, torch.zeros(2, dtype=torch.long)).backward()
        self.assertTrue(torch.isfinite(fake.grad).all())

    def test_fixed_buffers_copy_inputs_do_not_consume_rng_and_have_no_parameters(self):
        state = torch.get_rng_state().clone()
        labels, quotas, std = np.array([0, 0, 1]), np.array([2., 3.]), np.array([1., 2.])
        module = losses.NaturalReferenceRI(labels, quotas, std, ri_index=1)
        before_q, before_std = module.quotas.clone(), module.train_std.clone()
        quotas[:] = 100.
        std[:] = 500.
        torch.testing.assert_close(module.quotas, before_q, rtol=0., atol=0.)
        torch.testing.assert_close(module.train_std, before_std, rtol=0., atol=0.)
        torch.testing.assert_close(torch.get_rng_state(), state, rtol=0., atol=0.)
        self.assertEqual(len(list(module.parameters())), 0)
        self.assertTrue(all(not x.requires_grad for x in module.buffers()))

    def test_missing_or_nonpositive_quota_and_unsupported_class_are_rejected(self):
        for quotas in ([2., 0.], [2., -1.], [2., np.nan], [2., np.inf]):
            with self.assertRaises(ValueError):
                losses.NaturalReferenceRI([0, 1], quotas, [1., 2.], ri_index=1)
            with self.assertRaises(ValueError):
                losses.natural_reference_weights([0, 1], [1, 1], quotas)
        with self.assertRaises(ValueError):
            losses.NaturalReferenceRI([0, 0], [2., 3.], [1., 2.], ri_index=1)
        with self.assertRaises(ValueError):
            losses.natural_reference_weights([0, 1], [2, 0], [1., 1.])

    def test_invalid_indices_scales_labels_and_nonfinite_rows_fail_explicitly(self):
        for kwargs in ({"pm_index": -1, "ri_index": 1},
                       {"pm_index": 0, "ri_index": 2},
                       {"pm_index": 0, "ri_index": 0},
                       {"pm_index": .1, "ri_index": 1}):
            with self.assertRaises(ValueError):
                losses.NaturalReferenceRI([0], [1.], [1., 2.], **kwargs)
        for std in ([1., np.nan], [-1., 2.]):
            with self.assertRaises(ValueError):
                losses.NaturalReferenceRI([0], [1.], std, ri_index=1)
        module, _, _, rows, labels = natural_fixture()
        for fake, target in ((torch.tensor(rows*np.nan), torch.tensor(labels)),
                             (torch.tensor(rows), torch.tensor(labels+2)),
                             (torch.tensor(rows), torch.tensor(labels, dtype=torch.float64))):
            with self.assertRaises(ValueError):
                module.components(fake, target)
        with self.assertRaises(ValueError):
            losses.natural_reference_covariance(rows*np.nan, labels, [8, 2], [2, 8], 0, 2)

    def test_audit_constant_marginal_marks_correlation_undefined(self):
        audit = losses.natural_reference_covariance(np.ones((2, 3)), [0, 0], [2], [1], 0, 2)
        self.assertEqual(audit["covariance"], 0.)
        self.assertTrue(np.isnan(audit["correlation"]))

    def test_positive_unit_conversion_preserves_fixed_scale_penalty(self):
        module, real_labels, quotas, rows, labels = natural_fixture()
        before = module(torch.tensor(rows), torch.tensor(labels))
        scales, offsets = np.array([20., 5., 100.]), np.array([100., -50., 400.])
        converted = losses.NaturalReferenceRI(real_labels, quotas, module.train_std.numpy()*scales,
                                               pm_index=0, ri_index=2, dtype=torch.float64)
        after = converted(torch.tensor(rows*scales+offsets), torch.tensor(labels))
        torch.testing.assert_close(before, after, rtol=1e-13, atol=1e-13)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_natural_covariance_and_gradients_match_cpu(self):
        cpu, _, _, rows, labels = natural_fixture(torch.float32)
        gpu, _, _, _, _ = natural_fixture(torch.float32)
        gpu = gpu.cuda()
        x = torch.tensor(rows, dtype=torch.float32, requires_grad=True)
        y = torch.tensor(rows, dtype=torch.float32, device="cuda", requires_grad=True)
        a = cpu.components(x, torch.tensor(labels))
        b = gpu.components(y, torch.tensor(labels, device="cuda"))
        a["loss"].backward()
        b["loss"].backward()
        for key in ("loss", "covariance", "scaled_covariance", "effective_sample_size"):
            torch.testing.assert_close(a[key], b[key].cpu(), rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(x.grad, y.grad.cpu(), rtol=2e-6, atol=2e-6)


class SparseChemicalChecks(unittest.TestCase):
    def test_sparse_eligibility_chemical_means_and_reliability_use_only_supplied_real(self):
        module, real, labels, _ = sparse_fixture()
        np.testing.assert_array_equal(module.eligible_classes.numpy(), [False, True, True, False])
        np.testing.assert_allclose(module.reliability.numpy(), [.1, .2, .5, 1.], rtol=0., atol=0.)
        for c in range(4):
            np.testing.assert_allclose(module.class_means[c].numpy(), real[labels == c][:, [1, 2]].mean(0))
        np.testing.assert_allclose(module.mean_scale.numpy(), real[:, [1, 2]].std(0, ddof=0))

    def test_mean_errors_are_quota_weighted_with_reliability_and_no_external_coefficient(self):
        module, real, labels, _ = sparse_fixture()
        fake = real.copy()
        fake[labels == 1, 1:3] += module.mean_scale.numpy()*2.
        fake[labels == 2, 1:3] += module.mean_scale.numpy()*3.
        parts = module.components(torch.tensor(fake), torch.tensor(labels))
        self.assertEqual(int(parts["represented_classes"]), 2)
        self.assertEqual(float(parts["quota_mass"]), 9.)
        np.testing.assert_allclose(parts["class_weights"].numpy(), [0., 1/3, 2/3, 0.])
        expected = (1/3)*.2*4.+(2/3)*.5*9.
        self.assertAlmostEqual(float(parts["loss"]), expected, places=14)

    def test_classes_missing_minimum_batch_count_are_removed_and_quotas_renormalized(self):
        module, real, labels, _ = sparse_fixture()
        chosen = np.r_[np.flatnonzero(labels == 1)[:1], np.flatnonzero(labels == 2)[:2]]
        parts = module.components(torch.tensor(real[chosen]), torch.tensor(labels[chosen]))
        np.testing.assert_array_equal(parts["represented_mask"].numpy(), [False, False, True, False])
        np.testing.assert_array_equal(parts["class_weights"].numpy(), [0., 0., 1., 0.])
        self.assertEqual(float(parts["quota_mass"]), 6.)

    def test_only_sparse_chemical_columns_receive_mean_loss_gradients(self):
        module, real, labels, _ = sparse_fixture()
        fake = torch.tensor(real, requires_grad=True)
        with torch.no_grad():
            fake[torch.tensor(labels == 1), 1:3] += .05
            fake[torch.tensor(labels == 2), 1:3] -= .05
        module(fake, torch.tensor(labels)).backward()
        self.assertTrue(torch.isfinite(fake.grad).all())
        self.assertGreater(float(fake.grad.abs().sum()), 0.)
        np.testing.assert_array_equal(fake.grad[:, [0, 3]].numpy(), np.zeros((len(fake), 2)))
        np.testing.assert_array_equal(fake.grad[np.isin(labels, [0, 3])].numpy(), np.zeros((11, 4)))

    def test_empty_no_sparse_and_constant_real_dimensions_are_safe(self):
        real, labels = np.full((5, 4), .5), np.zeros(5, dtype=np.int64)
        module = losses.SparseChemicalMeanTargets(real, labels, [2.], dtype=torch.float64)
        np.testing.assert_allclose(module.mean_scale.numpy(), [1e-5, 1e-5])
        for count in (0, 1, 4):
            fake = torch.full((count, 4), .5, dtype=torch.float64, requires_grad=True)
            penalty = module(fake, torch.zeros(count, dtype=torch.long))
            self.assertEqual(float(penalty), 0.)
            penalty.backward()
            self.assertTrue(torch.isfinite(fake.grad).all())
        reliable = losses.SparseChemicalMeanTargets(real, labels, [2.], rare_threshold=5, dtype=torch.float64)
        fake = torch.full((4, 4), 1., dtype=torch.float64, requires_grad=True)
        self.assertEqual(float(reliable(fake, torch.zeros(4, dtype=torch.long))), 0.)

    def test_reliability_and_standardization_are_invariant_to_unit_conversion(self):
        module, real, labels, quotas = sparse_fixture()
        fake = real.copy()
        fake[labels == 1, 1:3] += .03
        before = module(torch.tensor(fake), torch.tensor(labels))
        scale, offset = np.array([10., 20., 100., 5.]), np.array([0., 20., -100., 3.])
        converted = losses.SparseChemicalMeanTargets(real*scale+offset, labels, quotas, dtype=torch.float64)
        after = converted(torch.tensor(fake*scale+offset), torch.tensor(labels))
        torch.testing.assert_close(before, after, rtol=1e-13, atol=1e-13)

    def test_bad_indices_nonfinite_input_labels_and_quotas_are_rejected(self):
        module, real, labels, quotas = sparse_fixture()
        for indices in ((1, 1), (0, 4), (1., 2), (1,), (1, 2, 3)):
            with self.assertRaises(ValueError):
                losses.SparseChemicalMeanTargets(real, labels, quotas, chemical_indices=indices)
        for data, target, q in ((real*np.nan, labels, quotas),
                               (real, labels, [2., 0., 6., 8.]),
                               (real, labels.astype(float), quotas),
                               (real, labels+2, quotas)):
            with self.assertRaises(ValueError):
                losses.SparseChemicalMeanTargets(data, target, q)
        with self.assertRaises(ValueError):
            module(torch.tensor(real*np.nan), torch.tensor(labels))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_sparse_loss_and_gradients_match_cpu(self):
        cpu, real, labels, _ = sparse_fixture(torch.float32)
        gpu, _, _, _ = sparse_fixture(torch.float32)
        gpu.cuda()
        real[labels == 1, 1:3] += .03
        x = torch.tensor(real, dtype=torch.float32, requires_grad=True)
        y = torch.tensor(real, dtype=torch.float32, device="cuda", requires_grad=True)
        a = cpu.components(x, torch.tensor(labels))
        b = gpu.components(y, torch.tensor(labels, device="cuda"))
        a["loss"].backward()
        b["loss"].backward()
        torch.testing.assert_close(a["loss"], b["loss"].cpu(), rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(x.grad, y.grad.cpu(), rtol=2e-6, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
