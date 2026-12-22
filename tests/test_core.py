"""Consequential checks: signs, gradients, identities, quotas and time leakage."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_experiment as experiment
import numpy as np
import pandas as pd
import torch
from physics import PhysicalMap, balance_index, exact_quotas, physical_penalties
from optimization_utils import allocate_with_caps
from optimize_physical_acceptance import physics_acceptance


class CoreChecks(unittest.TestCase):
    def test_optional_generation_peak_filter_preserves_class_quota_rule(self):
        frame = pd.DataFrame({"PM25":[100., 265.7, 265.8, 50.]})
        inferred = np.array([2,2,2,1])
        np.testing.assert_array_equal(experiment.generation_acceptance_mask(frame, inferred, 2), [True,True,True,False])
        np.testing.assert_array_equal(experiment.generation_acceptance_mask(frame, inferred, 2, 265.7), [True,True,False,False])
        with self.assertRaises(ValueError):
            experiment.generation_acceptance_mask(frame, inferred, 2, float("nan"))

    def test_generator_sampler_matches_final_class_quotas(self):
        labels = np.array([0, 0, 0, 1, 1, 2])
        quotas = np.array([1., 3., 6.])
        weights = experiment.generator_sampling_weights(labels, quotas)
        mass = np.bincount(labels, weights=weights)
        np.testing.assert_allclose(mass / mass.sum(), quotas / quotas.sum())
        np.testing.assert_allclose(np.bincount(labels, weights=experiment.generator_sampling_weights(labels)), 1.)
        zero = experiment.generator_sampling_weights(labels, [0., 3., 6.])
        self.assertTrue(np.all(zero[labels == 0] == 0))
        with self.assertRaises(ValueError):
            experiment.generator_sampling_weights(labels, [1., -1., 2.])
        with self.assertRaises(ValueError):
            experiment.generator_sampling_weights(labels, [0., 0., 0.])

    def test_reverse_covariance_directions_are_penalized(self):
        wrong = torch.tensor([[0.2, 0.2, 0.8], [0.5, 0.5, 0.5], [0.8, 0.8, 0.2]], requires_grad=True)
        parts = physical_penalties(wrong, torch.ones(3), 0, 1, 2, 1.0, 0.0)
        self.assertGreater(float(parts["diffusion"].detach()), 0)
        self.assertGreater(float(parts["chemistry"].detach()), 0)
        (parts["diffusion"]+parts["chemistry"]).backward()
        self.assertTrue(torch.isfinite(wrong.grad).all())
        self.assertGreater(float(wrong.grad.abs().sum()), 0)
        correct = torch.tensor([[0.2, 0.8, 0.2], [0.5, 0.5, 0.5], [0.8, 0.2, 0.8]])
        good = physical_penalties(correct, torch.ones(3), 0, 1, 2, 1.0, 0.0)
        self.assertEqual(float(good["diffusion"]), 0)
        self.assertEqual(float(good["chemistry"]), 0)

    def test_peak_has_gradient_only_above_train_peak(self):
        values = torch.tensor([[0.8, 0.4, 0.3], [1.3, 0.3, 0.5]], requires_grad=True)
        parts = physical_penalties(values, torch.ones(3), 0, 1, 2, 1.0)
        parts["peak"].backward()
        self.assertEqual(float(values.grad[0, 0]), 0)
        self.assertGreater(float(values.grad[1, 0]), 0)

    def test_differentiable_identity_map_uses_physical_units(self):
        names = ["PM25", "NO2", "MDA8", "BLH", "U10", "V10"]
        mapping = PhysicalMap(names, np.zeros(6), np.ones(6), np.zeros(8), np.ones(8))
        x = torch.tensor([[40., 20., 80., 500., 3., 4.]], requires_grad=True)
        _, raw = mapping(x)
        self.assertAlmostEqual(float(raw[0, -2].detach()), 2500., places=3)
        self.assertAlmostEqual(float(raw[0, -1].detach()), 100., places=3)
        raw[:, -2:].sum().backward()
        self.assertGreater(float(x.grad[0, 3]), 0)
        self.assertGreater(float(x.grad[0, 1]), 0)

    def test_quotas_sum_and_prioritize_sparse_classes(self):
        q = exact_quotas(np.array([100, 20, 5]), 31)
        self.assertEqual(int(q.sum()), 31)
        self.assertTrue(q[2] > q[1] > q[0])
        self.assertEqual(int(exact_quotas(np.array([3, 5]), 0).sum()), 0)

    def test_balance_index_can_be_negative(self):
        self.assertAlmostEqual(balance_index(np.array([98, 1, 1])), -0.8818)

    def test_windows_exclude_current_and_future_target(self):
        values = np.arange(20).reshape(10, 2)
        c, targets, endpoints = experiment.construct_windows(values, 3)
        np.testing.assert_array_equal(c[0], values[:3])
        np.testing.assert_array_equal(targets[0], values[3])
        self.assertEqual(endpoints[0], 3)

    def test_next_day_does_not_use_endpoint_features(self):
        dates = pd.date_range("2020-01-01", periods=10)
        data = pd.DataFrame({"date":dates,"PM25":np.arange(10.),"DI":np.arange(10.)+20})
        x = experiment.task_features(data,["DI"],np.array([5]),3,"next_day")
        changed = data.copy()
        changed.loc[5:, ["PM25", "DI"]] = 99999
        after = experiment.task_features(changed,["DI"],np.array([5]),3,"next_day")
        np.testing.assert_array_equal(x,after)

    def test_candidate_selection_enforces_validation_guard(self):
        rows = [dict(ratio=0.,rmse_all=10.,rmse_pollution=30.),
                dict(ratio=.5,rmse_all=10.4,rmse_pollution=27.),
                dict(ratio=1.,rmse_all=12.,rmse_pollution=20.)]
        self.assertEqual(experiment.choose_candidate(rows,10.,{"max_overall_validation_degradation":.05})["ratio"],.5)

    def test_class_condition_is_used_only_by_generator_and_critic(self):
        cfg = {"class_conditioning":True,"n_classes":2,"noise_dim":2,"hidden_size":4,"dropout":0.,"critic_hidden":[10,10,10]}
        g = experiment.Generator(3,cfg,np.array([[0.,0.,0.],[1.,1.,1.]]))
        d = experiment.Critic(6,3,cfg)
        context = torch.zeros(2,2,3)
        labels = torch.tensor([0,1])
        fake = g(context,torch.zeros(2,2),labels)
        score = d(context,fake,labels)
        self.assertEqual(tuple(score.shape),(2,))
        self.assertFalse(torch.allclose(fake[0],fake[1]))
        score.sum().backward()
        self.assertTrue(torch.isfinite(g.embedding.weight.grad).all())

    def test_optimization_legacy_quotas_match_patent(self):
        np.testing.assert_array_equal(allocate_with_caps([100,20,5],31),exact_quotas(np.array([100,20,5]),31))

    def test_capped_allocation_redistributes_budget(self):
        counts = np.array([100,20,5])
        q = allocate_with_caps(counts,80,exponent=1.,cap_multiplier=3.)
        self.assertEqual(int(q.sum()),80)
        self.assertLessEqual(q[2],15)
        self.assertTrue(np.all(q<=counts*3))
        with self.assertRaises(ValueError):
            allocate_with_caps(counts,126,cap_multiplier=1.)

    def test_capped_allocation_stress(self):
        rng=np.random.default_rng(19)
        for _ in range(100):
            counts=rng.integers(1,100,36)
            total=int(rng.integers(0,counts.sum()*2))
            for exponent in [0.,.5,1.]:
                q=allocate_with_caps(counts,total,exponent=exponent,cap_multiplier=2.)
                self.assertEqual(int(q.sum()),total)
                self.assertTrue(np.all(q<=counts*2))

    def test_peak_standardization_preserves_sign_and_scaling(self):
        x=torch.tensor([[1.2,.4,.4]],requires_grad=True)
        old=physical_penalties(x,torch.tensor([.2,.2,.2]),0,1,2,1.,peak_standardize=False)
        new=physical_penalties(x,torch.tensor([.2,.2,.2]),0,1,2,1.,peak_standardize=True)
        self.assertAlmostEqual(float((new['peak']/old['peak']).detach()),25.,places=4)
        new['peak'].backward()
        self.assertGreater(float(x.grad[0,0]),0.)

    def test_actual_augmentation_checks_chemistry_after_reweighting(self):
        good=pd.DataFrame({'PM25':[10.,20.,30.],'BLH':[100.,100.,100.],
            'U10':[3.,2.,1.],'V10':[0.,0.,0.],'DI':[300.,200.,100.],
            'NO2':[5.,10.,15.],'MDA8':[5.,10.,15.],'RI_proxy':[10.,20.,30.],
            'requested_cluster':[0,1,2],'assigned_cluster':[0,1,2]})
        self.assertTrue(physics_acceptance(good,good)['passed'])
        bad=good.copy();bad['NO2']=[15.,10.,5.];bad['MDA8']=[15.,10.,5.];bad['RI_proxy']=[30.,20.,10.]
        self.assertFalse(physics_acceptance(bad,good)['passed'])

    def test_actual_augmentation_rejects_peak_and_identity_defects(self):
        good=pd.DataFrame({'PM25':[10.,20.,30.],'BLH':[100.,100.,100.],
            'U10':[3.,2.,1.],'V10':[0.,0.,0.],'DI':[300.,200.,100.],
            'NO2':[5.,10.,15.],'MDA8':[5.,10.,15.],'RI_proxy':[10.,20.,30.],
            'requested_cluster':[0,1,2],'assigned_cluster':[0,1,2]})
        peak=good.copy();peak.loc[2,'PM25']=31.
        self.assertFalse(physics_acceptance(peak,good)['passed'])
        identity=good.copy();identity.loc[0,'DI']=350.
        self.assertFalse(physics_acceptance(identity,good)['passed'])


if __name__ == "__main__":
    unittest.main(verbosity=2)
