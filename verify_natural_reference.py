"""Independent saved-artifact audit of the frozen natural-reference experiment.

No fitting, generator inference, checkpoint reselection or test-period scoring is
performed. Original quota-distribution RI success and natural-reference RI
success remain separate audit fields. Missing class support never receives a
silently renormalized "natural" certificate.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

# Establish sklearn's OpenMP runtime before importing torch on this host.
import run_experiment as ex
import full_environment_gan as joint
import optimize_experiment as opt
import verify_capped_recon2_physics as prior
import verify_class_consistency as class_audit
from optimization_utils import allocate_with_caps
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OLD = ROOT/'outputs'/'class_consistency_20261013'
REFERENCES = ROOT/'outputs'/'full_environment_gan_20261013'
DESIGN = ROOT/'outputs'/'class_consistency_design_20261013'
BOOK = Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx')
EPOCHS = [25, 30, 35, 40, 60, 80, 100]
PROFILES = {
    'natural_reference_ri': dict(class_consistency_weight=100., within_class_weight=.1,
                               sparse_chemical_mean_weight=0.),
    'natural_reference_ri_sparse_means': dict(class_consistency_weight=100., within_class_weight=.1,
                                            sparse_chemical_mean_weight=1.),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def branch(out, row):
    return out/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/row['profile']


def synthetic_rows(path):
    frame = pd.read_csv(path, float_precision='round_trip')
    # Reconstruct the exact precision used by the generator/map and predictor.
    frame[joint.FULL_NAMES] = frame[joint.FULL_NAMES].astype(np.float32)
    return frame


def weighted_corr(pm, ri, weights):
    pm = pm-np.dot(weights, pm)
    ri = ri-np.dot(weights, ri)
    denominator = np.sqrt(np.dot(weights, pm*pm)*np.dot(weights, ri*ri))
    return float(np.dot(weights, pm*ri)/denominator) if denominator > 1e-14 else None


def natural_reference_check(frame, counts, quotas):
    """Restore real class masses using actual per-class accepted row counts.

    With complete quotas this is n_c/q_c. If a class has zero generated support,
    covariance/correlation are unavailable; natural mass is explicitly partial.
    """
    counts, quotas = np.asarray(counts, int), np.asarray(quotas, int)
    assert counts.shape == quotas.shape and counts.sum() > 0
    if not len(frame):
        return dict(natural_reference_corr_pm_ri=None,
                    natural_reference_cov_pm_ri=None,
                    natural_reference_effective_sample_size=0.,
                    natural_reference_support_fraction=0.), None
    labels = frame.requested_cluster.to_numpy(int)
    assert labels.min() >= 0 and labels.max() < len(counts)
    observed = np.bincount(labels, minlength=len(counts))
    support = float(counts[observed > 0].sum()/counts.sum())
    if np.any((counts > 0)&(observed <= 0)):
        return dict(natural_reference_corr_pm_ri=None,
                    natural_reference_cov_pm_ri=None,
                    natural_reference_effective_sample_size=0.,
                    natural_reference_support_fraction=support), None
    weights = counts[labels]/observed[labels]
    weights /= weights.sum()
    class_mass = np.bincount(labels, weights=weights, minlength=len(counts))
    np.testing.assert_allclose(class_mass, counts/counts.sum(), rtol=1e-14, atol=1e-14)
    if np.array_equal(observed, quotas):
        intended = counts[labels]/quotas[labels]
        intended /= intended.sum()
        np.testing.assert_array_equal(weights, intended)
    pm = frame.PM25.to_numpy(float)
    ri = frame.RI_proxy.to_numpy(float)
    result = dict(natural_reference_corr_pm_ri=weighted_corr(pm, ri, weights),
        natural_reference_cov_pm_ri=float(weights@((pm-weights@pm)*(ri-weights@ri))),
        natural_reference_effective_sample_size=float(1./(weights@weights)),
        natural_reference_maximum_row_weight=float(weights.max()),
        natural_reference_support_fraction=1.)
    return result, weights


def reference_passed(physical, natural):
    """The declared reference gate, with every shared original guard retained."""
    return bool(physical.get('quota_complete', False) and physical.get('finite', False)
        and physical.get('domain_passed', False)
        and physical.get('corr_pm_di') is not None and physical['corr_pm_di'] <= 0
        and natural.get('natural_reference_support_fraction') == 1.
        and natural.get('natural_reference_corr_pm_ri') is not None
        and natural['natural_reference_corr_pm_ri'] >= 0
        and physical.get('peak_exceedance_rate') == 0
        and physical.get('class_mismatch_rate') == 0
        and physical.get('identity_WS_max_abs_error', 1) <= 1e-4
        and physical.get('identity_DI_max_abs_error', 1) <= .02
        and physical.get('identity_RI_max_abs_error', 1) <= .001
        and physical.get('generated_pm_std', 0) > 1e-6)


def primitive_derived(frame):
    """Reconstruct physical fields in float64 directly from saved primitives."""
    rebuilt = frame.copy()
    rebuilt['WS'] = np.hypot(frame.U10.to_numpy(float), frame.V10.to_numpy(float))
    rebuilt['DI'] = frame.BLH.to_numpy(float)*rebuilt.WS.to_numpy(float)
    rebuilt['RI_proxy'] = frame.NO2.to_numpy(float)+frame.MDA8.to_numpy(float)
    return rebuilt


def verify_probe(base, inventory, quotas, old_base):
    """Validate stored A/B gates and the recorded A-only choice, without inference."""
    records_by_bank = {
        'A': opt.read_json(base/'probe_A_scores.json'),
        'B': opt.read_json(base/'probe_B_audit.json'),
    }
    summary = []
    for bank, records in records_by_bank.items():
        assert [r['epoch'] for r in records] == EPOCHS
        metadata = opt.read_json(base/f'probe_inventory_{bank}.json')
        old_metadata = opt.read_json(old_base/f'probe_inventory_{bank}.json')
        # The natural-reference extension adds two explanatory metadata fields.
        common = {key: value for key, value in metadata.items()
                  if key not in ['ri_gate_reference', 'original_ri_gate_also_reported']}
        assert common == old_metadata, ('probe rows/RNG inventory changed', base, bank)
        assert metadata['bank'] == bank and metadata['histories_participate_in_training']
        assert metadata['selection_score_reconstruction_weight'] == 1.
        assert metadata['selection_score_moment_weight'] == 5.
        assert metadata['ri_gate_reference'] == 'Natural training class frequency'
        assert metadata['original_ri_gate_also_reported']
        ids, labels = np.asarray(metadata['endpoint_ids'], int), np.asarray(metadata['labels'], int)
        np.testing.assert_array_equal(inventory.cluster.loc[ids].to_numpy(), labels)
        assert ids.max() == metadata['maximum_endpoint_id'] and ids.max() <= inventory.index.max()
        assert metadata['active_classes'] == np.flatnonzero(quotas).tolist()
        per_class = 256 if bank == 'A' else 128
        assert len(ids) == metadata['probe_rows'] == per_class*len(quotas)
        for record in records:
            assert record['bank'] == bank
            if record.get('score') is None:
                assert not record['qualified']
                assert not record.get('original_qualified', False)
                continue
            assert abs(record['score']-(record['reconstruction']+5.*record['moments'])) < 1e-6
            common_pass = bool(record['finite']
                and record['covered_active_classes'] == record['n_active_classes'] == len(quotas)
                and record['minimum_class_matching_fraction'] > 0
                and record['domain_passed'] and record['peak_exceedance_rate'] == 0
                and np.isfinite(record['score'])
                and record['corr_pm_di'] is not None and record['corr_pm_di'] <= 0)
            natural_corr = record.get('natural_reference_corr_pm_ri')
            natural_qualified = bool(common_pass and natural_corr is not None and natural_corr >= 0)
            original_corr = record.get('corr_pm_ri_proxy')
            original_qualified = bool(common_pass and original_corr is not None and original_corr >= 0)
            assert record['qualified'] == natural_qualified
            assert record['original_qualified'] == original_qualified
            covariance = record.get('natural_reference_cov_pm_ri')
            if natural_corr is not None and covariance is not None:
                assert np.isfinite([natural_corr, covariance]).all()
                assert -1.-1e-12 <= natural_corr <= 1.+1e-12
                assert (natural_corr >= 0) == (covariance >= 0)
            summary.append(dict(bank=bank, epoch=record['epoch'],
                original_qualified=original_qualified, reference_qualified=natural_qualified,
                score=record['score'], score_and_stored_gates_verified=True))
    # Recalculate the frozen choice only to verify it; never save a replacement.
    expected = prior.checkpoint_choice(records_by_bank['A'], EPOCHS)
    choice = opt.read_json(base/'checkpoint_choice.json')
    assert choice['selected_epoch'] == expected
    assert choice['selection_uses_bank'] == 'A' and choice['audit_bank_B_does_not_reselect']
    assert choice['qualified_checkpoint_exists'] == (expected is not None)
    return dict(final=100, training_selected=expected), summary


def verify_targets(base, prep, quotas, calibration, expected_cfg, train):
    """Check frozen loss calibration independently from real eligible endpoints."""
    targets = opt.read_json(base/'class_loss_targets.json')
    assert targets['class_margin_cap'] == calibration['margin_cap']
    assert targets['weights'] == dict(class_consistency=100., within_class=.1)
    np.testing.assert_array_equal(targets['class_margins'], calibration['adaptive_margins'].astype(np.float32).astype(float))
    np.testing.assert_array_equal(targets['center_separation'], calibration['center_achievable_gaps'].astype(np.float32).astype(float))
    np.testing.assert_array_equal(targets['real_counts'], calibration['real_counts'])
    np.testing.assert_array_equal(targets['eligible_within_classes'], calibration['eligible_classes'])
    for field, expected_field in [('class_means', 'class_means'),
        ('class_population_variances', 'class_variances'), ('mean_scale', 'mean_scale'), ('std_scale', 'std_scale')]:
        np.testing.assert_array_equal(targets[field], calibration[expected_field].astype(np.float32).astype(float))
    np.testing.assert_array_equal(targets['quotas'], quotas)
    assert targets['checkpoint_score_unchanged']
    reference = opt.read_json(base/'reference_loss_targets.json')
    np.testing.assert_array_equal(reference['real_counts'], calibration['real_counts'])
    np.testing.assert_array_equal(reference['quotas'], quotas)
    assert reference['sparse_chemical_mean_weight'] == expected_cfg['sparse_chemical_mean_weight']
    assert reference['sparse_fields'] == ['MDA8', 'NO2']
    assert reference['sparse_real_count_range'] == [2, 9] and reference['sparse_min_batch_count'] == 2
    assert reference['tolerance'] == expected_cfg['covariance_tolerance']
    assert reference['original_RI_sign_gate_reported_separately']
    global_std = calibration['global_real_standard_deviations']
    fixed_std = np.asarray(reference['fixed_real_training_std'], np.float32)
    np.testing.assert_allclose(fixed_std, np.maximum(global_std, 1e-5), rtol=2e-6, atol=2e-7)
    indices = [joint.FULL_NAMES.index('MDA8'), joint.FULL_NAMES.index('NO2')]
    chemicals = calibration['normalized'][:, indices]
    labels = calibration['labels']; counts = calibration['real_counts']
    sparse_means = np.stack([chemicals[labels == c].mean(0) for c in range(len(quotas))])
    sparse_stds = chemicals.std(0, ddof=0)
    sparse_eligible = (counts >= 2)&(counts < 10)
    dimension_weights = np.full(len(joint.FULL_NAMES), .5/(len(joint.FULL_NAMES)-1)); dimension_weights[0] = .5
    for epoch in EPOCHS:
        saved = torch.load(base/'checkpoints'/f'epoch_{epoch:03d}.pt', map_location='cpu', weights_only=True)
        assert saved['epoch'] == epoch and saved['primitive_names'] == joint.PRIMITIVES
        assert saved['config'] == expected_cfg, (base, epoch, 'config')
        assert all(torch.isfinite(v).all().item() for v in saved['generator'].values())
        assert all(torch.isfinite(v).all().item() for v in saved['critic'].values())
        np.testing.assert_array_equal(saved['mapping']['full_minimum'].numpy(), np.asarray(prep['full_minimum'], np.float32))
        np.testing.assert_array_equal(saved['mapping']['full_span'].numpy(), np.asarray(prep['full_span'], np.float32))
        assert saved['mapping']['pm_upper'].item() <= float(train.PM25.max())
        ap, within = saved['class_objective_targets'], saved['within_objective_targets']
        np.testing.assert_array_equal(ap['class_margins'].numpy(), calibration['adaptive_margins'].astype(np.float32))
        np.testing.assert_array_equal(ap['center_separation'].numpy(), calibration['center_achievable_gaps'].astype(np.float32))
        np.testing.assert_array_equal(ap['feature_minimum'].numpy(), np.asarray(prep['clustering']['feature_minimum'], np.float32))
        np.testing.assert_array_equal(ap['feature_span'].numpy(), np.asarray(prep['clustering']['feature_span'], np.float32))
        for field in ['class_means', 'class_variances', 'class_standard_deviations',
                      'global_real_standard_deviations', 'mean_scale', 'std_scale']:
            np.testing.assert_array_equal(within[field].numpy(), calibration[field].astype(np.float32))
        np.testing.assert_array_equal(within['real_counts'].numpy(), counts)
        np.testing.assert_array_equal(within['eligible_classes'].numpy(), calibration['eligible_classes'])
        np.testing.assert_array_equal(within['quotas'].numpy(), quotas.astype(np.float32))
        np.testing.assert_array_equal(within['target_weights'].numpy(), dimension_weights.astype(np.float32))
        ri = saved['reference_ri_targets']
        np.testing.assert_array_equal(ri['real_counts'].numpy(), counts)
        np.testing.assert_array_equal(ri['quotas'].numpy(), quotas.astype(np.float32))
        np.testing.assert_array_equal(ri['class_importance'].numpy(), (counts/quotas).astype(np.float32))
        np.testing.assert_array_equal(ri['natural_class_frequencies'].numpy(), (counts/counts.sum()).astype(np.float32))
        np.testing.assert_array_equal(ri['train_std'].numpy(), fixed_std)
        expected_scale = np.float32(max(float(fixed_std[0]), 1e-5)*max(float(fixed_std[-1]), 1e-5))
        assert ri['fixed_covariance_scale'].item() == float(expected_scale)
        assert ri['tolerance'].item() == float(np.float32(expected_cfg['covariance_tolerance']))
        sparse = saved['sparse_mean_targets']
        np.testing.assert_array_equal(sparse['chemical_indices'].numpy(), indices)
        np.testing.assert_array_equal(sparse['real_counts'].numpy(), counts)
        np.testing.assert_array_equal(sparse['quotas'].numpy(), quotas.astype(np.float32))
        np.testing.assert_array_equal(sparse['class_means'].numpy(), sparse_means.astype(np.float32))
        np.testing.assert_array_equal(sparse['global_real_standard_deviations'].numpy(), sparse_stds.astype(np.float32))
        np.testing.assert_array_equal(sparse['mean_scale'].numpy(), np.maximum(sparse_stds, 1e-5).astype(np.float32))
        np.testing.assert_array_equal(sparse['eligible_classes'].numpy(), sparse_eligible)
        np.testing.assert_array_equal(sparse['reliability'].numpy(), np.minimum(counts/10., 1.).astype(np.float32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'outputs'/'natural_reference_20261014')
    args = parser.parse_args(); out = args.output.resolve()
    if not (out/'natural_reference_complete.json').exists():
        raise RuntimeError('Complete the frozen experiment before running the final independent audit.')
    protocol = opt.read_json(out/'protocol_before_training.json')['protocol']
    complete = opt.read_json(out/'natural_reference_complete.json')
    source = ROOT/'data'/'supplied_data.csv'
    assert sha(source) == protocol['source_csv_sha256'] == complete['source_csv_sha256']
    assert sha(BOOK) == protocol['original_xlsx_sha256']
    assert protocol['no_test_evaluation'] and complete['test_evaluations'] == 0
    assert protocol['no_validation_used_for_calibration_or_selection'] and protocol['no_hyperparameter_search']
    assert protocol['profiles'] == PROFILES
    assert protocol['seeds'] == [42, 2026, 3407] and len(protocol['folds']) == 3
    assert protocol['checkpoint_candidates'] == EPOCHS
    assert protocol['correlation_threshold'] == .3 and protocol['imbalance_threshold'] == .6
    assert protocol['generator_base_config']['correlation_threshold'] == .3
    assert protocol['generator_base_config']['imbalance_threshold'] == .6
    assert protocol['physics_weight'] == .2 and protocol['original_global_moment_weight'] == 5.
    assert protocol['within_real_variance_ddof'] == 0 and protocol['within_fake_variance_ddof'] == 1
    assert protocol['within_min_real_count'] == 10 and protocol['within_min_batch_count'] == 4
    assert protocol['ratio'] == .05 and protocol['synthetic_weight'] == .25
    assert protocol['sparse_mean_fields'] == ['MDA8', 'NO2']
    assert protocol['sparse_real_count_range'] == [2, 9] and protocol['sparse_min_batch_count'] == 2
    assert complete['new_gans'] == protocol['n_new_gans'] == 18 and complete['completed']
    assert complete['original_excel_unchanged']
    assert sha(DESIGN/'class_design_audit.json') == protocol['design_audit_sha256']
    for name, digest in opt.read_json(out/'code_sha256.json').items():
        assert sha(out/'code_snapshot'/name) == digest, ('snapshot', name)
        assert sha(ROOT/name) == digest, ('working source differs from frozen run', name)

    data = pd.read_csv(source, float_precision='round_trip')
    data['date'] = pd.to_datetime(data.Date.astype(str), format='%Y%m%d')
    data = ex.engineer(data[data.date <= pd.Timestamp('2023-08-31')].sort_values('date').reset_index(drop=True))
    metrics = pd.read_csv(out/'validation_metrics.csv', float_precision='round_trip')
    quality = pd.read_csv(out/'accepted_quality.csv', float_precision='round_trip')
    reference = pd.read_csv(out/'reference_metrics.csv', float_precision='round_trip')
    gan_reference = pd.read_csv(out/'reference_gan_metrics.csv', float_precision='round_trip')
    gan_quality = pd.read_csv(out/'reference_gan_quality.csv', float_precision='round_trip')
    incumbent = pd.read_csv(out/'incumbent_inverse_R2_context.csv', float_precision='round_trip')
    assert not metrics.duplicated(['fold', 'seed', 'profile', 'checkpoint_strategy', 'kind']).any()
    assert not quality.duplicated(['fold', 'seed', 'profile', 'checkpoint_strategy']).any()
    assert len(quality) == 36 == complete['generation_sets']
    assert len(metrics) == complete['prediction_rows'] and len(metrics) <= 108
    assert len(reference) == 54 and len(gan_reference) == 54 and len(gan_quality) == 18 and len(incumbent) == 54
    assert complete['baseline_reference_gan_rows'] == len(gan_reference)
    assert complete['baseline_reference_quality_rows'] == len(gan_quality)
    fits = sum(not prior.flag(value) for value in metrics.fit_reused)
    assert fits == complete['new_prediction_fits']
    assert len(metrics)-fits == complete['prediction_copies']
    cohorts, choices, configs = {}, {}, {}
    metric_diffs, model_diffs, quality_diffs, reference_diffs = [], [], [], []
    choice_audit, probe_audit, calibration_audit, warm_audit, quality_audit = [], [], [], [], []
    torch.set_num_threads(4)
    for name, (train_end, val_end) in protocol['folds'].items():
        folder = out/f'fold_{name}'; old_folder = OLD/f'fold_{name}'
        prep = opt.read_json(folder/'fold_preprocessing.json')
        old_prep = opt.read_json(old_folder/'fold_preprocessing.json')
        train = data[data.date <= pd.Timestamp(train_end)].reset_index(drop=True)
        val = data[(data.date > pd.Timestamp(train_end))&(data.date <= pd.Timestamp(val_end))].reset_index(drop=True)
        assert len(train) == prep['n_train'] and len(val) == prep['n_validation']
        assert val.date.max() < pd.Timestamp('2023-09-01')
        assert prep['clustering']['B'] >= .6 and not prep['clustering']['expansion_triggered']
        for key in ['train_end', 'validation_end', 'n_train', 'n_eligible', 'n_validation',
                    'full_minimum', 'full_span', 'selection', 'clustering', 'primitives', 'predictors']:
            assert prep[key] == old_prep[key], (name, key)
        assert prep['predictors'] == joint.PREDICTORS and prep['primitives'] == joint.PRIMITIVES
        for filename in ['eligible_training_clusters.csv', 'cluster_centers.csv']:
            assert sha(folder/filename) == sha(old_folder/filename), (name, filename)
        inventory = pd.read_csv(folder/'eligible_training_clusters.csv', parse_dates=['date']).set_index('endpoint_id')
        np.testing.assert_array_equal(inventory.index.to_numpy(), np.arange(protocol['generator_base_config']['window'], len(train)))
        np.testing.assert_array_equal(inventory.date.to_numpy(), train.iloc[inventory.index].date.to_numpy())
        quota_info = opt.read_json(folder/'quota_capped_inverse.json')
        quotas, counts = np.asarray(quota_info['quotas'], int), np.asarray(quota_info['ap_counts'], int)
        assert quotas.sum() == round(len(inventory)*.05) == quota_info['total']
        assert counts.sum() == len(train) and np.all(quotas <= 3*counts) and np.all(quotas > 0)
        np.testing.assert_array_equal(allocate_with_caps(counts, int(quotas.sum()), exponent=1., cap_multiplier=3.), quotas)
        eligible_counts = np.bincount(inventory.cluster.to_numpy(int), minlength=len(quotas))
        np.testing.assert_array_equal(eligible_counts, quota_info['eligible_counts'])
        np.testing.assert_array_equal(quotas, opt.read_json(old_folder/'quota_capped_inverse.json')['quotas'])
        centers = pd.read_csv(folder/'cluster_centers.csv', float_precision='round_trip')
        calibration = class_audit.expected_calibration(train, inventory, prep, centers, quotas)
        recorded = opt.read_json(folder/'class_consistency_calibration.json')
        assert abs(recorded['margin_cap']-calibration['margin_cap']) < 1e-12
        assert abs(protocol['margin_caps'][name]-calibration['margin_cap']) < 1e-12
        np.testing.assert_array_equal(recorded['adaptive_margins'], calibration['adaptive_margins'].astype(np.float32).astype(float))
        np.testing.assert_array_equal(recorded['real_counts'], eligible_counts)
        assert recorded['eligible_moment_classes'] == np.flatnonzero(eligible_counts >= 10).tolist()
        assert recorded['all_real_endpoints_match_AP_request'] and not recorded['original_trigger']
        calibration_audit.append(dict(fold=name, margin_cap=calibration['margin_cap'],
            AP_labels_and_quotas_unchanged=True, real_counts_eligible_endpoints=True,
            original_B=float(prep['clustering']['B']), original_trigger=False,
            passed=True))
        cohorts[name] = (train, val, prep, quotas, inventory, centers, eligible_counts)
        for seed in protocol['seeds']:
            old_base = old_folder/f'seed_{seed}'/'class_and_moments'
            old_logs = pd.read_csv(old_base/'training_losses.csv', float_precision='round_trip')
            old_cfg = torch.load(old_base/'checkpoints'/'epoch_100.pt', map_location='cpu', weights_only=True)['config']
            for profile in PROFILES:
                base = folder/f'seed_{seed}'/profile
                state = opt.read_json(base/'training_complete.json')
                assert state['completed'] and state['seed'] == seed and state['epochs'] == 100
                assert state['checkpoint_candidates'] == EPOCHS
                assert state['calibrated_reference_constraint'] and state['new_penalties_inactive_during_warmup']
                assert state['class_consistency_weight'] == 100. and state['within_class_weight'] == .1
                assert state['sparse_chemical_mean_weight'] == PROFILES[profile]['sparse_chemical_mean_weight']
                logs = pd.read_csv(base/'training_losses.csv', float_precision='round_trip')
                np.testing.assert_array_equal(logs.epoch.to_numpy(), np.arange(1, 101))
                assert logs.phase.tolist() == ['pretrain']*20+['adversarial']*80
                assert np.isfinite(logs.drop(columns='phase').to_numpy()).all()
                assert logs.peak.max() == 0
                inactive = ['class_consistency', 'within_class_moments', 'within_class_mean',
                    'within_class_std', 'within_represented_classes', 'reference_chemistry',
                    'reference_covariance', 'reference_scaled_covariance', 'sparse_chemical_mean',
                    'sparse_represented_classes']
                assert (logs.loc[:19, inactive].to_numpy() == 0).all()
                if profile == 'natural_reference_ri':
                    assert (logs[['sparse_chemical_mean', 'sparse_represented_classes']].to_numpy() == 0).all()
                np.testing.assert_allclose(logs.within_class_moments.to_numpy(),
                    logs.within_class_mean.to_numpy()+logs.within_class_std.to_numpy(), rtol=2e-7, atol=2e-7)
                assert (logs[['class_consistency', 'within_class_moments', 'reference_chemistry', 'sparse_chemical_mean']].to_numpy() >= 0).all()
                objective = (logs.adversarial+2.*logs.reconstruction+5.*logs.moments
                    +.2*(logs.peak+logs.diffusion+logs.reference_chemistry)
                    +100.*logs.class_consistency+.1*logs.within_class_moments
                    +PROFILES[profile]['sparse_chemical_mean_weight']*logs.sparse_chemical_mean)
                np.testing.assert_allclose(logs.generator_total.iloc[20:].to_numpy(), objective.iloc[20:].to_numpy(), rtol=3e-7, atol=3e-6)
                numeric = [column for column in old_logs.columns if column not in ['epoch', 'phase']]
                warm_difference = float(np.max(np.abs(logs.loc[:19, numeric].to_numpy()-old_logs.loc[:19, numeric].to_numpy())))
                assert warm_difference == 0, (name, seed, profile, 'warmup mismatch')
                warm_audit.append(dict(fold=name, seed=seed, profile=profile,
                    maximum_first20_warmup_difference=warm_difference, prior_reference=str(old_base), passed=True))
                selected, probes = verify_probe(base, inventory, quotas, old_base)
                choices[(name, seed, profile)] = selected
                for row in probes:
                    probe_audit.append(dict(fold=name, seed=seed, profile=profile, **row))
                choice_audit.append(dict(fold=name, seed=seed, profile=profile,
                    selected_epoch=selected['training_selected'], A_only_choice_verified=True,
                    B_never_reselects=True, qualification_reference='natural_training_frequency', passed=True))
                expected_cfg = dict(protocol['generator_base_config'], n_classes=len(quotas),
                    pm_minimum=prep['full_minimum'][0], pm_span=prep['full_span'][0],
                    pm_maximum=float(train.PM25.max()), **PROFILES[profile],
                    class_margin_cap=protocol['margin_caps'][name], gan_class_probabilities=(quotas/quotas.sum()).tolist())
                for key, value in old_cfg.items():
                    if key != 'profile':
                        assert expected_cfg[key] == value, (name, seed, profile, 'baseline config changed', key)
                verify_targets(base, prep, quotas, calibration, expected_cfg, train)
                configs[(name, seed, profile)] = expected_cfg
            first = dict(configs[(name, seed, 'natural_reference_ri')])
            second = dict(configs[(name, seed, 'natural_reference_ri_sparse_means')])
            assert first.pop('sparse_chemical_mean_weight') == 0.
            assert second.pop('sparse_chemical_mean_weight') == 1. and first == second

    quality_lookup = {}
    for row in quality.to_dict('records'):
        train, val, prep, quotas, inventory, centers, counts = cohorts[row['fold']]
        base = branch(out, row); destination = base/row['checkpoint_strategy']
        epoch = choices[(row['fold'], int(row['seed']), row['profile'])][row['checkpoint_strategy']]
        actual_epoch = None if pd.isna(row['checkpoint_epoch']) else int(row['checkpoint_epoch'])
        assert actual_epoch == epoch
        assert row['physics_weight'] == .2 and row['class_consistency_weight'] == 100. and row['within_class_weight'] == .1
        assert row['sparse_chemical_mean_weight'] == PROFILES[row['profile']]['sparse_chemical_mean_weight']
        applicable = metrics[(metrics.fold == row['fold'])&(metrics.seed == row['seed'])
            &(metrics.profile == row['profile'])&(metrics.checkpoint_strategy == row['checkpoint_strategy'])]
        if epoch is None:
            assert not prior.flag(row['selected_checkpoint_available']) and row['n_generated'] == 0
            assert not prior.flag(row['original_physics_passed']) and not prior.flag(row['reference_constraint_passed'])
            assert (destination/'selection_failure.json').exists() and len(applicable) == 0
            quality_audit.append(dict(fold=row['fold'], seed=row['seed'], profile=row['profile'],
                checkpoint_strategy=row['checkpoint_strategy'], selected_checkpoint_available=False,
                original_passed=False, reference_constraint_passed=False, audit_passed=True))
            continue
        assert prior.flag(row['selected_checkpoint_available'])
        frame = synthetic_rows(destination/'synthetic.csv')
        completion = pd.read_csv(destination/'quota_completion.csv')
        got = np.bincount(frame.requested_cluster.to_numpy(int), minlength=len(quotas))
        assert not completion.cluster.duplicated().any()
        np.testing.assert_array_equal(completion.cluster.to_numpy(int), np.flatnonzero(quotas))
        np.testing.assert_array_equal(completion.requested.to_numpy(int), quotas[completion.cluster.to_numpy(int)])
        logged = np.zeros(len(quotas), int); logged[completion.cluster.to_numpy(int)] = completion.accepted.to_numpy(int)
        np.testing.assert_array_equal(got, logged); assert np.all(got <= quotas)
        assert np.all(completion.attempted >= completion.accepted)
        np.testing.assert_array_equal(inventory.cluster.loc[frame.context_id.to_numpy(int)].to_numpy(), frame.requested_cluster.to_numpy())
        primitive_class_disagreement = 0
        if len(frame):
            assigned = class_audit.similarities(frame, prep['selection']['selected'], centers, prep['clustering']).argmax(axis=1)
            np.testing.assert_array_equal(assigned, frame.assigned_cluster.to_numpy())
            # A secondary physical reconstruction checks precision-sensitive class boundaries.
            reconstructed = class_audit.similarities(primitive_derived(frame), prep['selection']['selected'], centers, prep['clustering']).argmax(axis=1)
            primitive_class_disagreement = int((reconstructed != assigned).sum())
            assert primitive_class_disagreement == 0, (destination, 'primitive-derived AP mismatch')
        physical = prior.physical_checks(frame, train, quotas)
        for key, value in physical.items():
            quality_diffs.append(prior.equivalent(value, row[key]))
        natural, weights = natural_reference_check(frame, counts, quotas)
        for key, value in natural.items():
            quality_diffs.append(prior.equivalent(value, row[key]))
        original_pass = physical['passed']; natural_pass = reference_passed(physical, natural)
        assert prior.flag(row['original_physics_passed']) == original_pass
        assert prior.flag(row['reference_constraint_passed']) == natural_pass
        if len(frame):
            assert physical['peak_exceedance_rate'] == 0 and physical['domain_passed']
        eligible = physical['quota_complete'] and physical.get('finite', False)
        assert len(applicable) == (3 if eligible else 0)
        if eligible:
            assert set(applicable.kind) == {'rf', 'hgb', 'svr'}
            assert all(prior.flag(v) == original_pass for v in applicable.physics_passed)
            assert all(prior.flag(v) == original_pass for v in applicable.original_physics_passed)
            assert all(prior.flag(v) == natural_pass for v in applicable.reference_constraint_passed)
        quality_lookup[(row['fold'], int(row['seed']), row['profile'], row['checkpoint_strategy'])] = physical
        quality_audit.append(dict(fold=row['fold'], seed=row['seed'], profile=row['profile'],
            checkpoint_strategy=row['checkpoint_strategy'], selected_checkpoint_available=True,
            checkpoint_epoch=epoch, n_generated=len(frame), quota_complete=physical['quota_complete'],
            original_passed=original_pass, reference_constraint_passed=natural_pass,
            natural_support_fraction=natural['natural_reference_support_fraction'],
            natural_effective_sample_size=natural['natural_reference_effective_sample_size'],
            original_corr_pm_ri=physical.get('corr_pm_ri_proxy'),
            natural_corr_pm_ri=natural['natural_reference_corr_pm_ri'],
            primitive_derived_AP_disagreements=primitive_class_disagreement, audit_passed=True))

    for row in metrics.to_dict('records'):
        train, val, prep, quotas, inventory, centers, counts = cohorts[row['fold']]
        destination = branch(out, row)/row['checkpoint_strategy']
        frame = synthetic_rows(destination/'synthetic.csv')
        result = class_audit.check_saved_prediction(row, destination/f"predictions_{row['kind']}.csv",
            train, val, inventory, metric_diffs, model_diffs, frame)
        baseline = reference[(reference.fold == row['fold'])&(reference.seed == row['seed'])
            &(reference.kind == row['kind'])&(reference.role == 'no_augmentation')].iloc[0].to_dict()
        prior.equivalent(opt.validation_score(result, baseline), row['score'])
        assert opt.passes_guard(result, baseline) == prior.flag(row['prediction_guard'])
        duplicate_same_state = metrics[(metrics.fold == row['fold'])&(metrics.seed == row['seed'])
            &(metrics.profile == row['profile'])&(metrics.checkpoint_epoch == row['checkpoint_epoch'])
            &(metrics.kind == row['kind'])]
        assert sum(not prior.flag(v) for v in duplicate_same_state.fit_reused) == 1
        if prior.flag(row['fit_reused']):
            first = branch(out, row)/row['fit_reused_from_strategy']
            assert row['fit_reused_from_strategy'] != row['checkpoint_strategy']
            for filename in [f"predictor_{row['kind']}.joblib", f"predictions_{row['kind']}.csv", 'synthetic.csv']:
                assert sha(destination/filename) == sha(first/filename), (destination, filename)
    # References are recalculated from saved predictions, never fit again.
    for row in gan_reference.to_dict('records'):
        train, val, prep, quotas, inventory, centers, counts = cohorts[row['fold']]
        class_audit.check_saved_prediction(row, Path(row['source_folder'])/f"predictions_{row['kind']}.csv",
            train, val, inventory, reference_diffs)
    for row in reference.to_dict('records'):
        train, val, prep, quotas, inventory, centers, counts = cohorts[row['fold']]
        path = REFERENCES/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/row['policy']/row['role']/f"weight_{row['synthetic_weight']:g}"/f"predictions_{row['kind']}.csv"
        class_audit.check_saved_prediction(row, path, train, val, inventory, reference_diffs)
    for row in incumbent.to_dict('records'):
        train, val, prep, quotas, inventory, centers, counts = cohorts[row['fold']]
        path = Path(row['source_batch'])/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/'patent_inverse'/'recon_2'/row['checkpoint_strategy']/f"predictions_covariance_gan_{row['kind']}.csv"
        class_audit.check_saved_prediction(row, path, train, val, inventory, reference_diffs)
    for row in gan_quality.to_dict('records'):
        train, val, prep, quotas, inventory, centers, counts = cohorts[row['fold']]
        assert not pd.isna(row['checkpoint_epoch']) and prior.flag(row['selected_checkpoint_available'])
        frame = synthetic_rows(Path(row['source_folder'])/'synthetic.csv')
        for key, value in prior.physical_checks(frame, train, quotas).items():
            quality_diffs.append(prior.equivalent(value, row[key]))

    maximum = lambda values: max(values, default=0.)
    assert maximum(metric_diffs) == 0, maximum(metric_diffs)
    assert maximum(quality_diffs) == 0, maximum(quality_diffs)
    assert maximum(reference_diffs) == 0, maximum(reference_diffs)
    assert maximum(model_diffs) < 1e-10
    assert len(warm_audit) == len(choice_audit) == 18
    for filename, rows in [
        ('independent_checkpoint_choice_audit.csv', choice_audit),
        ('independent_probe_gate_audit.csv', probe_audit),
        ('independent_class_calibration_audit.csv', calibration_audit),
        ('independent_prior_warmup_audit.csv', warm_audit),
        ('independent_reference_constraint_audit.csv', quality_audit),
    ]:
        pd.DataFrame(rows).to_csv(out/filename, index=False)
    audit = dict(completed=True, passed=True, new_gans=18, generator_sets=len(quality),
        baseline_generator_sets=len(gan_quality), prediction_rows=len(metrics),
        actual_new_prediction_fits=fits, prediction_copies=len(metrics)-fits,
        models_reloaded=len(model_diffs), reference_prediction_rows=len(gan_reference)+len(reference)+len(incumbent),
        maximum_metric_recalculation_difference=maximum(metric_diffs),
        maximum_model_prediction_difference=maximum(model_diffs),
        maximum_physical_and_natural_gate_recalculation_difference=maximum(quality_diffs),
        maximum_reference_metric_recalculation_difference=maximum(reference_diffs),
        all18_first20_warmups_identical_to_prior=True, all18_A_only_selection_choices_verified=True,
        probe_B_does_not_reselect=True, frozen_0_3_and_0_6_thresholds_unchanged=True,
        profiles_only_differ_in_sparse_chemical_mean_weight=True,
        quota_context_train_cohorts_and_AP_labels_verified=True,
        natural_reference_weights_use_eligible_counts_and_actual_generated_class_counts=True,
        incomplete_support_never_certified_natural=True,
        original_RI_and_reference_RI_gates_reported_separately=True,
        primitive_derived_AP_labels_verified=True, training_only_loss_targets_verified=True,
        code_snapshot_and_current_source_hashes_verified=True,
        original_excel_unchanged=True, original_xlsx_sha256=sha(BOOK), source_csv_sha256=sha(source),
        no_model_fitting=True, no_generator_inference=True, no_test_evaluation=True,
        no_checkpoint_reselection=True,
        audit_scope='Stored A/B score coefficients and qualification gates checked; raw probe outputs were not independently regenerated',
        independent_auditor_sha256=sha(Path(__file__)),
        original_passed_generation_sets=sum(bool(row['original_passed']) for row in quality_audit),
        reference_passed_generation_sets=sum(bool(row['reference_constraint_passed']) for row in quality_audit))
    ex.dump_json(out/'natural_reference_integrity_audit.json', audit)
    print(f"Passed: 18 GANs, {len(quality)} generation sets, {len(metrics)} saved model rows; "
          f"{fits} new fits / {len(metrics)-fits} copies; max model difference {maximum(model_diffs):.3g}.", flush=True)


if __name__ == '__main__':
    main()
