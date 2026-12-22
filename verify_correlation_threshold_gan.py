"""Independent saved-artifact audit for the separate .20 AP-filter GAN trial.

This verifier performs no fitting or generator inference and scores no test
period. It checks the original quota-distribution DI/RI gates, independently
recalculates the new .20 training-only AP margin, and treats matched bootstrap
fits, reused no-augmentation references and checkpoint copies separately.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import run_experiment as ex  # Initialize sklearn before torch on Windows.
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
AUDIT = ROOT/'outputs'/'correlation_threshold_sensitivity_20261014'
BOOK = Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx')
PROFILE = 'correlation_0.20'
EPOCHS = [25, 30, 35, 40, 60, 80, 100]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def branch(out, row):
    return out/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/PROFILE


def read_generated(path):
    frame = pd.read_csv(path, float_precision='round_trip')
    frame[joint.FULL_NAMES] = frame[joint.FULL_NAMES].astype(np.float32)
    return frame


def primitive_derived(frame):
    rebuilt = frame.copy()
    rebuilt['WS'] = np.hypot(frame.U10.to_numpy(float), frame.V10.to_numpy(float))
    rebuilt['DI'] = frame.BLH.to_numpy(float)*rebuilt.WS.to_numpy(float)
    rebuilt['RI_proxy'] = frame.NO2.to_numpy(float)+frame.MDA8.to_numpy(float)
    return rebuilt


def covariance_bound(real, labels, quotas):
    """Independent raw-unit Cauchy bound under this trial's quota frequencies."""
    means, stds, covariances = [], [], []
    for c in range(len(quotas)):
        values = real.loc[labels == c, ['PM25', 'RI_proxy']].to_numpy(float)
        assert len(values) > 0
        mu = values.mean(0)
        means.append(mu); stds.append(values.std(0, ddof=0))
        covariances.append(float(np.mean((values[:, 0]-mu[0])*(values[:, 1]-mu[1]))))
    means, stds = np.asarray(means), np.asarray(stds)
    p = np.asarray(quotas, float); p /= p.sum()
    between = float(p@((means[:, 0]-p@means[:, 0])*(means[:, 1]-p@means[:, 1])))
    maximum_within = float(p@(stds[:, 0]*stds[:, 1]))
    actual = between+float(p@np.asarray(covariances))
    return dict(between_covariance=between, maximum_within_covariance=maximum_within,
                upper_bound=between+maximum_within, actual_covariance=actual), means, stds, covariances


def verify_training_targets(base, prep, quotas, calibration, config, train):
    targets = opt.read_json(base/'class_loss_targets.json')
    assert targets['class_margin_cap'] == calibration['margin_cap']
    assert targets['weights'] == dict(class_consistency=100., within_class=.1)
    np.testing.assert_array_equal(targets['class_margins'], calibration['adaptive_margins'].astype(np.float32).astype(float))
    np.testing.assert_array_equal(targets['center_separation'], calibration['center_achievable_gaps'].astype(np.float32).astype(float))
    np.testing.assert_array_equal(targets['real_counts'], calibration['real_counts'])
    np.testing.assert_array_equal(targets['eligible_within_classes'], calibration['eligible_classes'])
    for field, source in [('class_means', 'class_means'), ('class_population_variances', 'class_variances'),
                          ('mean_scale', 'mean_scale'), ('std_scale', 'std_scale')]:
        np.testing.assert_array_equal(targets[field], calibration[source].astype(np.float32).astype(float))
    np.testing.assert_array_equal(targets['quotas'], quotas)
    assert targets['checkpoint_score_unchanged']
    assert not (base/'reference_loss_targets.json').exists()
    dimension_weights = np.full(len(joint.FULL_NAMES), .5/(len(joint.FULL_NAMES)-1)); dimension_weights[0] = .5
    for epoch in EPOCHS:
        saved = torch.load(base/'checkpoints'/f'epoch_{epoch:03d}.pt', map_location='cpu', weights_only=True)
        assert saved['epoch'] == epoch and saved['primitive_names'] == joint.PRIMITIVES
        assert saved['config'] == config, (base, epoch, 'frozen config')
        assert 'reference_ri_targets' not in saved and 'sparse_mean_targets' not in saved
        assert all(torch.isfinite(value).all().item() for value in saved['generator'].values())
        assert all(torch.isfinite(value).all().item() for value in saved['critic'].values())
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
        np.testing.assert_array_equal(within['real_counts'].numpy(), calibration['real_counts'])
        np.testing.assert_array_equal(within['eligible_classes'].numpy(), calibration['eligible_classes'])
        np.testing.assert_array_equal(within['quotas'].numpy(), quotas.astype(np.float32))
        np.testing.assert_array_equal(within['target_weights'].numpy(), dimension_weights.astype(np.float32))


def verify_completion(frame, completion, quotas, inventory, include_zero_quota_classes=False):
    got = np.bincount(frame.requested_cluster.to_numpy(int), minlength=len(quotas))
    assert not completion.cluster.duplicated().any()
    expected_classes = np.arange(len(quotas)) if include_zero_quota_classes else np.flatnonzero(quotas)
    np.testing.assert_array_equal(completion.cluster.to_numpy(int), expected_classes)
    np.testing.assert_array_equal(completion.requested.to_numpy(int), quotas[completion.cluster.to_numpy(int)])
    recorded = np.zeros(len(quotas), int)
    recorded[completion.cluster.to_numpy(int)] = completion.accepted.to_numpy(int)
    np.testing.assert_array_equal(got, recorded); assert np.all(got <= quotas)
    assert np.all(completion.attempted >= completion.accepted)
    np.testing.assert_array_equal(inventory.cluster.loc[frame.context_id.to_numpy(int)].to_numpy(), frame.requested_cluster.to_numpy())
    return got


def old_reference_path(row):
    return REFERENCES/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/row['policy']/row['role']/f"weight_{row['synthetic_weight']:g}"/f"predictions_{row['kind']}.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'outputs'/'correlation_threshold_gan_20261014')
    args = parser.parse_args(); out = args.output.resolve()
    if not (out/'correlation_threshold_gan_complete.json').exists():
        raise RuntimeError('Complete the frozen threshold experiment before its final audit.')
    protocol = opt.read_json(out/'protocol_before_training.json')['protocol']
    complete = opt.read_json(out/'correlation_threshold_gan_complete.json')
    source = ROOT/'data'/'supplied_data.csv'
    assert complete['completed'] and complete['new_gans'] == protocol['n_new_gans'] == 9
    assert complete['new_ap_preparation_fits'] == protocol['n_new_ap_preparation_fits'] == 3
    assert complete['test_evaluations'] == 0 and protocol['no_old_test_scoring']
    assert complete['original_excel_unchanged'] and complete['source_csv_unchanged']
    assert sha(source) == protocol['source_csv_sha256'] and sha(BOOK) == protocol['original_xlsx_sha256']
    assert sha(OLD/'protocol_before_training.json') == protocol['prior_protocol_sha256']
    assert protocol['profile'] == PROFILE and protocol['seeds'] == [42, 2026, 3407]
    assert len(protocol['folds']) == 3 and protocol['checkpoint_candidates'] == EPOCHS
    assert protocol['correlation_threshold'] == .20 and protocol['original_correlation_reference'] == .30
    assert protocol['imbalance_trigger'] == .6
    assert protocol['generator_base_config']['correlation_threshold'] == .20
    assert protocol['generator_base_config']['imbalance_threshold'] == .6
    assert protocol['choice_does_not_use_validation_RMSE']
    assert protocol['no_validation_used_for_GAN_training_AP_margin_or_checkpoint_selection']
    assert protocol['class_margin_targets_training_only'] and protocol['class_margin_calibrated_separately_per_new_0_20_fold']
    assert protocol['prior_audit_bounds_nonnegative_not_full_joint_feasibility']
    assert protocol['no_natural_reference_loss'] and protocol['no_sparse_chemical_means_loss']
    assert protocol['ratio'] == .05 and protocol['cap_multiplier'] == 3. and protocol['synthetic_weight'] == .25
    assert protocol['original_physics_weight'] == .2 and protocol['original_global_moment_weight'] == 5.
    for name, digest in protocol['prior_audit_sha256'].items():
        assert sha(AUDIT/name) == digest, ('prior audit', name)
    for name, digest in opt.read_json(out/'code_sha256.json').items():
        assert sha(out/'code_snapshot'/name) == digest and sha(ROOT/name) == digest, ('code', name)
    for name, digest in opt.read_json(out/'reference_source_hashes.json').items():
        assert sha(OLD/name) == digest, ('prior source', name)

    dates = pd.read_csv(source, usecols=['Date'])
    dates = pd.to_datetime(dates.Date.astype(str), format='%Y%m%d')
    assert dates.is_monotonic_increasing and not dates.duplicated().any()
    n = int((dates <= pd.Timestamp('2023-08-31')).sum())
    data = pd.read_csv(source, nrows=n, float_precision='round_trip')
    data['date'] = pd.to_datetime(data.Date.astype(str), format='%Y%m%d')
    data = ex.engineer(data)
    assert data.date.max() <= pd.Timestamp('2023-08-31')
    metrics = pd.read_csv(out/'validation_metrics.csv', float_precision='round_trip')
    quality = pd.read_csv(out/'accepted_quality.csv', float_precision='round_trip')
    references = pd.read_csv(out/'reference_metrics.csv', float_precision='round_trip')
    old_context = pd.read_csv(out/'old_reference_context.csv', float_precision='round_trip')
    gan_reference = pd.read_csv(out/'reference_gan_metrics.csv', float_precision='round_trip')
    gan_quality = pd.read_csv(out/'reference_gan_quality.csv', float_precision='round_trip')
    bootstrap_quality = pd.read_csv(out/'bootstrap_quality.csv', float_precision='round_trip')
    assert len(quality) == complete['generation_sets'] == 18
    assert len(metrics) == complete['prediction_rows'] and len(metrics) <= 54
    assert len(references) == 54 and len(old_context) == 54 and len(gan_reference) == 54 and len(gan_quality) == 18
    assert len(bootstrap_quality) == 9
    assert set(references.role) == {'no_augmentation', 'bootstrap'}
    assert sum(references.role == 'no_augmentation') == sum(references.role == 'bootstrap') == 27
    assert not metrics.duplicated(['fold', 'seed', 'profile', 'checkpoint_strategy', 'kind']).any()
    assert not quality.duplicated(['fold', 'seed', 'profile', 'checkpoint_strategy']).any()
    assert not references.duplicated(['fold', 'seed', 'role', 'kind']).any()
    assert set(metrics.profile) == set(quality.profile) == {PROFILE}
    assert (metrics.correlation_threshold == .20).all() and (quality.correlation_threshold == .20).all()
    fits = sum(not prior.flag(value) for value in metrics.fit_reused)
    assert fits == complete['new_GAN_prediction_fits']
    assert 27+fits == complete['new_prediction_fits'] == complete['total_new_prediction_fits']
    assert len(metrics)-fits == complete['prediction_copies']
    assert complete['new_bootstrap_prediction_fits'] == 27
    assert complete['reference_noaug_reused_rows'] == complete['reference_matched_bootstrap_rows'] == 27
    assert complete['bootstrap_quality_sets'] == 9
    cohorts, choices, configs = {}, {}, {}
    metric_diffs, model_diffs, quality_diffs, reference_diffs, bootstrap_model_diffs = [], [], [], [], []
    margin_audit, choice_audit, quality_audit, covariance_audit, bootstrap_audit = [], [], [], [], []
    sensitivity_classes = pd.read_csv(AUDIT/'class_moment_and_quota_statistics.csv', float_precision='round_trip')
    torch.set_num_threads(4)
    for name, (train_end, val_end) in protocol['folds'].items():
        folder = out/f'fold_{name}'; evidence_folder = AUDIT/f'fold_{name}'/'threshold_0.20'
        prep = opt.read_json(folder/'fold_preprocessing.json')
        expected = opt.read_json(evidence_folder/'analysis.json')
        old_prep = opt.read_json(OLD/f'fold_{name}'/'fold_preprocessing.json')
        train = data[data.date <= pd.Timestamp(train_end)].reset_index(drop=True)
        val = data[(data.date > pd.Timestamp(train_end))&(data.date <= pd.Timestamp(val_end))].reset_index(drop=True)
        assert prep['selection'] == expected['selection'] and prep['clustering'] == expected['clustering']
        assert prep['clustering']['B'] >= .6 and not prep['clustering']['expansion_triggered']
        assert len(train) == prep['n_train'] and len(val) == prep['n_validation']
        assert val.date.max() < pd.Timestamp('2023-09-01')
        for key in ['train_end', 'validation_end', 'n_train', 'n_eligible', 'n_validation',
                    'full_minimum', 'full_span', 'primitives', 'predictors']:
            assert prep[key] == old_prep[key], (name, key)
        assert prep['predictors'] == joint.PREDICTORS and prep['primitives'] == joint.PRIMITIVES
        inventory = pd.read_csv(folder/'eligible_training_clusters.csv', parse_dates=['date']).set_index('endpoint_id')
        prior_inventory = pd.read_csv(evidence_folder/'eligible_training_clusters.csv', parse_dates=['date']).set_index('endpoint_id')
        pd.testing.assert_frame_equal(inventory, prior_inventory, check_exact=True)
        np.testing.assert_array_equal(inventory.index.to_numpy(), np.arange(7, len(train)))
        np.testing.assert_array_equal(inventory.date.to_numpy(), train.iloc[inventory.index].date.to_numpy())
        centers = pd.read_csv(folder/'cluster_centers.csv', float_precision='round_trip')
        evidence_centers = pd.read_csv(evidence_folder/'cluster_centers.csv', float_precision='round_trip')
        pd.testing.assert_frame_equal(centers, evidence_centers, check_exact=True)
        quota_info = opt.read_json(folder/'quota_capped_inverse.json')
        quotas, counts = np.asarray(quota_info['quotas'], int), np.asarray(quota_info['ap_counts'], int)
        eligible_counts = np.bincount(inventory.cluster.to_numpy(int), minlength=len(quotas))
        np.testing.assert_array_equal(quotas, expected['quotas'])
        np.testing.assert_array_equal(counts, expected['clustering']['counts'])
        np.testing.assert_array_equal(eligible_counts, expected['eligible_counts'])
        np.testing.assert_array_equal(eligible_counts, quota_info['eligible_counts'])
        assert counts.sum() == len(train) and quotas.sum() == round(len(inventory)*.05) == quota_info['total']
        # The original allocator can legitimately assign zero quota to a
        # frequent class. Only active quota classes require generated support.
        assert np.all(quotas >= 0) and quotas.sum() > 0 and np.all(quotas <= 3*counts)
        np.testing.assert_array_equal(allocate_with_caps(counts, int(quotas.sum()), exponent=1., cap_multiplier=3.), quotas)
        calibration = class_audit.expected_calibration(train, inventory, prep, centers, quotas)
        recorded = opt.read_json(folder/'class_consistency_calibration.json')
        assert recorded['margin_cap'] == calibration['margin_cap']
        assert recorded['class_margin_fraction'] == .25 and recorded['all_real_endpoints_match_AP_request']
        assert recorded['positive_gap_count'] == len(inventory) and recorded['zero_or_negative_gap_count'] == 0
        assert recorded['total_real_endpoints'] == len(inventory)
        prior.equivalent(recorded['positive_gap_p10'], 2*calibration['margin_cap'])
        np.testing.assert_array_equal(recorded['adaptive_margins'], calibration['adaptive_margins'].astype(np.float32).astype(float))
        for quantile, value in recorded['real_gap_quantiles'].items():
            prior.equivalent(np.quantile(calibration['real_margin_gaps'], float(quantile)), value)
        bound, means, stds, covariances = covariance_bound(train.iloc[inventory.index], inventory.cluster.to_numpy(int), quotas)
        assert bound['upper_bound'] >= 0
        for key, value in bound.items():
            prior.equivalent(value, expected['quota_covariance_bound'][key])
        prior.equivalent(bound['upper_bound'], recorded['quota_covariance_upper_bound'])
        class_evidence = sensitivity_classes[(sensitivity_classes.fold == name)&(sensitivity_classes.threshold == .20)].sort_values('cluster')
        np.testing.assert_array_equal(class_evidence.ap_count.to_numpy(), counts)
        np.testing.assert_array_equal(class_evidence.eligible_count.to_numpy(), eligible_counts)
        np.testing.assert_array_equal(class_evidence.quota.to_numpy(), quotas)
        np.testing.assert_allclose(class_evidence[['pm_mean', 'ri_mean']].to_numpy(), means, rtol=0, atol=1e-10)
        np.testing.assert_allclose(class_evidence[['pm_std', 'ri_std']].to_numpy(), stds, rtol=0, atol=1e-10)
        np.testing.assert_allclose(class_evidence.pm_ri_covariance.to_numpy(), covariances, rtol=0, atol=1e-10)
        margin_audit.append(dict(fold=name, independently_recalculated_margin_cap=calibration['margin_cap'],
            new_0_20_margin_verified=True, old_0_30_margin_not_reused=True,
            all_real_AP_labels_match=True, threshold_audit_labels_quotas_centers_verified=True,
            active_quota_classes=int((quotas > 0).sum()), zero_quota_classes=int((quotas == 0).sum()), passed=True))
        covariance_audit.append(dict(fold=name, **bound, U_nonnegative=True,
            full_joint_feasibility_not_claimed=True, class_moments_match_prior_training_audit=True, passed=True))
        cohorts[name] = train, val, prep, quotas, inventory, centers
        for seed in protocol['seeds']:
            base = folder/f'seed_{seed}'/PROFILE
            state = opt.read_json(base/'training_complete.json')
            assert state['completed'] and state['seed'] == seed and state['epochs'] == 100
            assert state['checkpoint_candidates'] == EPOCHS and state['new_penalties_inactive_during_warmup']
            assert state['class_consistency_weight'] == 100. and state['within_class_weight'] == .1
            logs = pd.read_csv(base/'training_losses.csv', float_precision='round_trip')
            np.testing.assert_array_equal(logs.epoch.to_numpy(), np.arange(1, 101))
            assert logs.phase.tolist() == ['pretrain']*20+['adversarial']*80
            assert np.isfinite(logs.drop(columns='phase').to_numpy()).all() and logs.peak.max() == 0
            assert not set(['reference_chemistry', 'sparse_chemical_mean'])&set(logs.columns)
            inactive = ['class_consistency', 'within_class_moments', 'within_class_mean', 'within_class_std', 'within_represented_classes']
            assert (logs.loc[:19, inactive].to_numpy() == 0).all()
            np.testing.assert_array_equal(logs.generator_total.iloc[:20].to_numpy(), logs.reconstruction.iloc[:20].to_numpy())
            np.testing.assert_allclose(logs.within_class_moments.to_numpy(), logs.within_class_mean.to_numpy()+logs.within_class_std.to_numpy(), rtol=2e-7, atol=2e-7)
            objective = (logs.adversarial+2.*logs.reconstruction+5.*logs.moments
                +.2*(logs.peak+logs.diffusion+logs.chemistry)+100.*logs.class_consistency+.1*logs.within_class_moments)
            np.testing.assert_allclose(logs.generator_total.iloc[20:].to_numpy(), objective.iloc[20:].to_numpy(), rtol=3e-7, atol=3e-6)
            selected, metadata = class_audit.verify_probe(base, inventory, quotas)
            choices[(name, seed)] = selected
            config = dict(protocol['generator_base_config'], n_classes=len(quotas),
                pm_minimum=prep['full_minimum'][0], pm_span=prep['full_span'][0],
                pm_maximum=float(train.PM25.max()), class_margin_cap=calibration['margin_cap'],
                gan_class_probabilities=(quotas/quotas.sum()).tolist())
            verify_training_targets(base, prep, quotas, calibration, config, train)
            configs[(name, seed)] = config
            choice_audit.append(dict(fold=name, seed=seed, selected_epoch=selected['training_selected'],
                A_only_choice_verified=True, B_never_reselects=True, original_DI_RI_reference_kept=True, passed=True))

    for row in quality.to_dict('records'):
        train, val, prep, quotas, inventory, centers = cohorts[row['fold']]
        destination = branch(out, row)/row['checkpoint_strategy']
        epoch = choices[(row['fold'], int(row['seed']))][row['checkpoint_strategy']]
        assert (None if pd.isna(row['checkpoint_epoch']) else int(row['checkpoint_epoch'])) == epoch
        assert row['physics_weight'] == .2 and row['class_consistency_weight'] == 100. and row['within_class_weight'] == .1
        applicable = metrics[(metrics.fold == row['fold'])&(metrics.seed == row['seed'])&(metrics.checkpoint_strategy == row['checkpoint_strategy'])]
        if epoch is None:
            assert not prior.flag(row['selected_checkpoint_available']) and row['n_generated'] == 0
            assert not prior.flag(row['passed']) and (destination/'selection_failure.json').exists() and len(applicable) == 0
            quality_audit.append(dict(fold=row['fold'], seed=row['seed'], checkpoint_strategy=row['checkpoint_strategy'],
                checkpoint_available=False, original_passed=False, audit_passed=True))
            continue
        assert prior.flag(row['selected_checkpoint_available'])
        frame = read_generated(destination/'synthetic.csv')
        completion = pd.read_csv(destination/'quota_completion.csv')
        got = verify_completion(frame, completion, quotas, inventory)
        marker = opt.read_json(destination/'generation_complete.json')
        assert marker['completed'] and marker['checkpoint_epoch'] == epoch
        assert marker['synthetic_sha256'] == sha(destination/'synthetic.csv')
        assert marker['quota_completion_sha256'] == sha(destination/'quota_completion.csv')
        primitive_disagreements = 0
        if len(frame):
            inferred = class_audit.similarities(frame, prep['selection']['selected'], centers, prep['clustering']).argmax(1)
            np.testing.assert_array_equal(inferred, frame.assigned_cluster.to_numpy())
            rebuilt_labels = class_audit.similarities(primitive_derived(frame), prep['selection']['selected'], centers, prep['clustering']).argmax(1)
            primitive_disagreements = int((rebuilt_labels != inferred).sum())
            assert primitive_disagreements == 0
        actual = prior.physical_checks(frame, train, quotas)
        for key, value in actual.items():
            quality_diffs.append(prior.equivalent(value, row[key]))
        assert actual['quota_complete'] == bool(np.array_equal(got, quotas))
        eligible = actual['quota_complete'] and actual.get('finite', False)
        assert len(applicable) == (3 if eligible else 0)
        if eligible:
            assert set(applicable.kind) == {'rf', 'hgb', 'svr'}
            assert all(prior.flag(value) == actual['passed'] for value in applicable.physics_passed)
        quality_audit.append(dict(fold=row['fold'], seed=row['seed'], checkpoint_strategy=row['checkpoint_strategy'],
            checkpoint_available=True, checkpoint_epoch=epoch, n_generated=len(frame),
            original_passed=actual['passed'], quota_complete=actual['quota_complete'],
            corr_pm_di=actual.get('corr_pm_di'), corr_pm_ri=actual.get('corr_pm_ri_proxy'),
            primitive_derived_AP_disagreements=primitive_disagreements, audit_passed=True))

    for row in metrics.to_dict('records'):
        train, val, prep, quotas, inventory, centers = cohorts[row['fold']]
        destination = branch(out, row)/row['checkpoint_strategy']
        frame = read_generated(destination/'synthetic.csv')
        actual = class_audit.check_saved_prediction(row, destination/f"predictions_{row['kind']}.csv",
            train, val, inventory, metric_diffs, model_diffs, frame)
        baseline = references[(references.fold == row['fold'])&(references.seed == row['seed'])
            &(references.kind == row['kind'])&(references.role == 'no_augmentation')].iloc[0].to_dict()
        prior.equivalent(opt.validation_score(actual, baseline), row['score'])
        assert opt.passes_guard(actual, baseline) == prior.flag(row['prediction_guard'])
        same_state = metrics[(metrics.fold == row['fold'])&(metrics.seed == row['seed'])
            &(metrics.kind == row['kind'])&(metrics.checkpoint_epoch == row['checkpoint_epoch'])]
        assert sum(not prior.flag(value) for value in same_state.fit_reused) == 1
        if prior.flag(row['fit_reused']):
            first = branch(out, row)/row['fit_reused_from_strategy']
            assert row['fit_reused_from_strategy'] != row['checkpoint_strategy']
            for filename in ['synthetic.csv', f"predictor_{row['kind']}.joblib", f"predictions_{row['kind']}.csv"]:
                assert sha(destination/filename) == sha(first/filename)

    old_reference_rows = pd.read_csv(OLD/'reference_metrics.csv', float_precision='round_trip')
    for row in references.to_dict('records'):
        train, val, prep, quotas, inventory, centers = cohorts[row['fold']]
        if row['role'] == 'no_augmentation':
            assert prior.flag(row['reference_reused'])
            expected_row = old_reference_rows[(old_reference_rows.fold == row['fold'])&(old_reference_rows.seed == row['seed'])
                &(old_reference_rows.kind == row['kind'])&(old_reference_rows.role == 'no_augmentation')].iloc[0]
            for key in prior.full_metrics(val.PM25.to_numpy(), val.PM25.to_numpy()):
                prior.equivalent(row[key], expected_row[key])
            class_audit.check_saved_prediction(row, old_reference_path(row), train, val, inventory, reference_diffs)
        else:
            assert not prior.flag(row['reference_reused']) and row['correlation_threshold'] == .20
            folder = out/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/'bootstrap'/'weight_0.25'
            assert Path(row['source_folder']).resolve() == folder.resolve()
            frame = pd.read_csv(folder/'synthetic.csv', float_precision='round_trip')
            # Bootstrap consists of F64 source rows, not F32 generator output.
            np.testing.assert_array_equal(frame[joint.FULL_NAMES].to_numpy(float), train.iloc[frame.context_id.to_numpy(int)][joint.FULL_NAMES].to_numpy(float))
            np.testing.assert_array_equal(frame.requested_cluster.to_numpy(int), inventory.cluster.loc[frame.context_id.to_numpy(int)].to_numpy())
            np.testing.assert_array_equal(frame.requested_cluster.to_numpy(), frame.assigned_cluster.to_numpy())
            np.testing.assert_array_equal(np.bincount(frame.requested_cluster.to_numpy(int), minlength=len(quotas)), quotas)
            assert row['synthetic_weight'] == .25 and row['n_generated'] == len(frame)
            actual = class_audit.check_saved_prediction(row, folder/f"predictions_{row['kind']}.csv",
                train, val, inventory, reference_diffs, bootstrap_model_diffs, frame)
            baseline = references[(references.fold == row['fold'])&(references.seed == row['seed'])
                &(references.kind == row['kind'])&(references.role == 'no_augmentation')].iloc[0].to_dict()
            prior.equivalent(opt.validation_score(actual, baseline), row['score'])
            assert opt.passes_guard(actual, baseline) == prior.flag(row['prediction_guard'])
    for row in bootstrap_quality.to_dict('records'):
        train, val, prep, quotas, inventory, centers = cohorts[row['fold']]
        folder = out/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/'bootstrap'/'weight_0.25'
        assert Path(row['source_folder']).resolve() == folder.resolve()
        frame = pd.read_csv(folder/'synthetic.csv', float_precision='round_trip')
        verify_completion(frame, pd.read_csv(folder/'quota_completion.csv'), quotas, inventory,
                          include_zero_quota_classes=True)
        marker = opt.read_json(folder/'generation_complete.json')
        assert marker['completed']
        assert marker['synthetic_sha256'] == sha(folder/'synthetic.csv')
        assert marker['quota_completion_sha256'] == sha(folder/'quota_completion.csv')
        actual = prior.physical_checks(frame, train, quotas)
        for key, value in actual.items():
            quality_diffs.append(prior.equivalent(value, row[key]))
        bootstrap_audit.append(dict(fold=row['fold'], seed=row['seed'], n_generated=len(frame),
            matched_0_20_quota_verified=True, source_rows_exact=True, original_physics_passed=actual['passed'], audit_passed=True))
    for row in old_context.to_dict('records'):
        train, val, prep, quotas, inventory, centers = cohorts[row['fold']]
        class_audit.check_saved_prediction(row, old_reference_path(row), train, val, inventory, reference_diffs)
    for row in gan_reference.to_dict('records'):
        train, val, prep, quotas, inventory, centers = cohorts[row['fold']]
        destination = OLD/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/'class_and_moments'/row['checkpoint_strategy']
        class_audit.check_saved_prediction(row, destination/f"predictions_{row['kind']}.csv", train, val, inventory, reference_diffs)
    for row in gan_quality.to_dict('records'):
        train, val, prep, quotas, inventory, centers = cohorts[row['fold']]
        destination = OLD/f"fold_{row['fold']}"/f"seed_{int(row['seed'])}"/'class_and_moments'/row['checkpoint_strategy']
        old_quota = np.asarray(opt.read_json(OLD/f"fold_{row['fold']}"/'quota_capped_inverse.json')['quotas'])
        for key, value in prior.physical_checks(read_generated(destination/'synthetic.csv'), train, old_quota).items():
            quality_diffs.append(prior.equivalent(value, row[key]))
    maximum = lambda values: max(values, default=0.)
    assert maximum(metric_diffs) == 0 and maximum(reference_diffs) == 0 and maximum(quality_diffs) == 0
    assert maximum(model_diffs) < 1e-10 and maximum(bootstrap_model_diffs) < 1e-10
    assert len(choice_audit) == 9 and len(bootstrap_model_diffs) == 27
    qualification_counts = {strategy: sum(bool(row['original_passed']) for row in quality_audit
        if row['checkpoint_strategy'] == strategy) for strategy in ['final', 'training_selected']}
    assert qualification_counts['final'] == complete['fixed100_qualification_passes']
    assert qualification_counts['training_selected'] == complete['selected_qualification_passes']
    for filename, rows in [('independent_0_20_margin_audit.csv', margin_audit),
        ('independent_0_20_covariance_bound_audit.csv', covariance_audit),
        ('independent_checkpoint_choice_audit.csv', choice_audit),
        ('independent_original_physics_audit.csv', quality_audit),
        ('independent_matched_bootstrap_audit.csv', bootstrap_audit)]:
        pd.DataFrame(rows).to_csv(out/filename, index=False)
    result = dict(completed=True, passed=True, new_gans=9, new_AP_preparation_fits=3,
        generator_sets=len(quality), GAN_prediction_rows=len(metrics), actual_new_GAN_prediction_fits=fits,
        GAN_prediction_copies=len(metrics)-fits, GAN_models_reloaded=len(model_diffs),
        matched_bootstrap_prediction_fits=27, matched_bootstrap_models_reloaded=len(bootstrap_model_diffs),
        actual_total_new_prediction_fits=27+fits,
        fixed100_original_qualification_passes=qualification_counts['final'],
        training_selected_original_qualification_passes=qualification_counts['training_selected'],
        reused_no_augmentation_rows=27, reference_predictions_recalculated=len(references)+len(old_context)+len(gan_reference),
        maximum_metric_recalculation_difference=maximum(metric_diffs),
        maximum_reference_metric_recalculation_difference=maximum(reference_diffs),
        maximum_physical_gate_recalculation_difference=maximum(quality_diffs),
        maximum_model_prediction_difference=maximum(model_diffs),
        maximum_bootstrap_model_prediction_difference=maximum(bootstrap_model_diffs),
        new_0_20_AP_labels_centers_counts_quotas_match_training_sensitivity=True,
        new_0_20_training_only_class_margin_recalculated=True, old_0_30_margin_not_reused=True,
        all9_A_only_selection_choices_verified=True, B_never_reselects=True,
        original_quota_DI_RI_constraints_verified=True, no_natural_reference_gate_replacement=True,
        original_0_6_B_threshold_unchanged=True, original_B_trigger_not_met=True,
        requested_quota_support_and_primitive_derived_AP_labels_verified=True,
        zero_quota_classes_preserved_as_original_allocator_outputs=True,
        noaug_predictor_cohort_and_normalization_unchanged=True, matched_bootstrap_actual_source_rows_verified=True,
        all_three_quota_Cauchy_upper_bounds_nonnegative=True, full_joint_feasibility_not_claimed=True,
        original_excel_unchanged=True, original_xlsx_sha256=sha(BOOK), source_csv_sha256=sha(source),
        code_and_prior_snapshot_hashes_verified=True, independent_auditor_sha256=sha(Path(__file__)),
        no_model_fitting=True, no_generator_inference=True, no_checkpoint_reselection=True, no_test_evaluation=True,
        probe_scope='Stored A/B scores and original qualification gates checked; raw outputs not regenerated')
    ex.dump_json(out/'correlation_threshold_gan_integrity_audit.json', result)
    print(f"Passed: 9 GANs / {len(quality)} sets / {len(metrics)} GAN prediction rows; "
          f"{fits}+27 actual fits / {len(metrics)-fits} copies; original passes "
          f"{qualification_counts['final']}/9 final and {qualification_counts['training_selected']}/9 selected; "
          f"max model difference {max(maximum(model_diffs), maximum(bootstrap_model_diffs)):.3g}.", flush=True)


if __name__ == '__main__':
    main()
