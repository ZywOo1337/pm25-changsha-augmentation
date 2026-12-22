"""Independent zero-fit audit of concentration/growth density reweighting.

No experimental runner or density implementation is imported. Generic source,
history, AP, binning and pinball-tree checks come from earlier independent
audits. Density formulas below are reconstructed row by row.
"""
from pathlib import Path
import ast
import json
import traceback

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from threadpoolctl import threadpool_limits
import audit_rise_amplitude_20261015 as core
import audit_process_phase_20261015 as process


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/density_rise_20261015'
PRIOR = ROOT / 'outputs/process_phase_20261015'
OLD = ROOT / 'outputs/class_consistency_20261013'
HIGH = ROOT / 'outputs/high_concentration_optimization_20261014'
BASE = list(core.NAMES)
NAMES = list(process.NAMES)
LAG = BASE.index('PM25_lag1')
CONTROLS = ['original_hgb', 'rise_fast4', 'q75_process_phase']
NEW = ['density_y_q75', 'density_y_delta_q75']
FIXED = CONTROLS + NEW
CANDIDATES = ['q75_process_phase'] + NEW
OBJECTIVES = FIXED + ['training_selected']
FOLDS = {'main': ['2022-02-28', '2023-08-31', [2020, 2021]],
         'historical_2020': ['2020-02-29', '2021-02-28', [2018, 2019]],
         'historical_2021': ['2021-02-28', '2022-02-28', [2019, 2020]]}
PARAMETERS = dict(max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                  min_samples_leaf=20, l2_regularization=1., early_stopping=False,
                  loss='quantile', quantile=.75)
SOURCES = {}
core.SOURCES = SOURCES
process.SOURCES = SOURCES
sha = core.sha
tracked = core.tracked
read = core.read
csv = core.csv
load = core.load
same = core.same
array_sha = core.array_sha
semantic_hash = core.semantic_hash
check_numbers = core.check_numbers


def reflected_density(y, delta, dimensions, bandwidth=20.):
    """Evaluate Gaussian KDE at real R rows; self included, lower mirrors.

    The 2D joint density sums per-reference-row PRODUCTS. It is deliberately
    not a product of separately summed marginal densities. Gaussian/h
    normalization is retained in each dimension.
    """
    assert dimensions in (1, 2) and bandwidth == 20.
    y, delta = np.asarray(y, float), np.asarray(delta, float)
    assert y.shape == delta.shape and y.ndim == 1 and len(y)
    assert np.isfinite(y).all() and np.isfinite(delta).all()
    assert (y > 75).all() and (delta > 0).all()
    values = np.column_stack([y, delta])[:, :dimensions]
    lower = np.array([75., 0.])[:dimensions]
    normalizer = np.sqrt(2 * np.pi) * bandwidth
    result = np.empty(len(y), dtype=np.float64)
    for i, row in enumerate(values):
        product = np.ones(len(values), dtype=np.float64)
        for d in range(dimensions):
            direct = (row[d] - values[:, d]) / bandwidth
            reflected = (row[d] + values[:, d] - 2 * lower[d]) / bandwidth
            product *= (np.exp(-.5 * direct ** 2) + np.exp(-.5 * reflected ** 2)) / normalizer
        result[i] = np.sum(product, dtype=np.float64) / len(values)
    assert np.isfinite(result).all() and (result > 0).all()
    return result


def independently_calibrate_factors(density, old_weights):
    """Solve fixed absolute weight mass with clipped inverse-root density."""
    density, old_weights = np.asarray(density, float), np.asarray(old_weights, float)
    assert density.shape == old_weights.shape and (old_weights > 0).all()
    rarity = 1 / np.sqrt(density)
    target = float(np.sum(old_weights, dtype=np.float64))
    def mass(c):
        return float(np.sum(old_weights * np.clip(c * rarity, .25, 4.), dtype=np.float64))
    left, right = 0., 1.
    while mass(right) < target:
        right *= 2
        assert np.isfinite(right)
    for _ in range(200):
        middle = (left + right) / 2
        if mass(middle) < target:
            left = middle
        else:
            right = middle
    c = (left + right) / 2
    factor = np.clip(c * rarity, .25, 4.)
    changed = old_weights * factor
    assert abs(float(changed.sum()) - target) <= 2e-13 * max(1., target)
    assert (factor >= .25).all() and (factor <= 4.).all()
    return dict(density=density, rarity=rarity, calibration_c=c,
                multiplier=factor, changed_weights=changed,
                old_mass=target, new_mass=float(changed.sum()),
                old_ESS=float(old_weights.sum() ** 2 / np.sum(old_weights ** 2)),
                new_ESS=float(changed.sum() ** 2 / np.sum(changed ** 2)),
                clipped_lower=int((factor == .25).sum()),
                clipped_upper=int((factor == 4.).sum()))


def independent_arrays(real, extra):
    frame = real if extra is None else pd.concat([real, extra], ignore_index=True)
    x = frame[BASE].to_numpy(float)
    y = frame.PM25.to_numpy(float)
    delta = y - x[:, LAG]
    rise = delta > 0
    raw = np.where(real.PM25.to_numpy(float) > 75., 8., 1.)
    weights = np.r_[raw / raw.mean(), np.full(len(frame) - len(real), .25)]
    R = (np.arange(len(frame)) < len(real)) & (y > 75.) & rise
    assert R.any() and frame.context_date.le(real.context_date.max()).all()
    return frame, x, y, delta, rise, weights, R


def npz(path):
    with np.load(tracked(path), allow_pickle=False) as data:
        return {name: data[name].copy() for name in data.files}


def metadata_for(real, key, cutoff, folder, metadata):
    y = real.PM25.to_numpy(float)
    delta = y - real.PM25_lag1.to_numpy(float)
    mask = (y > 75.) & (delta > 0)
    raw = np.where(y > 75., 8., 1.)
    original = raw / raw.mean()
    assert real.context_date.le(cutoff).all()
    changed, checks = {}, []
    for dimensions, mode in enumerate(NEW, 1):
        ledger = csv(folder / f'{mode}_weight_ledger.csv')
        actual = npz(folder / f'{mode}_real_weight_arrays.npz')
        record = read(folder / f'{mode}_density_audit.json')
        assert record == next(r for r in metadata if r['key'] == key and r['mode'] == mode)
        assert record['key'] == key and record['train_end'] == cutoff and record['mode'] == mode
        assert record['dimensions'] == dimensions and record['bandwidth'] == 20.
        assert record['lower_bounds'] == ([75.] if dimensions == 1 else [75., 0.])
        assert record['self_included'] and record['bisection_iterations'] == 100
        points = np.c_[y[mask], delta[mask]][:, :dimensions]
        same(actual['context_id'], real.context_id.to_numpy(int), 0.)
        for name, values in [('y', y), ('delta', delta), ('subgroup_mask', mask),
                             ('subgroup_points', points), ('original_real_weights', original)]:
            same(actual[name], values, 0.)
        density = reflected_density(y[mask], delta[mask], dimensions)
        # Row-loop / per-axis h normalization is independent of the runner's
        # full kernel matrix and final h**d normalization.
        density_error = same(actual['density'], density, 2e-16)
        rebuilt = independently_calibrate_factors(density, original[mask])
        factor_error = same(actual['relative_multiplier'][mask], rebuilt['multiplier'], 2e-13)
        same(actual['raw_inverse_sqrt'], rebuilt['rarity'], 2e-11)
        assert abs(record['normalizing_constant'] - rebuilt['calibration_c']) <= 2e-13
        # Exact reproduction from actual saved rho checks the frozen 100-step
        # numeric algorithm and the hashes of the arrays actually fitted.
        inverse = actual['density'] ** -.5
        lo, hi = 0., float(4. / inverse.min())
        target = float(original[mask].sum())
        for _ in range(100):
            mid = (lo + hi) / 2.
            mass = float(np.sum(original[mask] * np.clip(mid * inverse, .25, 4.)))
            if mass < target:
                lo = mid
            else:
                hi = mid
        c = (lo + hi) / 2.
        factors = np.clip(c * inverse, .25, 4.)
        multiplier = np.ones(len(real)); multiplier[mask] = factors
        weights = original * multiplier
        same(record['normalizing_constant'], c, 0.)
        same(actual['raw_inverse_sqrt'], inverse, 0.)
        same(actual['relative_multiplier'], multiplier, 0.)
        same(actual['changed_real_weights'], weights, 0.)
        same(weights[~mask], original[~mask], 0.)
        same(weights[mask].sum(), original[mask].sum(), 1e-10)
        assert (factors >= .25).all() and (factors <= 4.).all()
        for name, values in [('context_id', real.context_id.to_numpy(int)),
                             ('context_date', real.context_date.to_numpy()),
                             ('pm25', y), ('observed_lag1', real.PM25_lag1.to_numpy(float)),
                             ('delta', delta), ('real_high_rise', mask),
                             ('relative_multiplier', multiplier), ('original_weight', original),
                             ('redistributed_weight', weights)]:
            same(ledger[name], values, 0.)
        same(ledger.loc[mask, 'density'], actual['density'], 0.)
        same(ledger.loc[mask, 'raw_inverse_sqrt'], inverse, 0.)
        assert ledger.loc[~mask, ['density', 'raw_inverse_sqrt']].isna().all().all()
        expected = dict(n_real=len(real), n_group=int(mask.sum()),
            group_mass_before=float(original[mask].sum()), group_mass_after=float(weights[mask].sum()),
            real_mass_before=float(original.sum()), real_mass_after=float(weights.sum()),
            group_ess_before=float(original[mask].sum() ** 2 / np.sum(original[mask] ** 2)),
            group_ess_after=float(weights[mask].sum() ** 2 / np.sum(weights[mask] ** 2)),
            all_real_ess_before=float(original.sum() ** 2 / np.sum(original ** 2)),
            all_real_ess_after=float(weights.sum() ** 2 / np.sum(weights ** 2)),
            n_multiplier_lower=int((factors == .25).sum()), n_multiplier_upper=int((factors == 4.).sum()),
            minimum_multiplier=float(factors.min()), maximum_multiplier=float(factors.max()))
        check_numbers(expected, record, 0.)
        for name, values in [('real_context_id', real.context_id.to_numpy(int)),
            ('real_x26', real[BASE].to_numpy(float)), ('real_y', y), ('real_delta', delta),
            ('subgroup_mask', mask), ('density', actual['density']), ('original_real_weights', original),
            ('relative_multiplier', multiplier), ('changed_real_weights', weights)]:
            assert record[name + '_sha256'] == array_sha(values), (key, mode, name)
        changed[mode] = weights
        checks.append(dict(key=key, mode=mode, train_end=cutoff, n_group=int(mask.sum()),
            reflected_density_independent_row_loop_max_error=density_error,
            independent_factor_max_error=factor_error,
            exact_actual_density_weights_and_ledger_hashes=True,
            same_R_reference_population=True, self_included=True,
            product_kernel_summed_per_reference_row=True,
            relative_bounds_and_absolute_subgroup_mass_preserved=True,
            real_non_R_weights_exact=True, group_ESS=expected['group_ess_after']))
    return changed, checks


def frozen_hashes(reference):
    assert reference.mode == 'q75_process_phase'
    assert reference.feature_names == NAMES and reference.base_names == BASE
    amplitude = reference.reference
    return dict(process_classifier=joblib.hash(reference.classifier),
        old_phase_classifier=joblib.hash(amplitude.phase_tail.classifier),
        q75_rise=joblib.hash(amplitude.phase_tail.rise),
        nonrise=joblib.hash(amplitude.phase_tail.nonrise),
        original_base=joblib.hash(amplitude.original.base),
        original_pollution_gate=joblib.hash(amplitude.original.gate),
        original_tail=joblib.hash(amplitude.original.tail),
        original_spec=joblib.hash(amplitude.spec), whole_reference=joblib.hash(reference))


def prior_match(real, extra, audit_path):
    saved = read(audit_path)
    frame, x, y, delta, rise, w, R = independent_arrays(real, extra)
    x38 = frame[NAMES].to_numpy(float)
    fields = dict(full_x38_sha256=array_sha(x38), original_x26_sha256=array_sha(x),
        current_y_sha256=array_sha(y), phase_labels_sha256=array_sha(rise.astype(int)),
        sample_weight_sha256=array_sha(w), context_id_sha256=array_sha(frame.context_id.to_numpy(int)))
    for name, value in fields.items():
        assert saved[name] == value, (audit_path, name)
    return dict(prior_audit_path=str(audit_path), exact_source_training_match=True, **fields)


def check_fits(folder, real, extra, seed, cutoff, reference, changed, stage, key, source_match):
    frame, x, y, delta, rise, w, R = independent_arrays(real, extra)
    x38 = frame[NAMES].to_numpy(float)
    audit = read(folder / 'training_audit.json')
    assert audit['stage'] == stage and audit['key'] == key and audit['fit_seed'] == seed and audit['train_end'] == cutoff
    assert audit['feature_names'] == BASE and audit['source_match'] == source_match
    assert audit['frozen_hashes'] == frozen_hashes(reference)
    check_numbers(dict(n_real=len(real), n_generated=len(frame)-len(real), n_rise=int(rise.sum())), audit, 0.)
    for name, values in [('full_x38', x38), ('full_x26', x), ('full_y', y), ('full_delta', delta),
        ('rise_mask', rise), ('original_weights', w), ('rise_x26', x[rise]),
        ('rise_target', delta[rise]), ('context_id', frame.context_id.to_numpy(int))]:
        assert audit[name + '_sha256'] == array_sha(values), (stage, key, name)
    members, models = [], {}
    for mode in NEW:
        weights = np.r_[changed[mode], np.full(len(frame)-len(real), .25)]
        same(weights[~R], w[~R], 0.)
        same(weights[R].sum(), w[R].sum(), 1e-10)
        assert (weights[len(real):] == .25).all()
        record = read(folder / f'{mode}_fit_audit.json')
        saved = npz(folder / f'{mode}_fit_arrays.npz')
        expected_arrays = dict(context_id=frame.context_id.to_numpy(int), full_x26=x, full_x38=x38,
            full_y=y, full_delta=delta, rise_mask=rise, original_full_weights=w,
            changed_full_weights=weights, relative_full_multiplier=weights/w, rise_weights=weights[rise])
        assert set(saved) == set(expected_arrays)
        for name, values in expected_arrays.items():
            same(saved[name], values, 0.)
        parameters = dict(PARAMETERS, random_state=seed)
        assert record['mode'] == mode and record['parameters'] == parameters
        check_numbers(dict(n_train=int(rise.sum()), rise_weight_sum=float(weights[rise].sum()),
                            generated_weight_sum=float(weights[len(real):].sum())), record, 0.)
        for name, values in [('full_weights', weights), ('rise_weights', weights[rise]),
                              ('rise_x26', x[rise]), ('rise_target', delta[rise])]:
            assert record[name + '_sha256'] == array_sha(values)
        model = load(folder / f'{mode}.joblib')
        assert type(model) is HistGradientBoostingRegressor
        for name, value in parameters.items():
            assert model.get_params(deep=False)[name] == value
        assert reference.reference.phase_tail.rise.get_params() == model.get_params()
        assert model.n_features_in_ == 26 and model.n_iter_ == 200 and len(model._predictors) == 200
        assert not model.do_early_stopping_ and not model.warm_start
        baseline_error = same(model._baseline_prediction.ravel()[0], core.weighted_quantile(delta[rise], weights[rise]), 1e-10)
        bin_error = core.check_bins(model, x[rise])
        leaf_error, leaves = core.check_quantile_leaves(model, x[rise], delta[rise], weights[rise])
        members.append(dict(mode=mode, n_rise=int(rise.sum()), exact_fit_arrays_and_SHA_verified=True,
            all26_bin_threshold_max_error=bin_error, weighted_q75_baseline_max_error=baseline_error,
            first5_pinball_residual_leaf_max_error=leaf_error, first5_verified_leaves=leaves,
            leaf_equation='learning_rate * weighted residual q75; L2 not added to pinball leaf line search'))
        models[mode] = model
    return models, dict(stage=stage, key=key, frozen_hashes_exact=True,
        original_and_generated_inputs_and_weights_matched=True,
        all_non_R_weights_exact=True, absolute_real_R_mass_preserved=True, members=members)


def independent_control_details(model, frame):
    x38 = frame[NAMES].to_numpy(float); x = x38[:, :26]
    assert model.feature_names == NAMES and model.base_names == BASE
    amplitude = model.reference
    details = process.original_details(amplitude, x)
    if model.mode == 'q75_process_phase':
        assert amplitude.mode == 'rise_q75'
        oldp = details['rise_probability'].copy(); oldq = details['predicted_pm25'].copy()
        probability = model.classifier.predict_proba(x38)[:, 1]
        lag = x[:, LAG]
        raw = lag + probability * details['raw_rise_magnitude'] - (1-probability)*details['raw_nonrise_magnitude']
        unbounded = lag + probability * details['rise_magnitude'] - (1-probability)*details['nonrise_magnitude']
        tail = np.maximum(0., unbounded)
        prediction = details['base_prediction'] + details['mixing_fraction']*(tail-details['base_prediction'])
        original = details['original_prediction']
        old_tail = amplitude.original.tail.predict(x)
        details.update(predicted_pm25=prediction, tail_prediction=tail, raw_tail_prediction=raw,
            raw_phase_tail_prediction=raw, phase_tail_prediction=tail, rise_probability=probability,
            reference_rise_probability=oldp, reference_q75_prediction=oldq, phase_q75_prediction=prediction,
            correction_weight=np.ones(len(x)), correction_before_shrink=prediction-original,
            correction_after_shrink=prediction-original, phase_class_prediction=probability >= .5,
            predicted_tail_increment=tail-lag, phase_predicted_increment=tail-lag,
            tail_floor_applied=np.zeros(len(x), bool), phase_tail_floor_applied=unbounded < 0,
            original_tail_prediction=old_tail)
    else:
        assert model.mode in ['original_hgb', 'rise_fast4'] and model.classifier is None
        assert amplitude.mode == model.mode
    actual = model.predict_details(x38)
    assert set(actual) == set(details)
    for name, values in details.items():
        same(actual[name], values, 0.)
    return details


def controls_at(parent, frame, spec):
    controls, paths = {}, {}
    for mode in CONTROLS:
        path = parent / mode / 'predictor.joblib'
        model = load(path)['model']
        assert model.mode == mode and model.spec == spec
        saved = csv(path.parent / 'predictions.csv')
        same(saved.date, frame.context_date, 0.)
        same(saved.observed_pm25, frame.PM25, 0.)
        details = independent_control_details(model, frame)
        same(saved.predicted_pm25, details['predicted_pm25'], 0.)
        for name, values in details.items():
            same(saved[name], values, 0.)
        controls[mode] = model; paths[mode] = str(path)
    qreference = controls['q75_process_phase'].reference
    for mode in CONTROLS:
        assert semantic_hash(controls[mode].reference.original) == semantic_hash(qreference.original)
    return controls, paths


def prediction(folder, frame, controls, rises, mode):
    blob = load(folder / 'predictor.joblib'); model = blob['model']
    assert model.feature_names == blob['feature_names'] == NAMES
    assert blob['rise_input_names'] == BASE and blob['mode'] == model.mode == mode
    assert blob['task'] == 'same_day' and blob['exploratory'] and not blob['formally_adopted']
    x38 = frame[NAMES].to_numpy(float); x = x38[:, :26]
    if mode in CONTROLS:
        assert semantic_hash(model) == semantic_hash(controls[mode])
        details = independent_control_details(controls[mode], frame)
    else:
        assert mode in NEW and type(model).__name__ == 'DensityRiseComposite'
        assert model.base_names == BASE and semantic_hash(model.reference) == semantic_hash(controls['q75_process_phase'])
        assert semantic_hash(model.rise) == semantic_hash(rises[mode])
        details = independent_control_details(controls['q75_process_phase'], frame)
        old_rise = details['raw_rise_magnitude'].copy()
        raw_rise = rises[mode].predict(x); up = np.maximum(0., raw_rise)
        lag = x[:, LAG]; probability = details['rise_probability']
        raw = lag + probability*raw_rise - (1-probability)*details['raw_nonrise_magnitude']
        unbounded = lag + probability*up - (1-probability)*details['nonrise_magnitude']
        tail = np.maximum(0., unbounded)
        p = details['base_prediction'] + details['mixing_fraction']*(tail-details['base_prediction'])
        details.update(predicted_pm25=p, tail_prediction=tail, raw_tail_prediction=raw,
            raw_phase_tail_prediction=raw, phase_tail_prediction=tail, raw_rise_magnitude=raw_rise,
            rise_magnitude=up, rise_floor_applied=raw_rise < 0, predicted_tail_increment=tail-lag,
            phase_predicted_increment=tail-lag, phase_q75_prediction=p,
            correction_weight=np.ones(len(x)), correction_before_shrink=p-details['original_prediction'],
            correction_after_shrink=p-details['original_prediction'], tail_floor_applied=np.zeros(len(x), bool),
            phase_tail_floor_applied=unbounded < 0, frozen_q75_raw_rise_magnitude=old_rise)
    state = semantic_hash(model)
    actual = model.predict_details(x38)
    assert set(actual) == set(details)
    maximum = 0.
    for name, values in details.items():
        maximum = max(maximum, same(actual[name], values, 0.))
    p = details['predicted_pm25']
    maximum = max(maximum, same(model.predict(x38), p, 0.))
    assert semantic_hash(model) == state
    assert np.isfinite(p).all() and (p >= 0).all()
    saved = csv(folder / 'predictions.csv')
    same(saved.date, frame.context_date, 0.); same(saved.observed_pm25, frame.PM25, 0.)
    same(saved.observed_lag1, frame.PM25_lag1, 0.)
    for name, values in details.items():
        maximum = max(maximum, same(saved[name], values, 0.))
    common_details = independent_control_details(controls['q75_process_phase'], frame)
    for name in ['base_prediction', 'gate_probability', 'mixing_fraction', 'original_prediction']:
        same(details[name], common_details[name], 0.)
    if mode in NEW:
        for name in ['rise_probability', 'reference_rise_probability', 'raw_nonrise_magnitude',
                     'nonrise_magnitude', 'nonrise_floor_applied', 'nonrise_upper_applied']:
            same(details[name], common_details[name], 0.)
    return p, details, maximum, core.metrics(frame.PM25.to_numpy(float), p)


def paired_increment_checks(table, stored, mode_column, grouping):
    maximum = 0.
    assert len(stored) == len(table.groupby(grouping)) * 2
    for keys, group in table.groupby(grouping, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        match = np.ones(len(stored), bool)
        for name, value in zip(grouping, keys):
            match &= stored[name].eq(value)
        baseline = group.loc[group[mode_column].eq('q75_process_phase')]
        assert len(baseline) == 1
        for mode in NEW:
            new = group.loc[group[mode_column].eq(mode)]; assert len(new) == 1
            row = stored.loc[match & stored.candidate.eq(mode)]; assert len(row) == 1
            assert row.iloc[0].reference == 'q75_process_phase'
            values = {}
            for metric in ['rmse_all', 'rmse_high', 'rmse_clean', 'bias_high']:
                a, b = float(baseline.iloc[0][metric]), float(new.iloc[0][metric])
                values.update({metric+'_reference': a, metric+'_candidate': b, metric+'_difference': b-a})
            maximum = max(maximum, check_numbers(values, row.iloc[0], 1e-12))
    return maximum


def run():
    assert (OUT / 'experiment_complete.json').exists(), 'Wait for completed density runner; audit never creates its output directory'
    assert not (OUT / 'integrity_audit.json').exists(), 'Refusing to overwrite audit result'
    tracked(__file__); tracked(ROOT / 'audit_rise_amplitude_20261015.py'); tracked(ROOT / 'audit_process_phase_20261015.py')
    done = read(OUT / 'experiment_complete.json'); protocol = read(OUT / 'protocol_before_fitting.json')
    frozen = read(OUT / 'inner_selection_frozen.json')
    assert done['completed'] and done['actual_new_rise_regressor_fits'] == 50
    assert done['inner_rise_fits'] == 8 and done['outer_rise_fits'] == 42
    for name in ['new_GAN_fits', 'new_classifier_fits', 'new_base_fits', 'new_pollution_gate_fits', 'new_nonrise_fits']:
        assert done[name] == 0
    check_numbers(dict(inner_metric_rows=25, outer_prediction_rows=162, outer_bin_rows=810,
                       phase_rows=972, density_metadata_records=14, real_prefix_computations=7,
                       unique_training_cutoffs=5), done, 0.)
    assert done['no_test_read_or_scoring'] and done['no_incumbent_replacement'] and done['only_training_inner_selection']
    assert protocol['fixed_methods'] == FIXED and protocol['selectable_candidates'] == CANDIDATES
    assert protocol['fallback'] == 'original_hgb' and protocol['raw_input_names'] == NAMES
    assert protocol['rise_input_names'] == BASE and protocol['rise_parameters'] == PARAMETERS
    assert protocol['folds'] == FOLDS and protocol['seeds'] == [42, 2026, 3407]
    assert protocol['arms'] == ['real_only', 'bootstrap', 'parent_epoch100']
    density_protocol = protocol['density']
    assert density_protocol['bandwidth_each_axis'] == 20. and density_protocol['lower_bound_y'] == 75.
    assert density_protocol['lower_bound_delta'] == 0. and density_protocol['only_real_subgroup']
    assert not density_protocol['upper_reflection'] and not density_protocol['upper_truncation']
    assert density_protocol['density_y_q75'] == ['PM25']
    assert density_protocol['density_y_delta_q75'] == ['PM25', 'PM25-PM25_lag1']
    redistribution = protocol['redistribution']
    assert redistribution['raw_multiplier'] == 'rho**(-0.5)'
    assert redistribution['final_relative_multiplier'] == 'clip(c*r,.25,4)'
    assert redistribution['solve'] == '100 deterministic bisection iterations; lo=0 hi=4/min(r)'
    assert redistribution['generated_per_row_weight'] == .25 and redistribution['all_other_real_weights_exactly_unchanged']
    assert protocol['expected_actual_fits'] == dict(inner_rise_regressors=8, outer_rise_regressors=42,
        total=50, new_GAN=0, new_classifier=0, new_base=0, new_pollution_gate=0, new_nonrise=0)
    assert protocol['expected_rows'] == dict(inner=25, outer=162, bins=810, posthoc_phase=972,
        density_metadata=14, real_prefix_computations=7, unique_training_cutoffs=5)
    assert protocol['inner_selection_before_outer'] and protocol['inner_selection_against'] == 'original_hgb'
    assert protocol['no_test_read_or_scoring'] and protocol['existing_validation_is_exploratory']
    assert protocol['no_incumbent_replacement'] and protocol['current_observed_PM_and_phase_absent_from_inference_inputs']
    assert protocol['physical_GAN_rules_AP_quotas_history_and_context_unchanged']
    assert protocol['no_new_GAN_samples_or_independent_pollution_events'] and protocol['no_new_physical_laws']
    assert protocol['no_upper_concentration_clamp'] and protocol['new_rise_floor_zero']
    assert protocol['real_only_three_display_seeds_share_one_actual_seed42_pair']
    check_numbers(dict(max_high_ratio=1.05, mean_high_ratio=.98, max_all_ratio=1.05,
        max_clean_ratio=1.10, mean_absolute_bias_ratio=.95, near_zero_abs_bias_threshold=1.), protocol['guards'], 0.)
    assert frozen['no_outer_data_used'] and frozen['protocol_sha256'] == sha(OUT/'protocol_before_fitting.json')
    assert frozen['inner_metrics_sha256'] == sha(OUT/'inner_metrics.csv')
    before = read(OUT/'source_integrity_before.json'); after = read(OUT/'source_integrity_after.json')
    assert after['unchanged']
    for path, value in before.items():
        assert after['source_sha256'][path] == value
    for path, value in after['source_sha256'].items():
        assert sha(tracked(path)) == value, path
    snapshot_hashes = read(OUT/'code_snapshot_hashes.json')
    for path, value in snapshot_hashes.items():
        assert sha(tracked(path)) == value == sha(tracked(OUT/'code_snapshot'/Path(path).name))
    helper = ROOT/'density_rise_models_20261015.py'
    for node in ast.walk(ast.parse(tracked(helper).read_text(encoding='utf-8'))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr != 'fit'
    specs = {fold: row['environment_history_26']['guarded']['spec'] for fold, row in read(HIGH/'inner_selection_frozen.json')['decisions'].items()}
    assert specs == protocol['frozen_specs']
    fits = csv(OUT/'fit_counts.csv')
    assert len(fits) == 50 and fits.actual_new_rise_fits.eq(1).all() and fits.seconds.ge(0).all()
    assert fits.stage.eq('inner').sum() == 8 and fits.stage.eq('outer').sum() == 42
    assert len(fits[['stage', 'key', 'mode']].drop_duplicates()) == 50
    for _, group in fits.groupby(['stage', 'key']):
        assert len(group) == 2 and set(group['mode']) == set(NEW)
    metadata = read(OUT/'density_metadata.json'); assert len(metadata) == 14
    assert len({r['key'] for r in metadata}) == 7 and len({r['train_end'] for r in metadata}) == 5
    # Seven are stage-prefix metadata groups, not seven independent cutoff
    # dates. The repeated 2020/2021 inner/outer real prefixes must be identical.
    same_cutoff_checks = []
    for cutoff in sorted({r['train_end'] for r in metadata}):
        for mode in NEW:
            rows = [r for r in metadata if r['train_end'] == cutoff and r['mode'] == mode]
            for record in rows[1:]:
                for field in ['n_real', 'n_group', 'real_context_id_sha256', 'real_x26_sha256',
                    'real_y_sha256', 'real_delta_sha256', 'subgroup_mask_sha256', 'density_sha256',
                    'original_real_weights_sha256', 'relative_multiplier_sha256', 'changed_real_weights_sha256']:
                    assert record[field] == rows[0][field], (cutoff, mode, field)
            same_cutoff_checks.append(dict(train_end=cutoff, mode=mode,
                stage_prefix_groups=len(rows), same_cutoff_real_arrays_densities_weights_exact=True))
    inner = csv(OUT/'inner_metrics.csv'); summaries = read(OUT/'inner_candidate_summaries.json')
    pairings = read(OUT/'inner_pairing_audits.json')
    assert len(inner) == 25 and len(summaries) == 9 and len(pairings) == 5
    needed = {}
    for fold, (_, _, years) in FOLDS.items():
        for year in years:
            needed.setdefault(year, {})[specs[fold]['id']] = specs[fold]
    data = core.load_data('2022-02-28')
    imap, fit_checks, density_checks, protection = {}, [], [], []
    prediction_error = metric_error = bin_error = phase_error = increment_error = 0.
    for year, routes in sorted(needed.items()):
        start = pd.Timestamp(f'{year}-03-01'); end = start + pd.DateOffset(years=1)-pd.Timedelta(days=1)
        cutoff = str((start-pd.Timedelta(days=1)).date()); folder = OUT/'inner'/f'year_{year}'
        r0 = data.iloc[7:].loc[data.iloc[7:].date.lt(start)]; v0 = data.loc[data.date.between(start, end)]
        real = process.frame38(r0, data, r0.index.to_numpy(int)); val = process.frame38(v0, data, v0.index.to_numpy(int))
        process.input_file(folder/'real_training_inputs.csv', real, data)
        process.input_file(folder/'validation_inputs.csv', val, data)
        changed, dc = metadata_for(real, f'inner_year_{year}', cutoff, folder/'density', metadata)
        density_checks.extend(dc)
        source_match = prior_match(real, None, PRIOR/'inner'/f'year_{year}'/'fitted_classifier/training_audit.json')
        first = None; rises = None
        for sid, spec in routes.items():
            controls, paths = controls_at(PRIOR/'inner'/f'year_{year}'/sid, val, spec)
            reference = controls['q75_process_phase']
            pair = next(p for p in pairings if p['year'] == year and p['spec_id'] == sid)
            assert pair == dict(year=year, spec_id=sid, source_models=paths, shared_same_year_rises=True,
                                frozen_hashes=frozen_hashes(reference))
            if first is None:
                first = reference
                rises, fit_check = check_fits(folder/'fitted_rises', real, None, 42, cutoff, reference,
                    changed, 'inner', f'year_{year}', source_match)
                fit_checks.append(fit_check)
            else:
                for member in ['classifier']:
                    assert semantic_hash(getattr(reference, member)) == semantic_hash(getattr(first, member))
                assert semantic_hash(reference.reference.phase_tail) == semantic_hash(first.reference.phase_tail)
            for mode in FIXED:
                p, d, pe, mm = prediction(folder/sid/mode, val, controls, rises, mode)
                prediction_error = max(prediction_error, pe)
                row = inner.loc[inner.year.eq(year) & inner.spec_id.eq(sid) & inner.candidate.eq(mode)]
                assert len(row) == 1 and row.iloc[0].train_end == cutoff and row.iloc[0].n_train == len(real)
                metric_error = max(metric_error, check_numbers({k:v for k,v in mm.items() if k in row}, row.iloc[0]))
                imap[(year, sid, mode)] = mm
                protection.append(dict(stage='inner', year=year, spec_id=sid, mode=mode,
                    **{k:int(v.sum()) for k,v in d.items() if k.endswith('_applied')}))
    assert len(fit_checks) == 4 and len(density_checks) == 8
    increment_error = paired_increment_checks(inner, csv(OUT/'inner_paired_increment_vs_frozen_q75_process_phase.csv'),
                                               'candidate', ['year', 'spec_id'])
    # Independent decisions are fully reconstructed BEFORE any outer metric.
    decisions = []
    for fold, (_, _, years) in FOLDS.items():
        sid = specs[fold]['id']; comparisons = []
        for candidate in CANDIDATES:
            outcomes = []
            for year in years:
                old, new = [imap[(year, sid, m)] for m in ['original_hgb', candidate]]
                ob, nb = abs(old['bias_high']), abs(new['bias_high'])
                outcomes.append(dict(year=year, high_ratio=new['rmse_high']/old['rmse_high'],
                    overall_ratio=new['rmse_all']/old['rmse_all'], clean_ratio=new['rmse_clean']/old['rmse_clean'],
                    abs_bias_ratio=nb/ob if ob >= 1 else None,
                    near_zero_bias_nonworse=bool(nb <= ob) if ob < 1 else True))
            mh = float(np.mean([r['high_ratio'] for r in outcomes])); ma = float(np.mean([r['overall_ratio'] for r in outcomes]))
            rel = [r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]
            mb = float(np.mean(rel)) if rel else 1.
            eligible = bool(max(r['high_ratio'] for r in outcomes) <= 1.05 and mh <= .98
                and max(r['overall_ratio'] for r in outcomes) <= 1.05 and max(r['clean_ratio'] for r in outcomes) <= 1.10
                and (mb <= .95 if rel else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            record = dict(fold=fold, candidate=candidate, outcomes=outcomes, inner_years=years,
                mean_high_ratio=mh, mean_abs_bias_ratio=mb, mean_overall_ratio=ma,
                eligible=eligible, score=.6*mh+.3*mb+.1*ma)
            stored = next(r for r in summaries if r['fold'] == fold and r['candidate'] == candidate)
            assert record == stored, (fold, candidate, record, stored)
            comparisons.append(record)
        valid = [r for r in comparisons if r['eligible']]
        selected = min(valid, key=lambda r:(r['score'], r['candidate']))['candidate'] if valid else 'original_hgb'
        decision = dict(selected_candidate=selected, spec=specs[fold], inner_years=years,
                        fallback=not bool(valid), comparisons=comparisons)
        assert frozen['decisions'][fold] == decision
        decisions.append(dict(fold=fold, **decision))
    print('Independent inner selection reconstructed; reading outer results next.', flush=True)
    data = core.load_data('2023-08-31')
    outer = csv(OUT/'validation_metrics.csv'); bins = csv(OUT/'concentration_bin_metrics.csv')
    phases = csv(OUT/'phase_metrics.csv'); pairings = read(OUT/'outer_pairing_audits.json')
    assert len(outer) == 162 and len(bins) == 810 and len(phases) == 972 and len(pairings) == 27
    increment_error = max(increment_error, paired_increment_checks(outer,
        csv(OUT/'paired_increment_vs_frozen_q75_process_phase.csv'), 'objective', ['fold', 'seed', 'arm']))
    bundles = aliases = 0; qualities = []; model_checks = []
    for fold, (cutoff, val_end, _) in FOLDS.items():
        folder = OUT/f'fold_{fold}'
        inventory = csv(OLD/f'fold_{fold}'/'eligible_training_clusters.csv'); ids = inventory.endpoint_id.to_numpy(int)
        real = process.frame38(data.iloc[ids], data, ids)
        v0 = data.loc[data.date.gt(cutoff) & data.date.le(val_end)]
        val = process.frame38(v0, data, v0.index.to_numpy(int))
        process.input_file(folder/'real_training_inputs.csv', real, data)
        process.input_file(folder/'validation_inputs.csv', val, data)
        changed, dc = metadata_for(real, f'outer_{fold}', cutoff, folder/'density', metadata)
        density_checks.extend(dc)
        quota = read(OLD/f'fold_{fold}'/'quota_capped_inverse.json')
        prep = read(OLD/f'fold_{fold}'/'fold_preprocessing.json')
        centers = csv(OLD/f'fold_{fold}'/'cluster_centers.csv')
        yv = val.PM25.to_numpy(float); selected = frozen['decisions'][fold]['selected_candidate']
        real_rises = None; real_predictions = None
        for seed in [42, 2026, 3407]:
            for arm in ['real_only', 'bootstrap', 'parent_epoch100']:
                dest = folder/f'seed_{seed}'/arm
                controls, paths = controls_at(PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm, val, specs[fold])
                reference = controls['q75_process_phase']
                extra = core.generated(data, fold, seed, arm, cutoff)
                if extra is not None:
                    extra = process.frame38(extra, data, extra.context_id.to_numpy(int))
                    process.input_file(dest/'generated_training.csv', extra, data, generated=arm == 'parent_epoch100')
                    if arm == 'parent_epoch100':
                        quality = core.physical_quality(extra, data.loc[data.date.le(cutoff)], quota['total'])
                        check_numbers(quality, read(dest/'generator_quality.json')); assert quality['passed']
                        same(core.classify(extra, prep['selection']['selected'], centers, prep['clustering']), extra.assigned_cluster.to_numpy(int), 0.)
                        counts = np.bincount(extra.requested_cluster.to_numpy(int), minlength=len(quota['quotas']))
                        same(counts, np.asarray(quota['quotas']), 0.); assert (counts <= 3*np.asarray(quota['ap_counts'])).all()
                        qualities.append(dict(fold=fold, seed=seed, AP_assignments_exact=True, quotas_exact=True, **quality))
                source_parent = PRIOR/f'fold_{fold}'/f'seed_{42 if arm == "real_only" else seed}'/arm
                source_match = prior_match(real, extra, source_parent/'fitted_classifier/training_audit.json')
                reused = arm == 'real_only' and seed != 42
                fit_seed = int(reference.reference.phase_tail.rise.random_state)
                expected_pair = dict(fold=fold, seed=seed, arm=arm, source_models=paths, fit_seed=fit_seed,
                    actual_new_rise_fits=0 if reused else 2, cache_reused=reused,
                    source_match=source_match, n_real=len(real), n_generated=0 if extra is None else len(extra),
                    frozen_hashes=frozen_hashes(reference))
                assert expected_pair == next(p for p in pairings if p['fold'] == fold and p['seed'] == seed and p['arm'] == arm)
                if reused:
                    assert not (dest/'fitted_rises').exists()
                    rises = real_rises; aliases += 1
                else:
                    rises, fit_check = check_fits(dest/'fitted_rises', real, extra, fit_seed, cutoff,
                        reference, changed, 'outer', f'{fold}/{seed}/{arm}', source_match)
                    fit_checks.append(fit_check); bundles += 1
                    if arm == 'real_only':
                        real_rises = rises
                predictions = {}
                for objective in OBJECTIVES:
                    mode = selected if objective == 'training_selected' else objective
                    p, d, pe, mm = prediction(dest/objective, val, controls, rises, mode)
                    predictions[objective] = p; prediction_error = max(prediction_error, pe)
                    row = outer.loc[outer.fold.eq(fold) & outer.seed.eq(seed) & outer.arm.eq(arm) & outer.objective.eq(objective)]
                    assert len(row) == 1; row = row.iloc[0]
                    assert row.selected_candidate == selected and row.n_real == len(real)
                    assert row.n_generated == (0 if extra is None else len(extra))
                    metric_error = max(metric_error, check_numbers({k:v for k,v in mm.items() if k in row}, row))
                    peak, maximum = int(np.argmax(yv)), int(np.argmax(p))
                    assert row.peak_date == val.context_date.iloc[peak] and row.maximum_prediction_date == val.context_date.iloc[maximum]
                    check_numbers(dict(peak_observed=yv[peak], peak_prediction=p[peak], maximum_prediction=p[maximum],
                        observed_at_maximum_prediction=yv[maximum]), row, 0.)
                    protection.append(dict(stage='outer', fold=fold, seed=seed, arm=arm, objective=objective,
                        mode=mode, **{k:int(v.sum()) for k,v in d.items() if k.endswith('_applied')}))
                    br = bins.loc[bins.fold.eq(fold) & bins.seed.eq(seed) & bins.arm.eq(arm) & bins.objective.eq(objective)]
                    assert len(br) == 5
                    for index, (lo, hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask = (yv > lo) & (yv <= hi); error = p[mask]-yv[mask]
                        rr = br.loc[br.bin_index.eq(index)]; assert len(rr) == 1
                        bin_error = max(bin_error, check_numbers(dict(n=int(mask.sum()),
                            rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                            bias=float(error.mean()) if len(error) else None), rr.iloc[0]))
                    ph = phases.loc[phases.fold.eq(fold) & phases.seed.eq(seed) & phases.arm.eq(arm) & phases.objective.eq(objective)]
                    assert len(ph) == 6; change = yv-val.PM25_lag1.to_numpy(float)
                    for phase, pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band, bmask in [('all',np.ones(len(yv),bool)),('high',yv>75)]:
                            mask = pmask & bmask; error = p[mask]-yv[mask]
                            rr = ph.loc[ph.phase.eq(phase) & ph.band.eq(band)]; assert len(rr) == 1
                            phase_error = max(phase_error, check_numbers(dict(n=int(mask.sum()),
                                rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                                bias=float(error.mean()) if len(error) else None,
                                mae=float(np.mean(abs(error))) if len(error) else None), rr.iloc[0]))
                    model_checks.append(dict(fold=fold, seed=seed, arm=arm, objective=objective,
                        all_frozen_reference_objects_exact=True, p38_nonrise_base_gate_spec_preserved=True,
                        formula_and_saved_reload_exact=True))
                same(predictions['training_selected'], predictions[selected], 0.)
                assert sha(dest/'training_selected/predictor.joblib') == sha(dest/selected/'predictor.joblib')
                if arm == 'real_only':
                    if real_predictions is None:
                        real_predictions = predictions
                    else:
                        for objective in OBJECTIVES:
                            same(predictions[objective], real_predictions[objective], 0.)
        print(f'Validated outer fold {fold}; {len(model_checks)} prediction bundles checked.', flush=True)
    assert bundles == 21 and aliases == 6 and len(fit_checks) == 25 and len(density_checks) == 14
    assert len(qualities) == 9 and len(model_checks) == 162
    assert len(list(OUT.glob('inner/year_*/fitted_rises/*_fit_audit.json'))) == 8
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_rises/*_fit_audit.json'))) == 42
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib'))) == 162
    events = [json.loads(line) for line in tracked(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted = [r for r in events if r['event'] == 'rise_fitted']
    assert len(fitted) == 50 and [r['cumulative_fits'] for r in fitted] == list(range(1,51))
    frozen_index = next(i for i,r in enumerate(events) if r['event'] == 'selection_frozen')
    assert all(i > frozen_index for i,r in enumerate(events) if r.get('stage') == 'outer' or r['event'] == 'outer_arm_complete')
    assert events[-1]['event'] == 'experiment_complete' and events[-1]['actual_new_rise_regressor_fits'] == 50
    for path, value in SOURCES.items():
        assert sha(path) == value, path
    result = dict(verified=True, status='passed', new_fits_by_audit=0,
        actual_new_rise_regressor_fits=50, inner_rise_fits=8, outer_rise_fits=42,
        new_GAN_fits=0, new_classifier_fits=0, new_base_fits=0, new_pollution_gate_fits=0, new_nonrise_fits=0,
        inner_metric_rows=25, outer_prediction_rows=162, outer_bin_rows=810, outer_phase_rows=972,
        metadata_records=14, stage_prefix_metadata_groups=7, unique_cutoff_dates=5,
        prefix_count_note='4 inner plus 3 outer stage-prefix groups, with only 5 unique cutoff dates; same-cutoff arrays and weights checked exact',
        same_cutoff_prefix_checks=same_cutoff_checks,
        real_only_reused_display_slots=6, same_real_only_predictions_verified=True,
        reflected_joint_density_independently_reconstructed=True, self_inclusive_lower_reflection_h20=True,
        joint_is_sum_of_per_j_products_not_product_of_marginal_sums=True,
        all50_fit_arrays_and_weight_SHA_exact=True, all50_q75_baselines_and_first5_pinball_leaves_verified=True,
        all50_all26_bin_thresholds_verified=True, weights_outside_real_high_rise_exact=True,
        generated_weight_point25_preserved=True, subgroup_absolute_mass_preserved=True,
        all_frozen_p38_old_p26_nonrise_base_gate_original_spec_and_GAN_sources_exact=True,
        inner_selection_reconstructed_before_any_outer_metric=True,
        original_GAN_AP_quotas_and_physics_9of9_passed=True,
        no_old_test_numeric_parse_after_20230831=True, no_test_scoring=True,
        no_incumbent_replacement=True, existing_validation_is_exploratory=True,
        saved_prediction_max_abs_difference=prediction_error, metric_max_abs_difference=metric_error,
        bin_max_abs_difference=bin_error, phase_max_abs_difference=phase_error,
        paired_increment_max_abs_difference=increment_error, source_files_and_code_snapshots_unchanged=True,
        decisions=decisions, density_checks=density_checks, fit_checks=fit_checks,
        GAN_quality_checks=qualities, model_checks=model_checks, protection_counts=protection,
        source_sha256=SOURCES, auditor_script_sha256=sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    omitted = ['decisions','density_checks','fit_checks','GAN_quality_checks','model_checks','protection_counts','source_sha256','same_cutoff_prefix_checks']
    print(json.dumps({k:v for k,v in result.items() if k not in omitted}, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception:
        traceback.print_exc()
        raise
