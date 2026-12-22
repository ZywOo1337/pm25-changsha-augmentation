"""Pre-frozen continuous-density comparisons for the rising q75 expert only.

Explicit --run required. Existing outputs are never overwritten. No test data
loader is called: only the prior process-phase saved train/validation CSVs.
"""
from pathlib import Path
import argparse
import ast
import json
import shutil
import time
import run_high_concentration_optimization as prev  # sklearn before torch
import run_process_phase_20261015 as process
import run_tail_augmentation_hgb_20261015 as common
import full_environment_gan as joint
from high_concentration_models import raw_tail_weights
from density_rise_models_20261015 import (DensityRiseComposite, reflected_density,
                                         mass_preserving_multipliers)
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = prev.ROOT
OUT = ROOT/'outputs/density_rise_20261015'
PRIOR = ROOT/'outputs/process_phase_20261015'
BASE = list(process.BASE)
NAMES = list(process.NAMES)
LAG = BASE.index('PM25_lag1')
CONTROLS = ('original_hgb', 'rise_fast4', 'q75_process_phase')
NEW = ('density_y_q75', 'density_y_delta_q75')
FIXED = (*CONTROLS, *NEW)
CANDIDATES = ('q75_process_phase', *NEW)
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
SOURCES, FITS, DENSITIES = {}, [], []


def track(path):
    path = Path(path).resolve()
    digest = prev.sha(path)
    if str(path) in SOURCES:
        assert SOURCES[str(path)] == digest, f'Changed source: {path}'
    SOURCES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def event(name, **values):
    row = dict(event=name, **values)
    with (OUT/'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def protocol(specs):
    return dict(client_date='2026-10-15', experiment='LDS-inspired continuous density, not histogram LDS or FDS',
        fixed_methods=FIXED, selectable_candidates=CANDIDATES, fallback='original_hgb',
        raw_input_names=NAMES, rise_input_names=BASE,
        source_inputs='exact process_phase saved CSV; synthetic FULL_NAMES restored to original float32; source training hashes matched',
        subgroup='real eligible training rows with PM25>75 and PM25-PM25_lag1>0',
        density=dict(kernel='self-inclusive Gaussian product kernel with lower reflection only',
            bandwidth_each_axis=20., lower_bound_y=75., lower_bound_delta=0.,
            density_y_q75=['PM25'], density_y_delta_q75=['PM25', 'PM25-PM25_lag1'],
            formula='rho_i=sum_j product_a[phi((z_ia-z_ja)/h)+phi((z_ia+z_ja-2L_a)/h)]/(n*h^d)',
            both_reference_sets='same real R=(y>75 and delta>0); 2D=sum_j Ky_ij*Kdelta_ij, not product of marginal density sums',
            upper_reflection=False, upper_truncation=False, only_real_subgroup=True),
        redistribution=dict(raw_multiplier='rho**(-0.5)', final_relative_multiplier='clip(c*r,.25,4)',
            solve='100 deterministic bisection iterations; lo=0 hi=4/min(r)',
            equality='sum(w_original*multiplier)=original real high-rise subgroup mass',
            original_real_weights='flat8 >75 normalized over all original real eligible rows only',
            generated_per_row_weight=.25, all_other_real_weights_exactly_unchanged=True,
            multipliers_are_relative_not_absolute_weights=True),
        rise_parameters=dict(prev.HGB, loss='quantile', quantile=.75),
        rise_fit_rows='all positive deltas, real and generated; reweighted subgroup is only real high positive-delta rows',
        frozen='p38 classifier, p26 classifier, base, pollution gate, nonrise expert, q75 control, original spec',
        physical_GAN_rules_AP_quotas_history_and_context_unchanged=True,
        no_new_GAN_samples_or_independent_pollution_events=True, no_new_physical_laws=True,
        no_upper_concentration_clamp=True, new_rise_floor_zero=True,
        phase_score_is_uncalibrated_tail_weighted_score=True, composite_not_a_conditional_quantile=True,
        guards=dict(max_high_ratio=1.05, mean_high_ratio=.98, max_all_ratio=1.05,
                    max_clean_ratio=1.10, mean_absolute_bias_ratio=.95,
                    near_zero_abs_bias_threshold=1., near_zero_bias_rule='nonworse; exclude relative mean'),
        score='.6*mean_high_ratio+.3*mean_abs_bias_ratio+.1*mean_overall_ratio; candidate lexical tie-break',
        inner_selection_against='original_hgb', inner_selection_before_outer=True,
        folds=prev.FOLDS, seeds=prev.SEEDS, arms=ARMS, frozen_specs=specs,
        expected_actual_fits=dict(inner_rise_regressors=8, outer_rise_regressors=42,
                                 total=50, new_GAN=0, new_classifier=0, new_base=0,
                                 new_pollution_gate=0, new_nonrise=0),
        expected_rows=dict(inner=25, outer=162, bins=810, posthoc_phase=972,
                           density_metadata=14, real_prefix_computations=7, unique_training_cutoffs=5),
        real_only_three_display_seeds_share_one_actual_seed42_pair=True,
        task='same-day estimation; current environment with observed history through t-1',
        current_observed_PM_and_phase_absent_from_inference_inputs=True,
        no_test_read_or_scoring=True, existing_validation_is_exploratory=True,
        no_incumbent_replacement=True)


def read_frame(path, cutoff=None, synthetic=False):
    frame = csv(path)
    if synthetic:
        frame[joint.FULL_NAMES] = frame[joint.FULL_NAMES].astype(np.float32)
    ids = frame.context_id.to_numpy()
    assert np.isfinite(ids).all() and np.equal(ids, np.floor(ids)).all() and (ids >= 7).all()
    assert np.isfinite(frame[NAMES+['PM25']].to_numpy(float)).all()
    assert (frame.PM25.to_numpy(float) >= 0).all() and (frame.PM25_lag1.to_numpy(float) >= 0).all()
    if cutoff is not None:
        assert frame.context_date.le(cutoff).all()
    return frame


def arrays(real, extra):
    frame = real if extra is None else pd.concat([real, extra], ignore_index=True)
    x38, y = frame[NAMES].to_numpy(float), frame.PM25.to_numpy(float)
    delta = y - x38[:, LAG]
    rw = raw_tail_weights(real.PM25.to_numpy(float), 'flat_8')
    rw = rw / rw.mean()
    weights = np.r_[rw, np.full(len(frame)-len(real), .25)]
    return frame, x38, y, delta, weights


def check_prior_training(real, extra, audit_path):
    audit = js(audit_path)
    frame, x, y, delta, w = arrays(real, extra)
    checks = dict(full_x38_sha256=common.array_sha(x), original_x26_sha256=common.array_sha(x[:, :26]),
        current_y_sha256=common.array_sha(y), phase_labels_sha256=common.array_sha((delta > 0).astype(int)),
        sample_weight_sha256=common.array_sha(w), context_id_sha256=common.array_sha(frame.context_id.to_numpy(int)))
    for key, value in checks.items():
        assert audit[key] == value, f'Prior input mismatch: {audit_path}: {key}'
    return dict(prior_audit_path=str(audit_path), exact_source_training_match=True, **checks)


def density_for(real, key, cutoff, folder):
    """Metadata only; same real-prefix density is reused by all arms and seeds."""
    folder.mkdir(parents=True)
    y = real.PM25.to_numpy(float)
    delta = y-real.PM25_lag1.to_numpy(float)
    group = (y > 75) & (delta > 0)
    assert group.any() and real.context_date.le(cutoff).all()
    rw = raw_tail_weights(y, 'flat_8'); rw = rw/rw.mean()
    result = {}
    for mode in NEW:
        points = y[group, None] if mode == 'density_y_q75' else np.c_[y[group], delta[group]]
        lower = [75.] if mode == 'density_y_q75' else [75., 0.]
        rho = reflected_density(points, lower, bandwidth=20.)
        factors, raw, constant = mass_preserving_multipliers(rho, rw[group])
        multiplier = np.ones(len(real)); multiplier[group] = factors
        new = rw * multiplier
        np.testing.assert_array_equal(new[~group], rw[~group])
        np.testing.assert_allclose(new[group].sum(), rw[group].sum(), rtol=1e-13, atol=1e-12)
        ledger = pd.DataFrame(dict(context_id=real.context_id.to_numpy(int), context_date=real.context_date,
            pm25=y, observed_lag1=real.PM25_lag1.to_numpy(float), delta=delta,
            real_high_rise=group, density=np.full(len(real), np.nan),
            raw_inverse_sqrt=np.full(len(real), np.nan), relative_multiplier=multiplier,
            original_weight=rw, redistributed_weight=new))
        ledger.loc[group, 'density'] = rho
        ledger.loc[group, 'raw_inverse_sqrt'] = raw
        ledger.to_csv(folder/f'{mode}_weight_ledger.csv', index=False)
        np.savez_compressed(folder/f'{mode}_real_weight_arrays.npz',
            context_id=real.context_id.to_numpy(int), y=y, delta=delta,
            subgroup_mask=group, subgroup_points=points, density=rho,
            raw_inverse_sqrt=raw, relative_multiplier=multiplier,
            original_real_weights=rw, changed_real_weights=new)
        old_group, new_group = rw[group], new[group]
        record = dict(key=key, mode=mode, train_end=cutoff, n_real=len(real), n_group=int(group.sum()),
            dimensions=points.shape[1], bandwidth=20., lower_bounds=lower, self_included=True,
            bisection_iterations=100, normalizing_constant=float(constant),
            group_mass_before=float(old_group.sum()), group_mass_after=float(new_group.sum()),
            real_mass_before=float(rw.sum()), real_mass_after=float(new.sum()),
            group_ess_before=float(old_group.sum()**2/np.sum(old_group**2)),
            group_ess_after=float(new_group.sum()**2/np.sum(new_group**2)),
            all_real_ess_before=float(rw.sum()**2/np.sum(rw**2)),
            all_real_ess_after=float(new.sum()**2/np.sum(new**2)),
            n_multiplier_lower=int((factors == .25).sum()), n_multiplier_upper=int((factors == 4.).sum()),
            minimum_multiplier=float(factors.min()), maximum_multiplier=float(factors.max()),
            real_context_id_sha256=common.array_sha(real.context_id.to_numpy(int)),
            real_x26_sha256=common.array_sha(real[BASE].to_numpy(float)),
            real_y_sha256=common.array_sha(y), real_delta_sha256=common.array_sha(delta),
            subgroup_mask_sha256=common.array_sha(group), density_sha256=common.array_sha(rho),
            original_real_weights_sha256=common.array_sha(rw),
            relative_multiplier_sha256=common.array_sha(multiplier),
            changed_real_weights_sha256=common.array_sha(new))
        dump(folder/f'{mode}_density_audit.json', record)
        DENSITIES.append(record); result[mode] = new
    dump(OUT/'density_metadata.json', DENSITIES)
    return result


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


def fit_rises(stage, key, real, extra, seed, cutoff, reference, changed, folder, source_match):
    folder.mkdir(parents=True)
    frame, x38, y, delta, w = arrays(real, extra)
    rise = delta > 0
    assert rise.any() and frame.context_date.le(cutoff).all()
    refhash = frozen_hashes(reference)
    audit = dict(stage=stage, key=key, fit_seed=seed, train_end=cutoff, n_real=len(real),
        n_generated=len(frame)-len(real), n_rise=int(rise.sum()),
        full_x38_sha256=common.array_sha(x38), full_x26_sha256=common.array_sha(x38[:, :26]),
        full_y_sha256=common.array_sha(y), full_delta_sha256=common.array_sha(delta),
        rise_mask_sha256=common.array_sha(rise), original_weights_sha256=common.array_sha(w),
        rise_x26_sha256=common.array_sha(x38[rise, :26]), rise_target_sha256=common.array_sha(delta[rise]),
        context_id_sha256=common.array_sha(frame.context_id.to_numpy(int)), source_match=source_match,
        feature_names=BASE, frozen_hashes=refhash)
    dump(folder/'training_audit.json', audit)
    result = {}
    for mode in NEW:
        weights = np.r_[changed[mode], np.full(len(frame)-len(real), .25)]
        other = np.ones(len(frame), bool)
        other[:len(real)] = ~((real.PM25.to_numpy(float) > 75) & (delta[:len(real)] > 0))
        np.testing.assert_array_equal(weights[other], w[other])
        assert (weights[len(real):] == .25).all()
        np.testing.assert_allclose(weights[:len(real)].sum(), w[:len(real)].sum(), rtol=1e-13)
        params = dict(prev.HGB, random_state=seed, loss='quantile', quantile=.75)
        assert reference.reference.phase_tail.rise.get_params() == HistGradientBoostingRegressor(**params).get_params()
        record = dict(mode=mode, parameters=params, n_train=int(rise.sum()),
            full_weights_sha256=common.array_sha(weights), rise_weights_sha256=common.array_sha(weights[rise]),
            rise_x26_sha256=common.array_sha(x38[rise, :26]), rise_target_sha256=common.array_sha(delta[rise]),
            rise_weight_sum=float(weights[rise].sum()), generated_weight_sum=float(weights[len(real):].sum()))
        dump(folder/f'{mode}_fit_audit.json', record)
        np.savez_compressed(folder/f'{mode}_fit_arrays.npz',
            context_id=frame.context_id.to_numpy(int), full_x26=x38[:, :26], full_x38=x38,
            full_y=y, full_delta=delta, rise_mask=rise,
            original_full_weights=w, changed_full_weights=weights,
            relative_full_multiplier=weights/w, rise_weights=weights[rise])
        start = time.perf_counter()
        model = HistGradientBoostingRegressor(**params).fit(x38[rise, :26], delta[rise], sample_weight=weights[rise])
        joblib.dump(model, folder/f'{mode}.joblib', compress=3)
        FITS.append(dict(stage=stage, key=key, mode=mode, fit_seed=seed, actual_new_rise_fits=1,
                         folder=str(folder), seconds=time.perf_counter()-start))
        pd.DataFrame(FITS).to_csv(OUT/'fit_counts.csv', index=False)
        result[mode] = model
        assert frozen_hashes(reference) == refhash
        event('rise_fitted', stage=stage, key=key, mode=mode, cumulative_fits=len(FITS))
    return result


def read_controls(parent, frame, spec):
    controls, paths = {}, {}
    for mode in CONTROLS:
        source = track(parent/mode/'predictor.joblib')
        model = joblib.load(source)['model']
        assert model.feature_names == NAMES and model.spec == spec
        saved = csv(source.parent/'predictions.csv')
        assert saved.date.tolist() == frame.context_date.tolist()
        np.testing.assert_array_equal(saved.observed_pm25.to_numpy(float), frame.PM25.to_numpy(float))
        np.testing.assert_array_equal(model.predict(frame[NAMES].to_numpy(float)), saved.predicted_pm25.to_numpy(float))
        controls[mode], paths[mode] = model, str(source)
    return controls, paths


def compose(controls, rises):
    models = dict(controls)
    for mode in NEW:
        models[mode] = DensityRiseComposite(controls['q75_process_phase'], rises[mode], list(NAMES), list(BASE), mode)
    return models


def save_result(folder, model, frame, reference, copy_from=None):
    folder.mkdir(parents=True)
    x = frame[NAMES].to_numpy(float)
    details, ref = model.predict_details(x), reference.predict_details(x)
    for name in ('base_prediction', 'gate_probability', 'mixing_fraction', 'original_prediction'):
        np.testing.assert_array_equal(details[name], ref[name])
    if isinstance(model, DensityRiseComposite):
        for name in ('rise_probability', 'reference_rise_probability', 'raw_nonrise_magnitude',
                     'nonrise_magnitude', 'nonrise_floor_applied', 'nonrise_upper_applied'):
            np.testing.assert_array_equal(details[name], ref[name])
        assert frozen_hashes(model.reference) == frozen_hashes(reference)
    prediction = details['predicted_pm25']
    assert np.isfinite(prediction).all() and (prediction >= 0).all()
    if copy_from is None:
        joblib.dump(dict(model=model, feature_names=NAMES, rise_input_names=BASE, mode=model.mode,
            task='same_day', exploratory=True, formally_adopted=False), folder/'predictor.joblib', compress=3)
    else:
        shutil.copy2(copy_from, folder/'predictor.joblib')
    reloaded = joblib.load(folder/'predictor.joblib')['model'].predict_details(x)
    assert reloaded.keys() == details.keys()
    for key in details:
        np.testing.assert_array_equal(reloaded[key], details[key])
    pd.DataFrame(dict(date=frame.context_date.to_numpy(), observed_pm25=frame.PM25.to_numpy(float),
        observed_lag1=frame.PM25_lag1.to_numpy(float), **details)).to_csv(folder/'predictions.csv', index=False)
    return prediction


def select_inner(rows, specs):
    table = pd.DataFrame(rows)
    choices, summaries = {}, []
    for fold, (_, _, years) in prev.FOLDS.items():
        comparisons = []
        for candidate in CANDIDATES:
            outcomes = []
            for year in years:
                pair = table[table.year.eq(year) & table.spec_id.eq(specs[fold]['id'])].set_index('candidate')
                old, new = pair.loc['original_hgb'], pair.loc[candidate]
                ob, nb = abs(old.bias_high), abs(new.bias_high)
                outcomes.append(dict(year=year, high_ratio=float(new.rmse_high/old.rmse_high),
                    overall_ratio=float(new.rmse_all/old.rmse_all), clean_ratio=float(new.rmse_clean/old.rmse_clean),
                    abs_bias_ratio=float(nb/ob) if ob >= 1 else None,
                    near_zero_bias_nonworse=bool(nb <= ob) if ob < 1 else True))
            mh = float(np.mean([r['high_ratio'] for r in outcomes]))
            ma = float(np.mean([r['overall_ratio'] for r in outcomes]))
            bb = [r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]
            mb = float(np.mean(bb)) if bb else 1.
            eligible = bool(max(r['high_ratio'] for r in outcomes) <= 1.05 and mh <= .98
                and max(r['overall_ratio'] for r in outcomes) <= 1.05
                and max(r['clean_ratio'] for r in outcomes) <= 1.10
                and (mb <= .95 if bb else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            record = dict(fold=fold, candidate=candidate, outcomes=outcomes, inner_years=years,
                mean_high_ratio=mh, mean_abs_bias_ratio=mb, mean_overall_ratio=ma,
                eligible=eligible, score=.6*mh+.3*mb+.1*ma)
            comparisons.append(record); summaries.append(record)
        valid = [r for r in comparisons if r['eligible']]
        selected = min(valid, key=lambda r:(r['score'], r['candidate']))['candidate'] if valid else 'original_hgb'
        choices[fold] = dict(selected_candidate=selected, spec=specs[fold], inner_years=years,
                             fallback=not bool(valid), comparisons=comparisons)
    dump(OUT/'inner_candidate_summaries.json', summaries)
    dump(OUT/'inner_selection_frozen.json', dict(decisions=choices, no_outer_data_used=True,
        inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv'),
        protocol_sha256=prev.sha(OUT/'protocol_before_fitting.json')))
    event('selection_frozen', choices={f:r['selected_candidate'] for f,r in choices.items()})
    return choices


def inner_stage(specs):
    needed, rows, pairings = {}, [], []
    for fold, (_, _, years) in prev.FOLDS.items():
        for year in years:
            needed.setdefault(year, {})[specs[fold]['id']] = specs[fold]
    for year, routes in sorted(needed.items()):
        cutoff = str((pd.Timestamp(f'{year}-03-01')-pd.Timedelta(days=1)).date())
        source = PRIOR/'inner'/f'year_{year}'
        real = read_frame(source/'real_training_inputs.csv', cutoff=cutoff)
        val = read_frame(source/'validation_inputs.csv')
        folder = OUT/'inner'/f'year_{year}'; folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv', index=False)
        val.to_csv(folder/'validation_inputs.csv', index=False)
        source_match = check_prior_training(real, None, source/'fitted_classifier/training_audit.json')
        changed = density_for(real, f'inner_year_{year}', cutoff, folder/'density')
        controls = {sid:read_controls(source/sid, val, spec) for sid, spec in routes.items()}
        reference = next(iter(controls.values()))[0]['q75_process_phase']
        assert reference.reference.phase_tail.rise.random_state == 42
        for values, _ in controls.values():
            for name in ('classifier',):
                assert joblib.hash(getattr(values['q75_process_phase'], name)) == joblib.hash(getattr(reference, name))
            for name in ('classifier', 'rise', 'nonrise'):
                assert joblib.hash(getattr(values['q75_process_phase'].reference.phase_tail, name)) == joblib.hash(getattr(reference.reference.phase_tail, name))
        rises = fit_rises('inner', f'year_{year}', real, None, 42, cutoff,
                         reference, changed, folder/'fitted_rises', source_match)
        for sid, (control, paths) in controls.items():
            models = compose(control, rises)
            for mode in FIXED:
                dest = folder/sid/mode
                p = save_result(dest, models[mode], val, control['q75_process_phase'])
                if mode in CONTROLS:
                    np.testing.assert_array_equal(p, control[mode].predict(val[NAMES].to_numpy(float)))
                rows.append(dict(year=year, spec_id=sid, candidate=mode, n_train=len(real), train_end=cutoff,
                    model_path=str(dest/'predictor.joblib'), predictions_path=str(dest/'predictions.csv'),
                    **common.metrics(val.PM25.to_numpy(float), p)))
            pairings.append(dict(year=year, spec_id=sid, source_models=paths, shared_same_year_rises=True,
                                 frozen_hashes=frozen_hashes(control['q75_process_phase'])))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv', index=False)
    assert len(FITS) == 8 and len(rows) == 25
    dump(OUT/'inner_pairing_audits.json', pairings)
    prior = csv(PRIOR/'inner_metrics.csv')
    for row in rows:
        if row['candidate'] in CONTROLS:
            match = prior[prior.year.eq(row['year']) & prior.spec_id.eq(row['spec_id']) & prior.candidate.eq(row['candidate'])]
            assert len(match) == 1
            for metric in ('rmse_all', 'rmse_high', 'rmse_clean', 'bias_high'):
                assert row[metric] == float(match.iloc[0][metric])
    paired_increments(pd.DataFrame(rows), 'candidate', ['year', 'spec_id']).to_csv(
        OUT/'inner_paired_increment_vs_frozen_q75_process_phase.csv', index=False)
    return select_inner(rows, specs)


def paired_increments(table, mode_column, grouping):
    """All paired changes use the identical frozen q75-process reference arm."""
    result = []
    for keys, group in table.groupby(grouping, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        baseline = group[group[mode_column].eq('q75_process_phase')]
        assert len(baseline) == 1
        old = baseline.iloc[0]
        for mode in NEW:
            matched = group[group[mode_column].eq(mode)]
            assert len(matched) == 1
            new = matched.iloc[0]
            record = dict(zip(grouping, keys)); record.update(candidate=mode, reference='q75_process_phase')
            for metric in ('rmse_all', 'rmse_high', 'rmse_clean', 'bias_high'):
                record[metric+'_reference'] = float(old[metric])
                record[metric+'_candidate'] = float(new[metric])
                record[metric+'_difference'] = float(new[metric]-old[metric])
            result.append(record)
    return pd.DataFrame(result)


def outer_stage(choices):
    # No outer model/input/metric is loaded before inner_selection_frozen exists.
    assert (OUT/'inner_selection_frozen.json').is_file()
    selection_sha = prev.sha(OUT/'inner_selection_frozen.json')
    rows, bins, phases, pairings = [], [], [], []
    for fold, (cutoff, _, _) in prev.FOLDS.items():
        source = PRIOR/f'fold_{fold}'
        real = read_frame(source/'real_training_inputs.csv', cutoff=cutoff)
        val = read_frame(source/'validation_inputs.csv')
        folder = OUT/f'fold_{fold}'; folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv', index=False)
        val.to_csv(folder/'validation_inputs.csv', index=False)
        changed = density_for(real, f'outer_{fold}', cutoff, folder/'density')
        cache = {}
        for seed in prev.SEEDS:
            for arm in ARMS:
                parent = source/f'seed_{seed}'/arm
                extra = None if arm == 'real_only' else read_frame(parent/'generated_training.csv', cutoff=cutoff, synthetic=arm == 'parent_epoch100')
                audit_parent = source/'seed_42'/arm if arm == 'real_only' else parent
                source_match = check_prior_training(real, extra, audit_parent/'fitted_classifier/training_audit.json')
                controls, paths = read_controls(parent, val, choices[fold]['spec'])
                reference = controls['q75_process_phase']
                fit_seed = int(reference.reference.phase_tail.rise.random_state)
                dest = folder/f'seed_{seed}'/arm; dest.mkdir(parents=True)
                if extra is not None:
                    extra.to_csv(dest/'generated_training.csv', index=False)
                if arm == 'parent_epoch100':
                    quality_path = track(parent/'generator_quality.json')
                    quality = js(quality_path); assert quality['passed']
                    shutil.copy2(quality_path, dest/'generator_quality.json')
                frame, x, y, delta, w = arrays(real, extra)
                key = (common.array_sha(x[:, :26]), common.array_sha(delta), common.array_sha(w), fit_seed)
                reused = arm == 'real_only' and key in cache
                if reused:
                    rises = cache[key]
                else:
                    rises = fit_rises('outer', f'{fold}/{seed}/{arm}', real, extra, fit_seed,
                        cutoff, reference, changed, dest/'fitted_rises', source_match)
                    if arm == 'real_only':
                        cache[key] = rises
                selected = choices[fold]['selected_candidate']
                models = compose(controls, rises); models['training_selected'] = models[selected]
                pairings.append(dict(fold=fold, seed=seed, arm=arm, source_models=paths,
                    fit_seed=fit_seed, actual_new_rise_fits=0 if reused else 2, cache_reused=reused,
                    source_match=source_match, n_real=len(real), n_generated=len(frame)-len(real),
                    frozen_hashes=frozen_hashes(reference)))
                yv = val.PM25.to_numpy(float)
                for objective, model in models.items():
                    target = dest/objective
                    p = save_result(target, model, val, reference,
                        copy_from=dest/selected/'predictor.joblib' if objective == 'training_selected' else None)
                    if objective in CONTROLS:
                        np.testing.assert_array_equal(p, controls[objective].predict(val[NAMES].to_numpy(float)))
                    peak, maximum = int(np.argmax(yv)), int(np.argmax(p))
                    rows.append(dict(fold=fold, seed=seed, arm=arm, objective=objective,
                        selected_candidate=selected, model_path=str(target/'predictor.joblib'),
                        predictions_path=str(target/'predictions.csv'), n_real=len(real), n_generated=len(frame)-len(real),
                        peak_date=val.context_date.iloc[peak], peak_observed=float(yv[peak]), peak_prediction=float(p[peak]),
                        maximum_prediction_date=val.context_date.iloc[maximum], maximum_prediction=float(p[maximum]),
                        observed_at_maximum_prediction=float(yv[maximum]), **common.metrics(yv, p)))
                    for index, (lo, hi) in enumerate([(-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf)]):
                        mask = (yv > lo) & (yv <= hi); e = p[mask]-yv[mask]
                        bins.append(dict(fold=fold, seed=seed, arm=arm, objective=objective, bin_index=index,
                            n=int(mask.sum()), rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,
                            bias=float(e.mean()) if len(e) else None))
                    change = yv-val.PM25_lag1.to_numpy(float)
                    for phase, pmask in [('rise', change > 0), ('fall', change < 0), ('unchanged', change == 0)]:
                        for band, bmask in [('all', np.ones(len(yv), bool)), ('high', yv > 75)]:
                            mask = pmask & bmask; e = p[mask]-yv[mask]
                            phases.append(dict(fold=fold, seed=seed, arm=arm, objective=objective, phase=phase,
                                band=band, n=int(mask.sum()), rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,
                                bias=float(e.mean()) if len(e) else None, mae=float(np.mean(abs(e))) if len(e) else None))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv', index=False)
                paired_increments(pd.DataFrame(rows), 'objective', ['fold', 'seed', 'arm']).to_csv(
                    OUT/'paired_increment_vs_frozen_q75_process_phase.csv', index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv', index=False)
                pd.DataFrame(phases).to_csv(OUT/'phase_metrics.csv', index=False)
                dump(OUT/'outer_pairing_audits.json', pairings)
                assert prev.sha(OUT/'inner_selection_frozen.json') == selection_sha
                event('outer_arm_complete', fold=fold, seed=seed, arm=arm, selected=selected)
    assert len(FITS) == 50 and len(rows) == 162 and len(bins) == 810 and len(phases) == 972
    assert len(DENSITIES) == 14


def snapshot_code():
    snapshot = OUT/'code_snapshot'; snapshot.mkdir()
    pending = [Path(__file__).resolve(), ROOT/'density_rise_models_20261015.py']
    seen = set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path); track(path); shutil.copy2(path, snapshot/path.name)
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                local = ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:
                    pending.append(local)
    dump(OUT/'code_snapshot_hashes.json', {str(path):prev.sha(path) for path in sorted(seen)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Run the fixed 50-fit experiment after external review')
    parser.add_argument('--print-protocol', action='store_true', help='Print protocol only, with no fitting or output creation')
    args = parser.parse_args()
    if not args.run and not args.print_protocol:
        parser.error('Explicit --run or --print-protocol required')
    # This existing selection contains training-inner specs, never external target values.
    frozen = js(prev.OUT/'inner_selection_frozen.json')
    specs = {f:r['environment_history_26']['guarded']['spec'] for f,r in frozen['decisions'].items()}
    frozen_protocol = protocol(specs)
    if args.print_protocol:
        print(json.dumps(frozen_protocol, ensure_ascii=False, indent=2)); return
    if OUT.exists():
        raise FileExistsError('Refusing to overwrite fixed experiment: '+str(OUT))
    OUT.mkdir(parents=True)
    # Protect all prior registered scientific sources, but parse no original test table.
    old_integrity = js(PRIOR/'source_integrity_after.json')
    assert old_integrity['unchanged']
    for path, expected in old_integrity['source_sha256'].items():
        track(path); assert SOURCES[str(Path(path).resolve())] == expected
    track(PRIOR/'experiment_complete.json')
    snapshot_code()
    dump(OUT/'protocol_before_fitting.json', frozen_protocol)
    dump(OUT/'source_integrity_before.json', SOURCES)
    with threadpool_limits(4):
        choices = inner_stage(specs)
        outer_stage(choices)
    assert all(prev.sha(path) == digest for path, digest in SOURCES.items())
    dump(OUT/'source_integrity_after.json', dict(unchanged=True, source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json', dict(completed=True, actual_new_rise_regressor_fits=50,
        inner_rise_fits=8, outer_rise_fits=42, new_GAN_fits=0, new_classifier_fits=0,
        new_base_fits=0, new_pollution_gate_fits=0, new_nonrise_fits=0,
        inner_metric_rows=25, outer_prediction_rows=162, outer_bin_rows=810, phase_rows=972,
        density_metadata_records=14, real_prefix_computations=7, unique_training_cutoffs=5,
        no_test_read_or_scoring=True,
        no_incumbent_replacement=True, only_training_inner_selection=True,
        existing_validation_is_exploratory=True))
    event('experiment_complete', actual_new_rise_regressor_fits=50)


if __name__ == '__main__':
    main()
