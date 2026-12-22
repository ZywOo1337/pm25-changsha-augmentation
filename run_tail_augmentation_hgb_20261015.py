"""Fixed main-fold HGB ablations: local tail rows and mass-matched GAN weights.

All candidate rules are frozen before fitting. No new GAN, gate, outer choice,
test scoring, or incumbent replacement. Importing this module does not fit/write.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import shutil
import time

import run_high_concentration_optimization as prev  # sklearn before torch
import full_environment_gan as joint
import tail_local_augmentation_20261015 as local
from high_concentration_models import ConcentrationRegressor, raw_tail_weights
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/tail_augmentation_hgb_20261015'
OLD = prev.OLD / 'fold_main'
LOCAL = ROOT / 'diagnostics/tail_augmentation_feasibility_20261015/fold_main'
PRIOR = prev.OUT / 'fold_main'
FEATURES = list(prev.FEATURES['environment_history_26'])
FULL = list(joint.FULL_NAMES)
HISTORY = list(prev.HISTORY)
SEEDS = (42, 2026, 3407)
SOURCE_HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


def tracked(path):
    path = Path(path)
    SOURCE_HASHES[str(path)] = sha(path)
    return path


def read_csv(path):
    return pd.read_csv(tracked(path), float_precision='round_trip')


def read_json(path):
    return json.loads(tracked(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def event(name, **values):
    row = dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
               event=name, **values)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (OUT / 'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def weighted_physics(frame, weights):
    weights = np.asarray(weights, float)
    assert len(weights) == len(frame) and np.isfinite(weights).all() and (weights > 0).all()
    weights = weights / weights.sum()
    y = frame.PM25.to_numpy(float)
    result = {}
    for name in ('DI', 'RI_proxy'):
        x = frame[name].to_numpy(float)
        covariance = float(np.sum(weights * (y - weights @ y) * (x - weights @ x)))
        denominator = np.sqrt(np.sum(weights * (y - weights @ y) ** 2) *
                              np.sum(weights * (x - weights @ x) ** 2))
        result['cov_pm_' + name] = covariance
        result['corr_pm_' + name] = float(covariance / denominator) if denominator > 0 else None
    result['passed'] = bool(result['cov_pm_DI'] <= 0 and result['cov_pm_RI_proxy'] >= 0)
    return result


def metrics(y, prediction):
    y = np.asarray(y, float)
    prediction = np.asarray(prediction, float)
    assert np.isfinite(prediction).all() and (prediction >= 0).all()
    result = prev.metrics(y, prediction)
    for tag, mask in [('all', np.ones(len(y), bool)), ('high', y > 75),
                      ('clean', y <= 75), ('gt115', y > 115), ('gt150', y > 150)]:
        error = prediction[mask] - y[mask]
        result['n_' + tag] = int(mask.sum())
        result['rmse_' + tag] = float(np.sqrt(np.mean(error ** 2))) if len(error) else None
        result['bias_' + tag] = float(error.mean()) if len(error) else None
        result['below_fraction_' + tag] = float((error < 0).mean()) if len(error) else None
    return result


def prepare():
    tracked(prev.SOURCE)
    data = prev.load_data()
    inventory = read_csv(OLD / 'eligible_training_clusters.csv')
    real = data.iloc[inventory.endpoint_id.to_numpy(int)].copy()
    train_prefix = data.loc[data.date.le('2022-02-28')].copy()
    val = data.loc[data.date.between('2022-03-01', '2023-08-31')].copy()
    assert len(real) == 2550 and len(val) == 549 and data.date.max() == pd.Timestamp('2023-08-31')
    prep = read_json(OLD / 'fold_preprocessing.json')
    centers = read_csv(OLD / 'cluster_centers.csv')
    quotas = read_json(OLD / 'quota_capped_inverse.json')
    cap = 3 * np.asarray(quotas['ap_counts'], int)
    by_id = inventory.set_index('endpoint_id').cluster
    raw_weights = raw_tail_weights(real.PM25.to_numpy(float), 'flat_8')
    real_weights = raw_weights / raw_weights.mean()
    frozen = read_json(prev.OUT / 'inner_selection_frozen.json')
    assert frozen['decisions']['main']['environment_history_26']['guarded']['spec']['id'] == 'gate_flat_8_p1'
    packs, qualifications, mass_rows = [], [], []
    for seed in SEEDS:
        folder = LOCAL / f'seed_{seed}'
        extra = read_csv(folder / 'tail_accepted_diagnostic.csv')
        assert len(extra) == 61 and 'context_id' not in extra and extra.history_source.eq('mixed_window').all()
        with np.load(tracked(folder / 'windows.npz'), allow_pickle=False) as archive:
            windows = archive['primitive_windows'][archive['AP_accepted'].astype(bool)]
        np.testing.assert_allclose(local.window_features(windows)[FULL + HISTORY],
                                   extra[FULL + HISTORY], rtol=0, atol=1e-10)
        anchor_ids = extra.parent_anchor_id.to_numpy(int)
        neighbor_ids = extra.parent_neighbor_id.to_numpy(int)
        coefficient = extra.mix_lambda.to_numpy(float)
        a = np.stack([data.iloc[i-7:i+1][joint.PRIMITIVES].to_numpy(float) for i in anchor_ids])
        b = np.stack([data.iloc[i-7:i+1][joint.PRIMITIVES].to_numpy(float) for i in neighbor_ids])
        np.testing.assert_allclose(windows, (1-coefficient[:, None, None])*a + coefficient[:, None, None]*b,
                                   rtol=0, atol=1e-10)
        assert data.date.iloc[np.r_[anchor_ids, neighbor_ids]].le('2022-02-28').all()
        repeat = data.iloc[anchor_ids][FULL + HISTORY].copy().reset_index(drop=True)
        repeat['requested_cluster'] = by_id.loc[anchor_ids].to_numpy(int)
        repeat['assigned_cluster'] = prev.ex.classify_generated(
            repeat, prep['selection']['selected'], centers, prep['clustering'])
        np.testing.assert_array_equal(repeat.requested_cluster, extra.requested_cluster)
        np.testing.assert_array_equal(local.concentration_band(repeat.PM25), local.concentration_band(extra.PM25))
        parent = read_csv(OLD / f'seed_{seed}/class_and_moments/final/synthetic.csv')
        parent[FULL] = parent[FULL].astype(np.float32)
        context_ids = parent.context_id.to_numpy(int)
        assert len(parent) == 128 and data.date.iloc[context_ids].le('2022-02-28').all()
        for name in HISTORY:
            parent[name] = data.iloc[context_ids][name].to_numpy(float)
        old_path = tracked(PRIOR / f'seed_{seed}/environment_history_26/original_direction/guarded/predictor.joblib')
        old = joblib.load(old_path)['model']
        assert old.feature_names == FEATURES and old.spec['id'] == 'gate_flat_8_p1'
        assert old.tail.get_params() == HistGradientBoostingRegressor(**prev.HGB, random_state=seed).get_params()
        prior = read_csv(old_path.parent / 'predictions.csv')
        xv = val[FEATURES].to_numpy(float)
        prediction, base, tail, gate, fraction = old.predict_components(xv)
        np.testing.assert_array_equal(pd.to_datetime(prior.date).to_numpy(), val.date.to_numpy())
        np.testing.assert_allclose(prior.observed_pm25, val.PM25, rtol=0, atol=0)
        np.testing.assert_allclose(prior.predicted_pm25, prediction, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(fraction, gate)
        options = []
        for method, new_rows in [('matched_anchor_repeat', repeat), ('local_full_window_mix', extra)]:
            for weight in (.25, 1.):
                options.append(dict(method=method, added_weight=weight,
                                    frame=pd.concat([parent, new_rows], ignore_index=True),
                                    weights=np.r_[np.full(len(parent), .25), np.full(len(new_rows), weight)],
                                    standalone=new_rows, n_new=61))
        high = parent.PM25.to_numpy(float) > 150
        targeted_weights = np.where(high, 1., .25)
        uniform_weight = float(targeted_weights.sum() / len(parent))
        for method, weights in [('GAN_gt150_weight1', targeted_weights),
                                 ('GAN_equal_mass_uniform', np.full(len(parent), uniform_weight))]:
            options.append(dict(method=method, added_weight=0., frame=parent.copy(),
                                weights=weights, standalone=parent, n_new=0))
        assert np.isclose(options[-1]['weights'].sum(), options[-2]['weights'].sum())
        for option in options:
            frame = option['frame']
            standalone = joint.accepted_physics(option['standalone'], train_prefix, len(option['standalone']))
            appended = joint.accepted_physics(frame, train_prefix, len(frame))
            count = np.bincount(frame.requested_cluster.to_numpy(int), minlength=len(cap))
            capacity = bool((count <= cap).all())
            effective = weighted_physics(frame, option['weights'])
            option['eligible'] = bool(standalone['passed'] and appended['passed'] and capacity and effective['passed'])
            qualifications.append(dict(seed=seed, method=option['method'], added_weight=option['added_weight'],
                eligible=option['eligible'], standalone_physics=standalone, appended_physics=appended,
                perAP_3Ni_passed=capacity, weighted_synthetic_physics=effective))
            for threshold in (75, 115, 150, 200):
                mass_rows.append(dict(seed=seed, method=option['method'], added_weight=option['added_weight'],
                    threshold=threshold, synthetic_n=int(frame.PM25.gt(threshold).sum()),
                    synthetic_weight=float(option['weights'][frame.PM25.to_numpy(float) > threshold].sum()),
                    synthetic_weight_total=float(option['weights'].sum()),
                    real_weight_total=float(real_weights.sum()),
                    real_tail_weight=float(real_weights[real.PM25.to_numpy(float) > threshold].sum())))
        packs.append(dict(seed=seed, parent=parent, repeat=repeat, extra=extra, old=old, old_path=old_path,
                          baseline_components=(prediction, base, tail, gate, fraction), options=options))
    return real, val, real_weights, packs, qualifications, mass_rows


def main():
    if OUT.exists():
        raise FileExistsError('Refusing to overwrite or silently repeat this fixed experiment: ' + str(OUT))
    OUT.mkdir(parents=True)
    for path in [Path(__file__), ROOT/'high_concentration_models.py', ROOT/'run_high_concentration_optimization.py',
                 ROOT/'run_experiment.py', ROOT/'full_environment_gan.py', ROOT/'tail_local_augmentation_20261015.py']:
        tracked(path)
    with threadpool_limits(4):
        real, val, real_weights, packs, qualifications, mass_rows = prepare()
        protocol = dict(client_date='2026-10-15', stage='fixed exploratory main-fold ablations',
            seeds=list(SEEDS), feature_names=FEATURES, n_real=2550, n_parent=128, n_local=61,
            train_end='2022-02-28', validation_start='2022-03-01', validation_end='2023-08-31',
            hgb_parameters=prev.HGB, real_weights='flat8 >75; normalize only original real rows, sum=2550',
            fixed_base_gate=True, old_parent_weight=.25,
            primary='same61 anchor repeat vs local mixed8day; added row weights .25 and1; 12 planned fits',
            secondary='original128 GAN: y>150 weight1/rest.25 vs all uniform at same mass; 6 planned fits',
            secondary_uniform_formula='(.25*128+.75*n_GAN_gt150)/128',
            weighted_physics_admission='synthetic population weighted cov(PM,DI)<=0 and cov(PM,RI_proxy)>=0',
            other_admission='standalone AND appended original physics AND savedAP 3Ni capacity',
            admission_frozen_before_any_fit=True, failed_candidates='record skip; never refill or relax',
            maximum_new_HGB_fits=18, baseline_fits=0, new_GAN_fits=0, new_gate_fits=0,
            baseline_precision='original GAN21 fields float32, history real float64; local61 mixed history float64',
            historical_folds_excluded='new tail-only original physics failed; no predictor fits in these folds',
            no_outer_selection=True, no_incumbent_replacement=True, no_test_scoring=True,
            no_new_blind_test=True, existing_validation_is_exploratory=True,
            task='same-day concentration estimation with observed history through t-1')
        snapshot = OUT/'code_snapshot'
        snapshot.mkdir()
        for path in [Path(__file__), ROOT/'high_concentration_models.py', ROOT/'run_high_concentration_optimization.py',
                     ROOT/'run_experiment.py', ROOT/'full_environment_gan.py', ROOT/'tail_local_augmentation_20261015.py']:
            shutil.copy2(path, snapshot/path.name)
        dump(OUT/'protocol_before_fitting.json', protocol)
        dump(OUT/'qualification_before_fitting.json', qualifications)
        dump(OUT/'source_integrity_before.json', SOURCE_HASHES)
        pd.DataFrame(mass_rows).to_csv(OUT/'training_weight_diagnostics.csv', index=False)
        event('protocol_frozen', planned_maximum_fits=18,
              eligible=sum(q['eligible'] for q in qualifications), n_candidates=len(qualifications))
        rows, bins, records = [], [], []
        fit_count = 0
        yv = val.PM25.to_numpy(float)
        xv = val[FEATURES].to_numpy(float)
        for pack in packs:
            seed = pack['seed']
            candidates = [dict(method='parent_GAN_incumbent', added_weight=0., eligible=True, n_new=0)] + pack['options']
            input_folder = OUT/f'seed_{seed}'/'training_inputs'
            input_folder.mkdir(parents=True)
            pack['parent'].to_csv(input_folder/'parent_GAN.csv', index=False)
            pack['extra'].to_csv(input_folder/'local_mixed.csv', index=False)
            pack['repeat'].to_csv(input_folder/'matched_anchor_repeat.csv', index=False)
            for candidate in candidates:
                method, weight = candidate['method'], candidate['added_weight']
                identifier = method + (f'_w{weight:g}' if candidate['n_new'] else '')
                folder = OUT/f'seed_{seed}'/identifier
                folder.mkdir()
                if not candidate['eligible']:
                    dump(folder/'skipped.json', dict(seed=seed, method=method, added_weight=weight,
                         reason='predeclared training-only admission failed', actual_new_fits=0))
                    records.append(dict(seed=seed, method=method, added_weight=weight, status='skipped', actual_new_fits=0))
                    continue
                started = time.perf_counter()
                if method == 'parent_GAN_incumbent':
                    model = pack['old']
                    shutil.copy2(pack['old_path'], folder/'predictor.joblib')
                    new_fit = 0
                else:
                    generated = candidate['frame']
                    x = np.vstack([real[FEATURES].to_numpy(float), generated[FEATURES].to_numpy(float)])
                    y = np.r_[real.PM25.to_numpy(float), generated.PM25.to_numpy(float)]
                    weights = np.r_[real_weights, candidate['weights']]
                    dump(folder/'fit_audit.json', dict(seed=seed, method=method, added_weight=weight,
                        x_sha256=array_sha(x), y_sha256=array_sha(y), sample_weight_sha256=array_sha(weights),
                        x_shape=list(x.shape), x_dtype=str(x.dtype), y_dtype=str(y.dtype),
                        n_real=len(real), n_parent=128, n_added=candidate['n_new'],
                        real_weight_sum=float(real_weights.sum()), parent_weight_sum=float(candidate['weights'][:128].sum()),
                        added_weight_sum=float(candidate['weights'][128:].sum()), total_weight_sum=float(weights.sum()),
                        source_train_end='2022-02-28', hgb_parameters=dict(prev.HGB, random_state=seed),
                        base_semantic_hash=joblib.hash(pack['old'].base), gate_semantic_hash=joblib.hash(pack['old'].gate)))
                    tail = HistGradientBoostingRegressor(**prev.HGB, random_state=seed).fit(x, y, sample_weight=weights)
                    fit_count += 1
                    new_fit = 1
                    event('fit_completed', seed=seed, method=method, added_weight=weight, cumulative_fits=fit_count)
                    model = ConcentrationRegressor(pack['old'].base, tail, pack['old'].gate,
                                                   dict(pack['old'].spec), FEATURES)
                    joblib.dump(dict(model=model, feature_names=FEATURES, spec=model.spec, task='same_day',
                        exploratory=True, formally_adopted=False, candidate=identifier), folder/'predictor.joblib', compress=3)
                    np.savez_compressed(folder/'training_weights.npz', real=real_weights,
                                        synthetic=candidate['weights'])
                p, base, tail_prediction, gate, fraction = model.predict_components(xv)
                reference = pack['baseline_components']
                for actual, expected in [(base, reference[1]), (gate, reference[3]), (fraction, reference[4])]:
                    np.testing.assert_array_equal(actual, expected)
                reloaded = joblib.load(folder/'predictor.joblib')['model'].predict(xv)
                np.testing.assert_array_equal(p, reloaded)
                predictions = pd.DataFrame(dict(date=val.date.to_numpy(), observed_pm25=yv, predicted_pm25=p,
                    base_prediction=base, tail_prediction=tail_prediction, gate_probability=gate, mixing_fraction=fraction))
                predictions.to_csv(folder/'predictions.csv', index=False)
                peak = int(np.argmax(yv))
                row = dict(seed=seed, method=method, added_weight=weight, candidate=identifier,
                    model_path=str(folder/'predictor.joblib'), predictions_path=str(folder/'predictions.csv'),
                    n_real=2550, n_parent=128, n_new=candidate['n_new'], actual_new_fits=new_fit,
                    seconds=time.perf_counter()-started, peak_date=str(val.date.iloc[peak].date()),
                    peak_observed=float(yv[peak]), peak_prediction=float(p[peak]), **metrics(yv, p))
                rows.append(row)
                for index, (lower, upper) in enumerate([(-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf)]):
                    mask = (yv > lower) & (yv <= upper)
                    error = p[mask]-yv[mask]
                    bins.append(dict(seed=seed, method=method, added_weight=weight, candidate=identifier,
                        bin_index=index, n=int(mask.sum()), rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                        bias=float(error.mean()) if len(error) else None))
                records.append(dict(seed=seed, method=method, added_weight=weight, status='completed', actual_new_fits=new_fit))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv', index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv', index=False)
                pd.DataFrame(records).to_csv(OUT/'fit_records.csv', index=False)
                event('candidate_saved', seed=seed, candidate=identifier, high_RMSE=row['rmse_high'],
                      clean_RMSE=row['rmse_clean'], peak_prediction=row['peak_prediction'])
        assert fit_count == sum(q['eligible'] for q in qualifications)
        assert all(sha(path) == digest for path, digest in SOURCE_HASHES.items())
        dump(OUT/'source_integrity_after.json', dict(unchanged=True, source_sha256=SOURCE_HASHES))
        dump(OUT/'experiment_complete.json', dict(completed=True, actual_new_HGB_fits=fit_count,
            maximum_planned_fits=18, prediction_rows=len(rows), bin_rows=len(bins),
            skipped_candidates=sum(not q['eligible'] for q in qualifications), new_GAN_fits=0, new_gate_fits=0,
            old_incumbents_replaced=False, no_test_scoring=True, existing_validation_is_exploratory=True))
        event('experiment_complete', actual_new_HGB_fits=fit_count, prediction_rows=len(rows))


if __name__ == '__main__':
    main()
