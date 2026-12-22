"""Zero-fit, training-inner-selected risk shrinkage of frozen q75 corrections."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import run_quantile_tail_optimization as q  # sklearn before torch
from risk_shrink_quantile_models import RiskShrunkQuantilePair
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/risk_shrink_quantile_20261015'
RESIDUAL = ROOT / 'outputs/residual_calibration_20261015'
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
FIXED = ('squared_error', 'quantile_0p75', 'risk_power1', 'risk_power2')
OBJECTIVES = (*FIXED, 'training_selected')
NAMES = list(q.NAMES)
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def load(path):
    return joblib.load(track(path))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def event(name, **fields):
    value = dict(event=name, **fields)
    with (OUT / 'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + '\n')
    print(json.dumps(value, ensure_ascii=False), flush=True)


def forbid_fit(*args, **kwargs):
    raise RuntimeError('This experiment permits inference only; fitting is forbidden')


def annual_source(year, sid, objective):
    return q.OUT / 'inner' / f'year_{year}' / sid / objective


def outer_source(fold, seed, arm, objective):
    return q.OUT / f'fold_{fold}' / f'seed_{seed}' / arm / objective


def inner_risk(year):
    manifest = js(RESIDUAL / 'oof_manifest.json')
    row, = [row for row in manifest if row['year'] == year]
    assert pd.Timestamp(row['train_end']) < pd.Timestamp(f'{year}-03-01')
    assert row['holdout_start'] == f'{year}-03-01'
    path = RESIDUAL / 'oof' / f'year_{year}' / 'risk.joblib'
    return load(path), path, dict(year=year, train_end=row['train_end'], n_train=row['n_train'],
                                 route='real-only prefix', manifest_source=str(RESIDUAL / 'oof_manifest.json'))


def outer_risk(fold):
    end = q.prev.FOLDS[fold][0]
    if fold == 'historical_2020':
        risk, path, provenance = inner_risk(2020)
        assert provenance['train_end'] == end
        return risk, path, provenance
    path = outer_source(fold, 42, 'real_only', 'squared_error') / 'predictor.joblib'
    risk = load(path)['model'].gate
    assert risk is not None
    manifest = js(q.OUT / 'outer_pairing_audits.json')
    row, = [row for row in manifest if row['fold'] == fold and row['seed'] == 42 and row['arm'] == 'real_only']
    assert row['n_generated'] == 0 and row['gate_model_hash'] == joblib.hash(risk)
    return risk, path, dict(train_end=end, n_train=row['n_real'], route='real-only outer prefix',
                            real_only_source=str(path), generated_rows=0)


def pair_from_folders(mse_folder, quantile_folder, risk):
    mse = load(mse_folder / 'predictor.joblib')['model']
    quantile = load(quantile_folder / 'predictor.joblib')['model']
    assert mse.feature_names == quantile.feature_names == NAMES
    assert mse.spec == quantile.spec
    assert joblib.hash(mse.base) == joblib.hash(quantile.base)
    assert joblib.hash(mse.gate) == joblib.hash(quantile.gate)
    assert mse.tail.loss == 'squared_error' and quantile.tail.loss == 'quantile'
    assert quantile.tail.quantile == .75
    params1, params2 = mse.tail.get_params(), quantile.tail.get_params()
    assert {key for key in params1 if params1[key] != params2[key]} == {'loss', 'quantile'}
    return RiskShrunkQuantilePair(mse, quantile, risk, list(NAMES))


def predictions(pair, frame, mse_folder, quantile_folder):
    x = frame[NAMES].to_numpy(float)
    original, quantile, risk = pair.predict_components(x)
    for expected, folder in ((original, mse_folder), (quantile, quantile_folder)):
        saved = csv(folder / 'predictions.csv')
        assert saved.date.tolist() == frame.date.dt.strftime('%Y-%m-%d').tolist()
        np.testing.assert_array_equal(saved.observed_pm25.to_numpy(), frame.PM25.to_numpy())
        np.testing.assert_allclose(expected, saved.predicted_pm25.to_numpy(), atol=1e-10, rtol=0)
    policies = dict(squared_error=original, quantile_0p75=quantile,
                    risk_power1=original + risk * (quantile - original),
                    risk_power2=original + risk ** 2 * (quantile - original))
    lower, upper = np.minimum(original, quantile), np.maximum(original, quantile)
    for key in ('risk_power1', 'risk_power2'):
        p = policies[key]
        assert ((p >= lower - 1e-10) & (p <= upper + 1e-10)).all()
        np.testing.assert_allclose(pair.predict(x, int(key[-1])), p, atol=0, rtol=0)
    return policies, risk


def measure(y, p):
    result = q.calibrated_metrics(y, p)
    result['peak_observed'] = float(y[np.argmax(y)])
    result['peak_prediction'] = float(p[np.argmax(y)])
    return result


def save_prediction(folder, frame, policies, risk, selected):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(date=frame.date.dt.strftime('%Y-%m-%d').to_numpy(),
                      observed_pm25=frame.PM25.to_numpy(), predicted_pm25=policies[selected],
                      original_prediction=policies['squared_error'],
                      quantile_prediction=policies['quantile_0p75'], risk_score=risk,
                      correction=policies[selected] - policies['squared_error'])).to_csv(
        folder / 'predictions.csv', index=False)
    dump(folder / 'policy.json', dict(selected=selected, new_fits=0, prediction_clipping=False,
                                     power=int(selected[-1]) if selected.startswith('risk_power') else None))


def inner():
    data = q.data_prefix('2022-02-28')
    specifications = q.specs()
    needed = {}
    for fold, (_, _, years) in q.prev.FOLDS.items():
        for year in years:
            needed.setdefault(year, {})[specifications[fold]['id']] = specifications[fold]
    rows, audits = [], []
    for year, routes in sorted(needed.items()):
        start = pd.Timestamp(f'{year}-03-01')
        end = start + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        frame = data[data.date.between(start, end)]
        risk, risk_path, provenance = inner_risk(year)
        for sid in routes:
            mse_folder = annual_source(year, sid, 'squared_error')
            q_folder = annual_source(year, sid, 'quantile_0p75')
            pair = pair_from_folders(mse_folder, q_folder, risk)
            if pair.mse.gate is not None:
                assert joblib.hash(pair.mse.gate) == joblib.hash(risk)
            policies, scores = predictions(pair, frame, mse_folder, q_folder)
            folder = OUT / 'inner' / f'year_{year}' / sid
            folder.mkdir(parents=True)
            joblib.dump(pair, folder / 'frozen_pair.joblib', compress=3)
            audits.append(dict(year=year, spec_id=sid, risk_source=str(risk_path),
                               risk_hash=joblib.hash(risk), risk_provenance=provenance,
                               base_hash=joblib.hash(pair.mse.base), gate_hash=joblib.hash(pair.mse.gate),
                               mse_source=str(mse_folder), quantile_source=str(q_folder),
                               data_end=str(frame.date.max().date()), new_fits=0))
            for objective in FIXED:
                p = policies[objective]
                save_prediction(folder / objective, frame, policies, scores, objective)
                rows.append(dict(year=year, spec_id=sid, objective=objective, **measure(frame.PM25.to_numpy(), p)))
        event('inner_year_completed', year=year, routes=list(routes), new_fits=0)
    table = pd.DataFrame(rows)
    assert len(table) == 20
    table.to_csv(OUT / 'inner_metrics.csv', index=False)
    dump(OUT / 'inner_pairing_audits.json', audits)
    comparisons, decisions = [], {}
    for fold, (_, _, years) in q.prev.FOLDS.items():
        sid = specifications[fold]['id']
        eligible = []
        for method in ('risk_power1', 'risk_power2'):
            scores, passes = [], []
            for year in years:
                subset = table[table.year.eq(year) & table.spec_id.eq(sid)].set_index('objective')
                old, new = subset.loc['squared_error'], subset.loc[method]
                ratios = dict(high_ratio=float(new.rmse_pollution / old.rmse_pollution),
                              bias_ratio=float(abs(new.bias_pollution) / max(abs(old.bias_pollution), 1e-8)),
                              all_ratio=float(new.rmse_all / old.rmse_all),
                              clean_ratio=float(new.rmse_clean / old.rmse_clean),
                              sign_change=float(new.sign_imbalance_pollution - old.sign_imbalance_pollution))
                near_zero = abs(old.bias_pollution) < 1
                bias_pass = abs(new.bias_pollution) <= abs(old.bias_pollution) if near_zero else ratios['bias_ratio'] <= .9
                passed = ratios['high_ratio'] <= .95 and bias_pass and ratios['all_ratio'] <= 1.05 and ratios['clean_ratio'] <= 1.10 and ratios['sign_change'] <= 1e-12
                passes.append(passed)
                scores.append(.6 * ratios['high_ratio'] + .3 * ratios['bias_ratio'] + .1 * ratios['all_ratio'])
                comparisons.append(dict(fold=fold, year=year, method=method, passed=bool(passed),
                                        near_zero_bias=bool(near_zero), absolute_bias_pass=bool(bias_pass), **ratios))
            if all(passes):
                eligible.append((float(np.mean(scores)), method))
        selected = min(eligible)[1] if eligible else 'squared_error'
        decisions[fold] = dict(selected=selected, inner_years=years, spec=specifications[fold],
                               eligible=eligible, fallback=not bool(eligible))
    pd.DataFrame(comparisons).to_csv(OUT / 'inner_comparisons.csv', index=False)
    dump(OUT / 'inner_selection_frozen.json', dict(decisions=decisions, no_outer_data_used=True,
         protocol_sha256=sha(OUT / 'protocol_before_fitting.json'),
         inner_metrics_sha256=sha(OUT / 'inner_metrics.csv'),
         inner_comparisons_sha256=sha(OUT / 'inner_comparisons.csv')))
    dump(OUT / 'inner_complete.json', dict(completed=True, new_fits=0, rows=len(table)))
    event('selection_frozen', decisions=decisions)


def outer():
    frozen = js(OUT / 'inner_selection_frozen.json')
    data = q.prev.load_data()  # excludes test target fields at read
    metrics, bins, risk_bins, audits = [], [], [], []
    for fold, (end, val_end, _) in q.prev.FOLDS.items():
        frame = data[data.date.gt(end) & data.date.le(val_end)]
        y = frame.PM25.to_numpy()
        risk, risk_path, provenance = outer_risk(fold)
        assert provenance['train_end'] == end
        for seed in q.prev.SEEDS:
            for arm in ARMS:
                mse_folder = outer_source(fold, seed, arm, 'squared_error')
                q_folder = outer_source(fold, seed, arm, 'quantile_0p75')
                pair = pair_from_folders(mse_folder, q_folder, risk)
                policies, scores = predictions(pair, frame, mse_folder, q_folder)
                folder = OUT / f'fold_{fold}' / f'seed_{seed}' / arm
                folder.mkdir(parents=True)
                joblib.dump(pair, folder / 'frozen_pair.joblib', compress=3)
                audits.append(dict(fold=fold, seed=seed, arm=arm, risk_source=str(risk_path),
                    risk_hash=joblib.hash(risk), risk_provenance=provenance,
                    mse_source=str(mse_folder), quantile_source=str(q_folder),
                    base_hash=joblib.hash(pair.mse.base), gate_hash=joblib.hash(pair.mse.gate),
                    real_only_seed_slots_reuse_one_model=arm == 'real_only', new_fits=0))
                for objective in OBJECTIVES:
                    selected = frozen['decisions'][fold]['selected'] if objective == 'training_selected' else objective
                    p = policies[selected]
                    save_prediction(folder / objective, frame, policies, scores, selected)
                    metrics.append(dict(fold=fold, seed=seed, arm=arm, objective=objective,
                        selected=selected, peak_date=str(frame.iloc[np.argmax(y)].date.date()), **measure(y, p)))
                    for index, (lo, hi) in enumerate([(-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf)]):
                        mask = (y > lo) & (y <= hi)
                        error = p[mask] - y[mask]
                        bins.append(dict(fold=fold, seed=seed, arm=arm, objective=objective,
                            bin_index=index, n=int(mask.sum()), rmse=float(np.sqrt(np.mean(error ** 2))) if len(error) else None,
                            bias=float(error.mean()) if len(error) else None,
                            below_fraction=float(np.mean(error < 0)) if len(error) else None))
                    for index in range(5):
                        mask = (scores >= index * .2) & ((scores < (index + 1) * .2) if index < 4 else (scores <= 1))
                        error = p[mask] - y[mask]
                        risk_bins.append(dict(fold=fold, seed=seed, arm=arm, objective=objective,
                            risk_bin=index, n=int(mask.sum()),
                            mean_score=float(scores[mask].mean()) if mask.any() else None,
                            high_fraction=float((y[mask] > 75).mean()) if mask.any() else None,
                            rmse=float(np.sqrt(np.mean(error ** 2))) if len(error) else None,
                            mean_abs_correction=float(np.abs(p[mask]-policies['squared_error'][mask]).mean()) if mask.any() else None))
                event('outer_arm_completed', fold=fold, seed=seed, arm=arm, new_fits=0)
    assert len(metrics) == 135 and len(bins) == len(risk_bins) == 675
    pd.DataFrame(metrics).to_csv(OUT / 'validation_metrics.csv', index=False)
    pd.DataFrame(bins).to_csv(OUT / 'concentration_bin_metrics.csv', index=False)
    pd.DataFrame(risk_bins).to_csv(OUT / 'risk_bin_diagnostics.csv', index=False)
    dump(OUT / 'outer_pairing_audits.json', audits)
    dump(OUT / 'experiment_complete.json', dict(completed=True, actual_new_model_fits=0,
        new_GAN_fits=0, new_regressor_fits=0, new_risk_fits=0, policies_evaluated=2,
        inner_metric_rows=20, outer_prediction_rows=135, outer_bin_rows=675,
        no_test_scoring=True, old_incumbents_replaced=False,
        existing_validation_is_exploratory=True, only_training_inner_selection=True))
    event('outer_complete', rows=135, bins=675, new_fits=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('inner', 'outer'), required=True)
    args = parser.parse_args()
    if args.stage == 'inner':
        if OUT.exists():
            raise FileExistsError('Refusing to overwrite experiment output')
        OUT.mkdir(parents=True)
        protocol = dict(formula='p_mse + r**k * (p_q75-p_mse)', fixed_powers=[1, 2],
            reference_controls=['squared_error', 'quantile_0p75'], selectable=['risk_power1', 'risk_power2'],
            no_fits=True, quantile=.75, folds=q.prev.FOLDS, seeds=q.prev.SEEDS, arms=ARMS,
            annual_guards=dict(high_ratio_max=.95, absolute_bias_ratio_max=.90, all_ratio_max=1.05,
                               clean_ratio_max=1.10, sign_imbalance_change_max=1e-12),
            near_zero_bias='original absbias<1 requires nonworse absolute bias',
            both_inner_years_required=True, rank='.6high+.3absbias+.1all ratio; lexical tie',
            fallback='squared_error', no_outer_selection=True, no_test_scoring=True,
            r='frozen natural-frequency real-only classifier for the same training prefix; common across arms/seeds',
            old_base_gate_data_weights_GAN_physics_unchanged=True, no_additional_physical_claims=True,
            prediction_clipping=False, input_information='same-day environment with observed history t-1 and earlier',
            scientific_limits=['exploratory reused validation', 'risk scores are not newly calibrated probabilities',
                'convex prediction cannot exceed max(MSE,q75) or solve peaks beyond that bound',
                'no new information, generator, or independent tail samples',
                'real_only displayed seed slots reuse one actual seed42 model'])
        dump(OUT / 'protocol_before_fitting.json', protocol)
        snapshot = OUT / 'code_snapshot'
        snapshot.mkdir()
        for name in ('run_risk_shrink_quantile_20261015.py', 'risk_shrink_quantile_models.py',
                     'run_quantile_tail_optimization.py', 'run_high_concentration_optimization.py',
                     'high_concentration_models.py'):
            track(ROOT / name)
            shutil.copyfile(ROOT / name, snapshot / name)
        track(q.prev.SOURCE)
        track(q.prev.OUT / 'inner_selection_frozen.json')
        dump(OUT / 'source_integrity_before.json', SOURCES)
    else:
        assert js(OUT / 'inner_complete.json')['completed']
        SOURCES.update(js(OUT / 'source_integrity_inner.json')['source_sha256'])
        assert not (OUT / 'experiment_complete.json').exists()
    HistGradientBoostingRegressor.fit = forbid_fit
    HistGradientBoostingClassifier.fit = forbid_fit
    with threadpool_limits(4):
        inner() if args.stage == 'inner' else outer()
    assert all(sha(path) == digest for path, digest in SOURCES.items())
    filename = 'source_integrity_inner.json' if args.stage == 'inner' else 'source_integrity_after.json'
    dump(OUT / filename, dict(unchanged=True, source_sha256=SOURCES))


if __name__ == '__main__':
    main()
