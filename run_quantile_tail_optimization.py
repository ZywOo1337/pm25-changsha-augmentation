"""Frozen q=.75 high-risk expert experiment with chronological inner guards."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import run_temporal_alignment_factorial as alignment
from high_concentration_models import ConcentrationRegressor
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

first = alignment.first
prev = first.prev
ROOT = prev.ROOT
OUT = ROOT / 'outputs/quantile_tail_optimization_20261014'
ARMS = ['real_only', 'bootstrap', 'parent_epoch100', 'raw_transition']
QUANTILE = .75
NAMES = prev.FEATURES['environment_history_26']


def array_sha(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def event(name, **values):
    row = dict(event=name, **values)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (OUT / 'progress.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def calibrated_metrics(y, prediction):
    result = prev.metrics(y, prediction)
    for name, threshold in [('pollution', 75), ('gt115', 115), ('gt150', 150)]:
        error = prediction[y > threshold] - y[y > threshold]
        result['below_fraction_' + name] = float(np.mean(error < 0))
        result['above_fraction_' + name] = float(np.mean(error > 0))
        result['sign_imbalance_' + name] = abs(float(np.mean(error < 0)) - float(np.mean(error > 0)))
        result['median_error_' + name] = float(np.median(error))
    return result


def data_prefix(end):
    data = first.load_training_prefix(end)
    shifted = data.PM25.shift(1)
    data['PM25_lag1'] = shifted
    data['PM25_lag2'] = data.PM25.shift(2)
    data['PM25_lag3'] = data.PM25.shift(3)
    data['PM25_past_mean3'] = shifted.rolling(3, min_periods=3).mean()
    data['PM25_past_mean7'] = shifted.rolling(7, min_periods=7).mean()
    data['PM25_past_std7'] = shifted.rolling(7, min_periods=7).std(ddof=0)
    return data


def specs():
    frozen = prev.read_json(prev.OUT / 'inner_selection_frozen.json')
    return {fold: row['environment_history_26']['guarded']['spec'] for fold, row in frozen['decisions'].items()}


def save_predictions(folder, model, features, validation):
    folder.mkdir(parents=True, exist_ok=True)
    prediction, base, tail, probability, fraction = model.predict_components(validation[features].to_numpy(float))
    assert np.isfinite(prediction).all()
    frame = pd.DataFrame(dict(date=validation.date.to_numpy(), observed_pm25=validation.PM25.to_numpy(float),
        predicted_pm25=prediction, base_prediction=base, tail_prediction=tail,
        gate_probability=probability, mixing_fraction=fraction))
    frame.to_csv(folder / 'predictions.csv', index=False)
    joblib.dump(dict(model=model, feature_names=features, task='same_day',
        history_information='observed t-1 and earlier', high_risk_loss=model.tail.loss,
        high_risk_quantile=model.tail.quantile), folder / 'predictor.joblib', compress=3)
    return prediction


def inner_stage():
    from quantile_tail_models import fit_quantile_tail
    assert not (OUT / 'inner_selection_frozen.json').exists()
    data = data_prefix('2022-02-28')
    byfold = specs()
    needed = {}
    for fold, (_, _, years) in prev.FOLDS.items():
        for year in years:
            needed.setdefault(year, {})[byfold[fold]['id']] = byfold[fold]
    original_metrics = pd.read_csv(prev.OUT / 'inner_real_only_metrics.csv', float_precision='round_trip')
    records = []
    new_regressors = 0
    new_gates = 0
    for year, annual_specs in sorted(needed.items()):
        start = pd.Timestamp(f'{year}-03-01')
        end = start + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        train = data.iloc[7:][data.iloc[7:].date.lt(start)]
        validation = data[data.date.between(start, end)]
        assert train.date.max() < validation.date.min()
        bank = prev.FitBank(train, None, NAMES, 42)
        before = bank.fit_count
        reference_spec = next(iter(annual_specs.values()))
        reference = bank.composite(reference_spec)
        modified, audit = fit_quantile_tail(reference, bank.x, bank.y, bank.weights(reference_spec['scheme']), quantile=QUANTILE)
        new_regressors += 3  # base squared + tail squared + tail quantile.
        gate_seen = reference.gate is not None
        for sid, spec in annual_specs.items():
            mse = bank.composite(spec)
            gate_seen = gate_seen or mse.gate is not None
            quantile = ConcentrationRegressor(mse.base, modified.tail, mse.gate, dict(spec), list(NAMES))
            assert quantile.base is mse.base and quantile.gate is mse.gate
            for objective, model in [('squared_error', mse), ('quantile_0p75', quantile)]:
                folder = OUT / 'inner' / f'year_{year}' / sid / objective
                prediction = save_predictions(folder, model, NAMES, validation)
                metric = calibrated_metrics(validation.PM25.to_numpy(float), prediction)
                if objective == 'squared_error':
                    old = original_metrics[original_metrics.year.eq(year) &
                        original_metrics.feature_set.eq('environment_history_26') & original_metrics.candidate.eq(sid)]
                    assert len(old) == 1
                    for name in ['rmse_all', 'rmse_pollution', 'rmse_clean', 'bias_pollution']:
                        assert abs(metric[name] - float(old.iloc[0][name])) < 1e-10
                records.append(dict(year=year, spec_id=sid, objective=objective,
                    n_train=len(train), train_end=str(train.date.max().date()),
                    validation_start=str(start.date()), validation_end=str(end.date()), **metric))
            annual_folder = OUT / 'inner' / f'year_{year}' / sid
            prev.dump(annual_folder / 'pairing_audit.json', dict(
                training_X_sha256=array_sha(bank.x), training_y_sha256=array_sha(bank.y),
                tail_weights_sha256=array_sha(bank.weights(spec['scheme'])),
                tail_weight_sum=float(bank.weights(spec['scheme']).sum()),
                gate_fits_real_only_and_ends_before_holdout=True,
                mse_quantile_share_base_and_gate=True,
                actual_route_base_hash=joblib.hash(mse.base), actual_route_gate_hash=joblib.hash(mse.gate),
                quantile_base_hash=joblib.hash(quantile.base), quantile_gate_hash=joblib.hash(quantile.gate),
                q75_tail_shared_with_reference_route=reference_spec['id'], quantile_model_audit=audit))
        new_gates += int(gate_seen)
        assert bank.fit_count - before == 2 + int(gate_seen)
        pd.DataFrame(records).to_csv(OUT / 'inner_metrics.csv', index=False)
        event('inner_year_completed', year=year, n_train=len(train), new_gate=int(gate_seen))
    table = pd.DataFrame(records)
    decisions = {}
    comparisons = []
    for fold, (_, _, years) in prev.FOLDS.items():
        sid = byfold[fold]['id']
        outcomes = []
        for year in years:
            subset = table[table.year.eq(year) & table.spec_id.eq(sid)].set_index('objective')
            old, new = subset.loc['squared_error'], subset.loc['quantile_0p75']
            ratios = dict(high_rmse_ratio=float(new.rmse_pollution / old.rmse_pollution),
                high_abs_bias_ratio=float(abs(new.bias_pollution) / max(abs(old.bias_pollution), 1e-8)),
                overall_rmse_ratio=float(new.rmse_all / old.rmse_all),
                clean_rmse_ratio=float(new.rmse_clean / old.rmse_clean),
                sign_imbalance_change=float(new.sign_imbalance_pollution - old.sign_imbalance_pollution))
            bias_pass = (abs(new.bias_pollution) <= abs(old.bias_pollution)) if abs(old.bias_pollution) < 1. else \
                (ratios['high_abs_bias_ratio'] <= .90)
            accepted = ratios['high_rmse_ratio'] <= .95 and bias_pass and \
                ratios['overall_rmse_ratio'] <= 1.05 and ratios['clean_rmse_ratio'] <= 1.10 and \
                ratios['sign_imbalance_change'] <= 1e-12
            outcomes.append(accepted)
            comparisons.append(dict(fold=fold, year=year, spec_id=sid, guard_passed=accepted,
                near_zero_original_bias=abs(old.bias_pollution)<1., absolute_bias_guard_passed=bias_pass, **ratios))
        adopt = all(outcomes)
        decisions[fold] = dict(selected_objective='quantile_0p75' if adopt else 'squared_error',
            quantile=QUANTILE if adopt else None, inner_years=years,
            spec=byfold[fold], all_inner_guards_passed=adopt)
    pd.DataFrame(comparisons).to_csv(OUT / 'inner_comparisons.csv', index=False)
    prev.dump(OUT / 'inner_selection_frozen.json', dict(decisions=decisions,
        original_spec_fixed=True, only_real_data_used=True, no_outer_data_used=True,
        no_quantile_search=True, B_or_outer_never_reselect=True,
        protocol_sha256=prev.sha(OUT / 'protocol_before_fitting.json'),
        metrics_sha256=prev.sha(OUT / 'inner_metrics.csv'),
        comparisons_sha256=prev.sha(OUT / 'inner_comparisons.csv')))
    prev.dump(OUT / 'inner_complete.json', dict(completed=True, new_regressor_fits=new_regressors,
        new_real_only_gate_fits=new_gates, old_inner_control_metrics_reproduced=True))
    event('inner_selection_frozen', decisions=decisions)


def old_model_folder(fold, seed, arm):
    if arm == 'real_only':
        return prev.OUT / f'fold_{fold}' / f'seed_{seed}' / 'environment_history_26' / 'real_only' / 'guarded'
    return alignment.OUT / f'fold_{fold}' / f'seed_{seed}' / 'predictors' / arm / 'weight_0.25' / 'history26_guarded'


def outer_frame(data, fold, seed, arm):
    if arm == 'real_only':
        return None
    if arm == 'bootstrap':
        labels = pd.read_csv(first.OLD / f'fold_{fold}' / 'eligible_training_clusters.csv')
        quotas = np.asarray(prev.read_json(first.OLD / f'fold_{fold}' / 'quota_capped_inverse.json')['quotas'], dtype=int)
        rng = np.random.default_rng(seed + 811)
        chosen = np.concatenate([rng.choice(np.flatnonzero(labels.cluster.to_numpy() == c), size=q, replace=True)
            for c, q in enumerate(quotas) if q])
        ids = labels.endpoint_id.to_numpy(int)[chosen]
        return data.iloc[ids][first.joint.FULL_NAMES + prev.HISTORY].copy().reset_index(drop=True)
    folder = alignment.OUT / f'fold_{fold}' / f'seed_{seed}' / arm
    assert prev.read_json(folder / 'quality.json')['passed']
    frame = pd.read_csv(folder / 'synthetic.csv', float_precision='round_trip')
    frame[first.joint.FULL_NAMES] = frame[first.joint.FULL_NAMES].astype(np.float32)
    ids = frame.context_id.to_numpy(int)
    assert data.date.iloc[ids].le(prev.FOLDS[fold][0]).all()
    for name in prev.HISTORY:
        frame[name] = data[name].iloc[ids].to_numpy(float)
    return frame


def outer_stage():
    from quantile_tail_models import fit_quantile_tail
    frozen = prev.read_json(OUT / 'inner_selection_frozen.json')
    data = prev.load_data()  # old test excluded before concentration fields are read.
    metrics = []
    bins = []
    fits = []
    pairings = []
    for fold, (end, val_end, _) in prev.FOLDS.items():
        ids = pd.read_csv(first.OLD / f'fold_{fold}' / 'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real = data.iloc[ids]
        validation = data[data.date.gt(end) & data.date.le(val_end)]
        assert real.date.max() <= pd.Timestamp(end)
        cache = {}
        for seed in prev.SEEDS:
            for arm in ARMS:
                source = old_model_folder(fold, seed, arm)
                blob = joblib.load(source / 'predictor.joblib')
                mse = blob['model']
                assert mse.spec == frozen['decisions'][fold]['spec']
                old_predictions = pd.read_csv(source / 'predictions.csv', float_precision='round_trip')
                assert old_predictions.date.tolist() == validation.date.dt.strftime('%Y-%m-%d').tolist()
                np.testing.assert_array_equal(old_predictions.observed_pm25.to_numpy(), validation.PM25.to_numpy(float))
                frame = outer_frame(data, fold, seed, arm)
                bank = first.FlexibleBank(real, frame, NAMES, mse.tail.random_state, .25)
                weights = bank.weights(mse.spec['scheme'])
                key = (arm, joblib.hash(mse))
                actual_fit = key not in cache
                if actual_fit:
                    quantile, audit = fit_quantile_tail(mse, bank.x, bank.y, weights, quantile=QUANTILE)
                    cache[key] = (quantile, audit)
                else:
                    quantile, audit = cache[key]
                assert joblib.hash(mse.base) == joblib.hash(quantile.base)
                assert joblib.hash(mse.gate) == joblib.hash(quantile.gate)
                pairings.append(dict(fold=fold, seed=seed, arm=arm, source=str(source),
                    source_model_sha256=prev.sha(source / 'predictor.joblib'),
                    X_sha256=array_sha(bank.x), y_sha256=array_sha(bank.y), weights_sha256=array_sha(weights),
                    n_real=len(real), n_generated=bank.n_generated,
                    real_weight_total=float(weights[:len(real)].sum()),
                    synthetic_weight_total=float(weights[len(real):].sum()),
                    synthetic_per_row_weight=.25,
                    base_model_hash=joblib.hash(mse.base), gate_model_hash=joblib.hash(mse.gate),
                    mse_tail_hash=joblib.hash(mse.tail), q75_tail_hash=joblib.hash(quantile.tail),
                    fit_seed=mse.tail.random_state, helper_audit=audit))
                fits.append(dict(fold=fold, seed=seed, arm=arm, new_quantile_regressor_fits=int(actual_fit),
                    new_gate_fits=0, existing_base_and_gate_reused=True))
                models = {'squared_error': mse, 'quantile_0p75': quantile,
                    'training_selected': quantile if frozen['decisions'][fold]['selected_objective'] == 'quantile_0p75' else mse}
                for objective, model in models.items():
                    folder = OUT / f'fold_{fold}' / f'seed_{seed}' / arm / objective
                    prediction = save_predictions(folder, model, NAMES, validation)
                    if objective == 'squared_error':
                        np.testing.assert_array_equal(prediction, old_predictions.predicted_pm25.to_numpy())
                    y = validation.PM25.to_numpy(float)
                    metrics.append(dict(fold=fold, seed=seed, arm=arm, objective=objective,
                        selected_objective=frozen['decisions'][fold]['selected_objective'],
                        n_train=len(real), n_generated=bank.n_generated,
                        original_generator_gate_passed=True if arm in ['parent_epoch100','raw_transition'] else None,
                        **calibrated_metrics(y, prediction)))
                    for index, (lo, hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask = (y > lo) & (y <= hi)
                        error = prediction[mask] - y[mask]
                        bins.append(dict(fold=fold, seed=seed, arm=arm, objective=objective, bin_index=index,
                            n=int(mask.sum()), rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                            bias=float(error.mean()) if len(error) else None,
                            below_fraction=float(np.mean(error<0)) if len(error) else None))
                pd.DataFrame(metrics).to_csv(OUT / 'validation_metrics.csv', index=False)
                pd.DataFrame(bins).to_csv(OUT / 'concentration_bin_metrics.csv', index=False)
                pd.DataFrame(fits).to_csv(OUT / 'fit_counts.csv', index=False)
                prev.dump(OUT / 'outer_pairing_audits.json', pairings)
                event('outer_arm_completed', fold=fold, seed=seed, arm=arm, actual_fit=actual_fit)
    assert len(metrics) == 108 and len(bins) == 540
    inner = prev.read_json(OUT / 'inner_complete.json')
    prev.dump(OUT / 'experiment_complete.json', dict(completed=True,
        new_GAN_fits=0, GAN_models_reused=18,
        new_inner_regressor_fits=inner['new_regressor_fits'], new_inner_real_only_gate_fits=inner['new_real_only_gate_fits'],
        new_outer_quantile_regressor_fits=sum(r['new_quantile_regressor_fits'] for r in fits),
        new_outer_gate_fits=0, prediction_rows=len(metrics), bin_rows=len(bins),
        old_test_scored=False, existing_validation_is_exploratory=True,
        old_incumbents_replaced=False, only_inner_selection=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['inner','outer'], required=True)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    protocol = dict(hypothesis='high-risk squared-loss regressor still underestimates peaks despite strong gate probability',
        fixed_quantile=QUANTILE, altered_parameter_names=['loss','quantile'],
        altered_component='tail only; unchanged base, gate, spec, data, weights, features, HGB parameters',
        specs=specs(), folds=prev.FOLDS, seeds=prev.SEEDS, arms=ARMS,
        inner='real only, 2018/2019/2020/2021 Mar-Feb chronological annual windows, shared controls seed42',
        inner_gate='fit each required prefix on real rows only; same object between loss arms; never reuse outer gate',
        guards_each_annual_window=dict(high_rmse_ratio_max=.95, high_absolute_bias_ratio_max=.90,
            overall_rmse_ratio_max=1.05, clean_rmse_ratio_max=1.10, sign_imbalance_not_worse=True),
        near_zero_bias_rule='if original abs bias <1 ug/m3, require new abs bias <= original abs bias; do not claim relative10% reduction',
        both_inner_years_must_pass=True, rejection_fallback='existing squared_error',
        fixed_quantile_ablation_outer_evaluated_even_if_inner_rejects=True,
        synthetic_weight=.25, real_weight_scheme='existing flat_8 normalized mean1; no tail upweight of synthetic rows',
        previous_original_and_raw_transition_GAN_sets_frozen=True, original_physical_qualification_unchanged=True,
        old_test_targets_excluded_at_read=True, no_new_test_score=True,
        no_outer_quantile_or_seed_selection=True, not_a_new_blind_test=True,
        source_sha256=prev.sha(prev.SOURCE), original_spec_sha256=prev.sha(prev.OUT/'inner_selection_frozen.json'),
        scientific_limitation='q75 is a conditional quantile objective, not an unbiased conditional mean guarantee',
        official_api='https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html')
    path = OUT / 'protocol_before_fitting.json'
    serialized = json.loads(json.dumps(protocol))
    if path.exists():
        assert prev.read_json(path)['protocol'] == serialized
    else:
        prev.dump(path, dict(protocol=protocol))
    snapshot = OUT / 'code_snapshot'
    snapshot.mkdir(exist_ok=True)
    for name in ['run_quantile_tail_optimization.py','quantile_tail_models.py',
        'high_concentration_models.py','run_high_concentration_optimization.py','run_temporal_consistency_gan.py']:
        destination = snapshot / name
        if not destination.exists():
            shutil.copyfile(ROOT / name, destination)
        else:
            assert prev.sha(destination) == prev.sha(ROOT / name)
    prev.dump(OUT / f'runtime_code_sha256_{args.stage}.json', {p.name:prev.sha(p) for p in snapshot.iterdir()})
    with threadpool_limits(4):
        if args.stage == 'inner':
            inner_stage()
        else:
            outer_stage()


if __name__ == '__main__':
    main()
