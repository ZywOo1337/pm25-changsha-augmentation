"""Independent arithmetic and scientific diagnosis of the seven frozen cells.

No fitting, model imports, draws, source edits, or input after 2023-08-31.
All metrics are calculated per seed before the displayed seed means.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'outputs/environment_trajectory_20261016'
OUT = ROOT / 'diagnostics/environment_trajectory_result_review_20261016'
FOLDS = ('main', 'historical_2020', 'historical_2021')
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
SEEDS = (42, 2026, 3407)
MODES = ('baseline', 'stats_rise', 'stats_phase', 'stats_both',
         'raw_rise', 'raw_phase', 'raw_both')
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest
    HASHES[str(path)] = digest
    return path


def read(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def metric_values(frame):
    y = frame.observed_pm25.to_numpy(float)
    pred = frame.predicted_pm25.to_numpy(float)
    lag = frame.observed_lag1.to_numpy(float)
    result = {'n_days': len(y)}
    for name, mask in {'all': np.ones(len(y), dtype=bool), 'high': y > 75,
                       'clean': y <= 75, 'high_rise': (y > 75) & (y > lag),
                       'high_fall': (y > 75) & (y <= lag)}.items():
        error = pred[mask] - y[mask]
        assert len(error)
        result.update({f'n_{name}': len(error),
            f'rmse_{name}': float(np.sqrt(np.mean(error ** 2))),
            f'mae_{name}': float(np.mean(np.abs(error))),
            f'bias_{name}': float(np.mean(error)),
            f'below_fraction_{name}': float(np.mean(error < 0)),
            f'above_fraction_{name}': float(np.mean(error > 0)),
            f'equal_fraction_{name}': float(np.mean(error == 0))})
    return result


def main():
    complete = json.loads(track(RUN / 'experiment_complete.json').read_text(encoding='utf-8'))
    assert complete['completed'] and complete['actual_new_fits'] == 84
    assert complete['prediction_collections'] == 189
    protocol = json.loads(track(RUN / 'protocol_before_fitting.json').read_text(encoding='utf-8'))
    assert set(protocol['cells']) == set(MODES)
    assert not OUT.exists(), 'Refusing overwrite of a completed diagnosis'
    OUT.mkdir(parents=True)
    track(__file__)
    write_json(OUT / 'protocol_before_diagnosis.json', dict(
        fits=0, new_random_draws=0, all_189_predictions_recomputed=True,
        high='observed PM25 >75', equal='exact floating equality, no selected tolerance',
        aggregation='Compute every metric per seed, then arithmetic mean across three fixed seeds; never mean-prediction RMSE.',
        dimensions='all 3 folds x 3 arms x 3 seeds x 7 cells',
        main_peak='Fixed 2023-01-10, observed 231.2, previously viewed diagnostic date',
        phase_probability='Tail-weighted classification score, not naturally calibrated probability',
        p_one='Algebraic upper bound of varying p alone within [0,1], frozen amplitudes and blend, not an attainable validated forecast',
        interpretation='Two-sided balance alone does not establish accuracy; inspect RMSE, bias, peak magnitude, and other folds.',
        no_fit_or_model_selection=True, no_test_numeric_parse_after_20230831=True))
    stored = read(RUN / 'validation_metrics.csv')
    assert len(stored) == 189
    rows, peaks, contrasts = [], [], []
    max_formula_difference, max_metric_difference = 0., 0.
    for fold in FOLDS:
        for arm in ARMS:
            for seed in SEEDS:
                frames = {}
                for mode in MODES:
                    frame = read(RUN / f'fold_{fold}/seed_{seed}/{arm}/{mode}/predictions.csv')
                    assert frame.date.is_unique and frame.date.max() <= '2023-08-31'
                    assert np.all(np.diff(pd.to_datetime(frame.date).to_numpy()) == np.timedelta64(1, 'D'))
                    frames[mode] = frame
                    y, lag = frame.observed_pm25.to_numpy(float), frame.observed_lag1.to_numpy(float)
                    p, up, down = (frame[k].to_numpy(float) for k in ('rise_probability', 'rise_magnitude', 'nonrise_magnitude'))
                    blend, base = frame.mixing_fraction.to_numpy(float), frame.base_prediction.to_numpy(float)
                    expected = base + blend * (np.maximum(0., lag + p * up - (1. - p) * down) - base)
                    difference = float(np.max(np.abs(expected - frame.predicted_pm25.to_numpy(float))))
                    max_formula_difference = max(max_formula_difference, difference)
                    assert difference < 1e-12
                    assert (p >= 0).all() and (p <= 1).all()
                    metrics = metric_values(frame)
                    saved = stored[stored.fold.eq(fold) & stored.arm.eq(arm) & stored.seed.eq(seed) & stored['mode'].eq(mode)]
                    assert len(saved) == 1
                    for key in ('rmse_all', 'rmse_high', 'rmse_clean', 'bias_high', 'below_fraction_high',
                                'rmse_high_rise', 'rmse_high_fall'):
                        d = abs(metrics[key] - float(saved.iloc[0][key]))
                        max_metric_difference = max(max_metric_difference, d)
                        assert d < 1e-12, key
                    rows.append(dict(fold=fold, arm=arm, seed=seed, mode=mode, **metrics))
                    imax = int(np.argmax(y))
                    peak = frame.iloc[imax]
                    maxpred = int(np.argmax(frame.predicted_pm25))
                    if fold == 'main':
                        assert peak.date == '2023-01-10' and peak.observed_pm25 == 231.2
                    p1 = float(peak.base_prediction + peak.mixing_fraction *
                               (max(0., peak.observed_lag1 + peak.rise_magnitude) - peak.base_prediction))
                    p1_required_up = float((peak.observed_pm25 - peak.base_prediction) /
                                          peak.mixing_fraction + peak.base_prediction - peak.observed_lag1)
                    required_up = float((p1_required_up + (1. - peak.rise_probability) * peak.nonrise_magnitude) /
                                        peak.rise_probability)
                    peaks.append(dict(fold=fold, arm=arm, seed=seed, mode=mode, peak_date=peak.date,
                        observed=float(peak.observed_pm25), observed_lag1=float(peak.observed_lag1),
                        observed_delta=float(peak.observed_pm25 - peak.observed_lag1),
                        predicted=float(peak.predicted_pm25), bias=float(peak.predicted_pm25 - peak.observed_pm25),
                        phase_score=float(peak.rise_probability), rise_q75_magnitude=float(peak.rise_magnitude),
                        raw_rise_q75_magnitude=float(peak.raw_rise_magnitude),
                        nonrise_magnitude=float(peak.nonrise_magnitude), mix=float(peak.mixing_fraction),
                        base_prediction=float(peak.base_prediction), tail_prediction=float(peak.tail_prediction),
                        algebraic_p1_prediction=p1, required_up_at_p1=p1_required_up,
                        required_up_at_actual_p=required_up,
                        maximum_prediction=float(frame.predicted_pm25.iloc[maxpred]),
                        maximum_prediction_date=str(frame.date.iloc[maxpred]),
                        maximum_date_offset_days=(pd.Timestamp(frame.date.iloc[maxpred]) - pd.Timestamp(peak.date)).days))
                baseline = frames['baseline']
                for mode, frame in frames.items():
                    for name in ('date', 'observed_pm25', 'observed_lag1', 'nonrise_magnitude',
                                 'base_prediction', 'mixing_fraction'):
                        np.testing.assert_array_equal(frame[name], baseline[name])
                    np.testing.assert_array_equal(frame.source_process_rise_probability, baseline.rise_probability)
                    if mode.endswith('_rise'):
                        np.testing.assert_array_equal(frame.rise_probability, baseline.rise_probability)
                    if mode.endswith('_phase'):
                        np.testing.assert_array_equal(frame.rise_magnitude, baseline.rise_magnitude)
                for encoding in ('stats', 'raw'):
                    b, r, p, both = [metric_values(frames[m]) for m in
                                    ('baseline', encoding + '_rise', encoding + '_phase', encoding + '_both')]
                    values = dict(fold=fold, arm=arm, seed=seed, encoding=encoding)
                    for key in ('rmse_high', 'rmse_clean', 'bias_high', 'below_fraction_high',
                                'rmse_high_rise', 'rmse_high_fall'):
                        values.update({key + '_rise_effect_phase_old': r[key] - b[key],
                                       key + '_phase_effect_rise_old': p[key] - b[key],
                                       key + '_rise_effect_phase_new': both[key] - p[key],
                                       key + '_phase_effect_rise_new': both[key] - r[key],
                                       key + '_interaction': both[key] - r[key] - p[key] + b[key]})
                    peak_idx = int(np.argmax(baseline.observed_pm25))
                    pred = {m: float(f.predicted_pm25.iloc[peak_idx]) for m, f in frames.items()}
                    values.update(peak_rise_effect_phase_old=pred[encoding + '_rise'] - pred['baseline'],
                                  peak_phase_effect_rise_old=pred[encoding + '_phase'] - pred['baseline'],
                                  peak_rise_effect_phase_new=pred[encoding + '_both'] - pred[encoding + '_phase'],
                                  peak_phase_effect_rise_new=pred[encoding + '_both'] - pred[encoding + '_rise'],
                                  peak_interaction=pred[encoding + '_both'] - pred[encoding + '_rise'] - pred[encoding + '_phase'] + pred['baseline'])
                    contrasts.append(values)
    assert len(rows) == len(peaks) == 189 and len(contrasts) == 54
    raw = pd.DataFrame(rows)
    peak = pd.DataFrame(peaks)
    factorial = pd.DataFrame(contrasts)
    raw.to_csv(OUT / 'all189_independent_metrics.csv', index=False)
    peak.to_csv(OUT / 'all189_peak_components.csv', index=False)
    factorial.to_csv(OUT / 'all54_per_seed_factorial_contrasts.csv', index=False)
    mean = raw.groupby(['fold', 'arm', 'mode'], sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    pm = peak.drop(columns=['peak_date', 'maximum_prediction_date']).groupby(['fold', 'arm', 'mode'], sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    fm = factorial.groupby(['fold', 'arm', 'encoding'], sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    mean.to_csv(OUT / 'all63_seed_metric_means.csv', index=False)
    pm.to_csv(OUT / 'all63_seed_peak_means.csv', index=False)
    fm.to_csv(OUT / 'all18_factorial_mean_contrasts.csv', index=False)
    gan = mean[mean.arm.eq('parent_epoch100')]
    gan.to_csv(OUT / 'all21_gan_metric_means.csv', index=False)
    main_peak = pm[pm.arm.eq('parent_epoch100') & pm.fold.eq('main')]
    main_peak.to_csv(OUT / 'all7_gan_main_peak_components.csv', index=False)
    assert all(sha(path) == digest for path, digest in HASHES.items())
    write_json(OUT / 'integrity_audit.json', dict(verified=True, new_fits=0, new_random_draws=0,
        predictions_checked=189, metrics_max_abs_difference=max_metric_difference,
        prediction_formula_max_abs_difference=max_formula_difference,
        source_unchanged=True, no_numeric_parse_after_20230831=True, source_sha256=HASHES))
    print(gan[['fold', 'mode', 'rmse_high', 'rmse_clean', 'bias_high', 'below_fraction_high', 'above_fraction_high']].to_string(index=False))
    print(main_peak[['mode', 'predicted', 'phase_score', 'rise_q75_magnitude', 'mix', 'algebraic_p1_prediction', 'required_up_at_actual_p', 'maximum_date_offset_days']].to_string(index=False))


if __name__ == '__main__':
    main()
