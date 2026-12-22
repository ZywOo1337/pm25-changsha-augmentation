"""Independent zero-fit report for the frozen peak-rise factorial experiment.

Reads saved experiment artifacts only. No raw workbook, supplied_data.csv,
old test period, model loading, fitting or outer-validation selection occurs.
The four-method peak plot is fixed in advance, rather than chosen by results.
"""
from pathlib import Path
import hashlib
import json
import itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import report_high_concentration_optimization as drawing

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/peak_rise_process_20261016'
REPORT = OUT / 'report'
FOLDS = ('main', 'historical_2020', 'historical_2021')
SEEDS = (42, 2026, 3407)
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
CELLS = tuple(f'rise_q{q}_{d}_{r}' for q in (75, 90) for d in (26, 38) for r in ('soft', 'hard'))
FIXED = ('original_hgb', *CELLS)
METHODS = (*FIXED, 'training_selected')
PLOT_SUBSET = ('rise_q75_26_soft', 'rise_q75_38_soft', 'rise_q90_38_soft', 'rise_q90_38_hard')
KEYS = ['fold', 'seed', 'arm', 'objective']
GROUPS = ['fold', 'arm', 'objective']
FLABEL = dict(main='主期', historical_2020='2020期', historical_2021='2021期')
ALABEL = dict(real_only='真实数据', bootstrap='配额重采样', parent_epoch100='物化约束GAN')
LABEL = dict(original_hgb='原HGB', training_selected='内层选定')
LABEL.update({m: f'q{m.split("_")[1][1:]}·{m.split("_")[2]}列·' + ('软路由' if m.endswith('soft') else '硬路由') for m in CELLS})
METRICS = ('rmse_all', 'rmse_high', 'rmse_clean', 'bias_high', 'rmse_gt115', 'rmse_gt150',
           'rmse_high_rise', 'rmse_high_fall', 'rmse_high_fast', 'bias_high_rise',
           'bias_high_fall', 'bias_high_fast', 'false_alarm_count', 'missed_high_count',
           'peak_prediction', 'maximum_prediction', 'global_peak_date_offset_days', 'r2')
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    assert 'supplied_data.csv' not in str(path) and path.suffix.lower() != '.xlsx'
    value = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == value
    HASHES[str(path)] = value
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def save(name, frame):
    frame.to_csv(REPORT / name, index=False, encoding='utf-8-sig')


def error(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-10, equal_nan=True)
    diff = np.abs(np.asarray(a, float) - np.asarray(b, float))
    return float(np.nanmax(diff)) if diff.size and np.isfinite(diff).any() else 0.


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


def recompute(f, fast):
    y = f.observed_pm25.to_numpy(float)
    p = f.predicted_pm25.to_numpy(float)
    lag = f.observed_lag1.to_numpy(float)
    e, delta = p - y, y - lag
    result = dict(n=len(y), n_pollution=int((y > 75).sum()),
                  mae=float(np.abs(e).mean()), r2=float(1 - np.sum(e**2) / np.sum((y-y.mean())**2)),
                  n_negative_prediction=int((p < 0).sum()),
                  false_alarm_count=int(((y <= 75) & (p > 75)).sum()),
                  missed_high_count=int(((y > 75) & (p <= 75)).sum()),
                  fast_threshold_training_q90=fast)
    masks = [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75),
             ('gt115', y > 115), ('gt150', y > 150), ('gt200', y > 200),
             ('high_rise', (y > 75) & (delta > 0)),
             ('high_fall', (y > 75) & (delta < 0)),
             ('high_nonrise', (y > 75) & (delta <= 0)),
             ('high_fast', (y > 75) & (delta >= fast))]
    for tag, mask in masks:
        ee = e[mask]
        result.update({f'n_{tag}': int(mask.sum()), f'rmse_{tag}': rmse(ee),
                       f'mae_{tag}': float(np.abs(ee).mean()) if len(ee) else np.nan,
                       f'bias_{tag}': float(ee.mean()) if len(ee) else np.nan,
                       f'below_fraction_{tag}': float((ee < 0).mean()) if len(ee) else np.nan})
    tp, fp, fn = int(((y > 75) & (p > 75)).sum()), result['false_alarm_count'], result['missed_high_count']
    result.update(pollution_precision=tp/(tp+fp) if tp+fp else 0.,
                  pollution_recall=tp/(tp+fn) if tp+fn else 0.,
                  pollution_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                  rmse_pollution=result['rmse_high'], bias_pollution=result['bias_high'],
                  mae_pollution=result['mae_high'], largest_5_error_SSE_fraction=float(np.sort(e**2)[-5:].sum()/np.sum(e**2)))
    dates = pd.to_datetime(f.date)
    assert dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    assert dates.max() <= pd.Timestamp('2023-08-31'), 'No old test observations may be read'
    oi, pi = int(np.argmax(y)), int(np.argmax(p))
    result.update(peak_date=str(dates.iloc[oi].date()), peak_observed=float(y[oi]),
                  peak_prediction=float(p[oi]), maximum_prediction_date=str(dates.iloc[pi].date()),
                  maximum_prediction=float(p[pi]), observed_at_maximum_prediction=float(y[pi]),
                  global_peak_date_offset_days=int(pi-oi),
                  error_at_observed_maximum=float(e[oi]), error_at_predicted_maximum=float(e[pi]))
    return result


def summarize(frame, metrics=METRICS, groups=GROUPS):
    rows = []
    for values, group in frame.groupby(groups, sort=False, dropna=False):
        row = dict(zip(groups, values))
        row.update(display_seed_slots=len(group), independent_models=1 if row.get('arm') == 'real_only' else len(group))
        for metric in metrics:
            row[metric+'_mean'] = float(group[metric].mean())
            row[metric+'_sd'] = float(group[metric].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def verify_routing(f, mode):
    if mode == 'original_hgb':
        return error(f.predicted_pm25, f.original_prediction)
    p = f.rise_probability.to_numpy(float)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    lag = f.observed_lag1.to_numpy(float)
    up = np.maximum(0, f.raw_rise_magnitude.to_numpy(float))
    down = np.clip(f.raw_nonrise_magnitude.to_numpy(float), 0, lag)
    route = (p >= .5).astype(float) if mode.endswith('hard') else p
    tail = np.maximum(0, lag + route*up - (1-route)*down)
    predicted = f.base_prediction.to_numpy(float) + f.mixing_fraction.to_numpy(float)*(tail-f.base_prediction.to_numpy(float))
    discrepancy = max(error(f.rise_magnitude, up), error(f.nonrise_magnitude, down),
                      error(f.tail_prediction, tail), error(f.predicted_pm25, predicted))
    if 'phase_weight_used' in f:
        discrepancy = max(discrepancy, error(f.phase_weight_used, route))
    assert np.isfinite(predicted).all() and (predicted >= 0).all()
    return discrepancy


def event_records(f, key):
    """Fixed high-day clustering; timing window extends three days on each side."""
    y, p = f.observed_pm25.to_numpy(float), f.predicted_pm25.to_numpy(float)
    dates = pd.to_datetime(f.date)
    high = np.flatnonzero(y > 75)
    if not len(high):
        return []
    clusters = np.split(high, np.flatnonzero(np.diff(high) > 7)+1)
    rows = []
    for index, indices in enumerate(clusters):
        span = np.arange(indices[0], indices[-1]+1)
        window = np.arange(max(0, span[0]-3), min(len(y), span[-1]+4))
        oi = int(span[np.argmax(y[span])])
        pi = int(window[np.argmax(p[window])])
        rows.append(dict(zip(KEYS, key), event_index=index, event_start=str(dates.iloc[span[0]].date()),
                         event_end=str(dates.iloc[span[-1]].date()), high_days=len(indices), span_days=len(span),
                         search_start=str(dates.iloc[window[0]].date()), search_end=str(dates.iloc[window[-1]].date()),
                         event_high_rmse=rmse((p-y)[indices]), observed_peak_date=str(dates.iloc[oi].date()),
                         observed_peak=float(y[oi]), predicted_at_observed_peak=float(p[oi]),
                         error_at_observed_peak=float(p[oi]-y[oi]),
                         predicted_max_date_in_padded_window=str(dates.iloc[pi].date()),
                         predicted_max_in_padded_window=float(p[pi]), observed_at_predicted_max=float(y[pi]),
                         peak_date_offset_days=int(pi-oi), search_max_at_window_edge=bool(pi in (window[0], window[-1]))))
    return rows


def actual_peak_endpoints(f, key, mode):
    if mode == 'original_hgb' or key[-1] == 'training_selected':
        return None
    y = f.observed_pm25.to_numpy(float)
    index = int(np.argmax(y))
    lag = float(f.observed_lag1.iloc[index])
    up = float(f.rise_magnitude.iloc[index])
    down = float(f.nonrise_magnitude.iloc[index])
    base, mix = float(f.base_prediction.iloc[index]), float(f.mixing_fraction.iloc[index])
    p0 = base + mix*(max(0., lag-down)-base)
    p1 = base + mix*(max(0., lag+up)-base)
    prediction = float(f.predicted_pm25.iloc[index])
    assert p0-1e-10 <= prediction <= p1+1e-10
    return dict(zip(KEYS, key), date=f.date.iloc[index], observed=float(y[index]), observed_lag1=lag,
                phase_score=float(f.rise_probability.iloc[index]), phase_route=float(f.phase_weight_used.iloc[index]),
                predicted_rise_magnitude=up, predicted_nonrise_magnitude=down, actual_prediction=prediction,
                fixed_expert_endpoint_r0=p0, fixed_expert_endpoint_r1=p1,
                shortfall_observation_minus_upper_endpoint=float(y[index]-p1))


def contrasts(table):
    pairs = []
    pairs += [(f'rise_q{q}_{d}_hard', f'rise_q{q}_{d}_soft', 'hard_minus_soft') for q in (75, 90) for d in (26, 38)]
    pairs += [(f'rise_q{q}_38_{r}', f'rise_q{q}_26_{r}', 'input38_minus_input26') for q in (75, 90) for r in ('soft', 'hard')]
    pairs += [(f'rise_q90_{d}_{r}', f'rise_q75_{d}_{r}', 'q90_minus_q75') for d in (26, 38) for r in ('soft', 'hard')]
    rows, interactions, arms = [], [], []
    for (fold, seed, arm), g in table.groupby(['fold', 'seed', 'arm'], sort=False):
        t = g.set_index('objective')
        for new, ref, kind in pairs:
            row = dict(fold=fold, seed=seed, arm=arm, new=new, reference=ref, contrast=kind)
            row.update({'difference_'+m: float(t.loc[new, m]-t.loc[ref, m]) for m in METRICS})
            rows.append(row)
        for route in ('soft', 'hard'):
            row = dict(fold=fold, seed=seed, arm=arm, contrast='q_by_input', fixed_level=route)
            for m in METRICS:
                row['interaction_'+m] = float((t.loc[f'rise_q90_38_{route}', m]-t.loc[f'rise_q75_38_{route}', m])-(t.loc[f'rise_q90_26_{route}', m]-t.loc[f'rise_q75_26_{route}', m]))
            interactions.append(row)
        for q in (75, 90):
            row = dict(fold=fold, seed=seed, arm=arm, contrast='routing_by_input', fixed_level=str(q))
            for m in METRICS:
                row['interaction_'+m] = float((t.loc[f'rise_q{q}_38_hard', m]-t.loc[f'rise_q{q}_38_soft', m])-(t.loc[f'rise_q{q}_26_hard', m]-t.loc[f'rise_q{q}_26_soft', m]))
            interactions.append(row)
    for (fold, seed, obj), group in table.groupby(['fold', 'seed', 'objective'], sort=False):
        t = group.set_index('arm')
        for ref in ('real_only', 'bootstrap'):
            row = dict(fold=fold, seed=seed, objective=obj, new='parent_epoch100', reference=ref)
            row.update({'difference_'+m: float(t.loc['parent_epoch100', m]-t.loc[ref, m]) for m in METRICS})
            arms.append(row)
    save('factorial_paired_contrasts_per_seed.csv', pd.DataFrame(rows))
    save('factorial_interactions_per_seed.csv', pd.DataFrame(interactions))
    save('GAN_minus_matched_real_and_bootstrap_per_seed.csv', pd.DataFrame(arms))
    for name, records, groups, prefix in [('factorial_paired_contrasts_mean_sd.csv', rows, ['fold', 'arm', 'new', 'reference', 'contrast'], 'difference_'),
                                           ('factorial_interactions_mean_sd.csv', interactions, ['fold', 'arm', 'contrast', 'fixed_level'], 'interaction_'),
                                           ('GAN_minus_matched_real_and_bootstrap_mean_sd.csv', arms, ['fold', 'objective', 'new', 'reference'], 'difference_')]:
        save(name, summarize(pd.DataFrame(records), [prefix+m for m in METRICS], groups))


def audit_inner(inner, frozen):
    """Recompute all 45 saved inner predictions and the pre-existing guard rule."""
    maximum = formula = 0.
    for year, group in inner.groupby('year', sort=False):
        train = csv(OUT / 'inner' / f'year_{year}' / 'real_training_inputs.csv')
        delta = train.PM25.to_numpy(float)-train.PM25_lag1.to_numpy(float)
        fast = float(np.quantile(delta[delta > 0], .9, method='linear'))
        for row in group.itertuples():
            f = csv(row.predictions_path)
            for name, value in recompute(f, fast).items():
                if name in inner.columns:
                    maximum = max(maximum, error(value, getattr(row, name)))
            formula = max(formula, verify_routing(f, row.candidate))
    guards = []
    for fold in FOLDS:
        decision = frozen['decisions'][fold]
        candidates = []
        assert {x['candidate'] for x in decision['comparisons']} == set(CELLS)
        for supplied in decision['comparisons']:
            outcomes = []
            for year in decision['inner_years']:
                pair = inner[inner.year.eq(year) & inner.spec_id.eq(decision['spec']['id'])].set_index('candidate')
                old, new = pair.loc['original_hgb'], pair.loc[supplied['candidate']]
                ob, nb = abs(old.bias_high), abs(new.bias_high)
                outcomes.append(dict(year=year, high_ratio=float(new.rmse_high/old.rmse_high),
                    overall_ratio=float(new.rmse_all/old.rmse_all), clean_ratio=float(new.rmse_clean/old.rmse_clean),
                    abs_bias_ratio=float(nb/ob) if ob >= 1 else None,
                    near_zero_bias_nonworse=bool(nb <= ob) if ob < 1 else True))
            mh = float(np.mean([x['high_ratio'] for x in outcomes]))
            ma = float(np.mean([x['overall_ratio'] for x in outcomes]))
            bias = [x['abs_bias_ratio'] for x in outcomes if x['abs_bias_ratio'] is not None]
            mb = float(np.mean(bias)) if bias else 1.
            eligible = bool(max(x['high_ratio'] for x in outcomes) <= 1.05 and mh <= .98
                and max(x['overall_ratio'] for x in outcomes) <= 1.05
                and max(x['clean_ratio'] for x in outcomes) <= 1.10
                and (mb <= .95 if bias else True) and all(x['near_zero_bias_nonworse'] for x in outcomes))
            score = .6*mh + .3*mb + .1*ma
            assert supplied['eligible'] == eligible
            for name, value in [('mean_high_ratio', mh), ('mean_abs_bias_ratio', mb), ('mean_overall_ratio', ma), ('score', score)]:
                maximum = max(maximum, error(value, supplied[name]))
            assert supplied['outcomes'] == outcomes
            guards.append(dict(fold=fold, candidate=supplied['candidate'], eligible=eligible,
                               mean_high_ratio=mh, mean_abs_bias_ratio=mb, mean_overall_ratio=ma, score=score))
            if eligible:
                candidates.append((score, supplied['candidate']))
        chosen = min(candidates)[1] if candidates else 'original_hgb'
        assert chosen == decision['selected_candidate']
    return pd.DataFrame(guards), maximum, formula


def quantile_crossing(frames, thresholds):
    """Independent q75/q90 regressors need not preserve pointwise ordering."""
    rows, dates = [], []
    for fold, seed, arm, dimension in itertools.product(FOLDS, SEEDS, ARMS, (26, 38)):
        lo = frames[fold, seed, arm, f'rise_q75_{dimension}_soft']
        hi = frames[fold, seed, arm, f'rise_q90_{dimension}_soft']
        difference = hi.raw_rise_magnitude.to_numpy(float)-lo.raw_rise_magnitude.to_numpy(float)
        crossing = difference < 0
        y = lo.observed_pm25.to_numpy(float)
        delta = y-lo.observed_lag1.to_numpy(float)
        for tag, mask in [('all', np.ones(len(lo), bool)), ('high', y > 75),
                          ('high_rise', (y > 75) & (delta > 0)),
                          ('high_fast', (y > 75) & (delta >= thresholds[fold]))]:
            d = difference[mask]
            rows.append(dict(fold=fold, seed=seed, arm=arm, input_dimension=dimension, subgroup=tag,
                n=int(mask.sum()), n_raw_quantile_crossings=int(crossing[mask].sum()),
                raw_quantile_crossing_fraction=float(crossing[mask].mean()) if mask.any() else np.nan,
                minimum_q90_minus_q75_raw_rise=float(d.min()) if len(d) else np.nan,
                mean_q90_minus_q75_raw_rise=float(d.mean()) if len(d) else np.nan))
        for i in np.flatnonzero(crossing):
            dates.append(dict(fold=fold, seed=seed, arm=arm, input_dimension=dimension,
                date=lo.date.iloc[i], observed_pm25=float(y[i]), observed_delta=float(delta[i]),
                raw_rise_q75=float(lo.raw_rise_magnitude.iloc[i]), raw_rise_q90=float(hi.raw_rise_magnitude.iloc[i]),
                q90_minus_q75_raw_rise=float(difference[i])))
    diagnostics = pd.DataFrame(rows)
    assert len(diagnostics) == 216 and diagnostics.subgroup.eq('all').sum() == 54
    save('raw_rise_quantile_crossing_diagnostics.csv', diagnostics)
    save('raw_rise_quantile_crossing_all_days_54_pairs.csv', diagnostics[diagnostics.subgroup.eq('all')])
    save('raw_rise_quantile_crossing_dates.csv', pd.DataFrame(dates))


def audit_saved_subgroups(frames):
    bins, phases = csv(OUT / 'concentration_bin_metrics.csv'), csv(OUT / 'phase_metrics.csv')
    assert len(bins) == 1350 and len(phases) == 1620
    max_bin = max_phase = 0.
    for row in bins.itertuples():
        f = frames[row.fold, row.seed, row.arm, row.objective]
        y, e = f.observed_pm25.to_numpy(float), (f.predicted_pm25-f.observed_pm25).to_numpy(float)
        lo, hi = ((-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf))[row.bin_index]
        mask = (y > lo) & (y <= hi)
        assert row.n == int(mask.sum())
        for name, value in [('rmse', rmse(e[mask])), ('bias', float(e[mask].mean()) if mask.any() else np.nan)]:
            max_bin = max(max_bin, error(value, getattr(row, name)))
    for row in phases.itertuples():
        f = frames[row.fold, row.seed, row.arm, row.objective]
        y, delta = f.observed_pm25.to_numpy(float), (f.observed_pm25-f.observed_lag1).to_numpy(float)
        e = (f.predicted_pm25-f.observed_pm25).to_numpy(float)
        phase = {'rise': delta > 0, 'fall': delta < 0, 'unchanged': delta == 0}[row.phase]
        mask = phase & (y > 75 if row.band == 'high' else np.ones(len(y), bool))
        assert row.n == int(mask.sum())
        for name, value in [('rmse', rmse(e[mask])), ('bias', float(e[mask].mean()) if mask.any() else np.nan),
                            ('mae', float(np.abs(e[mask]).mean()) if mask.any() else np.nan)]:
            max_phase = max(max_phase, error(value, getattr(row, name)))
    return max_bin, max_phase


def prior_round_context(frames, thresholds, table):
    """Saved prior candidates are descriptive context, never new selection arms."""
    sources = [('phase_weight_fall_20261016', 'density_nonrise_mse_38', '前轮：联合密度＋非升专家38列'),
               ('guarded_density_20261016', 'density_guarded', '前轮：联合密度收缩')]
    rows = []
    for source_name, objective, label in sources:
        source = ROOT / 'outputs' / source_name
        assert js(source / 'experiment_complete.json')['completed'] is True
        saved = csv(source / 'validation_metrics.csv')
        chosen = saved[saved.fold.eq('main') & saved.arm.eq('parent_epoch100') & saved.objective.eq(objective)]
        assert len(chosen) == 3 and set(chosen.seed) == set(SEEDS)
        for record in chosen.itertuples():
            f = csv(record.predictions_path)
            baseline = frames['main', record.seed, 'parent_epoch100', 'original_hgb']
            pd.testing.assert_frame_equal(f[['date', 'observed_pm25', 'observed_lag1']], baseline[['date', 'observed_pm25', 'observed_lag1']], check_exact=True)
            values = recompute(f, thresholds['main'])
            for metric in ('rmse_high', 'rmse_clean', 'peak_prediction'):
                error(values[metric], getattr(record, metric))
            rows.append(dict(fold='main', seed=record.seed, arm='parent_epoch100', objective=objective,
                             source_experiment=source_name, display_label=label,
                             used_in_current_inner_selection=False, **values))
    for objective, label in [('rise_q75_26_soft', '本轮固定起点：q75/26软'),
                             ('training_selected', '本轮内层选定')]:
        chosen = table[table.fold.eq('main') & table.arm.eq('parent_epoch100') & table.objective.eq(objective)]
        for record in chosen.to_dict('records'):
            rows.append(dict(record, source_experiment='peak_rise_process_20261016', display_label=label,
                             used_in_current_inner_selection=objective != 'training_selected'))
    per_seed = pd.DataFrame(rows)
    summary = summarize(per_seed, METRICS, ['fold', 'arm', 'objective', 'source_experiment', 'display_label'])
    expected = dict(density_nonrise_mse_38=(36.229, 9.887, 134.892), density_guarded=(36.203, 9.888, 133.651))
    for objective, targets in expected.items():
        row = summary[summary.objective.eq(objective)].iloc[0]
        np.testing.assert_allclose([row.rmse_high_mean, row.rmse_clean_mean, row.peak_prediction_mean], targets, rtol=0, atol=.0011)
    save('prior_round_main_GAN_context_per_seed.csv', per_seed)
    save('prior_round_main_GAN_context_mean_sd.csv', summary)
    return summary


def figure_peak(frames):
    drawing.style()
    mm = 1/25.4
    fig, ax = plt.subplots(figsize=(160*mm, 90*mm))
    fig.subplots_adjust(left=.11, right=.985, bottom=.20, top=.77)
    ref = frames['main', 42, 'parent_epoch100', PLOT_SUBSET[0]]
    mask = pd.to_datetime(ref.date).between('2023-01-05', '2023-01-15')
    window = ref.loc[mask, ['date', 'observed_pm25']].reset_index(drop=True)
    assert window.date.tolist() == pd.date_range('2023-01-05', '2023-01-15').strftime('%Y-%m-%d').tolist()
    dates = pd.to_datetime(window.date)
    ax.plot(dates, window.observed_pm25, color='black', lw=1, marker='o', markersize=3, label='观测')
    raw, summaries = [], []
    colors, markers = ('#0072B2', '#009E73', '#E69F00', '#D55E00'), ('s', 'D', '^', 'v')
    maximum, minimum = float(window.observed_pm25.max()), float(window.observed_pm25.min())
    for mode, color, marker in zip(PLOT_SUBSET, colors, markers):
        predictions = []
        for seed in SEEDS:
            f = frames['main', seed, 'parent_epoch100', mode].loc[mask].copy()
            pd.testing.assert_frame_equal(f[['date', 'observed_pm25']].reset_index(drop=True), window, check_exact=True)
            predictions.append(f.predicted_pm25.to_numpy(float))
            raw.append(f.assign(fold='main', seed=seed, arm='parent_epoch100', objective=mode))
        p = np.stack(predictions)
        mean, low, high = p.mean(axis=0), p.min(axis=0), p.max(axis=0)
        minimum, maximum = min(minimum, float(low.min())), max(maximum, float(high.max()))
        ax.fill_between(dates, low, high, color=color, alpha=.14, linewidth=0)
        ax.plot(dates, mean, color=color, lw=.9, marker=marker, markersize=3, markerfacecolor='white', label=LABEL[mode])
        summaries.append(window.assign(objective=mode, prediction_three_seed_mean=mean, prediction_seed_min=low, prediction_seed_max=high))
    ax.axvline(pd.Timestamp('2023-01-10'), color='.55', ls='--', lw=.6)
    ticks = dates.iloc[::2]
    ax.set_xticks(ticks, [d.strftime('%m-%d') for d in ticks])
    upper, lower = np.ceil(maximum/50)*50, min(0, np.floor(minimum/50)*50)
    ax.set_ylim(lower, upper*1.03)
    ax.set_yticks(np.arange(lower, upper+1, 50))
    ax.set_xlabel('日期（2023年）', labelpad=4)
    ax.set_ylabel('PM₂.₅/(μg·m⁻³)', labelpad=4)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.36), ncol=3, frameon=False, fontsize=6.5, columnspacing=1.0)
    ax.text(.5, 1.05, '预先指定的4/8个因子组合；阴影为3种子全范围（非置信区间）', transform=ax.transAxes,
            ha='center', va='bottom', fontsize=6.5)
    drawing.open_axes(ax)
    save('peak_process_fixed_four_cell_subset_per_seed.csv', pd.concat(raw, ignore_index=True))
    save('peak_process_fixed_four_cell_subset_mean_range.csv', pd.concat(summaries, ignore_index=True))
    figures = REPORT / 'figures'
    figures.mkdir()
    fig.savefig(figures / 'Fig01_固定四组合峰值过程.png', dpi=600)
    fig.savefig(figures / 'Fig01_固定四组合峰值过程.svg')
    plt.close(fig)


def md_table(frame, fields, rename=None):
    return frame[fields].rename(columns=rename or {}).round(3).to_markdown(index=False)


def write_report(summary, frozen, fits, endpoints, prior_context):
    main = summary[summary.arm.eq('parent_epoch100')].copy()
    main['验证期'] = main.fold.map(FLABEL)
    main['方法'] = main.objective.map(LABEL)
    selected = main[main.objective.eq('training_selected')]
    main_selected = selected[selected.fold.eq('main')].iloc[0]
    main_start = main[main.fold.eq('main') & main.objective.eq('rise_q75_26_soft')].iloc[0]
    others = summary[~summary.arm.eq('parent_epoch100')].copy()
    others['验证期'], others['数据臂'], others['方法'] = others.fold.map(FLABEL), others.arm.map(ALABEL), others.objective.map(LABEL)
    endpoints = endpoints[endpoints.arm.eq('parent_epoch100')].copy()
    endpoints['验证期'], endpoints['方法'] = endpoints.fold.map(FLABEL), endpoints.objective.map(LABEL)
    choices = frozen['decisions']
    fields = ['验证期', '方法', 'rmse_high_mean', 'rmse_clean_mean', 'rmse_high_rise_mean',
              'rmse_high_fall_mean', 'rmse_high_fast_mean', 'false_alarm_count_mean', 'peak_prediction_mean']
    names = dict(rmse_high_mean='高值RMSE', rmse_clean_mean='普通日RMSE', rmse_high_rise_mean='高值上升RMSE',
                 rmse_high_fall_mean='高值下降RMSE', rmse_high_fast_mean='高值快升RMSE',
                 false_alarm_count_mean='误报日数', peak_prediction_mean='最高观测日预测')
    lines = ['# 上升缺口仍未解决：输入、条件分位数与路由的固定因子对照', '',
             f'主期内层选定{LABEL[choices["main"]["selected_candidate"]]}，GAN高值RMSE为{main_selected.rmse_high_mean:.3f}，本轮固定起点为{main_start.rmse_high_mean:.3f}；真实最高日预测为{main_selected.peak_prediction_mean:.3f}，观测为231.2。峰值上升缺口仍未解决，不能将本轮称为超过前轮最终候选或已经解决峰值。', '',
             '2026-10-16。75次新上升专家拟合，包含内层12次、外层63次；原q75/26列专家复用。0次新GAN、基础模型、污染门控、上升判别器或非升专家拟合。报告仅重算保存的预测和标签，新增拟合数为0。', '',
             '8个预先固定的因子组合为：上升专家26/38列输入 × 上升幅度条件q75/q90 × 相位软/硬路由。所有组合使用冻结的过程38列判别分数；硬路由只按该分数≥0.5判断，不读取真实相位。原HGB为第9个固定对照，另完整报告内层选定方案。', '',
             '本轮8个组合均冻结density源中的旧26列非升专家；没有叠加上一轮新增38列非升专家。下面只在相同数据日期与三个保存种子下展示前轮候选作为上下文，它们不参与本轮内层选择，也不构成新的可择优分支。', '',
             md_table(prior_context, ['display_label', 'rmse_high_mean', 'rmse_clean_mean', 'rmse_high_fall_mean', 'peak_prediction_mean'],
                      dict(display_label='主期GAN同口径参考', rmse_high_mean='高值RMSE', rmse_clean_mean='普通日RMSE', rmse_high_fall_mean='高值下降RMSE', peak_prediction_mean='真实最高日预测')), '',
             '真实数据臂三个展示种子复用同一实际seed42模型；它们不是3个独立模型。GAN和重复采样各保留3个保存种子。均值和标准差仅描述这些保存模型。', '',
             '## GAN数据臂全部固定方法与内层选定方案', '',
             'RMSE与浓度单位μg/m³。高值为观测>75；高值上升为真实日增量>0，下降为<0；快升阈值来自各自训练前缀正增量的90%分位数。真实相位只用于训练和事后分组评价。', '',
             md_table(main, fields, names), '', '## 内层选择与实际拟合', '',
             '| 验证期 | 冻结选定方法 |', '|---|---|']
    for fold in FOLDS:
        lines.append(f'| {FLABEL[fold]} | {LABEL[choices[fold]["selected_candidate"]]} |')
    lines += ['', '内层选择和守门阈值在外层评价前冻结；外层单个最低值不会自动替换内层选定方案。全部验证期已被多轮探索使用，结果仍属于探索性时间验证，正式模型未自动替换。', '',
              md_table(selected, ['验证期', 'rmse_high_mean', 'rmse_clean_mean', 'bias_high_mean', 'peak_prediction_mean', 'maximum_prediction_mean'],
                       dict(rmse_high_mean='选定高值RMSE', rmse_clean_mean='选定普通日RMSE', bias_high_mean='选定高值偏差', peak_prediction_mean='最高观测日预测', maximum_prediction_mean='全期预测最大值')), '',
              '## 峰幅和峰时必须分开核验', '',
              '“最高观测日预测”衡量真实峰当天是否跟上；“全期预测最大值”可能发生在别的日期。逐种子峰位表保留两个日期、真实峰当天预测、预测最大日观测与有符号日期差。全期两最大日期之差可能跨事件，不能直接当成事件延迟。', '',
              '事件诊断将相邻高值日间隔≤7天归同簇，从首个到末个高日定义事件跨度，再向前后各扩3天寻找预测最大值；报告窗口边缘标记。相邻窗口可能重叠；该诊断不能替代完整事件检测或确定事件因果。', '',
              '![固定四组合峰值过程](figures/Fig01_固定四组合峰值过程.png)', '',
              '图固定展示q75/26软、q75/38软、q90/38软、q90/38硬这4/8个因子组合，并非按外层结果选出的最好4组。曲线为主期GAN3种子均值，阴影为全范围，不是置信区间；2023-01-05—15为预先指定窗口，纵轴覆盖全部观测和预测。全部8组与原HGB留在完整表格。', '',
              '## 真实峰日：上升判别与升幅是否都够', '',
              md_table(endpoints, ['验证期', '方法', 'observed_mean', 'phase_score_mean', 'phase_route_mean',
                                   'predicted_rise_magnitude_mean', 'actual_prediction_mean', 'fixed_expert_endpoint_r1_mean'],
                       dict(observed_mean='真实峰', phase_score_mean='连续上升分数', phase_route_mean='实际路由权重',
                            predicted_rise_magnitude_mean='预测上升幅度', actual_prediction_mean='实际预测', fixed_expert_endpoint_r1_mean='固定专家r=1端点')), '',
              'r=1端点仅在保存的升幅专家、基础模型与污染门控固定时，假设上升路由权重为1计算；它不是可用真实相位获得的实际性能，也不是物理上界。若该端点仍低于真实峰，只提高判相分数也无法在该固定专家下跟上；端点超过真实峰同样不保证实际预测准确或普通日安全。完整逐种子端点及r=0对照保存在[峰日专家端点表](actual_peak_frozen_expert_endpoints_per_seed.csv)。', '',
              '## 真实数据与配额重采样：全部方法', '',
              md_table(others, ['验证期', '数据臂', '方法', 'rmse_high_mean', 'rmse_clean_mean',
                               'rmse_high_rise_mean', 'rmse_high_fall_mean', 'rmse_high_fast_mean',
                               'false_alarm_count_mean', 'peak_prediction_mean'], names), '',
              '## 配对消融与数据臂', '',
              '同数据臂、同种子、同分位数和输入下比较硬减软；同分位数和路由下比较38减26；同输入和路由下比较q90减q75。因子交互单独输出。差值为新方案减参考，负RMSE差表示改善。', '',
              '输入、分位数或路由结构的收益不能归因于GAN。GAN贡献只比较相同结构下GAN减真实数据/配额重采样，并完整保留普通日、高值回落、误报和峰位代价。', '',
              '[全部270组独立重算指标](all_per_seed_metrics.csv) · [全部方法/数据臂均值与标准差](all_method_arm_mean_sd.csv) · [硬软/输入/分位数配对差](factorial_paired_contrasts_per_seed.csv) · [配对差均值与标准差](factorial_paired_contrasts_mean_sd.csv) · [因子交互](factorial_interactions_per_seed.csv) · [匹配结构GAN增量](GAN_minus_matched_real_and_bootstrap_mean_sd.csv) · [真实峰日与预测最大日](global_peak_amplitude_and_date_per_seed.csv) · [事件峰幅/峰时](event_peak_amplitude_and_timing_per_seed.csv)。', '',
              '## 解释边界', '',
              'q90是尾部权重下正增量幅度专家的条件分位数，最终经过相位、非升专家和污染门控混合的浓度不是校准的90%预测分位数。兼容输出列phase_q75_prediction在q90方法中也保存当前组合预测，不能按列名将它解释为q75。q75/q90模型分别拟合，逐点可能发生q90升幅小于q75；[54个全日配对的交叉主表](raw_rise_quantile_crossing_all_days_54_pairs.csv)、[216行分层诊断](raw_rise_quantile_crossing_diagnostics.csv)和[逐日清单](raw_rise_quantile_crossing_dates.csv)完整记录，不做事后重排或修复。54个配对=3期×3臂×3展示槽×2输入，只读取soft原始升幅，不重复hard或selected别名；216行是每对4个观测分组，不是216个独立模型，真实数据槽继续复用seed42。不同分位数的pinball值不能直接横向作为优劣证据。硬路由是一个预测规则，不代表真实相位已知，也不能保证偏差、普通日误报或峰时改善。', '',
              'GAN合成样本、定义恒等式、取值域、AP和统计方向验收均冻结；本轮没有增加新物理定律、没有生成新独立污染事件，也不能宣称质量守恒或新物理约束已得到验证。现有输入包含当日环境变量，任务仍为当日浓度估计。', '']
    (REPORT / '完整结果.md').write_text('\n'.join(lines), encoding='utf-8')
    short = ['# 上升缺口仍未解决', '',
             f'本轮75次上升专家拟合，主期内层选定高值RMSE为{main_selected.rmse_high_mean:.3f}，固定起点为{main_start.rmse_high_mean:.3f}；231.2的真实峰当天预测仅{main_selected.peak_prediction_mean:.3f}。', '',
             'GAN数据臂，三个保存种子均值；方法由更早内层冻结。', '',
             md_table(selected, ['验证期', 'rmse_high_mean', 'rmse_clean_mean', 'peak_prediction_mean'],
                      dict(rmse_high_mean='高值RMSE', rmse_clean_mean='普通日RMSE', peak_prediction_mean='最高观测日预测')), '',
             '完整报告保留全部9个固定方法、3个数据臂、硬软路由对照及峰位；真实数据臂三个展示槽复用1个实际模型。本轮训练只改变上升专家，GAN及物化验收冻结。']
    (REPORT / '简短汇报.md').write_text('\n'.join(short), encoding='utf-8')


def main():
    complete = js(OUT / 'experiment_complete.json')
    assert complete['completed'] is True
    protocol = js(OUT / 'protocol_before_fitting.json')
    frozen = js(OUT / 'inner_selection_frozen.json')
    supplied = csv(OUT / 'validation_metrics.csv')
    inner = csv(OUT / 'inner_metrics.csv')
    fits = csv(OUT / 'fit_counts.csv')
    assert len(supplied) == 270 and len(inner) == 45 and len(fits) == 75
    assert protocol['no_test_read_or_scoring'] is True
    assert frozen['no_outer_data_used'] is True
    assert frozen['inner_metrics_sha256'] == sha(OUT / 'inner_metrics.csv')
    assert frozen['protocol_sha256'] == sha(OUT / 'protocol_before_fitting.json')
    assert fits.actual_new_rise_fits.eq(1).all()
    assert fits.stage.value_counts().to_dict() == {'outer': 63, 'inner': 12}
    assert set(fits.kind) == {'rise_q75_38', 'rise_q90_26', 'rise_q90_38'}
    assert not supplied.duplicated(KEYS).any()
    assert set(map(tuple, supplied[KEYS].to_numpy())) == set(itertools.product(FOLDS, SEEDS, ARMS, METHODS))
    assert not REPORT.exists(), 'Refusing to overwrite an existing report'
    track(__file__)
    guards, max_metrics, max_formula = audit_inner(inner, frozen)
    frames, thresholds, rows, events, endpoints = {}, {}, [], [], []
    # Validate every source prediction before creating any report directory.
    for fold in FOLDS:
        real = csv(OUT / f'fold_{fold}/real_training_inputs.csv')
        changes = real.PM25.to_numpy(float) - real.PM25_lag1.to_numpy(float)
        thresholds[fold] = float(np.quantile(changes[changes > 0], .9, method='linear'))
    for row in supplied.itertuples():
        key = (row.fold, row.seed, row.arm, row.objective)
        f = csv(row.predictions_path)
        assert f.date.is_unique and np.isfinite(f[['observed_pm25', 'observed_lag1', 'predicted_pm25']]).all().all()
        values = recompute(f, thresholds[row.fold])
        for name, value in values.items():
            if name in supplied.columns:
                if isinstance(value, str):
                    assert value == str(getattr(row, name))
                else:
                    max_metrics = max(max_metrics, error(value, getattr(row, name)))
        mode = frozen['decisions'][row.fold]['selected_candidate'] if row.objective == 'training_selected' else row.objective
        max_formula = max(max_formula, verify_routing(f, mode))
        rows.append(dict(zip(KEYS, key), **values))
        events.extend(event_records(f, key))
        endpoint = actual_peak_endpoints(f, key, mode)
        if endpoint is not None:
            endpoints.append(endpoint)
        frames[key] = f
    for fold, seed, arm in itertools.product(FOLDS, SEEDS, ARMS):
        baseline = frames[fold, seed, arm, 'original_hgb']
        choice = frozen['decisions'][fold]['selected_candidate']
        pd.testing.assert_frame_equal(frames[fold, seed, arm, choice], frames[fold, seed, arm, 'training_selected'], check_exact=True)
        for mode in METHODS:
            f = frames[fold, seed, arm, mode]
            pd.testing.assert_frame_equal(f[['date', 'observed_pm25', 'observed_lag1']], baseline[['date', 'observed_pm25', 'observed_lag1']], check_exact=True)
        for q, d in itertools.product((75, 90), (26, 38)):
            a, b = (frames[fold, seed, arm, f'rise_q{q}_{d}_{r}'] for r in ('soft', 'hard'))
            for c in ('rise_probability', 'raw_rise_magnitude', 'raw_nonrise_magnitude', 'base_prediction', 'mixing_fraction'):
                np.testing.assert_array_equal(a[c], b[c])
    for fold, mode in itertools.product(FOLDS, METHODS):
        for seed in SEEDS[1:]:
            pd.testing.assert_frame_equal(frames[fold, 42, 'real_only', mode], frames[fold, seed, 'real_only', mode], check_exact=True)
    max_bin, max_phase = audit_saved_subgroups(frames)
    assert all(sha(p) == digest for p, digest in HASHES.items())
    REPORT.mkdir()
    table = pd.DataFrame(rows)
    summary = summarize(table)
    save('all_per_seed_metrics.csv', table)
    save('all_method_arm_mean_sd.csv', summary)
    peak_fields = KEYS + ['peak_date', 'peak_observed', 'peak_prediction', 'error_at_observed_maximum',
                         'maximum_prediction_date', 'maximum_prediction', 'observed_at_maximum_prediction',
                         'error_at_predicted_maximum', 'global_peak_date_offset_days']
    save('global_peak_amplitude_and_date_per_seed.csv', table[peak_fields])
    save('event_peak_amplitude_and_timing_per_seed.csv', pd.DataFrame(events))
    save('actual_new_rise_fit_counts.csv', fits)
    endpoints = pd.DataFrame(endpoints)
    assert len(endpoints) == 216
    endpoint_fields = ['observed', 'observed_lag1', 'phase_score', 'phase_route', 'predicted_rise_magnitude',
                       'predicted_nonrise_magnitude', 'actual_prediction', 'fixed_expert_endpoint_r0',
                       'fixed_expert_endpoint_r1', 'shortfall_observation_minus_upper_endpoint']
    endpoint_summary = summarize(endpoints, endpoint_fields)
    save('actual_peak_frozen_expert_endpoints_per_seed.csv', endpoints)
    save('actual_peak_frozen_expert_endpoints_mean_sd.csv', endpoint_summary)
    save('independently_recomputed_inner_guards.csv', guards)
    contrasts(table)
    quantile_crossing(frames, thresholds)
    prior_context = prior_round_context(frames, thresholds, table)
    figure_peak(frames)
    write_report(summary, frozen, fits, endpoint_summary, prior_context)
    assert all(sha(p) == digest for p, digest in HASHES.items())
    dump(REPORT / 'report_integrity.json', dict(verified=True, new_fits=0, outer_rows=len(table), inner_rows=len(inner),
         fit_records=len(fits), formula_max_abs_difference=max_formula, metric_max_abs_difference=max_metrics,
         bin_max_abs_difference=max_bin, phase_max_abs_difference=max_phase,
         raw_data_read=False, old_test_read=False, source_unchanged=True, source_sha256=HASHES,
         output_sha256={str(p.relative_to(REPORT)): sha(p) for p in REPORT.rglob('*') if p.is_file()}))
    print(summary[summary.arm.eq('parent_epoch100')][['fold', 'objective', 'rmse_high_mean', 'rmse_clean_mean', 'peak_prediction_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
