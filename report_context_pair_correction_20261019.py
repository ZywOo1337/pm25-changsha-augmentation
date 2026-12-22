"""Zero-fit reporting for the frozen background/context/pair correction screen.

The deterministic B0 baseline is a single prediction, never three seeds.
Only capped final CSV/JSON outcomes will be read after run completion.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import report_shared_spatial_20261019 as common


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/context_pair_correction_20261019_repaired'
REPORT = OUT / 'report'
AUDIT = ROOT / 'diagnostics/context_pair_repaired_review_20261019/audit_receipt.json'
REPAIR_HISTORY = ROOT / 'diagnostics/context_pair_repaired_review_20261019/packaging_repair_history.json'
CAP = pd.Timestamp('2021-02-21')
SEEDS = [42, 2026, 3407]
ARMS = ['L56_local', 'R59_shared_residual', 'C_oof_simplex',
        'A_oof_additive', 'P_oof_softphysics', 'S_scale', 'I_context',
        'K_pair_context', 'KP_pair_context_soft']
NEW_ARMS = ARMS[5:]
PRIMARY = 'KP_pair_context_soft'
PLOT_ARMS = ['L56_local', PRIMARY]
FOLDS = [('2018', '2018-03-01', '2019-02-28'),
         ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
CODE = dict(zip(ARMS, ['L56', 'R59', 'C', 'A', 'P', 'S', 'I', 'K', 'KP']))
LABEL = dict(zip(ARMS, ['L56 本地直接', 'R59 共享偏离', 'C 凸组合',
                      'A 显式校正', 'P 原软先验', 'S 背景主效应',
                      'I 条件交互', 'K 邻城配对', 'KP 条件软先验']))
COLOR = dict(zip(ARMS, ['#999999', '#0072B2', '#009E73', '#9966A3', '#CC79A7',
                       '#56B4E9', '#4E8F42', '#B99728', '#D55E00']))
LINE = dict(zip(ARMS, ['--', '-', ':', '--', '-.', ':', '--', '-', '-.']))
BASE_COLOR, BASE_LINE = '#3F6574', ':'
FIELDS = ['rmse_all', 'rmse_high', 'rmse_clean', 'weighted_timing_cost',
          'matched_peak_time_mae', 'n_missed_events',
          'n_false_predicted_events', 'event_peak_amplitude_rmse']
WIDTH_MM, DPI = 180., 600
LABEL_NOTE = '“观测”为最终数据表参考标签；上游无逐单元格标记，不能逐值认证原始实测。'
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    assert path.suffix.lower() in ['.csv', '.json', '.py'], path
    if path.suffix.lower() != '.py':
        assert path.parent == OUT.resolve() or path in [AUDIT.resolve(), REPAIR_HISTORY.resolve()], 'Only capped outcomes, the exact audit and repair receipt may be read.'
    digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest, path
    HASHES[str(path)] = digest
    return path


def read(name):
    return json.loads(track(OUT / name).read_text(encoding='utf-8-sig'))


def csv(name):
    return pd.read_csv(track(OUT / name), float_precision='round_trip')


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def save(name, table):
    table.to_csv(REPORT / name, index=False, encoding='utf-8-sig')


def configure_helpers():
    for name, value in dict(OUT=OUT, REPORT=REPORT, CAP=CAP, SEEDS=SEEDS, ARMS=ARMS,
        FOLDS=FOLDS, CODE=CODE, LABEL=LABEL, COLOR=COLOR, LINE=LINE,
        WIDTH_MM=WIDTH_MM, WIDTH_IN=WIDTH_MM / 25.4, DPI=DPI, LABEL_NOTE=LABEL_NOTE).items():
        setattr(common, name, value)


def validate(metrics, events, daily, pooled, means, base_metrics, base_events, base_daily, base_pooled):
    for table in [metrics, events, daily, base_metrics, base_events, base_daily]:
        table['fold'] = table.fold.astype(str)
    assert len(metrics) == 81 and len(events) == 1458 and len(daily) == 29403
    assert len(pooled) == 27 and len(means) == 9
    assert len(base_metrics) == 3 and len(base_events) == 54 and len(base_daily) == 1089 and len(base_pooled) == 1
    assert set(metrics.seed) == set(SEEDS) and set(metrics.arm) == set(ARMS)
    for table, keys in [(metrics, ['seed', 'fold', 'arm']), (pooled, ['seed', 'arm']),
        (daily, ['seed', 'fold', 'arm', 'date']), (events, ['seed', 'fold', 'arm', 'event_id']),
        (base_daily, ['fold', 'date']), (base_metrics, ['fold']), (base_events, ['fold', 'event_id'])]:
        assert not table.duplicated(keys).any()
    for dd in [daily, base_daily]:
        dd['date'] = pd.to_datetime(dd.date)
        assert dd.date.min() == pd.Timestamp(FOLDS[0][1]) and dd.date.max() == CAP
        assert (dd.date <= CAP).all() and (dd.predicted_pm25 >= 0).all()
        assert np.isfinite(dd[['observed_pm25', 'predicted_pm25']]).all().all()
    for ee in [events, base_events]:
        for col in ['observed_start', 'observed_end', 'observed_peak_date']:
            dates = pd.to_datetime(ee[col])
            assert dates.notna().all() and (dates <= CAP).all()
        assert (pd.to_datetime(ee.predicted_peak_date.dropna()) <= CAP).all()
    for mm in [metrics, base_metrics]:
        for col in ['peak_date', 'maximum_prediction_date']:
            assert (pd.to_datetime(mm[col]) <= CAP).all()
    frames, base_frames, checks = {}, {}, []
    for fold, start, end in FOLDS:
        expected = pd.date_range(start, end)
        bb = base_daily[base_daily.fold.eq(fold)].copy().sort_values('date').reset_index(drop=True)
        np.testing.assert_array_equal(bb.date.to_numpy(), expected.to_numpy())
        base_frames[fold] = bb
        canonical = None
        for seed in SEEDS:
            for arm in ARMS:
                ff = daily[daily.seed.eq(seed) & daily.fold.eq(fold) & daily.arm.eq(arm)]
                ff = ff.copy().sort_values('date').reset_index(drop=True)
                np.testing.assert_array_equal(ff.date.to_numpy(), expected.to_numpy())
                np.testing.assert_array_equal(ff.observed_pm25, bb.observed_pm25)
                mm = metrics[metrics.seed.eq(seed) & metrics.fold.eq(fold) & metrics.arm.eq(arm)].iloc[0]
                ee = events[events.seed.eq(seed) & events.fold.eq(fold) & events.arm.eq(arm)].sort_values('event_id')
                assert len(ee) == int(mm.n_observed_events) and len(ee) > 0
                assert int((~ee.matched.map(common.truth)).sum()) == int(mm.n_missed_events)
                cc = ee[['event_id', 'observed_start', 'observed_end', 'observed_peak_date', 'observed_peak']].reset_index(drop=True)
                if canonical is None:
                    canonical = cc
                else:
                    pd.testing.assert_frame_equal(canonical, cc, check_dtype=False)
                check_concentration(ff, mm)
                frames[(seed, fold, arm)] = ff
                checks.append(dict(seed=seed, fold=fold, arm=arm, n=len(ff), events=len(ee),
                    start=start, end=end, concentration_metrics_recomputed=True, missed_count_recomputed=True))
        bee = base_events[base_events.fold.eq(fold)].sort_values('event_id')
        pd.testing.assert_frame_equal(canonical, bee[['event_id', 'observed_start', 'observed_end',
            'observed_peak_date', 'observed_peak']].reset_index(drop=True), check_dtype=False)
        check_concentration(bb, base_metrics[base_metrics.fold.eq(fold)].iloc[0])
    for seed in SEEDS:
        for arm in ARMS:
            take = lambda table: table.seed.eq(seed) & table.arm.eq(arm)
            ff, ee, mm = daily[take(daily)], events[take(events)], metrics[take(metrics)]
            row = pooled[take(pooled)].iloc[0]
            assert len(ff) == int(row.n) == 1089 and len(ee) == 54
            check_concentration(ff, row)
            check_timing(ee, row)
            for col in ['n_missed_events', 'n_false_predicted_events', 'matched_peak_time_absolute_error_sum',
                        'n_matched_events', 'on_time_events']:
                assert int(mm[col].sum()) == int(row[col])
    check_concentration(base_daily, base_pooled.iloc[0])
    check_timing(base_events, base_pooled.iloc[0])
    assert int(base_pooled.iloc[0].n) == 1089
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        row = means[means.arm.eq(arm)].iloc[0]
        for col in FIELDS:
            if col in row.index:
                np.testing.assert_allclose(float(group[col].mean()), float(row[col]), rtol=1e-12, atol=1e-10)
    return frames, base_frames, checks


def check_concentration(frame, row):
    y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
    for suffix, mask in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75)]:
        value = float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2)))
        np.testing.assert_allclose(value, float(row['rmse_' + suffix]), rtol=1e-12, atol=1e-10)
        if 'bias_' + suffix in row.index:
            np.testing.assert_allclose(float(np.mean(p[mask] - y[mask])),
                                       float(row['bias_' + suffix]), rtol=1e-12, atol=1e-10)


def check_timing(events, row):
    w = np.maximum(events.observed_peak.to_numpy(float) - 75., 1.)
    cost = np.array([abs(float(v)) if common.truth(m) else 3.
                     for v, m in zip(events.peak_offset_days, events.matched)])
    np.testing.assert_allclose(float(w @ cost / w.sum()), float(row.weighted_timing_cost), rtol=1e-12, atol=1e-10)


def base_highest_tables(base_metrics, base_events):
    records = []
    for fold, _, _ in FOLDS:
        ee = base_events[base_events.fold.eq(fold)]
        row = ee.sort_values(['observed_peak', 'event_id'], ascending=[False, True]).iloc[0]
        metric = base_metrics[base_metrics.fold.eq(fold)].iloc[0]
        matched = common.truth(row.matched)
        records.append(dict(fold=fold, event_id=int(row.event_id), observed_start=row.observed_start,
            observed_end=row.observed_end, observed_peak_date=row.observed_peak_date,
            observed_peak=float(row.observed_peak), prediction_at_observed_peak=float(row.prediction_at_observed_peak),
            matched=matched, matched_peak_date=row.predicted_peak_date,
            matched_peak_value=float(row.predicted_peak) if matched else np.nan,
            matched_offset_days=float(row.peak_offset_days) if matched else np.nan,
            annual_max_date=metric.maximum_prediction_date, annual_max_value=float(metric.maximum_prediction),
            annual_max_matches_true_peak=metric.maximum_prediction_date == metric.peak_date,
            deterministic_single_curve=True, no_seed_replication=True))
    return pd.DataFrame(records)


def curve_legend():
    return ([Line2D([], [], color='black', lw=1.1, label='观测'),
             Line2D([], [], color=BASE_COLOR, ls=BASE_LINE, lw=1., label='B0 邻城均值')]
            + [Line2D([], [], color=COLOR[a], ls=LINE[a], lw=1., label=LABEL[a]) for a in PLOT_ARMS])


def trajectory_figures(groups, highest, base_frames, base_highest):
    paths, records = [], []
    for zoom in [True, False]:
        fig, axes = plt.subplots(3, 1, figsize=(WIDTH_MM / 25.4, 6.2 if zoom else 5.8))
        fig.subplots_adjust(left=.094, right=.984, bottom=.105 if zoom else .115,
                            top=.925, hspace=.43 if zoom else .35)
        panels = []
        full_max = max(float(f[['observed_pm25', 'predicted_max']].max().max())
                       for (fold, arm), f in groups.items() if arm in PLOT_ARMS)
        full_max = max(full_max, max(float(f.predicted_pm25.max()) for f in base_frames.values()))
        for index, (ax, (fold, start, end)) in enumerate(zip(axes, FOLDS)):
            common.design.axes_style(ax)
            bb = base_frames[fold]
            hp = base_highest[base_highest.fold.eq(fold)].iloc[0]
            peak = pd.Timestamp(hp.observed_peak_date)
            if zoom:
                begin = pd.Timestamp(hp.observed_start) - pd.Timedelta(days=5)
                finish = pd.Timestamp(hp.observed_end) + pd.Timedelta(days=5)
                valid_begin, valid_end = max(begin, pd.Timestamp(start)), min(finish, pd.Timestamp(end))
            else:
                begin = valid_begin = pd.Timestamp(start)
                finish = valid_end = pd.Timestamp(end)
            mask = bb.date.between(valid_begin, valid_end)
            if zoom:
                maximum = max(float(groups[(fold, a)].loc[mask, ['observed_pm25', 'predicted_max']].max().max()) for a in PLOT_ARMS)
                maximum = max(maximum, float(bb.loc[mask, 'predicted_pm25'].max()))
                upper = max(100., float(np.ceil(maximum * 1.39 / 25.) * 25.))
                ax.text(.015, .975, f'B0 真峰日 {hp.prediction_at_observed_peak:.1f}\n'
                    f'峰日偏差 {common.offset(hp.matched_offset_days, hp.matched)}',
                    transform=ax.transAxes, ha='left', va='top', linespacing=1.3,
                    color=BASE_COLOR, fontproperties=common.design.cjk(6.7))
            else:
                upper = max(100., float(np.ceil(full_max * 1.06 / 50.) * 50.))
            ax.plot(bb.date[mask], bb.predicted_pm25[mask], color=BASE_COLOR, ls=BASE_LINE,
                    lw=1. if zoom else .75, marker='o' if zoom else None, ms=1.8, zorder=2)
            for column, arm in enumerate(PLOT_ARMS, start=1):
                ff = groups[(fold, arm)]
                ax.fill_between(ff.date[mask], ff.predicted_min[mask], ff.predicted_max[mask],
                                color=COLOR[arm], alpha=.13, lw=0, zorder=1)
                ax.plot(ff.date[mask], ff.predicted_mean[mask], color=COLOR[arm], ls=LINE[arm],
                        lw=1. if zoom else .75, marker='o' if zoom else None, ms=1.8, zorder=3 + column)
                if zoom:
                    row = highest[highest.fold.eq(fold) & highest.arm.eq(arm)].iloc[0]
                    ax.text(.015 + .335 * column, .975,
                        f'{CODE[arm]} 真峰日均值 {row.true_peak_day_prediction_mean:.1f}\n'
                        f'峰日偏差 {row.matched_offset_seed_order}', transform=ax.transAxes,
                        ha='left', va='top', linespacing=1.3, color=COLOR[arm], fontproperties=common.design.cjk(6.7))
                    value = float(ff.loc[ff.date.eq(peak), 'predicted_mean'].iloc[0])
                    ax.scatter([peak], [value], s=18, facecolors='white', edgecolors=COLOR[arm], lw=.8, zorder=8)
            ax.plot(bb.date[mask], bb.observed_pm25[mask], color='black', lw=1.15 if zoom else .8,
                    marker='o' if zoom else None, ms=2.4, zorder=7)
            ax.set_ylim(0, upper)
            ax.set_ylabel('PM₂.₅ / (μg·m⁻³)', fontproperties=common.design.cjk(8))
            if zoom:
                ax.axvline(peak, color='#BBBBBB', ls=':', lw=.7, zorder=0)
                ax.set_xlim(begin - pd.Timedelta(hours=6), finish + pd.Timedelta(hours=6))
                ax.set_title(f'({chr(97 + index)}) {start[:4]}—{end[:4]}', loc='left')
                ax.text(1., 1.055, f'真实峰 {hp.observed_peak_date} / {hp.observed_peak:.1f}',
                        transform=ax.transAxes, ha='right', va='bottom', fontproperties=common.design.cjk(7.5))
                ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            else:
                ax.axhline(75, color='#B8B8B8', ls=':', lw=.55, zorder=0)
                ax.set_xlim(begin, finish)
                ax.set_title(f'({chr(97 + index)}) {start}—{end}', loc='left')
                ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            panels.append(dict(fold=fold, data_start=valid_begin.strftime('%Y-%m-%d'),
                data_end=valid_end.strftime('%Y-%m-%d'), days_plotted=int(mask.sum()),
                seed_arms=PLOT_ARMS, seeds=SEEDS, deterministic_B0_curves=1,
                B0_has_no_seed_band=True, band='all three seed min/max; not CI',
                complete_fold=not zoom, no_favourable_date_selection=True))
        axes[-1].set_xlabel('日期（月-日）' if zoom else '日期', fontproperties=common.design.cjk(8))
        fig.legend(handles=curve_legend(), loc='upper center', bbox_to_anchor=(.54, .985),
                   ncol=4, prop=common.design.cjk(7.), handlelength=2.1, columnspacing=1.1)
        fig.text(.54, .025, '同日估计；L56/KP为三seed均值与范围（非置信区间）；B0单次。',
                 ha='center', fontproperties=common.design.cjk(6.5))
        name = ('Fig01_每折最高过程_B0与全部三个种子' if zoom
                else 'Fig02_三个时间折完整1089日_B0与均值范围')
        made, record = common.save_figure(fig, name, panels)
        paths += made
        records.append(record)
    return paths, records


def paired_figure(pooled, base_pooled):
    fields = [('rmse_all', '整体RMSE / (μg·m⁻³)'), ('rmse_high', '高值日RMSE / (μg·m⁻³)'),
              ('rmse_clean', '普通日RMSE / (μg·m⁻³)'), ('weighted_timing_cost', '含漏报峰时 / 天')]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_MM / 25.4, 4.8))
    fig.subplots_adjust(left=.10, right=.985, bottom=.19, top=.935, hspace=.54, wspace=.35)
    markers, jitter, panels = ['o', 's', '^'], [-.17, 0., .17], []
    labels = [CODE[a] for a in ARMS]
    for index, (ax, (name, title)) in enumerate(zip(axes.flat, fields)):
        common.design.axes_style(ax)
        data = np.stack([pooled[pooled.arm.eq(a)].set_index('seed').loc[SEEDS, name].to_numpy(float) for a in ARMS])
        assert data.shape == (9, 3) and np.isfinite(data).all()
        ref = float(base_pooled.iloc[0][name])
        ax.axhline(ref, color=BASE_COLOR, ls=BASE_LINE, lw=.8, zorder=0)
        for si, seed in enumerate(SEEDS):
            ax.plot(np.arange(9) + jitter[si], data[:, si], color='#C6C6C6', lw=.6, zorder=1)
        for ai, arm in enumerate(ARMS):
            for si, seed in enumerate(SEEDS):
                ax.scatter(ai + jitter[si], data[ai, si], marker=markers[si], s=14,
                           facecolors=COLOR[arm], edgecolors='white', lw=.3, zorder=3)
            ax.plot([ai - .29, ai + .29], [data[ai].mean()] * 2, color=COLOR[arm], lw=1.3, zorder=4)
        ax.set_xlim(-.45, 8.45)
        ax.set_xticks(range(9), labels, fontproperties=common.design.cjk(6.5))
        ax.set_title(f'({chr(97 + index)}) {title}', loc='left', fontproperties=common.design.cjk(7.4))
        ax.margins(y=.20)
        panels.append(dict(metric=name, seeds=SEEDS, arms=ARMS,
            source='per-seed three-fold pooled_metrics.csv', per_seed_days=1089,
            horizontal_reference_B0=ref, deterministic_B0_count=1, paired_by='seed',
            horizontal_bar='mean of three seed metrics', never_computed_from_mean_trajectory=True))
    handles = [Line2D([], [], color='#444444', marker=m, ms=3.5, ls='None', label=f'seed {s}') for s, m in zip(SEEDS, markers)]
    handles += [Line2D([], [], color=BASE_COLOR, ls=BASE_LINE, lw=.8, label='B0（单次）')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .065), ncol=4,
               prop=common.design.cjk(6.8), columnspacing=1.4, handlelength=1.6)
    fig.text(.54, .020, '同日估计；点为各seed池化指标，短横为均值；虚线为单次B0。',
             ha='center', fontproperties=common.design.cjk(6.5))
    return common.save_figure(fig, 'Fig03_九方案三个种子池化指标_附单次B0', panels)


def add_matched_mae(pooled, base_pooled, means):
    # Frozen runner stores sufficient statistics, not this derived column.
    # Derive each seed first; do not divide three-seed mean statistics.
    for table in [pooled, base_pooled]:
        derived = table.matched_peak_time_absolute_error_sum / table.n_matched_events.replace(0, np.nan)
        if 'matched_peak_time_mae' in table:
            np.testing.assert_allclose(table.matched_peak_time_mae, derived, equal_nan=True, rtol=1e-12, atol=1e-10)
        else:
            table['matched_peak_time_mae'] = derived
        table['matched_peak_time_mae_derived_from_saved_counts'] = True
    result = means.copy()
    result['matched_peak_time_mae'] = result.arm.map(pooled.groupby('arm').matched_peak_time_mae.mean())
    result['matched_peak_time_mae_derived_mean_of_seed_ratios'] = True
    return result


CHEM = ['NO2', 'DI', 'RI']
SIGNS = dict(zip(CHEM, [1., -1., 1.]))
COEFFICIENTS = ['alphaD', 'alphaR', 'gamma0', 'background'] + [
    prefix + name for prefix in ['chem_', 'context_', 'pair_'] for name in CHEM]
TERMS = ['expert_correction', 'additive_intercept', 'background_main'] + [
    prefix + name for prefix in ['chemical_main_', 'context_', 'pair_'] for name in CHEM]
GATE_KEYS = ['primary_passed_all_three', 'stable_beyond_spatial_base_all_three',
             'stable_beyond_C_all_three', 'all_nine_peak_cases_aligned', 'training_screen_repaired']


def validate_contributions(contributions, coefficients, daily_diff, coefficient_diff, daily):
    assert len(contributions) == 13068 and len(coefficients) == 36
    assert len(daily_diff) == 3267 and len(coefficient_diff) == 9
    for table in [contributions, coefficients, daily_diff, coefficient_diff]:
        table['fold'] = table.fold.astype(str)
    for table in [contributions, daily_diff]:
        table['date'] = pd.to_datetime(table.date)
        assert (table.date <= CAP).all()
    assert not contributions.duplicated(['seed', 'fold', 'arm', 'date']).any()
    assert not coefficients.duplicated(['seed', 'fold', 'arm']).any()
    assert set(coefficients.arm) == set(NEW_ARMS) and set(coefficients.seed) == set(SEEDS)
    assert (pd.to_datetime(coefficients.last_meta_date) <= CAP).all()
    assert coefficients.groupby('fold').meta_rows.unique().map(lambda a: len(a) == 1).all()
    assert coefficients.groupby('fold').meta_rows.first().to_dict() == {'2018': 358, '2019': 723, '2020': 1089}
    assert coefficients.accepted.map(common.truth).all() and coefficients.optimizer_success.map(common.truth).all()
    assert (coefficients.KKT_Linf <= coefficients.KKT_limit).all()
    assert ((coefficients[['alphaD', 'alphaR']] >= -1e-9).all().all()
            and (coefficients.alphaD + coefficients.alphaR <= 1 + 1e-9).all())
    scales = ['s', 'b_scale'] + ['old_scale_' + c for c in CHEM] + ['kappa_scale_' + c for c in CHEM]
    assert (coefficients[scales] > 0).all().all()
    np.testing.assert_allclose(coefficients.objective,
        coefficients.mse + coefficients.ridge_term + coefficients.sign_penalty, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(coefficients.ridge_term,
        .01 * (coefficients[COEFFICIENTS[3:]] ** 2).sum(axis=1), rtol=1e-12, atol=1e-10)
    assert (coefficients[coefficients.arm.ne(PRIMARY)].sign_penalty == 0).all()
    context_cols, pair_cols = ['context_' + c for c in CHEM], ['pair_' + c for c in CHEM]
    assert np.allclose(coefficients[coefficients.arm.eq('S_scale')][context_cols + pair_cols], 0)
    assert np.allclose(coefficients[coefficients.arm.eq('I_context')][pair_cols], 0)

    m = contributions.merge(coefficients, on=['seed', 'fold', 'arm'], suffixes=('', '_coef'), validate='many_to_one')
    close = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-8)
    close(m.b_z, (m.b0 - m.b_mean) / m.b_scale)
    close(m.expert_correction, m.alphaD * (m.pD - m.b0) + m.alphaR * (m.pR - m.b0))
    close(m.additive_intercept, m.s * m.gamma0)
    close(m.background_main, m.s * m.b_z * m.background)
    for name in CHEM:
        # Contribution names overlap context/pair coefficient names after merge.
        context_beta, pair_beta = m['context_' + name + '_coef'], m['pair_' + name + '_coef']
        close(m['kappa_z_' + name], (m['kappa_' + name] - m['kappa_mean_' + name]) / m['kappa_scale_' + name])
        close(m['chemical_main_' + name], m.s * m['z_' + name] * m['chem_' + name])
        close(m['context_' + name], m.s * m.b_z * m['z_' + name] * context_beta)
        close(m['pair_' + name], m.s * m['kappa_z_' + name] * pair_beta)
        close(m['conditional_slope_' + name], m['chem_' + name] + context_beta * m.b_z)
        close(m['explicit_raw_derivative_' + name], m.s / m['old_scale_' + name] * m['conditional_slope_' + name])
    close(contributions.b0 + contributions[TERMS].sum(axis=1), contributions.unclipped_prediction)
    close(np.maximum(contributions.unclipped_prediction, 0), contributions.predicted_pm25)
    fields = ['observed_pm25', 'predicted_pm25']
    left = contributions.set_index(['seed', 'fold', 'arm', 'date'])[fields].sort_index()
    right = daily[daily.arm.isin(NEW_ARMS)].set_index(['seed', 'fold', 'arm', 'date'])[fields].sort_index()
    pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=1e-12, atol=1e-10)
    k = contributions[contributions.arm.eq('K_pair_context')].set_index(['seed', 'fold', 'date']).sort_index()
    kp = contributions[contributions.arm.eq(PRIMARY)].set_index(['seed', 'fold', 'date']).sort_index()
    dd = daily_diff.set_index(['seed', 'fold', 'date']).sort_index()
    assert k.index.equals(kp.index) and k.index.equals(dd.index)
    for col in TERMS + ['unclipped_prediction', 'predicted_pm25']:
        close(kp[col] - k[col], dd['KP_minus_K_' + col])
    close(dd[['KP_minus_K_' + t for t in TERMS]].sum(axis=1), dd.KP_minus_K_unclipped_prediction)
    ck = coefficients[coefficients.arm.eq('K_pair_context')].set_index(['seed', 'fold']).sort_index()
    cp = coefficients[coefficients.arm.eq(PRIMARY)].set_index(['seed', 'fold']).sort_index()
    cd = coefficient_diff.set_index(['seed', 'fold']).sort_index()
    assert ck.index.equals(cp.index) and ck.index.equals(cd.index)
    for col in COEFFICIENTS + ['objective', 'mse', 'ridge_term', 'sign_penalty']:
        close(cp[col] - ck[col], cd['KP_minus_K_' + col])
        close(cp[col], cd['KP_' + col]); close(ck[col], cd['K_' + col])
    slope_rows = []
    for (seed, fold, arm), ff in contributions.groupby(['seed', 'fold', 'arm'], sort=False):
        for name in CHEM:
            slope, raw = ff['conditional_slope_' + name], ff['explicit_raw_derivative_' + name]
            slope_rows.append(dict(seed=int(seed), fold=fold, arm=arm, chemical=name, n=len(ff),
                min_standardized_slope=float(slope.min()), max_standardized_slope=float(slope.max()),
                mean_standardized_slope=float(slope.mean()), sign_violation_count=int((slope * SIGNS[name] < 0).sum()),
                sign_violation_fraction=float((slope * SIGNS[name] < 0).mean()),
                min_explicit_raw_derivative=float(raw.min()), max_explicit_raw_derivative=float(raw.max()),
                scope='explicit term only; fixed b, kappa and expert outputs; not total model derivative'))
    return pd.DataFrame(slope_rows), dict(all_13068_component_sums_checked=True,
        all_3267_KP_K_differences_checked=True, all_36_coefficients_and_own_scales_checked=True,
        explicit_conditional_derivatives_recomputed=True, new_fits=0, model_loads=0)


def check_decision(metrics, pooled, base_pooled, decision):
    rows = []
    five = ['rmse_all', 'rmse_high', 'rmse_clean', 'n_missed_events', 'n_false_predicted_events']
    for seed in SEEDS:
        tab = pooled[pooled.seed.eq(seed)].set_index('arm')
        p, d, c, b = tab.loc[PRIMARY], tab.loc['L56_local'], tab.loc['C_oof_simplex'], base_pooled.iloc[0]
        pf = metrics[metrics.seed.eq(seed) & metrics.arm.eq(PRIMARY)].set_index('fold')
        df = metrics[metrics.seed.eq(seed) & metrics.arm.eq('L56_local')].set_index('fold')
        req = {key + '_not_more': bool(p[key] <= d[key]) for key in five + [
            'matched_peak_time_absolute_error_sum', 'event_peak_amplitude_rmse']}
        req.update(weighted_timing_lower=bool(p.weighted_timing_cost < d.weighted_timing_cost),
            timing_lower_in_two_folds=bool((pf.weighted_timing_cost < df.weighted_timing_cost).sum() >= 2))
        br, cr = ({key + '_not_more': bool(p[key] <= ref[key]) for key in five} for ref in [b, c])
        peaks = bool((pf.highest_event_matched.map(common.truth) & pf.highest_event_offset_days.eq(0)
                      & pf.maximum_prediction_date.eq(pf.peak_date)).all())
        original = next(row for row in decision['results'] if row['seed'] == seed)
        assert req == original['requirements'] and br == original['B0_requirements'] and cr == original['C_requirements']
        assert all(req.values()) == original['primary_passed'] and all(br.values()) == original['stable_beyond_B0']
        assert all(cr.values()) == original['stable_beyond_C'] and peaks == original['all_three_highest_processes_aligned']
        rows.append(dict(seed=seed, D_gate=all(req.values()), B0_gate=all(br.values()), C_gate=all(cr.values()),
            all_three_highest_processes_aligned=peaks, complete_repair=all(req.values()) and all(br.values()) and all(cr.values()) and peaks,
            **{'D_' + k: v for k, v in req.items()}, **{'B0_' + k: v for k, v in br.items()}, **{'C_' + k: v for k, v in cr.items()}))
    gates = pd.DataFrame(rows)
    for key, col in zip(GATE_KEYS, ['D_gate', 'B0_gate', 'C_gate', 'all_three_highest_processes_aligned', 'complete_repair']):
        assert bool(gates[col].all()) == decision[key]
    return gates


def local_tail_tables(daily, base_daily, contributions):
    ref = base_daily[['fold', 'date', 'observed_pm25', 'predicted_pm25']].rename(
        columns={'predicted_pm25': 'B0_pm25'}).copy()
    ref['observed_local_residual_y_minus_B0'] = ref.observed_pm25 - ref.B0_pm25
    ref['diagnostic_group'] = np.select([ref.observed_local_residual_y_minus_B0 > 25,
        ref.observed_local_residual_y_minus_B0 < -25], ['positive_gt25', 'negative_lt_minus25'], default='other')
    ref = ref[ref.diagnostic_group.ne('other')].copy()
    pp = daily[['seed', 'fold', 'arm', 'date', 'observed_pm25', 'predicted_pm25']].merge(
        ref, on=['fold', 'date', 'observed_pm25'], validate='many_to_one')
    pp['prediction_error_pred_minus_y'] = pp.predicted_pm25 - pp.observed_pm25
    pp['underestimated'] = pp.predicted_pm25 < pp.observed_pm25
    extra = contributions.drop(columns=['observed_pm25', 'predicted_pm25']).copy()
    pp = pp.merge(extra, on=['seed', 'fold', 'arm', 'date'], how='left', validate='one_to_one')
    pp['new_component_values_available'] = pp.arm.isin(NEW_ARMS)
    for row in ref.itertuples(index=False):
        take = pp[pp.fold.eq(row.fold) & pp.date.eq(row.date)]
        assert len(take) == len(ARMS) * len(SEEDS) and set(take.arm) == set(ARMS)
    assert pp[pp.new_component_values_available][TERMS].notna().all().all()
    assert pp[~pp.new_component_values_available][TERMS].isna().all().all()
    summaries = []
    for (group, arm, seed), ff in pp.groupby(['diagnostic_group', 'arm', 'seed'], sort=False):
        e = ff.prediction_error_pred_minus_y.to_numpy(float)
        summaries.append(dict(diagnostic_group=group, arm=arm, seed=int(seed), n_days=len(ff),
            rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(abs(e))), bias=float(np.mean(e)),
            underestimation_fraction=float(np.mean(e < 0)), overestimation_fraction=float(np.mean(e > 0)),
            equality_fraction=float(np.mean(e == 0)), diagnostic_only_no_inference_gate=True))
    metrics = pd.DataFrame(summaries)
    assert len(metrics) == len(ARMS) * len(SEEDS) * 2
    means = metrics.groupby(['diagnostic_group', 'arm'], sort=False).agg(
        n_days=('n_days', 'first'), n_seeds=('seed', 'size'), rmse=('rmse', 'mean'),
        mae=('mae', 'mean'), bias=('bias', 'mean'), underestimation_fraction=('underestimation_fraction', 'mean'),
        overestimation_fraction=('overestimation_fraction', 'mean'), equality_fraction=('equality_fraction', 'mean')).reset_index()
    assert means.n_seeds.eq(3).all()
    base_rows = []
    for group, ff in ref.groupby('diagnostic_group', sort=False):
        e = (ff.B0_pm25 - ff.observed_pm25).to_numpy(float)
        base_rows.append(dict(diagnostic_group=group, n_days=len(ff), rmse=float(np.sqrt(np.mean(e ** 2))),
            mae=float(np.mean(abs(e))), bias=float(np.mean(e)), underestimation_fraction=float(np.mean(e < 0)),
            B0_predictors=1, B0_seed_replications=0))
    base_metrics = pd.DataFrame(base_rows)
    positive = pp[pp.diagnostic_group.eq('positive_gt25')].copy()
    negative = pp[pp.diagnostic_group.eq('negative_lt_minus25')].copy()
    positive_days = int(ref.diagnostic_group.eq('positive_gt25').sum())
    negative_days = int(ref.diagnostic_group.eq('negative_lt_minus25').sum())
    receipt = dict(positive_rule='reference_y - floor0_B0 > 25', negative_rule='reference_y - floor0_B0 < -25',
        positive_days=positive_days, negative_days=negative_days, positive_model_rows=len(positive), negative_model_rows=len(negative),
        prior_expected_positive_days=8, prior_expected_negative_days=12,
        equals_prior_counts=positive_days == 8 and negative_days == 12,
        all_matching_dates_retained=True, all_nine_arms_all_three_seeds=True,
        B0_is_floor0_final_reference_rule=True, raw_neighbor_mean_floor_equivalence_not_inferred_from_missing_inputs=True,
        no_tail_date_selection=True, diagnostic_only=True, no_inference_gate=True, no_model_selection=True,
        component_sources='new S/I/K/KP contributions only; cached arm unavailable components kept missing')
    return positive, negative, metrics, means, ref, base_metrics, receipt


def write_note(means, base_pooled, highest_compact, base_highest, decision, gates, tail_means, tail_base, tail_receipt):
    conclusion = ('本轮KP未通过预先固定的修复判据，拒绝采用该方案。继续保留此前C作为当前主参考；'
                  '本轮主方案仍为KP，不能事后把C的成绩改写为本轮成功。'
                  if not decision['training_screen_repaired'] else
                  '本轮达到固定训练期筛选判据，仍属于反复查看历史折的探索结果，不自动采用。')
    lines = ['# 区域背景、化学条件与邻城配对校正', '', conclusion, '',
        '同日浓度估计。固定三个历史时间折与三个seed；复用上轮全部五方案和同一批合法时间OOF输入。'
        '修复运行完成36个低维凸优化问题，每个问题一次固定SLSQP；没有新增树、GAN或专家重拟合。', '',
        '首次运行的三个seed均在第一次优化完成后，因结果记录字典重复关键字而中断，未保存模型、未collect或评分。'
        '原源码与目录保留；修复仅删除重复记录参数、改输出路径并保存修复来源，科学数据、模型、目标、参数与门槛不变。'
        '调用账目为此前3次中断加修复后36次完成，累计39次优化调用。修复运行内没有静默重启；'
        '这属于记录包装故障恢复，不能算新方法或根据成绩择优重跑。', '',
        '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配MAE/天|漏报/54|误报过程|事件幅度RMSE|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    lines.append('|B0 邻城均值（单次）|' + '|'.join(common.fmt(base_pooled.iloc[0][k]) for k in FIELDS) + '|')
    for arm in ARMS:
        rr = means[means.arm.eq(arm)].iloc[0]
        lines.append('|' + LABEL[arm] + '|' + '|'.join(common.fmt(rr[k]) for k in FIELDS) + '|')
    lines += ['', '浓度误差单位μg·m⁻³。各seed先池化三个时间折，再平均三个seed的指标；'
        '匹配MAE先用每seed绝对峰时和/匹配数派生，再平均。B0只算一个确定性预测器。'
        '图中的三seed均值曲线和最小—最大范围只用于展示，范围不是置信区间，曲线评分不冒充seed指标均值。', '',
        '|seed|KP对L56九项|KP对B0五项|KP对C五项|三个最高过程与年度最大日全对齐|完整修复|',
        '|---|---|---|---|---|---|']
    yes = lambda v: '通过' if v else '未通过'
    for row in gates.itertuples(index=False):
        lines.append(f'|{row.seed}|{yes(row.D_gate)}|{yes(row.B0_gate)}|{yes(row.C_gate)}|'
                     f'{yes(row.all_three_highest_processes_aligned)}|{yes(row.complete_repair)}|')
    lines += ['', '三个seed全通过：' + '；'.join(f'{k}={decision[k]}' for k in GATE_KEYS) + '。'
        '主方案预先固定KP；全部四部分同时通过才满足本轮训练期修复标准，不事后换方案或自动采用。', '',
        'L56九项为整体/高值/普通RMSE、漏报、误报、匹配绝对峰时和、事件幅度RMSE不增，'
        '含漏报峰时严格下降且至少两个折下降。B0和同seed C的强对照各要求三类RMSE、漏报与误报五项不增。'
        '最高峰门槛另外要求九个最高过程匹配偏差为0且预测年度最大日等于参考最大日。', '',
        '## 分解链与边界', '',
        'b为另外两城当天PM均值经floor0；D/R为原冻结专家。s、化学差z以及合法OOF行完全沿用上轮；'
        '每折合法OOF行358/723/1089，训练内计算新增b和κ的均值/尺度。没有新增信息源或读取评价标签拟合。', '',
        'S在原A的显式末端校正中加入自由背景主效应b_z；I再加入b_z·z三个条件交互；'
        'K再加入三个配对项κ_j=(PM₁−PM₂)(chem₁,j−chem₂,j)/4，按本折OOF统计量标准化；'
        'KP与K同式，仅多条件软先验。κ在两座邻城连同其化学值一起交换时不变，表示两个邻城PM和化学配对的统计量，'
        '不是新增独立观测、物理通量或来源解析。背景/交互/配对/软约束分别按A→S→I→K→KP检查，不能只凭KP相对L56变化归因。', '',
        '新增参数量S/I/K/KP分别7/10/13/13；αD、αR非负且和≤1，截距不惩罚；'
        '背景、化学主项、交互和配对系数统一0.01岭惩罚。拟合未截断输出的自然平方误差，推理仅floor0，'
        '没有峰日抬高、时间平移或真实类别路由。交互与配对是标准低容量表征，不宣称新算法。', '',
        'KP在训练OOF背景状态上，对显式项条件斜率γ_j+δ_j·b_z施加η=0.2平方hinge偏好（NO₂正、DI负、RI正）。'
        '报告同时保存条件斜率、其s/旧化学尺度换算后的显式导数及训练/评价违反比例。'
        '这是固定背景、配对项和专家输出时的显式项偏导；实际专家仍依赖化学输入，不是总预测的全局单调或质量守恒。'
        '该对象与交底书GAN生成样本的边际协方差约束不同，当前软先验无收益不能否定原GAN物化约束。RI=NO₂+MDA8仍有时间口径代理局限。', '',
        '## 固定最高参考过程', '',
        '每折固定最高参考污染过程起止前后5天，不按预测表现选窗。图仅画B0/L56/KP；表保留全部九方案。'
        '偏差顺序为seed42／2026／3407。', '',
        '|折|方案|参考峰日|参考峰值|真峰日预测|匹配峰日偏差/天|', '|---|---|---|---:|---:|---|']
    for fold, _, _ in FOLDS:
        br = base_highest[base_highest.fold.eq(fold)].iloc[0]
        lines.append(f'|{fold}|B0（单次）|{br.observed_peak_date}|{br.observed_peak:.1f}|'
                     f'{br.prediction_at_observed_peak:.1f}|{common.offset(br.matched_offset_days, br.matched)}|')
        for row in highest_compact[highest_compact.fold.eq(fold)].itertuples(index=False):
            lines.append(f'|{fold}|{CODE[row.arm]}|{row.observed_peak_date}|{row.observed_peak:.1f}|'
                         f'{row.true_peak_day_prediction_mean:.1f}|{row.matched_offset_seed_order}|')
    lines += ['', '全部81个最高过程（逐seed匹配日期、幅度、真峰日预测与年度最大日）、1458条事件、29403条预测均保留；'
        'B0另存3个最高过程、54条事件、1089条预测，不复制seed。新增36组参数、13068条逐项贡献、'
        'K/KP的3267条逐日差与9组参数差全部保存；不能仅因KP个别指标优于K就宣布物化有效。', '',
        '## 全部局地偏离日诊断', '',
        f'按参考标签相对B0的残差固定分层：r>25共{tail_receipt["positive_days"]}日，'
        f'r<−25共{tail_receipt["negative_days"]}日。全部日期、九方案和三个seed均保留，'
        '不是只看2019最高日；本分层只能用于事后诊断，不能用作推理门控或重新选模型。'
        '以下为各seed分层指标的均值；B0单次，误差定义pred−y。', '',
        '|方案|正尾RMSE|正尾bias|正尾低估比例|负尾RMSE|负尾bias|负尾低估比例|',
        '|---|---:|---:|---:|---:|---:|---:|']
    def tail_line(name, pp, nn):
        return (f'|{name}|{pp.rmse:.2f}|{pp.bias:.2f}|{pp.underestimation_fraction:.1%}|'
                f'{nn.rmse:.2f}|{nn.bias:.2f}|{nn.underestimation_fraction:.1%}|')
    lines.append(tail_line('B0（单次）', tail_base[tail_base.diagnostic_group.eq('positive_gt25')].iloc[0],
        tail_base[tail_base.diagnostic_group.eq('negative_lt_minus25')].iloc[0]))
    for arm in ARMS:
        ss = tail_means[tail_means.arm.eq(arm)]
        lines.append(tail_line(CODE[arm], ss[ss.diagnostic_group.eq('positive_gt25')].iloc[0],
            ss[ss.diagnostic_group.eq('negative_lt_minus25')].iloc[0]))
    lines += ['', '逐日表同时保存参考值、B0、残差、预测、误差及可用的新方案贡献；'
        '缓存方案没有本轮贡献时保留缺失，不补零冒充。阈值应用于固定floor0后的B0，'
        '未因与旧rawmean分层计数不同而删除日期；计数核验单独记录。', '', '每seed的未通过项：', '']
    for row in decision['results']:
        parts = []
        for label, key in [('L56', 'requirements'), ('B0', 'B0_requirements'), ('C', 'C_requirements')]:
            fail = [k for k, passed in row[key].items() if not passed]
            parts.append(label + '：' + ('、'.join(fail) if fail else '全部通过'))
        lines.append(f'- seed {row["seed"]}；' + '；'.join(parts) + '。')
    lines += ['', '“观测”“真实”指用户最终数据表参考标签；上游CTGAN缺逐单元格来源标记，不能逐值认证原始实测。'
        '已知原邻城负值沿原协议保留，κ或残差极端不能直接解释为物理局地排放。', '',
        '当前为用户确认的同日估计，不能称提前一天预报。历史时间折已反复查看，属于探索；'
        '较早OOF专家与最终专家的训练量和年份仍有差异，当前结构不保证消除漂移。'
        '本轮不读2021-02-21后数值及外层测试；既有GAN资产保留但无新GAN训练。'
        '报告只读完成后的CSV/JSON复算，不加载模型或拟合，模型与输入的独立审计另行保留。', '']
    (REPORT / '本轮结论.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    assert not REPORT.exists(), 'Never overwrite delivered reports.'
    audit = json.loads(track(AUDIT).read_text(encoding='utf-8-sig'))
    assert audit.get('verified') is True, 'Independent audit must be verified before reporting.'
    repair = json.loads(track(REPAIR_HISTORY).read_text(encoding='utf-8-sig'))
    assert repair['occurred'] is True and repair['completed_optimizer_calls_before_interruption'] == 3
    assert repair['models_saved'] == repair['metric_evaluations'] == 0
    assert repair['result_based_selection'] is False
    assert repair['scientific_inputs_objective_prior_solver_and_gates_unchanged'] is True
    assert repair['repaired_completed_problems_planned'] == 36 and repair['total_optimizer_calls_if_completed'] == 39
    complete, decision = read('run_complete.json'), read('screening_decision.json')
    protocol, prepared = read('protocol_before_training.json')['protocol'], read('prepared.json')
    assert complete['completed'] is True and complete['primary'] == decision['primary'] == protocol['primary'] == PRIMARY
    assert complete['actual_optimization_problems'] == 36
    assert complete['prior_interrupted_optimizer_calls'] == 3 and complete['total_optimizer_calls_including_interrupted'] == 39
    assert complete['new_tree_fits'] == complete['new_GAN_fits'] == complete['expert_refits'] == 0
    assert complete['cached_seed_arms'] == 5 and complete['maximum_numeric_date'] == '2021-02-21'
    assert complete['old_internal_validation_read'] is False and complete['outer_evaluation'] is False
    assert complete['final_problem_solved'] is False and complete['adopted'] is False
    assert protocol['arms'] == ARMS and protocol['seeds'] == SEEDS and prepared['completed'] is True
    for key in GATE_KEYS:
        assert complete[key] == decision[key]
    metrics, events, daily = csv('fold_metrics.csv'), csv('event_metrics.csv'), csv('all_daily_predictions.csv')
    pooled, supplied_means, inventory = csv('pooled_metrics.csv'), csv('three_seed_means.csv'), csv('fit_inventory.csv')
    base_metrics, base_events = csv('B0_fold_metrics.csv'), csv('B0_all54events.csv')
    base_daily, base_pooled = csv('B0_all1089days.csv'), csv('B0_pooled_one_predictor.csv')
    coefficients, contributions = csv('context_pair_meta_coefficients.csv'), csv('context_pair_output_contributions.csv')
    daily_diff, coefficient_diff = csv('KP_K_daily_difference.csv'), csv('KP_K_coefficient_difference.csv')
    comparisons = csv('all_models_vs_B0_and_C.csv')
    assert len(inventory) == 81 and inventory.actual_optimization_problems.sum() == 36
    assert inventory.cached_control.map(common.truth).sum() == 45 and len(comparisons) == 27
    original_pooled, original_base_pooled = pooled.copy(), base_pooled.copy()
    means = add_matched_mae(pooled, base_pooled, supplied_means)
    frames, base_frames, checks = validate(metrics, events, daily, pooled, supplied_means,
                                          base_metrics, base_events, base_daily, base_pooled)
    slope_summary, component_checks = validate_contributions(contributions, coefficients, daily_diff, coefficient_diff, daily)
    gates = check_decision(metrics, pooled, base_pooled, decision)
    tail_positive, tail_negative, tail_metrics, tail_means, tail_ref, tail_base, tail_receipt = local_tail_tables(
        daily, base_daily, contributions)
    configure_helpers()
    groups, mean_curves = common.trajectory_tables(frames)
    highest_all, highest_compact = common.highest_tables(metrics, events)
    base_highest = base_highest_tables(base_metrics, base_events)
    assert len(highest_all) == 81 and len(highest_compact) == 27 and len(base_highest) == 3
    highest_contributions = contributions.merge(highest_all[['seed', 'fold', 'arm', 'observed_peak_date']],
        on=['seed', 'fold', 'arm'], validate='many_to_one')
    highest_contributions = highest_contributions[
        highest_contributions.date.eq(pd.to_datetime(highest_contributions.observed_peak_date))].copy()
    assert len(highest_contributions) == 36
    means_long = []
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        for field in FIELDS + ['bias_all', 'bias_high', 'bias_clean']:
            means_long.append(dict(arm=arm, metric=field, mean=float(group[field].mean()),
                sd=float(group[field].std(ddof=1)), n_seeds=3, complete_three_seeds=True,
                derived_from_counts=field == 'matched_peak_time_mae',
                scope='mean of per-seed three-fold pooled metrics; never score of mean curve'))
    REPORT.mkdir(); (REPORT / 'figures').mkdir()
    tables = [('all_fold_metrics.csv', metrics), ('all_event_metrics.csv', events),
        ('all_daily_predictions.csv', daily), ('all_seed_pooled_metrics.csv', original_pooled),
        ('all_seed_pooled_metrics_with_derived_MAE.csv', pooled), ('three_seed_means.csv', supplied_means),
        ('three_seed_means_from_runner_UNCHANGED.csv', supplied_means),
        ('three_seed_means_with_derived_MAE.csv', means), ('three_seed_means_sd_long.csv', pd.DataFrame(means_long)),
        ('highest_process_all81_cases.csv', highest_all), ('highest_process_twentyseven_group_summary.csv', highest_compact),
        ('B0_highest_process_all3_cases.csv', base_highest), ('B0_fold_metrics.csv', base_metrics),
        ('B0_all54events.csv', base_events), ('B0_all1089days.csv', base_daily), ('B0_pooled_one_predictor.csv', original_base_pooled),
        ('B0_pooled_one_predictor_with_derived_MAE.csv', base_pooled), ('all_fit_inventory.csv', inventory),
        ('context_pair_meta_coefficients.csv', coefficients), ('context_pair_output_contributions.csv', contributions),
        ('highest_process_all36_new_meta_contributions.csv', highest_contributions),
        ('explicit_conditional_slopes_evaluation_summary.csv', slope_summary),
        ('KP_K_daily_difference.csv', daily_diff), ('KP_K_coefficient_difference.csv', coefficient_diff),
        ('all_models_vs_B0_and_C.csv', comparisons), ('primary_gate_by_seed.csv', gates),
        ('local_positive_tail_all_arms_all_seeds.csv', tail_positive),
        ('local_negative_tail_all_arms_all_seeds.csv', tail_negative),
        ('local_tail_metrics_all_arms_all_seeds.csv', tail_metrics),
        ('local_tail_three_seed_means.csv', tail_means), ('local_tail_reference_all_dates.csv', tail_ref),
        ('local_tail_B0_single_predictor.csv', tail_base),
        ('mean_trajectory_plot_data_NOT_seed_metric_means.csv', mean_curves)]
    for name, table in tables:
        save(name, table)
    dump(REPORT / 'screening_decision_unchanged.json', decision)
    dump(REPORT / 'protocol_unchanged.json', protocol)
    dump(REPORT / 'independent_audit_receipt_unchanged.json', audit)
    dump(REPORT / 'execution_repair_history_unchanged.json', repair)
    dump(REPORT / 'local_tail_diagnostic_receipt.json', tail_receipt)
    common.design.style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7.5, 'axes.labelsize': 8., 'axes.titlesize': 7.8})
    paths, figure_records = trajectory_figures(groups, highest_compact, base_frames, base_highest)
    more_paths, record = paired_figure(pooled, base_pooled)
    paths += more_paths; figure_records.append(record)
    write_note(means, base_pooled, highest_compact, base_highest, decision, gates, tail_means, tail_base, tail_receipt)
    for source in [__file__, ROOT / 'report_shared_spatial_20261019.py', ROOT / 'report_epl_mlp_20261017.py',
                   ROOT / 'run_context_pair_correction_20261019.py',
                   ROOT / 'run_context_pair_correction_20261019_repaired.py', ROOT / 'context_pair_meta_models_20261019.py']:
        track(source)
    for path, digest in HASHES.items():
        assert sha(path) == digest, path
    dump(REPORT / 'report_source_hashes.json', HASHES)
    dump(REPORT / 'figure_manifest.json', dict(paths=paths, figures=figure_records,
        figure_count=3, total_axes=10, width_mm=WIDTH_MM, png_dpi=DPI, formats=['png', 'svg', 'pdf'],
        seeds=SEEDS, all_three_seeds=True, arms=ARMS, trajectory_seed_arms=PLOT_ARMS,
        trajectory_deterministic_baselines=['B0_spatial_mean'], B0_predictors=1, B0_seed_replications=0,
        paired_plot_arms=ARMS, task='user-confirmed same-day concentration estimation', primary=PRIMARY,
        date_ranges=[dict(fold=f, start=s, end=e) for f, s, e in FOLDS],
        maximum_numeric_date='2021-02-21', per_seed_days=1089, per_seed_true_events=54,
        band='L56/KP all-three-seed pointwise min/max; B0 has no band; not CI',
        metric_summary='mean of per-seed pooled metrics; matched MAE derived per seed then averaged',
        reference_label_provenance='Final user tables; upstream CTGAN per-cell provenance unavailable',
        physical_prior_scope='Explicit conditional slopes Gamma+Delta*b_z only with frozen b/kappa/expert outputs; not total-model derivative or patent GAN covariance',
        render_params=dict(chinese_font='SimSun', latin_font='Times New Roman', base_font_pt=7.5,
            legend_font_pt=7., svg_fonttype='path', pdf_fonttype=42, bbox_inches=None),
        data_hashes={p: h for p, h in HASHES.items() if Path(p).suffix in ['.csv', '.json']},
        no_date_shift=True, no_favourable_seed_selection=True, new_fits=0, model_loads=0,
        experiment_execution_accounting=dict(prior_interrupted_optimizer_calls=3,
            completed_repaired_problems=36, total_optimizer_calls=39, score_based_recovery=False),
        visual_QA='Inspect all rendered PNGs before delivery.'))
    dump(REPORT / 'report_receipt.json', dict(completed=True,
        time=datetime.now(timezone(timedelta(hours=8))).isoformat(), new_fits=0, model_loads=0,
        source_files=len(HASHES), figures=3, output_images=len(paths), metric_rows=81, event_rows=1458,
        daily_rows=29403, pooled_rows=27, highest_cases=81, B0_highest_cases=3, B0_predictors=1,
        B0_metric_rows=3, B0_event_rows=54, B0_daily_rows=1089, B0_pooled_rows=1,
        contribution_rows=13068, coefficient_rows=36, KP_K_daily_rows=3267, KP_K_coefficient_rows=9,
        complete_three_seeds=True, maximum_numeric_date='2021-02-21', checks=checks,
        component_checks=component_checks, primary=PRIMARY, **{k: bool(decision[k]) for k in GATE_KEYS},
        local_tail_diagnostic=tail_receipt, independent_audit_verified=True,
        actual_experiment_new_tree_fits=0, actual_experiment_new_GAN_fits=0, expert_refits=0,
        cached_seed_arms=5, actual_optimization_problems=36, optimizer_restarts=0,
        completed_repaired_optimization_problems=36, interrupted_before_result_packaging_calls=3,
        total_optimizer_calls_including_interrupted_original_run=39,
        original_interrupted_run_saved_models=0, original_interrupted_run_collected_or_scored=False,
        recovery_scope='duplicate receipt keyword/output path/source snapshot/accounting only; scientific protocol unchanged',
        recovery_is_score_based_selection=False,
        final_problem_solved=False, adopted=False))
    print(json.dumps(dict(completed=True, figures=3, paths=paths, report=str(REPORT.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()


