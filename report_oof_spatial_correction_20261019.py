"""Zero-fit reporting for the frozen temporal-OOF spatial correction screen.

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
OUT = ROOT / 'outputs/oof_spatial_correction_20261019'
REPORT = OUT / 'report'
CAP = pd.Timestamp('2021-02-21')
SEEDS = [42, 2026, 3407]
ARMS = ['L56_local', 'R59_shared_residual', 'C_oof_simplex',
        'A_oof_additive', 'P_oof_softphysics']
PRIMARY = 'P_oof_softphysics'
PLOT_ARMS = ['L56_local', PRIMARY]
FOLDS = [('2018', '2018-03-01', '2019-02-28'),
         ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
CODE = dict(zip(ARMS, ['L56', 'R59', 'C', 'A', 'P']))
LABEL = dict(zip(ARMS, ['L56 本地直接', 'R59 共享偏离', 'C 凸组合',
                      'A 显式校正', 'P 软先验']))
COLOR = dict(zip(ARMS, ['#999999', '#0072B2', '#009E73', '#9966A3', '#D55E00']))
LINE = dict(zip(ARMS, ['--', '-', ':', '--', '-.']))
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
        assert path.parent == OUT.resolve(), 'Only this study final outcomes may be read.'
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
    assert len(metrics) == 45 and len(events) == 810 and len(daily) == 16335
    assert len(pooled) == 15 and len(means) == 5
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
        fig.text(.54, .045, '同日估计；B0仅一条确定性曲线；L56/P为三seed均值与范围（非置信区间）。',
                 ha='center', fontproperties=common.design.cjk(6.5))
        fig.text(.54, .015, LABEL_NOTE, ha='center', fontproperties=common.design.cjk(6.3))
        name = ('Fig01_每折最高过程_B0与全部三个种子' if zoom
                else 'Fig02_三个时间折完整1089日_B0与均值范围')
        made, record = common.save_figure(fig, name, panels)
        paths += made
        records.append(record)
    return paths, records


def paired_figure(pooled, base_pooled):
    fields = [('rmse_all', '整体RMSE / (μg·m⁻³)'), ('rmse_high', '高值日RMSE / (μg·m⁻³)'),
              ('rmse_clean', '普通日RMSE / (μg·m⁻³)'), ('weighted_timing_cost', '含漏报峰时 / 天')]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_MM / 25.4, 4.45))
    fig.subplots_adjust(left=.10, right=.985, bottom=.22, top=.935, hspace=.54, wspace=.35)
    markers, jitter, panels = ['o', 's', '^'], [-.07, 0., .07], []
    labels = ['L56\n本地直接', 'R59\n共享偏离', 'C\n凸组合', 'A\n显式校正', 'P\n软先验']
    for index, (ax, (name, title)) in enumerate(zip(axes.flat, fields)):
        common.design.axes_style(ax)
        data = np.stack([pooled[pooled.arm.eq(a)].set_index('seed').loc[SEEDS, name].to_numpy(float) for a in ARMS])
        assert data.shape == (5, 3) and np.isfinite(data).all()
        ref = float(base_pooled.iloc[0][name])
        ax.axhline(ref, color=BASE_COLOR, ls=BASE_LINE, lw=.8, zorder=0)
        for si, seed in enumerate(SEEDS):
            ax.plot(np.arange(5) + jitter[si], data[:, si], color='#C6C6C6', lw=.6, zorder=1)
        for ai, arm in enumerate(ARMS):
            for si, seed in enumerate(SEEDS):
                ax.scatter(ai + jitter[si], data[ai, si], marker=markers[si], s=17,
                           facecolors=COLOR[arm], edgecolors='white', lw=.3, zorder=3)
            ax.plot([ai - .19, ai + .19], [data[ai].mean()] * 2, color=COLOR[arm], lw=1.3, zorder=4)
        ax.set_xlim(-.38, 4.38)
        ax.set_xticks(range(5), labels, fontproperties=common.design.cjk(6.5))
        ax.set_title(f'({chr(97 + index)}) {title}', loc='left', fontproperties=common.design.cjk(7.4))
        ax.margins(y=.20)
        panels.append(dict(metric=name, seeds=SEEDS, arms=ARMS,
            source='per-seed three-fold pooled_metrics.csv', per_seed_days=1089,
            horizontal_reference_B0=ref, deterministic_B0_count=1, paired_by='seed',
            horizontal_bar='mean of three seed metrics', never_computed_from_mean_trajectory=True))
    handles = [Line2D([], [], color='#444444', marker=m, ms=3.5, ls='None', label=f'seed {s}') for s, m in zip(SEEDS, markers)]
    handles += [Line2D([], [], color=BASE_COLOR, ls=BASE_LINE, lw=.8, label='B0（单次）')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .095), ncol=4,
               prop=common.design.cjk(6.8), columnspacing=1.4, handlelength=1.6)
    fig.text(.54, .055, '点为每seed池化指标，短横线为三seed指标均值；水平虚线为单次B0。',
             ha='center', fontproperties=common.design.cjk(6.6))
    fig.text(.54, .030, '同日浓度估计；P仅对显式化学增量加软符号偏好，不代表整体物理守恒。',
             ha='center', fontproperties=common.design.cjk(6.4))
    fig.text(.54, .010, LABEL_NOTE, ha='center', fontproperties=common.design.cjk(6.2))
    return common.save_figure(fig, 'Fig03_五方案三个种子池化指标_附单次B0', panels)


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


def validate_contributions(contributions, coefficients, daily_diff, coefficient_diff, daily):
    assert len(contributions) == 9801 and len(coefficients) == 27
    assert len(daily_diff) == 3267 and len(coefficient_diff) == 9
    for table in [contributions, coefficients, daily_diff, coefficient_diff]:
        table['fold'] = table.fold.astype(str)
    for table in [contributions, daily_diff]:
        table['date'] = pd.to_datetime(table.date)
        assert (table.date <= CAP).all()
    assert not contributions.duplicated(['seed', 'fold', 'arm', 'date']).any()
    assert not coefficients.duplicated(['seed', 'fold', 'arm']).any()
    assert set(coefficients.arm) == set(ARMS[2:]) and set(coefficients.seed) == set(SEEDS)
    assert (pd.to_datetime(coefficients.last_meta_date) <= CAP).all()
    assert coefficients.groupby('fold').meta_rows.unique().map(lambda a: len(a) == 1).all()
    assert coefficients.groupby('fold').meta_rows.first().to_dict() == {'2018': 358, '2019': 723, '2020': 1089}
    assert ((coefficients[['alphaD', 'alphaR']] >= -1e-9).all().all()
            and (coefficients.alphaD + coefficients.alphaR <= 1 + 1e-9).all())
    assert (coefficients[['s', 'scale_NO2', 'scale_DI', 'scale_RI']] > 0).all().all()
    assert coefficients.candidate_systems.sum() == 630 and coefficients.actual_lstsq_calls.sum() == 603
    terms = ['additive_intercept', 'additive_NO2', 'additive_DI', 'additive_RI']
    np.testing.assert_allclose(contributions[terms].sum(axis=1), contributions.additive_total, rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(contributions.b0 + contributions.expert_correction + contributions.additive_total,
                               contributions.unclipped_prediction, rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(np.maximum(contributions.unclipped_prediction, 0),
                               contributions.predicted_pm25, rtol=1e-12, atol=1e-8)
    fields = ['observed_pm25', 'predicted_pm25']
    left = contributions.set_index(['seed', 'fold', 'arm', 'date'])[fields].sort_index()
    right = daily[daily.arm.isin(ARMS[2:])].set_index(['seed', 'fold', 'arm', 'date'])[fields].sort_index()
    pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=1e-12, atol=1e-10)
    cc = contributions[contributions.arm.eq('C_oof_simplex')]
    assert np.allclose(cc.additive_total, 0) and np.allclose(cc[terms], 0)
    lower, upper = cc[['b0', 'pD', 'pR']].min(axis=1), cc[['b0', 'pD', 'pR']].max(axis=1)
    assert (cc.predicted_pm25 >= lower - 1e-8).all() and (cc.predicted_pm25 <= upper + 1e-8).all()
    a = contributions[contributions.arm.eq('A_oof_additive')].set_index(['seed', 'fold', 'date']).sort_index()
    p = contributions[contributions.arm.eq(PRIMARY)].set_index(['seed', 'fold', 'date']).sort_index()
    dd = daily_diff.set_index(['seed', 'fold', 'date']).sort_index()
    assert a.index.equals(p.index) and a.index.equals(dd.index)
    for col in ['expert_correction'] + terms + ['additive_total', 'unclipped_prediction', 'predicted_pm25']:
        np.testing.assert_allclose(p[col] - a[col], dd['P_minus_A_' + col], rtol=1e-12, atol=1e-8)
    return dict(all_9801_component_sums_checked=True, all_3267_A_P_differences_checked=True,
                all_C_predictions_within_expert_envelope=True,
                alpha_simplex_and_27_own_scalers_checked=True,
                seed_matched_MAE='derived from saved per-seed counts; means are means of ratios')


def main():
    assert not REPORT.exists(), 'Never overwrite delivered reports.'
    complete, decision = read('run_complete.json'), read('screening_decision.json')
    protocol = read('protocol_before_training.json')['protocol']
    source_design, meta_prepared = read('final_CAP_design_sources.json'), read('meta_inputs_prepared.json')
    assert complete['completed'] is True and complete['primary'] == decision['primary'] == protocol['primary'] == PRIMARY
    assert complete['actual_new_expert_tree_fits'] == 6 and complete['cached_final_experts'] == 18
    assert complete['actual_meta_problems'] == 27 and complete['candidate_LS_systems'] == 630
    assert complete['actual_lstsq_calls'] == 603
    assert complete['new_GAN_fits'] == complete['actual_final_expert_refits'] == 0
    assert complete['maximum_numeric_date'] == '2021-02-21'
    assert complete['old_internal_validation_read'] is False and complete['outer_evaluation'] is False
    assert complete['final_problem_solved'] is False and complete['adopted'] is False
    assert protocol['arms'] == ARMS and protocol['seeds'] == SEEDS
    for key in ['primary_passed_all_three', 'stable_beyond_spatial_base_all_three',
                'all_nine_peak_cases_aligned', 'training_screen_repaired']:
        assert decision[key] == complete[key]
    assert set(r['seed'] for r in decision['results']) == set(SEEDS)
    assert meta_prepared['completed'] is True and meta_prepared['meta_rows'] == [358, 723, 1089]
    metrics, events, daily = csv('fold_metrics.csv'), csv('event_metrics.csv'), csv('all_daily_predictions.csv')
    pooled, supplied_means, inventory = csv('pooled_metrics.csv'), csv('three_seed_means.csv'), csv('fit_inventory.csv')
    base_metrics, base_events = csv('B0_fold_metrics.csv'), csv('B0_all54events.csv')
    base_daily, base_pooled = csv('B0_all1089days.csv'), csv('B0_pooled_one_predictor.csv')
    coefficients, contributions = csv('meta_coefficients.csv'), csv('meta_output_contributions.csv')
    daily_diff, coefficient_diff = csv('A_P_daily_difference.csv'), csv('A_P_coefficient_difference.csv')
    comparisons = csv('all_models_vs_B0_per_seed.csv')
    assert len(inventory) == 45 and inventory.actual_meta_problems.sum() == 27
    assert inventory.cached_final_expert.map(common.truth).sum() == 18 and len(comparisons) == 15
    original_pooled, original_base_pooled = pooled.copy(), base_pooled.copy()
    means = add_matched_mae(pooled, base_pooled, supplied_means)
    frames, base_frames, checks = validate(metrics, events, daily, pooled, supplied_means,
                                           base_metrics, base_events, base_daily, base_pooled)
    component_checks = validate_contributions(contributions, coefficients, daily_diff, coefficient_diff, daily)
    configure_helpers()
    groups, mean_curves = common.trajectory_tables(frames)
    highest_all, highest_compact = common.highest_tables(metrics, events)
    base_highest = base_highest_tables(base_metrics, base_events)
    assert len(highest_all) == 45 and len(highest_compact) == 15 and len(base_highest) == 3
    highest_contributions = contributions.merge(highest_all[['seed', 'fold', 'arm', 'observed_peak_date']],
        on=['seed', 'fold', 'arm'], validate='many_to_one')
    highest_contributions = highest_contributions[
        highest_contributions.date.eq(pd.to_datetime(highest_contributions.observed_peak_date))].copy()
    assert len(highest_contributions) == 27
    means_long = []
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        for field in FIELDS + ['bias_all', 'bias_high', 'bias_clean']:
            means_long.append(dict(arm=arm, metric=field, mean=float(group[field].mean()),
                sd=float(group[field].std(ddof=1)), n_seeds=3, complete_three_seeds=True,
                derived_from_counts=field == 'matched_peak_time_mae',
                scope='mean of per-seed three-fold pooled metrics; never score of mean curve'))
    REPORT.mkdir()
    (REPORT / 'figures').mkdir()
    tables = [('all_fold_metrics.csv', metrics), ('all_event_metrics.csv', events),
        ('all_daily_predictions.csv', daily), ('all_seed_pooled_metrics.csv', original_pooled),
        ('all_seed_pooled_metrics_with_derived_MAE.csv', pooled),
        ('three_seed_means.csv', supplied_means),
        ('three_seed_means_from_runner_UNCHANGED.csv', supplied_means),
        ('three_seed_means_with_derived_MAE.csv', means), ('three_seed_means_sd_long.csv', pd.DataFrame(means_long)),
        ('highest_process_all45_cases.csv', highest_all), ('highest_process_fifteen_group_summary.csv', highest_compact),
        ('B0_highest_process_all3_cases.csv', base_highest), ('B0_fold_metrics.csv', base_metrics),
        ('B0_all54events.csv', base_events), ('B0_all1089days.csv', base_daily),
        ('B0_pooled_one_predictor.csv', original_base_pooled),
        ('B0_pooled_one_predictor_with_derived_MAE.csv', base_pooled),
        ('all_fit_inventory.csv', inventory), ('meta_coefficients.csv', coefficients),
        ('meta_output_contributions.csv', contributions), ('highest_process_all27_meta_contributions.csv', highest_contributions),
        ('A_P_daily_difference.csv', daily_diff), ('A_P_coefficient_difference.csv', coefficient_diff),
        ('all_models_vs_B0_per_seed.csv', comparisons),
        ('mean_trajectory_plot_data_NOT_seed_metric_means.csv', mean_curves)]
    for name, table in tables:
        save(name, table)
    dump(REPORT / 'screening_decision_unchanged.json', decision)
    dump(REPORT / 'OOF_design_sources_unchanged.json', source_design)
    common.design.style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7.5, 'axes.labelsize': 8., 'axes.titlesize': 7.8})
    paths, figure_records = trajectory_figures(groups, highest_compact, base_frames, base_highest)
    more_paths, record = paired_figure(pooled, base_pooled)
    paths += more_paths
    figure_records.append(record)
    def score(arm, field):
        return float(means[means.arm.eq(arm)].iloc[0][field])
    lines = ['# 时间OOF空间组合与显式化学校正', '',
        '同日浓度估计；固定三个seed（42、2026、3407）及三个历史折。'
        '新增6个2017起点专家树，复用18个最终专家；12条复用OOF专家流是这些缓存专家的子集，'
        '不另算拟合。完成27个小型元模型问题、630个候选检查，其中603次有自由变量的最小二乘求解；'
        'C的顶点检查不算新增最小二乘拟合。没有新增GAN或最终专家重拟合。', '',
        '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配MAE/天|漏报/54|误报过程|事件幅度RMSE|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    lines.append('|B0 邻城均值（单次）|' + '|'.join(common.fmt(base_pooled.iloc[0][k]) for k in FIELDS) + '|')
    for arm in ARMS:
        lines.append('|' + LABEL[arm] + '|' + '|'.join(common.fmt(score(arm, k)) for k in FIELDS) + '|')
    lines += ['', '浓度误差单位μg·m⁻³。每seed先池化三折，再求三个seed指标均值；'
        'B0是一次确定性计算，不是三个seed的平均。匹配MAE由保存的每seed绝对峰时误差和/匹配数派生，'
        '再平均三个比值；未用平均误差和除以平均匹配数替代。', '',
        '图1、2的L56/P为三seed逐日均值和最小—最大范围（非置信区间），B0只画一条曲线、没有seed范围。'
        '这些均值曲线只作展示，未把曲线评分冒充seed指标均值。全部45个最高过程、810条事件、16335条预测，'
        '以及独立B0的3个最高过程、54条事件、1089条预测均保留。', '',
        '“观测”“真实”指最终数据表参考标签；上游CTGAN没有逐单元格来源标记，不能逐值认证原始实测。', '',
        '## OOF来源与方法', '',
        'D为缓存L56本地直接专家，R为缓存R59共享残差专家；本轮没有改用本地残差专家。'
        '新增2017起点专家仅使用2017-02-21及以前训练，预测2017-03-01至2018-02-28；'
        '另接缓存2018/2019年度专家流，每条预测均由目标日期之前拟合的专家产生。'
        '各外层训练截止内合法OOF记录数为358/723/1089；统计量与标签均按各自训练截止截取，留7天空档。', '',
        '令b为floor0后的另外两城当天PM均值，dD=(D−b)/s、dR=(R−b)/s，'
        'z为目标城相对邻城均值的NO₂/DI/RI代理差，经本折合法OOF行标准化。'
        'C=b+s(αD·dD+αR·dR)，α≥0且αD+αR≤1；余下质量归b。'
        'A在C基础上联合学习显式末端增量s(γ0+γNO2·zNO2+γDI·zDI+γRI·zRI)。'
        'P与A同式，仅在训练目标增加η=0.2的软符号偏好（NO₂正、DI负、RI正）；两者物理项系数另有0.01岭惩罚，截距不惩罚。', '',
        'C→A同时加入截距与化学项，称末端加性校正，不能归因于某个单一物化机制。'
        'A→P才检验软先验。P预先固定为主方案，不因C或A更好而事后换主方案。'
        '元模型拟合原始仿射输出的平方误差，推理最终仅floor0；没有针对已知峰日手工加幅度。', '',
        'C只能处在b/D/R逐日凸包内，候选全低时不能恢复局地高峰。A/P显式项可以超出凸包，但不保证正确外推。'
        '虽然显式项之后没有新残差树，混合专家本身仍依赖化学输入，因此软符号不表示整体输出全局单调或物理守恒；'
        '它与交底书GAN生成样本的边际协方差约束也不是同一数学对象。RI使用NO₂+MDA8，仍有时段口径代理局限。', '',
        '全部27个元模型的α、γ0、γ、s、均值/尺度、活跃先验与KKT记录见meta_coefficients.csv；'
        '全部9801条b/专家修正/截距/三个化学贡献及floor前后输出见meta_output_contributions.csv。'
        'A-P逐日3267条和参数9组差分全部保存，不能仅因P某个指标好于A就宣称物化有效。', '',
        '## 三折最高参考过程', '',
        '每折窗口固定为最高参考过程起止前后5日；图仅画B0、L56及P，表保留全部五方案。'
        'seed偏差顺序42／2026／3407；漏报仍按事件匹配定义，不以窗口最大值替代。', '',
        '|时间折|方案|参考峰日|参考峰值|真峰日预测|峰日偏差/天|',
        '|---|---|---|---:|---:|---|']
    for fold, _, _ in FOLDS:
        br = base_highest[base_highest.fold.eq(fold)].iloc[0]
        lines.append(f'|{fold}|B0（单次）|{br.observed_peak_date}|{br.observed_peak:.1f}|'
                     f'{br.prediction_at_observed_peak:.1f}|{common.offset(br.matched_offset_days, br.matched)}|')
        for row in highest_compact[highest_compact.fold.eq(fold)].itertuples(index=False):
            lines.append(f'|{row.fold}|{CODE[row.arm]}|{row.observed_peak_date}|{row.observed_peak:.1f}|'
                         f'{row.true_peak_day_prediction_mean:.1f}|{row.matched_offset_seed_order}|')
    lines += ['', '逐seed最高峰的匹配日期/幅度、真峰日预测、全局最大日期与值均在highest_process_all45_cases.csv；'
        'B0另存3行，不复制seed。最高日全部27组元模型贡献也单独保留；没有只解释一个已知失败日。', '',
        '## 固定判据', '',
        '主门槛为P对同seed L56的原九项：整体/高值/普通RMSE、漏报、误报、匹配绝对峰时和及事件幅度RMSE不增，'
        '含漏报峰时严格下降且至少两折下降。另设对单次B0的稳定性检验：三类RMSE、漏报与误报在每seed均不增；'
        '独立峰门槛要求九个最高过程偏差0，且预测年度最大日期与参考最大日期相同。完整训练期修复须三部分全部通过。', '',
        f'原九项主门槛三个seed全通过：{"是" if decision["primary_passed_all_three"] else "否"}；'
        f'稳定优于B0：{"是" if decision["stable_beyond_spatial_base_all_three"] else "否"}；'
        f'九个最高过程及全局最大日期全对齐：{"是" if decision["all_nine_peak_cases_aligned"] else "否"}；'
        f'完整训练期修复判据：{"通过" if decision["training_screen_repaired"] else "未通过"}。'
        '不自动采用，不宣布最终问题解决。', '']
    for row in decision['results']:
        failed = [k for k, passed in row['requirements'].items() if not passed]
        base_failed = [k for k, passed in row['B0_requirements'].items() if not passed]
        lines.append(f'- seed {row["seed"]}：主门槛{"通过" if row["primary_passed"] else "未通过"}；'
            f'B0稳定性{"通过" if row["stable_beyond_B0"] else "未通过"}；'
            f'三个最高过程及全局最大日期全对齐：{"是" if row["all_three_highest_processes_aligned"] else "否"}。'
            + ('主门槛未通过项：' + '、'.join(failed) + '。' if failed else '')
            + ('B0未通过项：' + '、'.join(base_failed) + '。' if base_failed else ''))
    lines += ['', 'OOF专家训练期更早、样本更少，最终专家训练更充分且年份不同，误差关系和修正分布可能漂移；'
        'OOF权重不保证最终修正可靠，也不保证不增普通日误差或漏报。没有用最终评价标签重标定。', '',
        '本轮是用户确认的同日估计，不是提前一天预报；过去与邻城观测可用性按既定任务处理。'
        '所有历史折已反复查看，属于探索而非独立盲验证；不读2021-02-21以后数值或外层测试。'
        '本轮无新GAN；既有GAN/物化资产保留。报告只读完成后的CSV/JSON复算，不加载模型或拟合，不能替代独立模型审计。', '']
    (REPORT / '本轮结论.md').write_text('\n'.join(lines), encoding='utf-8')
    for source in [__file__, ROOT / 'report_shared_spatial_20261019.py', ROOT / 'report_epl_mlp_20261017.py']:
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
        band='L56/P all-three-seed pointwise min/max; B0 has no band; not CI',
        metric_summary='mean of per-seed pooled metrics; matched MAE derived per seed then averaged',
        reference_label_provenance='Final user tables; upstream CTGAN per-cell provenance unavailable',
        physical_prior_scope='Explicit Gamma chemical increment only; not global monotonicity or patent GAN covariance constraint',
        render_params=dict(chinese_font='SimSun', latin_font='Times New Roman', base_font_pt=7.5,
            legend_font_pt=7., svg_fonttype='path', pdf_fonttype=42, bbox_inches=None),
        data_hashes={p: h for p, h in HASHES.items() if Path(p).suffix in ['.csv', '.json']},
        no_date_shift=True, no_favourable_seed_selection=True, new_fits=0, model_loads=0,
        visual_QA='Inspect all rendered PNGs before delivery.'))
    dump(REPORT / 'report_receipt.json', dict(completed=True,
        time=datetime.now(timezone(timedelta(hours=8))).isoformat(), new_fits=0, model_loads=0,
        source_files=len(HASHES), figures=3, output_images=len(paths), metric_rows=45, event_rows=810,
        daily_rows=16335, pooled_rows=15, highest_cases=45, B0_highest_cases=3, B0_predictors=1,
        B0_metric_rows=3, B0_event_rows=54, B0_daily_rows=1089, B0_pooled_rows=1,
        contribution_rows=9801, coefficient_rows=27, A_P_daily_rows=3267, A_P_coefficient_rows=9,
        complete_three_seeds=True, maximum_numeric_date='2021-02-21', checks=checks,
        component_checks=component_checks, primary=PRIMARY,
        primary_passed_all_three=bool(decision['primary_passed_all_three']),
        stable_beyond_spatial_base_all_three=bool(decision['stable_beyond_spatial_base_all_three']),
        all_nine_peak_cases_aligned=bool(decision['all_nine_peak_cases_aligned']),
        training_screen_repaired=bool(decision['training_screen_repaired']),
        actual_experiment_new_expert_trees=6, cached_unique_final_experts=18,
        cached_OOF_streams_are_subset_not_new_fits=12, meta_problems=27,
        candidate_checks=630, actual_lstsq_calls=603, final_problem_solved=False, adopted=False))
    print(json.dumps(dict(completed=True, figures=3, paths=paths, report=str(REPORT.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
