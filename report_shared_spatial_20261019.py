"""Zero-fit report of the completed three-seed same-day shared-city screen.

Only capped final CSV/JSON outcomes are read. No model, feature bank, workbook,
old internal-validation result, or original raw data is loaded.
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
import report_epl_mlp_20261017 as design


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/shared_spatial_pilot_20261019'
REPORT = OUT / 'report'
CAP = pd.Timestamp('2021-02-21')
SEEDS = [42, 2026, 3407]
ARMS = ['L56_local', 'S59_shared_direct', 'R59_shared_residual']
FOLDS = [('2018', '2018-03-01', '2019-02-28'),
         ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
CODE = dict(zip(ARMS, ['L56', 'S59', 'R59']))
LABEL = dict(zip(ARMS, ['L56 本地', 'S59 共享直接', 'R59 共享偏离']))
COLOR = dict(zip(ARMS, ['#888888', '#0072B2', '#D55E00']))
LINE = dict(zip(ARMS, ['--', '-', '-.']))
WIDTH_MM = 180.
WIDTH_IN = WIDTH_MM / 25.4
DPI = 600
HASHES = {}
LABEL_NOTE = '“观测”为最终数据表参考标签；上游无逐单元格标记，不能逐值认证原始实测。'
MAIN_FIELDS = ['rmse_all', 'rmse_high', 'rmse_clean', 'weighted_timing_cost',
               'matched_peak_time_mae', 'n_missed_events',
               'n_false_predicted_events', 'event_peak_amplitude_rmse']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    assert path.suffix.lower() in ['.csv', '.json', '.py'], path
    if path.suffix.lower() != '.py':
        assert path.parent == OUT.resolve(), 'Only this experiment final outcome files may be read.'
    digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest, path
    HASHES[str(path)] = digest
    return path


def read(path):
    return json.loads(track(path).read_text(encoding='utf-8-sig'))


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def save(name, table):
    table.to_csv(REPORT / name, index=False, encoding='utf-8-sig')


def truth(value):
    return str(value).lower() == 'true'


def offset(value, matched=True):
    if not matched or pd.isna(value):
        return '漏报'
    return f'{int(value):+d}' if float(value) else '0'


def fmt(value):
    return '—' if pd.isna(value) else f'{float(value):.2f}'


def validate(metrics, events, daily, pooled, supplied_means):
    for table in [metrics, events, daily]:
        table['fold'] = table.fold.astype(str)
    assert len(metrics) == 27 and len(events) == 486 and len(daily) == 9801
    assert len(pooled) == 9 and len(supplied_means) == 3
    assert set(metrics.seed) == set(SEEDS) and set(metrics.arm) == set(ARMS)
    assert not metrics.duplicated(['seed', 'fold', 'arm']).any()
    assert not pooled.duplicated(['seed', 'arm']).any()
    assert not daily.duplicated(['seed', 'fold', 'arm', 'date']).any()
    assert not events.duplicated(['seed', 'fold', 'arm', 'event_id']).any()
    daily['date'] = pd.to_datetime(daily.date)
    assert daily.date.min() == pd.Timestamp(FOLDS[0][1]) and daily.date.max() == CAP
    assert (daily.date <= CAP).all()
    assert np.isfinite(daily[['observed_pm25', 'observed_lag1', 'predicted_pm25']]).all().all()
    assert (daily.predicted_pm25 >= 0).all()
    for column in ['observed_start', 'observed_end', 'observed_peak_date']:
        dates = pd.to_datetime(events[column])
        assert dates.notna().all() and (dates <= CAP).all()
    assert (pd.to_datetime(events.predicted_peak_date.dropna()) <= CAP).all()
    for column in ['peak_date', 'maximum_prediction_date']:
        assert (pd.to_datetime(metrics[column]) <= CAP).all()

    frames, checks = {}, []
    for fold, start, end in FOLDS:
        expected = pd.date_range(start, end)
        shared_observed, canonical_events = None, None
        for seed in SEEDS:
            for arm in ARMS:
                key = (seed, fold, arm)
                frame = (daily[daily.seed.eq(seed) & daily.fold.eq(fold) & daily.arm.eq(arm)]
                         .copy().sort_values('date').reset_index(drop=True))
                assert len(frame) == len(expected), key
                np.testing.assert_array_equal(frame.date.to_numpy(), expected.to_numpy())
                y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
                if shared_observed is None:
                    shared_observed = y.copy()
                else:
                    np.testing.assert_array_equal(y, shared_observed)
                row = metrics[metrics.seed.eq(seed) & metrics.fold.eq(fold) & metrics.arm.eq(arm)].iloc[0]
                for suffix, mask in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75)]:
                    value = float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2)))
                    np.testing.assert_allclose(value, float(row['rmse_' + suffix]), rtol=1e-12, atol=1e-10)
                group = events[events.seed.eq(seed) & events.fold.eq(fold) & events.arm.eq(arm)].sort_values('event_id')
                assert len(group) == int(row.n_observed_events) and len(group) > 0
                canonical = group[['event_id', 'observed_start', 'observed_end',
                                   'observed_peak_date', 'observed_peak']].reset_index(drop=True)
                if canonical_events is None:
                    canonical_events = canonical
                else:
                    pd.testing.assert_frame_equal(canonical_events, canonical, check_dtype=False)
                frames[key] = frame
                checks.append(dict(seed=seed, fold=fold, arm=arm, n=len(frame),
                    start=start, end=end, events=len(group), saved_RMSE_recomputed=True))

    for seed in SEEDS:
        for arm in ARMS:
            frame = daily[daily.seed.eq(seed) & daily.arm.eq(arm)]
            y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
            row = pooled[pooled.seed.eq(seed) & pooled.arm.eq(arm)].iloc[0]
            assert len(frame) == 1089 and int(row.n) == 1089
            for suffix, mask in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75)]:
                value = float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2)))
                np.testing.assert_allclose(value, float(row['rmse_' + suffix]), rtol=1e-12, atol=1e-10)
            group = events[events.seed.eq(seed) & events.arm.eq(arm)]
            assert len(group) == 54
            weights = np.maximum(group.observed_peak.to_numpy(float) - 75., 1.)
            costs = np.array([abs(float(v)) if truth(m) else 3.
                              for v, m in zip(group.peak_offset_days, group.matched)])
            value = float(weights @ costs / weights.sum())
            np.testing.assert_allclose(value, float(row.weighted_timing_cost), rtol=1e-12, atol=1e-10)
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        source = supplied_means[supplied_means.arm.eq(arm)].iloc[0]
        for name in MAIN_FIELDS:
            np.testing.assert_allclose(float(group[name].mean()), float(source[name]), rtol=1e-12, atol=1e-10)
    return frames, checks


def trajectory_tables(frames):
    groups, records = {}, []
    for fold, _, _ in FOLDS:
        for arm in ARMS:
            example = frames[(42, fold, arm)]
            values = np.stack([frames[(seed, fold, arm)].predicted_pm25.to_numpy() for seed in SEEDS])
            assert values.shape[0] == 3
            table = pd.DataFrame(dict(date=example.date, observed_pm25=example.observed_pm25,
                predicted_mean=values.mean(axis=0), predicted_min=values.min(axis=0),
                predicted_max=values.max(axis=0)))
            groups[(fold, arm)] = table
            copy = table.copy()
            copy['fold'], copy['arm'], copy['n_seeds'] = fold, arm, 3
            records.append(copy)
    return groups, pd.concat(records, ignore_index=True)


def highest_tables(metrics, events):
    all_rows = []
    for fold, _, _ in FOLDS:
        canonical = events[events.seed.eq(42) & events.fold.eq(fold) & events.arm.eq(ARMS[0])]
        selected = canonical.sort_values(['observed_peak', 'event_id'], ascending=[False, True]).iloc[0]
        for arm in ARMS:
            for seed in SEEDS:
                row = events[events.seed.eq(seed) & events.fold.eq(fold) & events.arm.eq(arm)
                             & events.event_id.eq(selected.event_id)].iloc[0]
                metric = metrics[metrics.seed.eq(seed) & metrics.fold.eq(fold) & metrics.arm.eq(arm)].iloc[0]
                all_rows.append(dict(seed=seed, fold=fold, arm=arm, event_id=int(selected.event_id),
                    observed_start=selected.observed_start, observed_end=selected.observed_end,
                    observed_peak_date=selected.observed_peak_date, observed_peak=float(selected.observed_peak),
                    prediction_at_observed_peak=float(row.prediction_at_observed_peak),
                    matched=truth(row.matched), matched_peak_date=row.predicted_peak_date,
                    matched_peak_value=float(row.predicted_peak) if truth(row.matched) else np.nan,
                    matched_offset_days=float(row.peak_offset_days) if truth(row.matched) else np.nan,
                    annual_max_date=metric.maximum_prediction_date,
                    annual_max_value=float(metric.maximum_prediction),
                    annual_max_matches_true_peak=metric.maximum_prediction_date == metric.peak_date))
    all_rows = pd.DataFrame(all_rows)
    compact = []
    for fold, _, _ in FOLDS:
        for arm in ARMS:
            group = all_rows[all_rows.fold.eq(fold) & all_rows.arm.eq(arm)].set_index('seed').loc[SEEDS]
            compact.append(dict(fold=fold, arm=arm, event_id=int(group.event_id.iloc[0]),
                observed_start=group.observed_start.iloc[0], observed_end=group.observed_end.iloc[0],
                observed_peak_date=group.observed_peak_date.iloc[0],
                observed_peak=float(group.observed_peak.iloc[0]),
                true_peak_day_prediction_mean=float(group.prediction_at_observed_peak.mean()),
                true_peak_day_prediction_min=float(group.prediction_at_observed_peak.min()),
                true_peak_day_prediction_max=float(group.prediction_at_observed_peak.max()),
                seed_order='/'.join(str(s) for s in SEEDS),
                matched_offset_seed_order='/'.join(offset(r.matched_offset_days, r.matched)
                    for r in group.itertuples()),
                matched_peak_date_seed_order='/'.join(str(r.matched_peak_date) if r.matched else '漏报'
                    for r in group.itertuples()),
                annual_max_date_seed_order='/'.join(group.annual_max_date.astype(str))))
    return all_rows, pd.DataFrame(compact)


def legend():
    return ([Line2D([], [], color='black', lw=1.15, label='观测')]
            + [Line2D([], [], color=COLOR[a], ls=LINE[a], lw=1., label=LABEL[a]) for a in ARMS])


def save_figure(fig, name, panel_records):
    fig.canvas.draw()
    axes = []
    for ax, info in zip(fig.axes, panel_records):
        axes.append(dict(**info, position_fraction=[float(x) for x in ax.get_position().bounds],
            y_limits=[float(x) for x in ax.get_ylim()],
            x_limits_numeric=[float(x) for x in ax.get_xlim()],
            line_count=len(ax.lines), collection_count=len(ax.collections)))
    paths = []
    for suffix in ['png', 'svg', 'pdf']:
        path = REPORT / 'figures' / f'{name}.{suffix}'
        fig.savefig(path, dpi=DPI, facecolor='white')
        paths.append(str(path.resolve()))
    record = dict(name=name, paths=paths, axes_count=len(fig.axes), axes=axes, png_dpi=DPI,
        size_inches=[float(x) for x in fig.get_size_inches()],
        size_mm=[float(x) * 25.4 for x in fig.get_size_inches()])
    plt.close(fig)
    return paths, record


def plot_trajectories(groups, highest):
    paths, manifests = [], []
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH_IN, 6.2))
    fig.subplots_adjust(left=.094, right=.984, bottom=.105, top=.925, hspace=.43)
    panels = []
    for index, (ax, (fold, start, end)) in enumerate(zip(axes, FOLDS)):
        design.axes_style(ax)
        chosen = highest[highest.fold.eq(fold) & highest.arm.eq(ARMS[0])].iloc[0]
        peak = pd.Timestamp(chosen.observed_peak_date)
        begin = pd.Timestamp(chosen.observed_start) - pd.Timedelta(days=5)
        finish = pd.Timestamp(chosen.observed_end) + pd.Timedelta(days=5)
        valid_begin, valid_end = max(begin, pd.Timestamp(start)), min(finish, pd.Timestamp(end))
        base = groups[(fold, ARMS[0])]
        mask = base.date.between(valid_begin, valid_end)
        maximum = max(float(groups[(fold, arm)].loc[mask,
            ['observed_pm25', 'predicted_max']].max().max()) for arm in ARMS)
        upper = max(100., float(np.ceil(maximum * 1.39 / 25.) * 25.))
        for column, arm in enumerate(ARMS):
            frame = groups[(fold, arm)]
            ax.fill_between(frame.date[mask], frame.predicted_min[mask], frame.predicted_max[mask],
                            color=COLOR[arm], alpha=.13, lw=0, zorder=1)
            ax.plot(frame.date[mask], frame.predicted_mean[mask], color=COLOR[arm], ls=LINE[arm],
                    marker='o', ms=1.9, lw=1., zorder=3 + column)
            row = highest[highest.fold.eq(fold) & highest.arm.eq(arm)].iloc[0]
            ax.text(.015 + .335 * column, .975,
                f'{CODE[arm]} 真峰日均值 {row.true_peak_day_prediction_mean:.1f}\n'
                f'峰日偏差 {row.matched_offset_seed_order}天', transform=ax.transAxes,
                ha='left', va='top', linespacing=1.3, color=COLOR[arm],
                fontproperties=design.cjk(6.7))
            value = float(frame.loc[frame.date.eq(peak), 'predicted_mean'].iloc[0])
            ax.scatter([peak], [value], s=18, facecolors='white', edgecolors=COLOR[arm], lw=.8, zorder=8)
        ax.plot(base.date[mask], base.observed_pm25[mask], '-o', color='black', lw=1.15, ms=2.4, zorder=7)
        ax.axvline(peak, color='#BBBBBB', ls=':', lw=.7, zorder=0)
        ax.set_ylim(0, upper)
        ax.set_xlim(begin - pd.Timedelta(hours=6), finish + pd.Timedelta(hours=6))
        ax.set_ylabel('PM₂.₅ / (μg·m⁻³)', fontproperties=design.cjk(8))
        ax.set_title(f'({chr(97 + index)}) {start[:4]}—{end[:4]}', loc='left')
        ax.set_title(f'真实峰 {peak:%Y-%m-%d} / {chosen.observed_peak:.1f}',
                     loc='right', fontproperties=design.cjk(7.4))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, int(np.ceil((finish - begin).days / 7.)))))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        panels.append(dict(fold=fold, event_id=int(chosen.event_id),
            selected_by='largest observed event peak; first event for ties',
            observed_peak_date=peak.strftime('%Y-%m-%d'), requested_start=begin.strftime('%Y-%m-%d'),
            requested_end=finish.strftime('%Y-%m-%d'), data_start=valid_begin.strftime('%Y-%m-%d'),
            data_end=valid_end.strftime('%Y-%m-%d'), days_plotted=int(mask.sum()), seeds=SEEDS,
            line='arithmetic mean of all three raw seed predictions at each date',
            band='pointwise min/max of those same three predictions; not a confidence interval',
            annotation_offset_order=SEEDS,
            cropped_to_fold=bool(begin != valid_begin or finish != valid_end)))
    axes[-1].set_xlabel('日期（月-日）', fontproperties=design.cjk(8))
    fig.legend(handles=legend(), loc='upper center', bbox_to_anchor=(.54, .985),
               ncol=4, prop=design.cjk(7.), handlelength=2.1, columnspacing=1.1)
    fig.text(.54, .045, '同日浓度估计；浅带为三seed范围（非置信区间）；偏差按42／2026／3407列出。',
             ha='center', fontproperties=design.cjk(6.7))
    fig.text(.54, .015, LABEL_NOTE, ha='center', fontproperties=design.cjk(6.3))
    made, record = save_figure(fig, 'Fig01_每折最高过程_三个种子完整范围', panels)
    paths += made
    manifests.append(record)

    fig, axes = plt.subplots(3, 1, figsize=(WIDTH_IN, 5.8))
    fig.subplots_adjust(left=.094, right=.984, bottom=.115, top=.925, hspace=.35)
    maximum = max(float(frame[['observed_pm25', 'predicted_max']].max().max()) for frame in groups.values())
    upper = max(100., float(np.ceil(maximum * 1.06 / 50.) * 50.))
    panels = []
    for index, (ax, (fold, start, end)) in enumerate(zip(axes, FOLDS)):
        design.axes_style(ax)
        base = groups[(fold, ARMS[0])]
        for arm in ARMS:
            frame = groups[(fold, arm)]
            ax.fill_between(frame.date, frame.predicted_min, frame.predicted_max,
                            color=COLOR[arm], alpha=.13, lw=0, zorder=1)
            ax.plot(frame.date, frame.predicted_mean, color=COLOR[arm], ls=LINE[arm], lw=.75, zorder=3 + ARMS.index(arm))
        ax.plot(base.date, base.observed_pm25, color='black', lw=.8, zorder=7)
        ax.axhline(75, color='#B8B8B8', ls=':', lw=.55, zorder=0)
        ax.set_xlim(pd.Timestamp(start), pd.Timestamp(end))
        ax.set_ylim(0, upper)
        ax.set_title(f'({chr(97 + index)}) {start}—{end}', loc='left')
        ax.set_ylabel('PM₂.₅ / (μg·m⁻³)', fontproperties=design.cjk(8))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        panels.append(dict(fold=fold, data_start=start, data_end=end, days_plotted=len(base),
            complete_fold=True, seeds=SEEDS, date_selection='none',
            line='mean of all three seed predictions', band='pointwise min/max; not CI'))
    axes[-1].set_xlabel('日期', fontproperties=design.cjk(8))
    fig.legend(handles=legend(), loc='upper center', bbox_to_anchor=(.54, .985),
               ncol=4, prop=design.cjk(7.), handlelength=2.1, columnspacing=1.1)
    fig.text(.54, .045, '完整1089个评价日；线为三seed均值，浅带为最小—最大范围（非置信区间）。',
             ha='center', fontproperties=design.cjk(6.8))
    fig.text(.54, .015, LABEL_NOTE, ha='center', fontproperties=design.cjk(6.3))
    made, record = save_figure(fig, 'Fig02_三个时间折完整1089日_均值与范围', panels)
    paths += made
    manifests.append(record)
    return paths, manifests


def plot_paired(pooled):
    fields = [('rmse_all', '整体RMSE / (μg·m⁻³)'),
              ('rmse_high', '高值日RMSE / (μg·m⁻³)'),
              ('rmse_clean', '普通日RMSE / (μg·m⁻³)'),
              ('weighted_timing_cost', '含漏报峰时 / 天')]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 4.25))
    fig.subplots_adjust(left=.10, right=.98, bottom=.205, top=.93, hspace=.51, wspace=.33)
    markers = ['o', 's', '^']
    jitter = [-.07, 0., .07]
    panels = []
    for index, (ax, (name, title)) in enumerate(zip(axes.flat, fields)):
        design.axes_style(ax)
        data = np.stack([pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS, name].to_numpy(float)
                         for arm in ARMS])
        assert data.shape == (3, 3) and np.isfinite(data).all()
        for si, seed in enumerate(SEEDS):
            ax.plot(np.arange(3) + jitter[si], data[:, si], color='#C6C6C6', lw=.65, zorder=1)
        for ai, arm in enumerate(ARMS):
            for si, seed in enumerate(SEEDS):
                ax.scatter(ai + jitter[si], data[ai, si], marker=markers[si],
                           s=18, facecolors=COLOR[arm], edgecolors='white', lw=.3, zorder=3)
            ax.plot([ai - .17, ai + .17], [data[ai].mean()] * 2, color=COLOR[arm], lw=1.4, zorder=4)
        ax.set_xlim(-.35, 2.35)
        ax.set_xticks(range(3), ['L56\n本地', 'S59\n共享直接', 'R59\n共享偏离'],
                      fontproperties=design.cjk(7.))
        ax.set_title(f'({chr(97 + index)}) {title}', loc='left', fontproperties=design.cjk(7.5))
        ax.margins(y=.20)
        panels.append(dict(metric=name, seeds=SEEDS, arms=ARMS,
            source='per-seed pooled_metrics.csv over the same three folds',
            per_seed_days=1089, paired_by='seed', horizontal_bar='mean of three seed metrics',
            never_computed_from_mean_trajectory=True))
    handles = [Line2D([], [], color='#444444', marker=m, ms=3.5, ls='None', label=f'seed {seed}')
               for seed, m in zip(SEEDS, markers)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .07),
               ncol=3, prop=design.cjk(7.), columnspacing=1.7, handlelength=1.)
    fig.text(.54, .035, '点为每seed三折池化指标，灰线连接同一seed；短横线为三个指标的均值。',
             ha='center', fontproperties=design.cjk(6.8))
    fig.text(.54, .012, LABEL_NOTE, ha='center', fontproperties=design.cjk(6.3))
    return save_figure(fig, 'Fig03_三个种子池化指标_配对比较', panels)


def main():
    assert not REPORT.exists(), 'Preserve reports; never overwrite.'
    complete = read(OUT / 'run_complete.json')
    assert complete['completed'] is True and complete['new_predictor_fits'] == 24
    assert complete['cached_baselines'] == 3 and complete['new_GAN_fits'] == 0
    assert complete['maximum_numeric_date'] == '2021-02-21'
    assert complete['old_internal_validation_read'] is False and complete['outer_evaluation'] is False
    assert complete['final_problem_solved'] is False and complete['adopted'] is False
    metrics = csv(OUT / 'fold_metrics.csv')
    events = csv(OUT / 'event_metrics.csv')
    daily = csv(OUT / 'all_daily_predictions.csv')
    pooled = csv(OUT / 'pooled_metrics.csv')
    supplied_means = csv(OUT / 'three_seed_means.csv')
    decision = read(OUT / 'screening_decision.json')
    assert decision['primary'] == 'R59_shared_residual'
    assert decision['final_problem_solved'] is False and decision['adopted'] is False
    assert set(row['seed'] for row in decision['results']) == set(SEEDS)
    frames, checks = validate(metrics, events, daily, pooled, supplied_means)
    groups, mean_curves = trajectory_tables(frames)
    highest_all, highest_compact = highest_tables(metrics, events)
    means_long = []
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        for name in MAIN_FIELDS:
            means_long.append(dict(arm=arm, metric=name, mean=float(group[name].mean()),
                sd=float(group[name].std(ddof=1)), n_seeds=3, complete_three_seeds=True,
                scope='per-seed metrics pooled over three folds; not metric of mean prediction'))

    REPORT.mkdir()
    (REPORT / 'figures').mkdir()
    save('all_fold_metrics.csv', metrics)
    save('all_event_metrics.csv', events)
    save('all_daily_predictions.csv', daily)
    save('all_seed_pooled_metrics.csv', pooled)
    save('three_seed_means.csv', supplied_means)
    save('three_seed_means_sd_long.csv', pd.DataFrame(means_long))
    save('highest_process_all27_cases.csv', highest_all)
    save('highest_process_nine_group_summary.csv', highest_compact)
    save('mean_trajectory_plot_data_NOT_seed_metric_means.csv', mean_curves)
    design.style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7.5,
                         'axes.labelsize': 8., 'axes.titlesize': 7.8})
    paths, figure_records = plot_trajectories(groups, highest_compact)
    more_paths, record = plot_paired(pooled)
    paths += more_paths
    figure_records.append(record)

    def mean(arm, field):
        return float(supplied_means[supplied_means.arm.eq(arm)].iloc[0][field])

    lines = ['# 三城共享同日浓度估计', '',
        '固定三个seed、三个训练时期时间折；只评价长沙1089个日期和54个真实高值过程。'
        '完成24次新拟合，另回放seed42的3个本地对照。每模型固定1200棵树，无验证早停或择树。', '',
        '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配MAE/天|漏报/54|误报过程|事件幅度RMSE|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        lines.append('|' + LABEL[arm] + '|' + '|'.join(fmt(mean(arm, name)) for name in MAIN_FIELDS) + '|')
    lines += ['', '表为每seed先在三个时间折池化，再求三个seed指标均值；浓度误差单位μg·m⁻³。'
        '先合并逐日平方误差计算池化RMSE，不对三折RMSE直接平均。图1、2的均值曲线仅用于展示，'
        '没有将均值曲线的误差冒充三个seed误差的均值；浅带仅为三个预测的最小—最大范围，不是置信区间。', '',
        '图表中的“观测”“真实”均指用户最终数据表中的参考标签。上游CTGAN没有逐单元格真实/插补标记，'
        '不能认证每个参考数值都来自原始实测。', '',
        'L56只用长沙训练；S59将三城轮流作为目标，共享一个直接浓度估计器并加入3个城市标识；'
        'R59使用相同共享输入和样本，以另外两城最终表同日PM均值为已知区域基准，学习目标城相对该基准的偏离。'
        '目标城当天PM及其派生均值不进入自己的输入；三城按日期统一切折后才展开角色。', '',
        '区域基准仅是另外两城均值这一统计基准，不是物理区域源解析；'
        '残差坐标本身不增加新观测或新物理知识。', '',
        'L56到S59同时改变共享训练任务和城市条件，不能解释成纯样本数消融；S59与R59的输入、样本、顺序和预算一致，'
        '比较的是区域基准与目标坐标。共享记录来自真实城市数据，但同步记录不是独立污染事件的三倍扩充。', '',
        '## 最高真实过程', '',
        '偏差顺序固定为42／2026／3407；日期为原事件匹配结果，漏报不以局部窗口最大值替代。', '',
        '|时间折|方案|真实峰日|真实峰值|真峰日预测均值|三seed峰日偏差/天|',
        '|---|---|---|---:|---:|---|']
    for row in highest_compact.itertuples(index=False):
        lines.append(f'|{row.fold}|{CODE[row.arm]}|{row.observed_peak_date}|{row.observed_peak:.1f}|'
                     f'{row.true_peak_day_prediction_mean:.1f}|{row.matched_offset_seed_order}|')
    lines += ['', '全部27个最高过程实例的峰日、幅度、漏报、全年预测最大日期与值，见highest_process_all27_cases.csv。'
        '完整486条事件、9801条逐日预测和27条时间折指标均保留，没有只选有利seed或日期。', '',
        '## 固定判据', '',
        f'主方案R59全部三个seed同时通过联合改善判据：{"是" if decision["primary_passed_all_three"] else "否"}；'
        f'训练时期峰时修复判据：{"通过" if decision["training_screen_repaired"] else "未通过"}。'
        '不自动改用其他方案，不宣布最终问题已经解决，不自动替换原模型。', '']
    for row in decision['results']:
        failed = [name for name, passed in row['requirements'].items() if not passed]
        lines.append(f'- seed {row["seed"]}：联合判据{"通过" if row["primary_passed"] else "未通过"}；'
            f'三折最高过程和全年最大日期全部对齐：{"是" if row["all_three_highest_processes_aligned"] else "否"}。'
            + ('未通过项：' + '、'.join(failed) + '。' if failed else ''))
    lines += ['', '输入包括其他两城当天参考PM与目标城当天环境，这是用户确认的同日浓度估计任务，不能称提前一天预报。'
        '本轮是训练时期探索，历史时间折曾用于其他比较；不读取后续内部验证，不评价外层测试。', '',
        '本轮使用用户最终三城数据表，没有新训GAN。DI/RI仍为既有派生输入，不是本轮新增物化损失；RI=NO₂+MDA8是统计代理，不是化学守恒。'
        '既有物化GAN资产不变；本轮不能称完成新增物化约束生成训练。上游CTGAN的拟合范围和逐单元格标记未知，'
        '无法据此次遮挡排除原始预处理泄漏。训练剔除原绝对辅助标签为负的2条记录，不按残差正负删样本。', '',
        '报告只读取本轮最终CSV/JSON，复算日期、真实值一致性、各seed的浓度误差和含漏报峰时；'
        '没有加载模型或新增拟合。报告复算不替代独立模型与来源审计。', '']
    (REPORT / '本轮结论.md').write_text('\n'.join(lines), encoding='utf-8')
    track(__file__)
    track(ROOT / 'report_epl_mlp_20261017.py')
    for path, digest in HASHES.items():
        assert sha(path) == digest, path
    dump(REPORT / 'report_source_hashes.json', HASHES)
    data_hashes = {path: value for path, value in HASHES.items() if Path(path).suffix in ['.csv', '.json']}
    dump(REPORT / 'figure_manifest.json', dict(paths=paths, figures=figure_records,
        figure_count=3, total_axes=10, width_mm=WIDTH_MM, png_dpi=DPI,
        formats=['png', 'svg', 'pdf'], seeds=SEEDS, all_three_seeds=True, arms=ARMS,
        task='same-day concentration estimation', primary='R59_shared_residual',
        date_ranges=[dict(fold=fold, start=start, end=end) for fold, start, end in FOLDS],
        maximum_numeric_date='2021-02-21', per_seed_days=1089, per_seed_true_events=54,
        band='pointwise minimum/maximum of the three seeds, not CI',
        metric_summary='mean of per-seed three-fold pooled metrics; not scores on the mean curve',
        reference_label_provenance='Final user tables; upstream CTGAN has no per-cell original/imputed mask; not every value can be certified as raw measurement',
        regional_baseline='Statistical mean of other two same-day reference PM labels; no source apportionment or new physical law',
        data_hashes=data_hashes,
        render_params=dict(chinese_font='SimSun', latin_font='Times New Roman',
            base_font_pt=7.5, label_font_pt=8., legend_font_pt=7.,
            svg_fonttype='path', pdf_fonttype=42, bbox_inches=None, band_alpha=.13),
        no_date_shift=True, no_favourable_seed_selection=True, new_fits=0, model_loads=0,
        visual_QA='Root must inspect rendered PNGs before delivery.'))
    dump(REPORT / 'report_receipt.json', dict(completed=True,
        time=datetime.now(timezone(timedelta(hours=8))).isoformat(), new_fits=0, model_loads=0,
        source_files=len(HASHES), figures=3, output_images=len(paths), metric_rows=len(metrics),
        event_rows=len(events), daily_rows=len(daily), pooled_rows=len(pooled),
        highest_cases=len(highest_all), complete_three_seeds=True,
        maximum_numeric_date='2021-02-21', checks=checks,
        primary_passed_all_three=bool(decision['primary_passed_all_three']),
        training_screen_repaired=bool(decision['training_screen_repaired']),
        final_problem_solved=False, adopted=False))
    print(json.dumps(dict(completed=True, figures=3, paths=paths,
        report=str(REPORT.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
