"""Plot the completed training-period spatial information screen, with zero fits.

Only saved CSV/JSON outcomes in the new spatial pilot are read. No workbook,
feature bank, checkpoint, internal-validation prediction, or model is loaded.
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
OUT = ROOT / 'outputs/spatial_information_pilot_20261018'
REPORT = OUT / 'report'
CAP = pd.Timestamp('2021-02-21')
WIDTH_MM = 180.
WIDTH_IN = WIDTH_MM / 25.4
DPI = 600
FOLDS = [('2018', '2018-03-01', '2019-02-28'),
         ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
ARMS = ['L46_local', 'P54_neighbour_past', 'S56_neighbour_same_day']
CODE = dict(zip(ARMS, ['L46', 'P54', 'S56']))
LABEL = dict(zip(ARMS, ['L46 本地', 'P54 邻城历史', 'S56 同日观测对照']))
COLOR = dict(zip(ARMS, ['#999999', '#0072B2', '#D55E00']))
LINE = dict(zip(ARMS, ['--', '-', '-.']))
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    assert path.suffix.lower() in ['.csv', '.json', '.py'], path
    if path.suffix.lower() != '.py':
        assert path.parent == OUT.resolve(), 'Only the designated pilot outcome files may be read.'
    digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest, path
    HASHES[str(path)] = digest
    return path


def read(path):
    return json.loads(track(path).read_text(encoding='utf-8-sig'))


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def dump(path, record):
    Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def save(name, frame):
    frame.to_csv(REPORT / name, index=False, encoding='utf-8-sig')


def truth(value):
    return str(value).lower() == 'true'


def offset(value):
    if pd.isna(value):
        return '漏报'
    return f'{int(value):+d}' if float(value) else '0'


def validate(metrics, events, daily, pooled):
    metrics['fold'] = metrics.fold.astype(str)
    events['fold'] = events.fold.astype(str)
    daily['fold'] = daily.fold.astype(str)
    assert len(metrics) == 9 and not metrics.duplicated(['fold', 'arm']).any()
    assert metrics.seed.eq(42).all()
    assert set(metrics.arm) == set(ARMS) and set(daily.arm) == set(ARMS)
    assert not daily.duplicated(['fold', 'arm', 'date']).any()
    daily['date'] = pd.to_datetime(daily.date)
    assert daily.date.max() == CAP and (daily.date <= CAP).all()
    assert np.isfinite(daily[['observed_pm25', 'predicted_pm25', 'observed_lag1']]).all().all()
    assert (daily.predicted_pm25 >= 0).all()
    for column in ['observed_start', 'observed_end', 'observed_peak_date']:
        values = pd.to_datetime(events[column])
        assert values.notna().all() and (values <= CAP).all()
    predicted_dates = pd.to_datetime(events.predicted_peak_date.dropna())
    assert (predicted_dates <= CAP).all()
    assert not events.duplicated(['fold', 'arm', 'event_id']).any()
    frames = {}
    checks = []
    for fold, start, end in FOLDS:
        expected = pd.date_range(start, end)
        observed = None
        canonical = None
        for arm in ARMS:
            frame = (daily[daily.fold.eq(fold) & daily.arm.eq(arm)].copy()
                     .sort_values('date').reset_index(drop=True))
            assert len(frame) == len(expected)
            np.testing.assert_array_equal(frame.date.to_numpy(), expected.to_numpy())
            if observed is None:
                observed = frame.observed_pm25.to_numpy().copy()
            else:
                np.testing.assert_array_equal(frame.observed_pm25.to_numpy(), observed)
            row = metrics[metrics.fold.eq(fold) & metrics.arm.eq(arm)].iloc[0]
            error = frame.predicted_pm25.to_numpy() - observed
            high = observed > 75
            for name, mask in [('all', np.ones(len(frame), bool)), ('high', high), ('clean', ~high)]:
                actual = float(np.sqrt(np.mean(error[mask] ** 2)))
                np.testing.assert_allclose(actual, float(row['rmse_' + name]), rtol=1e-12, atol=1e-10)
            group = events[events.fold.eq(fold) & events.arm.eq(arm)].sort_values('event_id')
            assert len(group) == int(row.n_observed_events)
            same = group[['event_id', 'observed_start', 'observed_end',
                          'observed_peak_date', 'observed_peak']].reset_index(drop=True)
            if canonical is None:
                canonical = same
            else:
                pd.testing.assert_frame_equal(same, canonical, check_dtype=False)
            assert len(group) > 0
            frames[(fold, arm)] = frame
            checks.append(dict(fold=fold, arm=arm, rows=len(frame),
                first_date=frame.date.min().strftime('%Y-%m-%d'),
                last_date=frame.date.max().strftime('%Y-%m-%d'),
                events=len(group), saved_RMSE_recomputed=True))
    for arm in ARMS:
        frame = daily[daily.arm.eq(arm)]
        y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
        for name, mask in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75)]:
            actual = float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2)))
            np.testing.assert_allclose(actual, pooled[arm]['rmse_' + name], rtol=1e-12, atol=1e-10)
    return frames, checks


def legend():
    return ([Line2D([], [], color='black', lw=1.15, label='观测')]
            + [Line2D([], [], color=COLOR[arm], ls=LINE[arm], lw=1., label=LABEL[arm])
               for arm in ARMS])


def save_figure(fig, name, panel_records):
    fig.canvas.draw()
    axes_records = []
    for ax, record in zip(fig.axes, panel_records):
        axes_records.append(dict(**record,
            position_fraction=[float(x) for x in ax.get_position().bounds],
            y_limits=[float(x) for x in ax.get_ylim()],
            x_limits_numeric=[float(x) for x in ax.get_xlim()],
            plotted_line_count=len(ax.lines)))
    paths = []
    for suffix in ['png', 'svg', 'pdf']:
        path = REPORT / 'figures' / f'{name}.{suffix}'
        fig.savefig(path, dpi=DPI, facecolor='white')
        paths.append(str(path.resolve()))
    record = dict(name=name, paths=paths, axes_count=len(fig.axes),
        size_inches=[float(x) for x in fig.get_size_inches()],
        size_mm=[float(x) * 25.4 for x in fig.get_size_inches()],
        png_dpi=DPI, axes=axes_records)
    plt.close(fig)
    return paths, record


def figures(frames, events):
    design.style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7.5,
                         'axes.labelsize': 8., 'axes.titlesize': 7.8})
    all_paths, records, highest = [], [], []
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH_IN, 6.15))
    fig.subplots_adjust(left=.094, right=.984, bottom=.075, top=.925, hspace=.43)
    panels = []
    for index, (ax, (fold, start, end)) in enumerate(zip(axes, FOLDS)):
        design.axes_style(ax)
        original = frames[(fold, ARMS[0])]
        candidates = events[events.fold.eq(fold) & events.arm.eq(ARMS[0])]
        selected = candidates.sort_values(['observed_peak', 'event_id'],
                                         ascending=[False, True]).iloc[0]
        peak_day = pd.Timestamp(selected.observed_peak_date)
        requested_start = pd.Timestamp(selected.observed_start) - pd.Timedelta(days=5)
        requested_end = pd.Timestamp(selected.observed_end) + pd.Timedelta(days=5)
        actual_start = max(requested_start, pd.Timestamp(start))
        actual_end = min(requested_end, pd.Timestamp(end))
        mask = original.date.between(actual_start, actual_end)
        assert bool(mask.any())
        current_maximum = max(float(frames[(fold, arm)].loc[mask,
            ['observed_pm25', 'predicted_pm25']].max().max()) for arm in ARMS)
        # Reserve a labelled upper band for three short annotations, without
        # covering any observed or predicted trace or altering its coordinates.
        ylim = max(100., float(np.ceil(current_maximum * 1.39 / 25.) * 25.))
        ax.plot(original.date[mask], original.observed_pm25[mask], '-o', color='black',
                ms=2.5, lw=1.15, zorder=5)
        for column, arm in enumerate(ARMS):
            frame = frames[(fold, arm)]
            ax.plot(frame.date[mask], frame.predicted_pm25[mask], color=COLOR[arm],
                    ls=LINE[arm], lw=1., marker='o', ms=2.0, zorder=2 + column)
            row = events[events.fold.eq(fold) & events.arm.eq(arm)
                         & events.event_id.eq(selected.event_id)].iloc[0]
            value = float(frame.loc[frame.date.eq(peak_day), 'predicted_pm25'].iloc[0])
            np.testing.assert_allclose(value, float(row.prediction_at_observed_peak),
                                       rtol=1e-12, atol=1e-10)
            if truth(row.matched):
                matched_day = pd.Timestamp(row.predicted_peak_date)
                second = f'匹配峰 {matched_day:%m-%d}（{offset(row.peak_offset_days)}天）'
                matched_date = matched_day.strftime('%Y-%m-%d')
            else:
                second, matched_date = '匹配峰：漏报', None
            ax.text(.015 + column * .335, .975,
                    f'{CODE[arm]} 真峰日预测 {value:.1f}\n{second}',
                    transform=ax.transAxes, ha='left', va='top', linespacing=1.3,
                    fontproperties=design.cjk(6.8), color=COLOR[arm])
            ax.scatter([peak_day], [value], s=19, facecolors='white',
                       edgecolors=COLOR[arm], linewidths=.85, zorder=7)
            highest.append(dict(fold=fold, arm=arm, seed=42,
                event_id=int(selected.event_id), observed_start=selected.observed_start,
                observed_end=selected.observed_end,
                observed_peak_date=peak_day.strftime('%Y-%m-%d'),
                observed_peak=float(selected.observed_peak), prediction_at_observed_peak=value,
                matched=truth(row.matched), matched_peak_date=matched_date,
                matched_offset_days=float(row.peak_offset_days) if truth(row.matched) else np.nan,
                matched_peak_value=float(row.predicted_peak) if truth(row.matched) else np.nan,
                requested_window_start=requested_start.strftime('%Y-%m-%d'),
                requested_window_end=requested_end.strftime('%Y-%m-%d'),
                displayed_data_start=actual_start.strftime('%Y-%m-%d'),
                displayed_data_end=actual_end.strftime('%Y-%m-%d'),
                window_clipped_to_available_fold=(actual_start != requested_start or actual_end != requested_end)))
        ax.axvline(peak_day, color='#BBBBBB', ls=':', lw=.7, zorder=0)
        ax.set_ylim(0, ylim)
        ax.set_xlim(requested_start - pd.Timedelta(hours=6), requested_end + pd.Timedelta(hours=6))
        ax.set_ylabel('PM₂.₅ / (μg·m⁻³)', fontproperties=design.cjk(8))
        ax.set_title(f'({chr(97 + index)}) {start[:4]}—{end[:4]}', loc='left')
        ax.set_title(f'真实峰 {peak_day:%Y-%m-%d} / {float(selected.observed_peak):.1f}',
                     loc='right', fontproperties=design.cjk(7.4))
        interval = max(1, int(np.ceil((requested_end - requested_start).days / 7)))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        panels.append(dict(fold=fold, selected_event_id=int(selected.event_id),
            selected_by='largest observed event peak, first event_id for ties',
            observed_peak_date=peak_day.strftime('%Y-%m-%d'),
            observed_event_start=str(selected.observed_start), observed_event_end=str(selected.observed_end),
            requested_start=requested_start.strftime('%Y-%m-%d'), requested_end=requested_end.strftime('%Y-%m-%d'),
            data_start=actual_start.strftime('%Y-%m-%d'), data_end=actual_end.strftime('%Y-%m-%d'),
            days_plotted=int(mask.sum()), window='observed event start/end plus 5 days',
            cropped_to_fold=bool(actual_start != requested_start or actual_end != requested_end)))
    axes[-1].set_xlabel('日期（月-日）', fontproperties=design.cjk(8))
    fig.legend(handles=legend(), loc='upper center', bbox_to_anchor=(.54, .986),
               ncol=4, prop=design.cjk(7.), handlelength=2.1, columnspacing=1.1)
    paths, record = save_figure(fig, 'Fig01_每折最高真实污染过程', panels)
    all_paths += paths
    records.append(record)

    fig, axes = plt.subplots(3, 1, figsize=(WIDTH_IN, 5.7))
    fig.subplots_adjust(left=.094, right=.984, bottom=.09, top=.925, hspace=.35)
    maximum = max(float(frame[['observed_pm25', 'predicted_pm25']].max().max())
                  for frame in frames.values())
    limit = max(100., float(np.ceil(maximum * 1.06 / 50.) * 50.))
    panels = []
    for index, (ax, (fold, start, end)) in enumerate(zip(axes, FOLDS)):
        design.axes_style(ax)
        original = frames[(fold, ARMS[0])]
        ax.plot(original.date, original.observed_pm25, color='black', lw=.85, zorder=5)
        for arm in ARMS:
            frame = frames[(fold, arm)]
            ax.plot(frame.date, frame.predicted_pm25, color=COLOR[arm], ls=LINE[arm],
                    lw=.7, zorder=2 + ARMS.index(arm))
        ax.axhline(75, color='#B8B8B8', ls=':', lw=.55, zorder=0)
        ax.set_ylim(0, limit)
        ax.set_xlim(pd.Timestamp(start), pd.Timestamp(end))
        ax.set_ylabel('PM₂.₅ / (μg·m⁻³)', fontproperties=design.cjk(8))
        ax.set_title(f'({chr(97 + index)}) {start}—{end}', loc='left')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        panels.append(dict(fold=fold, data_start=start, data_end=end,
                           days_plotted=len(original), complete_fold=True, date_selection='none'))
    axes[-1].set_xlabel('日期', fontproperties=design.cjk(8))
    fig.legend(handles=legend(), loc='upper center', bbox_to_anchor=(.54, .986),
               ncol=4, prop=design.cjk(7.), handlelength=2.1, columnspacing=1.1)
    paths, record = save_figure(fig, 'Fig02_三个时间折完整时序', panels)
    all_paths += paths
    records.append(record)
    return all_paths, records, pd.DataFrame(highest)


def main():
    assert not REPORT.exists(), 'Preserve existing reports; no silent overwrite.'
    complete = read(OUT / 'run_complete.json')
    assert complete['completed'] is True and complete['new_predictor_fits'] == 6
    assert complete['cached_local_baselines'] == 3 and complete['new_GAN_fits'] == 0
    assert complete['maximum_numeric_date'] == '2021-02-21'
    assert complete['old_internal_validation_read'] is False and complete['outer_evaluation'] is False
    metrics = csv(OUT / 'fold_metrics.csv')
    events = csv(OUT / 'event_metrics.csv')
    daily = csv(OUT / 'all_daily_predictions.csv')
    pooled = read(OUT / 'pooled_metrics.json')
    decision = read(OUT / 'screening_decision.json')
    assert decision['primary'] == 'P54_neighbour_past'
    assert decision['final_problem_solved'] is False and decision['adopted'] is False
    frames, checks = validate(metrics, events, daily, pooled)
    REPORT.mkdir()
    (REPORT / 'figures').mkdir()
    paths, figures_info, highest = figures(frames, events)
    save('highest_process_all_folds_all_arms.csv', highest)
    save('fold_metrics.csv', metrics)
    save('pooled_metrics.csv', pd.DataFrame([dict(arm=arm, **pooled[arm]) for arm in ARMS]))
    # Reproducible selection and scope notes only; no decorative narrative.
    notes = ['# 图注', '',
        '图1：每折按观测最高污染过程固定选择，窗口为真实过程起止日期各延长5天；标出真实峰日各方案的预测值及原事件匹配结果。'
        '超出该折保存预测范围的部分留空并在manifest中标记，未补入其他模型或训练期预测。', '',
        '图2：三个时间折的完整逐日观测与预测；横轴保留全部保存日期，无事后曲线平移。', '',
        'L46：本地46维；P54：增加湘潭、株洲历史浓度lag1至lag3及各自历史差分，共8维；'
        'S56：再增加两城同日实测PM，仅作同日观测对照。所有方案的本地输入仍含当天环境，均不能称提前一天预报。', '',
        'seed固定42，新增6次拟合，3个既有L46对照回放；不同时间折不是三个独立随机种子。'
        '本轮仅为训练时期的信息增量检验，不评价后续内部验证或外层测试，不新增GAN拟合，不自动采纳。', '']
    (REPORT / '图注.md').write_text('\n'.join(notes), encoding='utf-8')
    track(__file__)
    track(ROOT / 'report_epl_mlp_20261017.py')
    for path, digest in HASHES.items():
        assert sha(path) == digest, path
    dump(REPORT / 'report_source_hashes.json', HASHES)
    data_hashes = {path: digest for path, digest in HASHES.items()
                   if Path(path).suffix in ['.csv', '.json']}
    dump(REPORT / 'figure_manifest.json', dict(
        paths=paths, figures=figures_info, figure_count=2, total_axes=6,
        png_dpi=DPI, formats=['png', 'svg', 'pdf'], width_mm=WIDTH_MM,
        render_params=dict(chinese_font='SimSun', latin_font='Times New Roman',
            base_font_pt=7.5, label_font_pt=8., legend_font_pt=7., legend_columns=4,
            background='white', svg_fonttype='path', pdf_fonttype=42,
            bbox_inches=None, curves_shifted=False),
        data_hashes=data_hashes, date_ranges=[dict(fold=f, start=s, end=e) for f, s, e in FOLDS],
        maximum_numeric_date='2021-02-21', seed=42, arms=ARMS,
        same_day_control='S56_neighbour_same_day', all_local_inputs_include_same_day_environment=True,
        new_fits=0, model_loads=0, old_internal_validation_read=False,
        visual_QA='Root must inspect rendered figures before delivery.'))
    dump(REPORT / 'report_receipt.json', dict(completed=True,
        time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        new_fits=0, model_loads=0, source_files=len(HASHES), figures=2,
        output_images=len(paths), metric_rows=len(metrics), event_rows=len(events),
        daily_rows=len(daily), highest_process_rows=len(highest),
        maximum_numeric_date='2021-02-21', checks=checks,
        signal_gate=bool(decision['signal_gate']), screen_solved=bool(decision['screen_solved']),
        final_problem_solved=False, adopted=False))
    print(json.dumps(dict(completed=True, figures=2, paths=paths,
        report=str(REPORT.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
