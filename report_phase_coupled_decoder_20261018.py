"""Zero-fit report for the audited predicted-phase coupled decoder experiment.

Reads only explicitly capped result CSV/JSON files. Never loads a model or raw
data, and never invokes an imported historical reporting main function.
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
OUT = ROOT / 'outputs/phase_coupled_decoder_20261018'
PREVIOUS = ROOT / 'outputs/turn_phase_shared_20261018'
AUDIT = ROOT / 'diagnostics/phase_coupled_decoder_review_20261018'
REPORT = OUT / 'report'
SEEDS = [42, 2026, 3407]
ARMS = ['T0_point', 'T_phase', 'M_coupled']
POLICIES = ['rmse_selected', 'timing_selected', 'fixed200']
LABEL = {'T0_point': '原模型', 'T_phase': '独立转折辅助', 'M_coupled': '显式相位耦合'}
COLOR = {'T0_point': '#0072B2', 'T_phase': '#009E73', 'M_coupled': '#D55E00'}
LINE = {'T0_point': '--', 'T_phase': '-.', 'M_coupled': '-'}
KEY = ['seed', 'arm', 'policy']
START = pd.Timestamp('2021-03-01')
CAP = pd.Timestamp('2022-02-28')
FIELDS = ['rmse_all', 'rmse_high', 'rmse_clean', 'weighted_timing_cost',
          'matched_peak_time_mae', 'n_missed_events',
          'n_false_predicted_events', 'event_peak_amplitude_rmse',
          'peak_prediction']
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    assert path.suffix.lower() in ['.csv', '.json', '.py'], path
    assert path.name != 'supplied_data.csv', path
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


def fmt(value):
    return '—' if pd.isna(value) else f'{float(value):.2f}'


def truth(value):
    return str(value).lower() == 'true'


def offset(value):
    if pd.isna(value):
        return '漏报'
    return f'{int(value):+d}' if float(value) != 0 else '0'


def allowed_prediction(path):
    """The result table may name only the two capped experiment trees."""
    path = Path(path).resolve()
    assert path.name == 'predictions.csv', path
    assert any(path.is_relative_to(folder.resolve()) for folder in [OUT, PREVIOUS]), path
    return path


def load_frames(results):
    frames = {}
    expected = pd.date_range(START, CAP, freq='D')
    common_observed = None
    for row in results.itertuples(index=False):
        frame = csv(allowed_prediction(row.prediction_path))
        frame['date'] = pd.to_datetime(frame.date)
        assert len(frame) == 365
        assert frame.date.is_monotonic_increasing and not frame.date.duplicated().any()
        assert np.array_equal(frame.date.to_numpy(), expected.to_numpy())
        assert np.isfinite(frame[['observed_pm25', 'predicted_pm25', 'observed_lag1']]).all().all()
        assert (frame.predicted_pm25 >= 0).all()
        if common_observed is None:
            common_observed = frame.observed_pm25.to_numpy().copy()
        else:
            np.testing.assert_array_equal(frame.observed_pm25.to_numpy(), common_observed)
        error = frame.predicted_pm25.to_numpy() - frame.observed_pm25.to_numpy()
        high = frame.observed_pm25.to_numpy() > 75
        for name, mask in [('all', np.ones(365, bool)), ('high', high), ('clean', ~high)]:
            np.testing.assert_allclose(float(getattr(row, 'rmse_' + name)),
                                       float(np.sqrt(np.mean(error[mask] ** 2))),
                                       rtol=1e-12, atol=1e-10)
        frames[(int(row.seed), row.arm, row.policy)] = frame
    return frames


def collect_events(results):
    """Use saved matching, preserving the independent audit's event definition."""
    cached_path = OUT / 'cached_events.csv'
    if not cached_path.exists():
        cached_path = PREVIOUS / 'event_metrics.csv'
    cached_events = csv(cached_path)
    cached_keys = results[results.arm.isin(['T0_point', 'T_phase'])][KEY]
    cached_events = cached_events.merge(cached_keys, on=KEY, how='inner', validate='many_to_one')
    new_events = csv(OUT / 'event_metrics.csv')
    assert set(new_events.arm) == {'M_coupled'}
    events = pd.concat([cached_events, new_events], ignore_index=True)
    assert not events.duplicated(KEY + ['event_id']).any()
    assert len(events) == len(results) * 12
    for name in ['observed_start', 'observed_end', 'observed_peak_date']:
        dates = pd.to_datetime(events[name])
        assert dates.between(START, CAP).all(), name
    predicted_dates = pd.to_datetime(events.predicted_peak_date.dropna())
    assert predicted_dates.between(START, CAP).all()
    canonical = None
    for group, rows in events.groupby(KEY, sort=False):
        rows = rows.sort_values('event_id')
        assert len(rows) == 12 and rows.event_id.tolist() == list(range(12)), group
        values = rows[['event_id', 'observed_start', 'observed_end',
                       'observed_peak_date', 'observed_peak']].reset_index(drop=True)
        if canonical is None:
            canonical = values
        else:
            pd.testing.assert_frame_equal(values, canonical, check_dtype=False)
    return events


def mean_table(results):
    rows = []
    missing = []
    for policy in POLICIES:
        for arm in ARMS:
            group = results[results.arm.eq(arm) & results.policy.eq(policy)]
            complete = len(group) == 3 and set(group.seed) == set(SEEDS)
            for seed in SEEDS:
                present = bool(group.seed.eq(seed).any())
                missing.append(dict(seed=seed, arm=arm, policy=policy, present=present,
                    status='available' if present else 'no eligible epoch; no substitute',
                    complete_three_seeds=complete))
            for name in FIELDS:
                rows.append(dict(policy=policy, arm=arm, metric=name, n_seeds=len(group),
                    complete_three_seeds=complete,
                    mean=group[name].mean() if complete else np.nan,
                    sd=group[name].std(ddof=1) if complete else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(missing)


def highest_table(results, events):
    rows = []
    for row in results.itertuples(index=False):
        group = events[events.seed.eq(row.seed) & events.arm.eq(row.arm)
                       & events.policy.eq(row.policy)]
        event = group.sort_values(['observed_peak', 'event_id'], ascending=[False, True]).iloc[0]
        rows.append(dict(seed=row.seed, arm=row.arm, policy=row.policy, epoch=row.epoch,
            observed_peak_date=event.observed_peak_date, observed_peak=event.observed_peak,
            matched=event.matched, event_predicted_peak_date=event.predicted_peak_date,
            event_offset_days=event.peak_offset_days, event_predicted_peak=event.predicted_peak,
            prediction_on_true_peak=row.peak_prediction,
            annual_max_date=row.maximum_prediction_date, annual_max=row.maximum_prediction))
    return pd.DataFrame(rows)


def plots(results, events, frames):
    design.style()
    folder = REPORT / 'figures'
    folder.mkdir()
    paths = []
    handles = [Line2D([], [], color='black', lw=1.15, label='观测')]
    handles += [Line2D([], [], color=COLOR[arm], ls=LINE[arm], lw=1., label=LABEL[arm]) for arm in ARMS]
    primary = results[results.policy.eq('rmse_selected')]
    ymax = max(float(frames[(s, a, 'rmse_selected')][['observed_pm25', 'predicted_pm25']].max().max())
               for s in SEEDS for a in ARMS)
    ymax = max(200., float(np.ceil(ymax / 50.) * 50.))
    canonical = events[events.seed.eq(42) & events.arm.eq('T0_point')
                       & events.policy.eq('rmse_selected')].sort_values('event_id')
    peaks = sorted(pd.to_datetime(canonical.sort_values('observed_peak', ascending=False)
                                  .head(2).observed_peak_date))

    fig, axes = plt.subplots(2, 3, figsize=(8.5, 5.0), sharey=True)
    fig.subplots_adjust(left=.083, right=.986, bottom=.13, top=.885, wspace=.23, hspace=.43)
    for ri, date in enumerate(peaks):
        for ci, seed in enumerate(SEEDS):
            ax = axes[ri, ci]
            design.axes_style(ax)
            original = frames[(seed, 'T0_point', 'rmse_selected')]
            mask = original.date.between(date - pd.Timedelta(days=4), date + pd.Timedelta(days=4))
            ax.plot(original.date[mask], original.observed_pm25[mask], '-o', color='black',
                    lw=1.15, ms=2.2, zorder=4)
            for arm in ARMS:
                current = frames[(seed, arm, 'rmse_selected')]
                ax.plot(current.date[mask], current.predicted_pm25[mask],
                        color=COLOR[arm], ls=LINE[arm], marker='o', ms=1.7, lw=1.)
            event = events[events.seed.eq(seed) & events.arm.eq('M_coupled')
                           & events.policy.eq('rmse_selected')
                           & events.observed_peak_date.eq(date.strftime('%Y-%m-%d'))].iloc[0]
            label = '耦合方案：漏报' if not truth(event.matched) else '耦合方案峰日：' + offset(event.peak_offset_days) + '天'
            ax.text(.035, .96, label, va='top', transform=ax.transAxes,
                    fontproperties=design.cjk(7.1), color=COLOR['M_coupled'])
            ax.axvline(date, color='#BBBBBB', ls=':', lw=.65)
            ax.set_ylim(0, ymax)
            ax.set_xlim(date - pd.Timedelta(days=4.3), date + pd.Timedelta(days=4.3))
            ax.set_title(f'({chr(97 + ri * 3 + ci)}) seed {seed} · {date:%m-%d}', loc='left')
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.set_xlabel('2021年', fontproperties=design.cjk(7.5))
            if ci == 0:
                ax.set_ylabel('PM₂.₅ / (μg·m⁻³)', fontproperties=design.cjk(8))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, .985),
               ncol=4, prop=design.cjk(7.6), handlelength=2.3, columnspacing=1.5)
    fig.text(.53, .026, '按观测确定最高两个过程，完整展示三个seed；各方案沿用整体RMSE选轮次。',
             ha='center', fontproperties=design.cjk(7))
    paths += design.save_figure(fig, folder, 'Fig01_最高两个过程_全部三个种子')

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 5.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.083, right=.986, bottom=.12, top=.905, hspace=.31)
    for ax, seed in zip(axes, SEEDS):
        design.axes_style(ax)
        original = frames[(seed, 'T0_point', 'rmse_selected')]
        ax.plot(original.date, original.observed_pm25, color='black', lw=.8, zorder=4)
        for arm in ARMS:
            current = frames[(seed, arm, 'rmse_selected')]
            ax.plot(current.date, current.predicted_pm25, color=COLOR[arm], ls=LINE[arm], lw=.65)
        ax.axhline(75, color='#AAAAAA', ls=':', lw=.5)
        ax.set_ylim(0, ymax)
        ax.set_xlim(START, CAP)
        ax.set_title(f'seed {seed}', loc='left')
        ax.set_ylabel('μg·m⁻³')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    axes[-1].set_xlabel('日期', fontproperties=design.cjk(8))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, .987),
               ncol=4, prop=design.cjk(7.6), handlelength=2.3, columnspacing=1.5)
    paths += design.save_figure(fig, folder, 'Fig02_完整365天真实与预测')

    dates = canonical.observed_peak_date.tolist()
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 4.25))
    fig.subplots_adjust(left=.155, right=.986, bottom=.15, top=.93, hspace=.57)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#DDDDDD')
    for ax, seed in zip(axes, SEEDS):
        matrix = []
        for arm in ARMS:
            group = events[events.seed.eq(seed) & events.arm.eq(arm)
                           & events.policy.eq('rmse_selected')].sort_values('event_id')
            matrix.append([float(value) if truth(matched) else np.nan
                           for value, matched in zip(group.peak_offset_days, group.matched)])
        matrix = np.asarray(matrix)
        ax.imshow(matrix, cmap=cmap, vmin=-3, vmax=3, aspect='auto', interpolation='nearest')
        for ri in range(3):
            for ci in range(12):
                value = matrix[ri, ci]
                ax.text(ci, ri, offset(value), ha='center', va='center',
                        fontproperties=design.cjk(7),
                        color='white' if np.isfinite(value) and abs(value) >= 2.5 else 'black')
        ax.set_yticks(range(3), [LABEL[arm] for arm in ARMS], fontproperties=design.cjk(7))
        ax.set_xticks(range(12), [date[5:] for date in dates], fontsize=7)
        ax.tick_params(length=0, pad=4)
        ax.set_title(f'seed {seed}', loc='left')
    fig.text(.57, .035, '真实峰日（月-日）；负值提前、正值滞后，灰色漏报。色阶±3天饱和，文字为实际偏差。',
             ha='center', fontproperties=design.cjk(7))
    paths += design.save_figure(fig, folder, 'Fig03_全部12个过程峰日偏差')
    return paths


def main():
    assert not REPORT.exists(), 'Use a fresh report directory; never overwrite.'
    complete = read(OUT / 'run_complete.json')
    audit = read(AUDIT / 'audit_receipt.json')
    assert complete['completed'] and complete['actual_new_predictor_fits'] == 3
    assert complete['new_GAN_fits'] == 0 and complete['maximum_evaluation_date'] == '2022-02-28'
    assert audit['verified'] is True, 'Independent audit must pass before reporting.'
    protocol = read(OUT / 'protocol_before_training.json')
    decision = read(OUT / 'screening_decision.json')
    inventory = csv(OUT / 'fit_inventory.csv')
    assert len(inventory) == 3 and set(inventory.seed) == set(SEEDS)
    assert inventory.epochs.eq(200).all() and inventory.optimizer_steps.eq(1800).all()
    new = csv(OUT / 'validation_metrics.csv')
    controls = csv(OUT / 'cached_controls.csv')
    assert set(new.arm) == {'M_coupled'} and len(new) <= 9
    assert set(controls.arm) == {'T0_point', 'T_phase'}
    results = pd.concat([controls, new], ignore_index=True)
    assert not results.duplicated(KEY).any()
    assert set(results.policy).issubset(POLICIES)
    assert len(results[results.policy.eq('rmse_selected')]) == 9
    for arm in ARMS:
        assert set(results[results.arm.eq(arm) & results.policy.eq('rmse_selected')].seed) == set(SEEDS)
    frames = load_frames(results)
    events = collect_events(results)
    means, availability = mean_table(results)
    highest = highest_table(results, events)
    diagnostics = OUT / 'decoder_diagnostics'
    diagnostic_receipt = read(diagnostics / 'completion_receipt.json')
    assert diagnostic_receipt['completed'] is True
    diagnostic_tables = {}
    for path in sorted(diagnostics.glob('*.csv')):
        table = csv(path)
        for column in table.columns:
            if 'date' in column.lower():
                dates = pd.to_datetime(table[column].dropna())
                assert (dates <= CAP).all(), (path, column)
        diagnostic_tables[path.name] = table

    REPORT.mkdir()
    save('all_results.csv', results)
    save('all_events.csv', events)
    save('complete_three_seed_means.csv', means)
    save('policy_availability.csv', availability)
    save('highest_peak_all_seeds_all_policies.csv', highest)
    save('new_fit_inventory.csv', inventory)
    for name, table in diagnostic_tables.items():
        assert not (REPORT / name).exists(), name
        save(name, table)
    dump(REPORT / 'decoder_diagnostics_receipt.json', diagnostic_receipt)
    paths = plots(results, events, frames)

    def mean(arm, field, policy='rmse_selected'):
        return means[means.arm.eq(arm) & means.metric.eq(field)
                     & means.policy.eq(policy)].iloc[0]['mean']

    solved = bool(decision['main']['solved_all_three'])
    improved = bool(decision['main']['improved_all_three'])
    verdict = ('本阶段通过已冻结的内部联合判据；验证年份已反复使用，仍不自动采纳。'
               if solved else '本阶段未通过全部三个seed的峰时修复判据，不替换原模型。')
    lines = ['# 显式相位耦合解码：完整三次结果', '', f'**{verdict}**', '',
        '本阶段新增3次浓度网络拟合，每个seed训练200轮、1800步，0次新GAN拟合。'
        '原模型T0_point与独立转折辅助T_phase为上一阶段保存的对照，未重新训练，也不计入本阶段新增次数。', '',
        '## 修改与可检验问题', '',
        '上一阶段的辅助头仅通过共享隐层训练影响浓度头。本阶段保留完整历史PM、当天环境和原池化历史，'
        '增加5个正值绝对浓度专家，用模型自己预测的softmax相位概率作加权和，让阶段识别直接参与浓度解码。'
        '推理全程使用预测概率，不输入真实相位，也不平移曲线。', '',
        '真实训练端点的2176个内部样本使用两侧变化超过±5 μg·m⁻³构造上涨延续、峰顶转折、下降延续、'
        '谷底转折和其他5类标签。t+1仅用于训练监督，最晚监督值为2021-02-21；第一、最后端点不计算相位监督。'
        '这些标签是回顾性定义，不能当成线上已知的峰顶状态。', '',
        '对有相位标签的真实样本，点损失为0.8×混合预测平方误差＋0.2×对应专家平方误差，ρ=0.20；'
        '两项分配原有真实样本权重，没有额外增加真实样本的总权重。无相位标签的真实端点及GAN端点只用混合预测误差。'
        '另沿用类别平方根倒数加权交叉熵；其系数按训练初始隐层梯度范数预算固定，后续不保证梯度比例恒定。', '',
        '真实相位只指导训练专家的分工；训练时真类别选专家与推理时预测概率混合存在分布差异，可能导致专家坍缩或峰值平滑。'
        'softmax也不能因数值在0与1之间就称已校准概率。', '',
        '模型由上一阶段9126参数增至9291参数，新增165个专家参数；原始预测器为8961参数。'
        '本阶段同时改变模型容量、解码耦合方式及专家损失，属于不完美消融，不能把全部差异归因于单独的“相位耦合”。', '',
        '## 同一政策下的三seed均值', '',
        '内部验证为2021-03-01至2022-02-28，共365天、39个>75 μg·m⁻³高值日、12个连续高值过程。'
        '下表统一使用rmse_selected，浓度误差单位为μg·m⁻³。含漏报峰时按原规则对漏报计3天成本；匹配MAE单独排除漏报，不能独立代表成功。', '',
        '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配MAE/天|漏报/12|误报过程|事件幅度RMSE|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        lines.append('|' + LABEL[arm] + '|' + '|'.join(fmt(mean(arm, field)) for field in FIELDS[:8]) + '|')
    lines += ['', f'全部三个seed同时通过联合改善判据：{"是" if improved else "否"}；'
              f'全部峰时修复判据：{"是" if solved else "否"}。'
              '联合判据要求含漏报峰时严格下降，漏报、误报、匹配偏差总和及整体/高值/普通日/事件幅度误差均不增加；'
              '“修复”还要求三个seed的最高过程峰日及全年预测最大日期均与真实最高峰日相同。', '',
        '## 最高真实过程：三个seed完整列出', '',
        '|seed|方案|事件预测峰日|偏差/天|事件峰值|真实峰日预测值|全年预测最大日期|全年预测最大值|',
        '|---:|---|---|---:|---:|---:|---|---:|']
    primary_highest = highest[highest.policy.eq('rmse_selected')]
    for seed in SEEDS:
        for arm in ARMS:
            row = primary_highest[primary_highest.seed.eq(seed) & primary_highest.arm.eq(arm)].iloc[0]
            lines.append(f'|{seed}|{LABEL[arm]}|{row.event_predicted_peak_date}|'
                         f'{offset(row.event_offset_days) if truth(row.matched) else "漏报"}|'
                         f'{fmt(row.event_predicted_peak)}|{fmt(row.prediction_on_true_peak)}|'
                         f'{row.annual_max_date}|{fmt(row.annual_max)}|')
    true_peak = primary_highest.iloc[0]
    lines += ['', f'真实最高峰为{true_peak.observed_peak_date}，浓度{fmt(true_peak.observed_peak)} μg·m⁻³。'
        '事件匹配的过程峰日与全年最大预测日期分别报告，不能相互替代。', '',
        '## 其他选轮次政策与缺失资格', '',
        '|政策|方案|现有seed数|完整三次|', '|---|---|---:|---|']
    for policy in POLICIES:
        for arm in ARMS:
            group = results[results.policy.eq(policy) & results.arm.eq(arm)]
            lines.append(f'|{policy}|{LABEL[arm]}|{len(group)}|{"是" if len(group) == 3 else "否"}|')
    absent = availability[~availability.present]
    if len(absent):
        lines += ['', '缺少资格的组合：' + '；'.join(f'{row.arm} / seed {row.seed} / {row.policy}'
                    for row in absent.itertuples(index=False)) + '。均保留缺失，不用其他轮次补位，也不计算不完整组合的三seed均值。']
    else:
        lines += ['', '本阶段所列三种政策的三seed结果均可用。']
    lines += ['', 'all_results.csv保留全部政策的单seed结果，all_events.csv保留对应全部12个事件；'
        'complete_three_seed_means.csv提供完整三次均值及样本标准差，policy_availability.csv明确缺失资格，'
        'highest_peak_all_seeds_all_policies.csv逐项列出最高峰、幅度和全年预测最大日期。'
        '图中统一为rmse_selected，不因其他政策表现更好而更换展示轮次。', '',
        'decoder_diagnostics的已完成CSV亦逐项附入报告。名称含oracle、true_phase或DIAGNOSTIC_ONLY的专家结果'
        '使用事后真实标签或诊断性替代解码，仅用于分析专家分工，绝不作为可部署成绩、主结果、选轮次或采用依据。'
        '部署成绩始终是原始预测softmax加权混合输出。', '',
        '## GAN、物化约束与文献边界', '',
        '每seed沿用109条已接受的物化/季节/历史约束GAN端点，权重0.10，没有新训GAN。'
        '合成端点拼接原生真实历史，不构成新观测污染过程，不赋予其来源日期的未来阶段标签。'
        '本阶段保留既有DI/RI物化软约束及可追溯来源，没有新增严格化学动力学方程。'
        'RI=NO₂+MDA8为代理，MDA8与日均O₃统计口径不同，该代理不等于化学守恒。', '',
        '[CaReTS最新稿](https://arxiv.org/html/2511.09789v3)已有趋势分类、偏差回归及概率融合思路；'
        '其方向相对最后已知观测定义，与本次两侧峰顶标签不同，作者匿名代码链接目前已过期，不能称完整复现作者实现。'
        '[多任务峰谷研究](https://link.springer.com/chapter/10.1007/978-3-030-38961-1_22)也已有局部转折任务。'
        '多任务、相位条件专家与概率混合本身不作为创新，本阶段是针对现有失败模式的探索性适配。', '',
        '## 数据边界与核验', '',
        '训练截止2021-02-21，7天空档，验证数值截止2022-02-28，没有外层评价。'
        '输入使用当天环境和截至前一天的PM，因此属于同日估计；不能称提前一天预报。'
        '训练t+1仅用于损失，推理没有未来真实浓度或未来环境输入，没有事后平移预测曲线。', '',
        '该验证年份已多次使用，本阶段还依据上一阶段观察到的失败作出修改，因此属于探索，不能称盲预注册、独立验证或可靠泛化证明。'
        '上游CTGAN插补独立性和小时聚合口径仍待原始记录认证。此前误读旧混合日期摘要的事件已单独留档；本报告只读取封顶结果CSV/JSON。', '',
        '独立审计audit_receipt.json已核实verified=true后才生成此报告；报告另核对365天日期、三方案真实值一致及保存的整体/高值/普通日RMSE。'
        '本报告没有加载模型、没有拟合，也不扩大审计声明的覆盖范围；独立数值核验细节以诊断目录中的回执为准。', '']
    (REPORT / '本轮结论.md').write_text('\n'.join(lines), encoding='utf-8')

    track(__file__)
    track(ROOT / 'report_epl_mlp_20261017.py')
    for path, digest in HASHES.items():
        assert sha(path) == digest, path
    dump(REPORT / 'report_source_hashes.json', HASHES)
    dump(REPORT / 'figure_manifest.json', dict(paths=paths, png_dpi=600, figure_count=3,
        arms=ARMS, seeds=SEEDS, policy='rmse_selected', all_three_seeds=True,
        complete365days=True, all12events=True, validation_start='2021-03-01',
        validation_end='2022-02-28', top_two_events_chosen_by='observed event peak magnitude',
        no_curve_shift=True, generated_from_saved_audited_predictions=True,
        visual_QA='Root must inspect rendered PNGs separately before delivery.'))
    dump(REPORT / 'report_receipt.json', dict(completed=True,
        time=datetime.now(timezone(timedelta(hours=8))).isoformat(), new_fits=0,
        model_loads=0, source_files=len(HASHES), figures=3,
        result_rows=len(results), event_rows=len(events), prediction_files=len(frames),
        availability_rows=len(availability), missing_policy_combinations=len(absent),
        decoder_diagnostic_csv_files=len(diagnostic_tables),
        independent_audit_verified=True, solved=solved, improved=improved,
        no_automatic_adoption=True))
    print(json.dumps(dict(completed=True, figures=3, solved=solved,
                          report=str(REPORT.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
