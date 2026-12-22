"""Zero-fit figures and complete tables for the frozen chemistry spatial screen.

Run only after the parent confirms run_complete. This script reads final capped
CSV/JSON files, never workbooks, feature banks, model files or fit arrays. The
shared-report module supplies plotting helpers; its main is never called and
its source/output files remain unchanged.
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
from matplotlib.lines import Line2D
import report_shared_spatial_20261019 as common


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/chemistry_spatial_pilot_20261019'
REPORT = OUT / 'report'
CAP = pd.Timestamp('2021-02-21')
SEEDS = [42, 2026, 3407]
ARMS = ['L56_local', 'R59_shared_residual', 'B65_new_chem',
        'U65_learned_base', 'P65_softphysics']
PRIMARY = 'P65_softphysics'
PLOT_ARMS = ['L56_local', 'R59_shared_residual', PRIMARY]
FOLDS = [('2018', '2018-03-01', '2019-02-28'),
         ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
CODE = dict(zip(ARMS, ['L56', 'R59', 'B65', 'U65', 'P65']))
LABEL = dict(zip(ARMS, ['L56 本地', 'R59 共享偏离', 'B65 加化学',
                      'U65 校正基准', 'P65 基准先验']))
COLOR = dict(zip(ARMS, ['#888888', '#0072B2', '#009E73', '#9966A3', '#D55E00']))
LINE = dict(zip(ARMS, ['--', '-', ':', '--', '-.']))
MAIN_FIELDS = ['rmse_all', 'rmse_high', 'rmse_clean', 'weighted_timing_cost',
               'matched_peak_time_mae', 'n_missed_events',
               'n_false_predicted_events', 'event_peak_amplitude_rmse']
WIDTH_MM, DPI = 180., 600
HASHES = {}
LABEL_NOTE = '“观测”为最终数据表参考标签；上游无逐单元格标记，不能逐值认证原始实测。'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    assert path.suffix.lower() in ['.csv', '.json', '.py'], path
    if path.suffix.lower() != '.py':
        assert path.parent == OUT.resolve(), 'Only this experiment final outcomes may be read.'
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


def validate(metrics, events, daily, pooled, supplied_means, inventory, complete):
    for table in [metrics, events, daily, inventory]:
        table['fold'] = table.fold.astype(str)
    assert len(metrics) == len(inventory) == 45
    assert len(events) == 810 and len(daily) == 16335
    assert len(pooled) == 15 and len(supplied_means) == 5
    assert set(metrics.seed) == set(SEEDS) and set(metrics.arm) == set(ARMS)
    for table, keys in [(metrics, ['seed', 'fold', 'arm']),
                        (inventory, ['seed', 'fold', 'arm']),
                        (pooled, ['seed', 'arm']),
                        (daily, ['seed', 'fold', 'arm', 'date']),
                        (events, ['seed', 'fold', 'arm', 'event_id'])]:
        assert not table.duplicated(keys).any()
    assert int(inventory.actual_new_tree_fits.sum()) == complete['actual_new_tree_fits']
    assert int(inventory.cached_control.map(common.truth).sum()) == 18
    assert int(inventory.aliased.map(common.truth).sum()) == complete['P_tree_aliases']
    assert complete['actual_new_tree_fits'] + complete['P_tree_aliases'] == 27
    assert (inventory.loc[inventory.arm.isin(ARMS[:2]), 'actual_new_tree_fits'] == 0).all()
    daily['date'] = pd.to_datetime(daily.date)
    assert daily.date.min() == pd.Timestamp(FOLDS[0][1]) and daily.date.max() == CAP
    assert (daily.date <= CAP).all()
    assert np.isfinite(daily[['observed_pm25', 'observed_lag1', 'predicted_pm25']]).all().all()
    assert (daily.predicted_pm25 >= 0).all()
    for col in ['observed_start', 'observed_end', 'observed_peak_date']:
        dates = pd.to_datetime(events[col])
        assert dates.notna().all() and (dates <= CAP).all()
    assert (pd.to_datetime(events.predicted_peak_date.dropna()) <= CAP).all()
    for col in ['peak_date', 'maximum_prediction_date']:
        assert (pd.to_datetime(metrics[col]) <= CAP).all()
    frames, checks = {}, []
    for fold, start, end in FOLDS:
        expected = pd.date_range(start, end)
        same_truth, same_events = None, None
        for seed in SEEDS:
            for arm in ARMS:
                key = (seed, fold, arm)
                frame = daily[daily.seed.eq(seed) & daily.fold.eq(fold) & daily.arm.eq(arm)]
                frame = frame.copy().sort_values('date').reset_index(drop=True)
                assert len(frame) == len(expected), key
                np.testing.assert_array_equal(frame.date.to_numpy(), expected.to_numpy())
                y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
                if same_truth is None:
                    same_truth = y.copy()
                else:
                    np.testing.assert_array_equal(y, same_truth)
                row = metrics[metrics.seed.eq(seed) & metrics.fold.eq(fold) & metrics.arm.eq(arm)].iloc[0]
                for suffix, mask in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75)]:
                    value = float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2)))
                    np.testing.assert_allclose(value, float(row['rmse_' + suffix]), rtol=1e-12, atol=1e-10)
                ee = events[events.seed.eq(seed) & events.fold.eq(fold) & events.arm.eq(arm)].sort_values('event_id')
                assert len(ee) == int(row.n_observed_events) and len(ee) > 0
                assert int((~ee.matched.map(common.truth)).sum()) == int(row.n_missed_events)
                canon = ee[['event_id', 'observed_start', 'observed_end',
                            'observed_peak_date', 'observed_peak']].reset_index(drop=True)
                if same_events is None:
                    same_events = canon
                else:
                    pd.testing.assert_frame_equal(same_events, canon, check_dtype=False)
                frames[key] = frame
                checks.append(dict(seed=seed, fold=fold, arm=arm, n=len(frame),
                                   start=start, end=end, events=len(ee),
                                   saved_RMSE_recomputed=True, missed_count_recomputed=True))
    for seed in SEEDS:
        for arm in ARMS:
            mask = lambda table: table.seed.eq(seed) & table.arm.eq(arm)
            frame, ee, mm = daily[mask(daily)], events[mask(events)], metrics[mask(metrics)]
            y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
            row = pooled[mask(pooled)].iloc[0]
            assert len(frame) == int(row.n) == 1089 and len(ee) == 54
            for suffix, include in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75)]:
                value = float(np.sqrt(np.mean((p[include] - y[include]) ** 2)))
                np.testing.assert_allclose(value, float(row['rmse_' + suffix]), rtol=1e-12, atol=1e-10)
            weights = np.maximum(ee.observed_peak.to_numpy(float) - 75., 1.)
            costs = np.array([abs(float(v)) if common.truth(m) else 3.
                              for v, m in zip(ee.peak_offset_days, ee.matched)])
            np.testing.assert_allclose(float(weights @ costs / weights.sum()),
                                       float(row.weighted_timing_cost), rtol=1e-12, atol=1e-10)
            for name in ['n_missed_events', 'n_false_predicted_events',
                         'matched_peak_time_absolute_error_sum', 'n_matched_events', 'on_time_events']:
                assert int(mm[name].sum()) == int(row[name])
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        source = supplied_means[supplied_means.arm.eq(arm)].iloc[0]
        for name in MAIN_FIELDS:
            np.testing.assert_allclose(float(group[name].mean()), float(source[name]), rtol=1e-12, atol=1e-10)
    return frames, checks


def configure_helpers():
    # Globals apply only to the imported helper module in this Python process.
    # No shared-study code or results are rewritten, and its main is not run.
    for name, value in dict(OUT=OUT, REPORT=REPORT, CAP=CAP, SEEDS=SEEDS,
                            ARMS=ARMS, FOLDS=FOLDS, CODE=CODE, LABEL=LABEL,
                            COLOR=COLOR, LINE=LINE, WIDTH_MM=WIDTH_MM,
                            WIDTH_IN=WIDTH_MM / 25.4, DPI=DPI, LABEL_NOTE=LABEL_NOTE).items():
        setattr(common, name, value)


def plot_paired(pooled):
    fields = [('rmse_all', '整体RMSE / (μg·m⁻³)'),
              ('rmse_high', '高值日RMSE / (μg·m⁻³)'),
              ('rmse_clean', '普通日RMSE / (μg·m⁻³)'),
              ('weighted_timing_cost', '含漏报峰时 / 天')]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_MM / 25.4, 4.45))
    fig.subplots_adjust(left=.10, right=.985, bottom=.22, top=.935, hspace=.54, wspace=.35)
    markers, jitter, panels = ['o', 's', '^'], [-.07, 0., .07], []
    short_labels = ['L56\n本地', 'R59\n共享偏离', 'B65\n加化学', 'U65\n校正基准', 'P65\n基准先验']
    for index, (ax, (name, title)) in enumerate(zip(axes.flat, fields)):
        common.design.axes_style(ax)
        data = np.stack([pooled[pooled.arm.eq(a)].set_index('seed').loc[SEEDS, name].to_numpy(float)
                         for a in ARMS])
        assert data.shape == (5, 3) and np.isfinite(data).all()
        for si, seed in enumerate(SEEDS):
            ax.plot(np.arange(5) + jitter[si], data[:, si], color='#C6C6C6', lw=.60, zorder=1)
        for ai, arm in enumerate(ARMS):
            for si, seed in enumerate(SEEDS):
                ax.scatter(ai + jitter[si], data[ai, si], marker=markers[si],
                           s=17, facecolors=COLOR[arm], edgecolors='white', lw=.3, zorder=3)
            ax.plot([ai - .19, ai + .19], [data[ai].mean()] * 2, color=COLOR[arm], lw=1.3, zorder=4)
        ax.set_xlim(-.38, 4.38)
        ax.set_xticks(range(5), short_labels, fontproperties=common.design.cjk(6.5))
        ax.set_title(f'({chr(97 + index)}) {title}', loc='left', fontproperties=common.design.cjk(7.4))
        ax.margins(y=.20)
        panels.append(dict(metric=name, seeds=SEEDS, arms=ARMS,
            source='per-seed pooled_metrics.csv over the same three folds',
            per_seed_days=1089, paired_by='seed', horizontal_bar='mean of three seed metrics',
            never_computed_from_mean_trajectory=True))
    handles = [Line2D([], [], color='#444444', marker=m, ms=3.5, ls='None', label=f'seed {seed}')
               for seed, m in zip(SEEDS, markers)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .095),
               ncol=3, prop=common.design.cjk(7.), columnspacing=1.7, handlelength=1.)
    fig.text(.54, .055, '点为每seed三折池化指标；灰线配对同一seed；短横线为三个指标均值。',
             ha='center', fontproperties=common.design.cjk(6.6))
    fig.text(.54, .030, '同日浓度估计；先验仅作用于低维基准，残差树可抵消先验。',
             ha='center', fontproperties=common.design.cjk(6.6))
    fig.text(.54, .010, LABEL_NOTE, ha='center', fontproperties=common.design.cjk(6.2))
    return common.save_figure(fig, 'Fig03_五方案三个种子池化指标_配对比较', panels)


def main():
    assert not REPORT.exists(), 'Preserve reports; never overwrite.'
    complete = read('run_complete.json')
    assert complete['completed'] is True and complete['logical_new_tree_arms'] == 27
    assert complete['reused_control_models'] == 18 and complete['actual_lowdim_model_fits'] == 6
    assert complete['new_GAN_fits'] == 0 and complete['maximum_numeric_date'] == '2021-02-21'
    assert complete['old_internal_validation_read'] is False and complete['outer_evaluation'] is False
    assert complete['final_problem_solved'] is False and complete['adopted'] is False
    assert complete['actual_refits'] == 0
    metrics, events, daily = csv('fold_metrics.csv'), csv('event_metrics.csv'), csv('all_daily_predictions.csv')
    pooled, supplied_means = csv('pooled_metrics.csv'), csv('three_seed_means.csv')
    inventory, comparisons = csv('fit_inventory.csv'), csv('secondary_comparisons.csv')
    baseline_complete, baseline_fits = read('baselines_complete.json'), read('baseline_fit_inventory.json')
    decision, protocol = read('screening_decision.json'), read('protocol_before_training.json')
    assert decision['primary'] == protocol['protocol']['primary'] == PRIMARY
    assert decision['final_problem_solved'] is False and decision['adopted'] is False
    assert decision['primary_passed_all_three'] == complete['primary_passed_all_three']
    assert decision['training_screen_repaired'] == complete['training_screen_repaired']
    assert set(r['seed'] for r in decision['results']) == set(SEEDS)
    assert len(comparisons) == 12 and baseline_complete['completed'] is True
    assert len(baseline_fits) == baseline_complete['actual_lowdim_model_fits'] == 6
    assert complete['actual_new_tree_fits'] == baseline_complete['expected_new_tree_fits']
    frames, checks = validate(metrics, events, daily, pooled, supplied_means, inventory, complete)
    configure_helpers()
    groups, mean_curves = common.trajectory_tables(frames)
    highest_all, highest_compact = common.highest_tables(metrics, events)
    assert len(highest_all) == 45 and len(highest_compact) == 15
    means_long = []
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        for field in MAIN_FIELDS:
            means_long.append(dict(arm=arm, metric=field, mean=float(group[field].mean()),
                sd=float(group[field].std(ddof=1)), n_seeds=3, complete_three_seeds=True,
                scope='mean of per-seed metrics pooled over three folds, not scores of mean curve'))
    coefficient_rows, baseline_summaries = [], []
    for row in baseline_fits:
        assert pd.Timestamp(row['latest_training_date']) <= CAP
        baseline_summaries.append(dict(fold=str(row['fold']), kind=row['kind'],
            eta=float(row['eta']), objective=float(row['objective']),
            sign_penalty=float(row['sign_penalty']), gradient_Linf=float(row['gradient_Linf']),
            actual_active_regime=json.dumps(row['actual_active_regime']),
            latest_training_date=row['latest_training_date'],
            baseline_only_not_final_output=True))
        for name, value in zip(row['feature_names'], row['theta']):
            coefficient_rows.append(dict(fold=str(row['fold']), kind=row['kind'],
                feature=name, theta=float(value), eta=float(row['eta']),
                sign_penalty=float(row['sign_penalty']), gradient_Linf=float(row['gradient_Linf']),
                baseline_only_not_final_output=True))
    assert len(coefficient_rows) == 42
    REPORT.mkdir()
    (REPORT / 'figures').mkdir()
    for name, table in [('all_fold_metrics.csv', metrics), ('all_event_metrics.csv', events),
                        ('all_daily_predictions.csv', daily), ('all_seed_pooled_metrics.csv', pooled),
                        ('three_seed_means.csv', supplied_means),
                        ('three_seed_means_sd_long.csv', pd.DataFrame(means_long)),
                        ('highest_process_all45_cases.csv', highest_all),
                        ('highest_process_fifteen_group_summary.csv', highest_compact),
                        ('all_fit_inventory.csv', inventory), ('all_secondary_comparisons.csv', comparisons),
                        ('lowdim_coefficients_all6_models.csv', pd.DataFrame(coefficient_rows)),
                        ('lowdim_summary_all6_models.csv', pd.DataFrame(baseline_summaries)),
                        ('mean_trajectory_plot_data_NOT_seed_metric_means.csv', mean_curves)]:
        save(name, table)
    dump(REPORT / 'baseline_alias_decisions.json', baseline_complete)
    dump(REPORT / 'screening_decision_unchanged.json', decision)
    common.design.style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7.5,
                         'axes.labelsize': 8., 'axes.titlesize': 7.8})
    # The two trajectory figures are prespecified main contrasts; complete
    # five-arm trajectories and all individual results remain in report CSVs.
    common.ARMS = PLOT_ARMS
    paths, figure_records = common.plot_trajectories(groups, highest_compact)
    common.ARMS = ARMS
    more_paths, figure_record = plot_paired(pooled)
    paths += more_paths
    figure_records.append(figure_record)
    def mean(arm, field):
        return float(supplied_means[supplied_means.arm.eq(arm)].iloc[0][field])
    lines = ['# 化学空间信息与基准软先验：同日浓度估计', '',
        f'三个固定seed（42、2026、3407）、三个时间折；长沙1089个评价日、54个参考高值过程。'
        f'本轮新增{complete["actual_new_tree_fits"]}次树模型拟合和6个低维模型，'
        f'复用18个既有对照；P与U按训练状态完全一致条件复用{complete["P_tree_aliases"]}次。'
        '复用判定不使用评价成绩。没有新增GAN或重复拟合。', '',
        '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配MAE/天|漏报/54|误报过程|事件幅度RMSE|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        lines.append('|' + LABEL[arm] + '|' + '|'.join(common.fmt(mean(arm, key)) for key in MAIN_FIELDS) + '|')
    lines += ['', '浓度误差单位μg·m⁻³。每seed先合并三折逐日平方误差计算池化RMSE，再求三个seed指标均值；'
        '没有对折RMSE直接平均，也没有用均值曲线误差代替三个seed指标均值。'
        '图1、2为全部三个seed逐日均值及最小—最大范围，浅带不是置信区间；图3是每seed实际池化指标。', '',
        '图表中的“观测”“真实”指用户最终数据表参考标签。上游CTGAN没有逐单元格真实/插补标记，'
        '不能认证每个参考数值都是原始实测。', '',
        '## 方法分解', '',
        'L56是长沙本地训练对照；R59是三城共享训练、预测相对另外两城同日PM均值b的偏离。'
        'B65沿用R59的b及共享样本，新增邻城NO₂、DI、RI代理的均值和目标城相对均值的差。'
        '6列在已有目标城变量条件下只有3项新增独立邻城化学摘要，不能说新增6项独立观测。'
        'R59→B65检验这些化学信息及其表达。', '',
        'B65→U65保持相同65列、样本、顺序和树预算，改用训练拟合的七参数基准g，再拟合y−g的残差树。'
        '低维基准与树在同一训练样本上拟合，这是样本内加性分解，不是OOF堆叠。'
        'U65→P65只在g的低维系数拟合加入η=0.2平方hinge软符号偏好：NO₂和RI对比为正向、DI对比为负向。'
        'P65是预先固定主方案。R59→P65是直接次级对照，B/U/P分解结果全部保留。', '',
        'b只是另外两城同日参考PM均值这一统计基准，不是物理区域源解析。g的软符号偏好仅是代理先验，'
        '不是PM/NO₂固定比例、化学质量守恒或交底书原生成器损失。下游残差树可抵消g，'
        '不能声称最终输出满足单调物理规律。RI使用NO₂+MDA8，混用日均与日最大8小时口径，仍有代理局限。', '',
        'g的条件系数软符号偏好与交底书对GAN生成样本的边际协方差约束不是同一数学对象。'
        '因此P65相对U65无收益或变差，只能评价本轮固定数据和划分下的基准先验，'
        '不能据此否定原GAN物化约束或相应物理机制。', '',
        '低维系数、先验惩罚和梯度记录见lowdim_coefficients_all6_models.csv；'
        '全部训练状态复用决定见baseline_alias_decisions.json。若P与U状态相同，'
        '应解释为本数据下该先验未改变前向模型，不能把复用计为新增实验证据。', '',
        '## 固定最高过程', '',
        '窗口按每折最高参考过程起止日期向前后各扩5日固定。偏差顺序为42／2026／3407；'
        '漏报沿用事件匹配结果，不用窗口最大值代替。图1只画预先指定L56/R59/P65，表保留全部五方案。', '',
        '|时间折|方案|参考峰日|参考峰值|真峰日预测均值|三seed峰日偏差/天|',
        '|---|---|---|---:|---:|---|']
    for row in highest_compact.itertuples(index=False):
        lines.append(f'|{row.fold}|{CODE[row.arm]}|{row.observed_peak_date}|{row.observed_peak:.1f}|'
                     f'{row.true_peak_day_prediction_mean:.1f}|{row.matched_offset_seed_order}|')
    lines += ['', '全部45个最高过程实例（27个逻辑新方案实例、18个复用对照）、810条事件、'
        '16335条逐日结果、45条折指标及15条seed池化指标全部保留。'
        '最高过程实例表包含匹配峰日/峰值、真峰日幅度、漏报、每折预测全局最大日期与值。'
        '完整1089日期图无有利选日、平移或择seed。', '',
        '## 唯一主门槛', '',
        '唯一主检验是P65对相同seed的L56：整体/高值/普通日RMSE、漏报、误报、'
        '匹配时间绝对偏差总和及事件幅度RMSE均不增，含漏报峰时严格下降且至少两折下降；'
        '全部三个seed均须通过。峰时修复还要求九个最高过程匹配偏差为0、'
        '每折预测全局最大日期等于真实全局最大日期。', '',
        f'P65联合门槛三个seed全部通过：{"是" if decision["primary_passed_all_three"] else "否"}；'
        f'训练时期峰时修复判据：{"通过" if decision["training_screen_repaired"] else "未通过"}。'
        '不因B65或U65成绩更好而事后更换主方案或另设门槛，不自动采纳模型，不宣布最终问题解决。', '']
    for row in decision['results']:
        failed = [key for key, passed in row['requirements'].items() if not passed]
        lines.append(f'- seed {row["seed"]}：联合门槛{"通过" if row["primary_passed"] else "未通过"}；'
            f'三个最高过程及全局最大日期全部对齐：{"是" if row["all_three_highest_processes_aligned"] else "否"}。'
            + ('未通过项：' + '、'.join(failed) + '。' if failed else ''))
    lines += ['', '训练状态复用决定（在树拟合前固定）：', '']
    for row in baseline_complete['alias_decisions']:
        lines.append(f'- 时间折{row["fold"]}：P与U完整前向状态'
            + ('bitwise相同，三个seed复用U树。' if row['P_aliases_U'] else '不相同，三个seed分别拟合P树。'))
    lines += ['', '输入包括同日邻城PM和三城当天化学/环境信息，这是用户确认的同日浓度估计，'
        '不能称提前一天预报。目标城同日PM及其派生信息不进入该城输入；三城统一按日期切折，留7天空档。'
        '本轮未读2021-02-21之后的数值、不碰后续内部验证或外层测试。', '',
        '这些历史时间折已经多次用于探索，本轮不是独立盲验证。最终数据上游CTGAN拟合范围、逐单元格来源及'
        '业务观测到达时刻未认证。共享同日记录也不等于独立污染过程数量增加三倍。'
        '本轮没有新训GAN；已有GAN及物化资产保持原样。', '',
        '报告只读本轮完成的CSV/JSON，复算日期、参考标签一致性、浓度误差、漏报数和含漏报峰时；'
        '没有加载模型或拟合。报告复算不替代独立来源及模型审计。', '']
    (REPORT / '本轮结论.md').write_text('\n'.join(lines), encoding='utf-8')
    for source in [__file__, ROOT / 'report_shared_spatial_20261019.py', ROOT / 'report_epl_mlp_20261017.py']:
        track(source)
    for path, digest in HASHES.items():
        assert sha(path) == digest, path
    dump(REPORT / 'report_source_hashes.json', HASHES)
    data_hashes = {p: h for p, h in HASHES.items() if Path(p).suffix in ['.csv', '.json']}
    dump(REPORT / 'figure_manifest.json', dict(paths=paths, figures=figure_records,
        figure_count=3, total_axes=10, width_mm=WIDTH_MM, png_dpi=DPI,
        formats=['png', 'svg', 'pdf'], seeds=SEEDS, all_three_seeds=True,
        arms=ARMS, all_arms=ARMS, trajectory_plot_arms=PLOT_ARMS, paired_plot_arms=ARMS,
        task='user-confirmed same-day concentration estimation', primary=PRIMARY,
        sole_primary_gate_comparator='L56_local', secondary_direct_comparator='R59_shared_residual',
        date_ranges=[dict(fold=f, start=s, end=e) for f, s, e in FOLDS],
        maximum_numeric_date='2021-02-21', per_seed_days=1089, per_seed_true_events=54,
        band='pointwise minimum/maximum of three seeds, not confidence interval',
        metric_summary='mean of per-seed pooled metrics, never score of mean prediction',
        reference_label_provenance='Final tables, upstream CTGAN per-cell provenance unavailable',
        physics='Soft proxy prior on lowdimensional g only; residual tree may counteract it; no conservation claim',
        render_params=dict(chinese_font='SimSun', latin_font='Times New Roman', base_font_pt=7.5,
            legend_font_pt=7., png_dpi=DPI, svg_fonttype='path', pdf_fonttype=42, bbox_inches=None),
        data_hashes=data_hashes, no_date_shift=True, no_favourable_seed_selection=True,
        new_fits=0, new_report_fits=0, model_loads=0,
        visual_QA='Inspect all rendered PNGs before delivery.'))
    dump(REPORT / 'report_receipt.json', dict(completed=True,
        time=datetime.now(timezone(timedelta(hours=8))).isoformat(), new_fits=0, model_loads=0,
        source_files=len(HASHES), figures=3, output_images=len(paths), metric_rows=len(metrics),
        event_rows=len(events), daily_rows=len(daily), pooled_rows=len(pooled), highest_cases=45,
        complete_three_seeds=True, maximum_numeric_date='2021-02-21', checks=checks,
        primary=PRIMARY, sole_primary_comparator='L56_local',
        primary_passed_all_three=bool(decision['primary_passed_all_three']),
        training_screen_repaired=bool(decision['training_screen_repaired']),
        actual_experiment_tree_fits=complete['actual_new_tree_fits'],
        lowdim_fits=6, control_models_reused=18, P_tree_aliases=complete['P_tree_aliases'],
        final_problem_solved=False, adopted=False))
    print(json.dumps(dict(completed=True, figures=3, paths=paths,
                          report=str(REPORT.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
