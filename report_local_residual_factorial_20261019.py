"""Zero-fit report of the prespecified local/shared x direct/residual screen.

Read only this study's final capped CSV/JSON. No workbook, feature bank, model
or late-period result is loaded. Run only when the parent confirms completion.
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
OUT = ROOT / 'outputs/local_residual_factorial_20261019'
REPORT = OUT / 'report'
CAP = pd.Timestamp('2021-02-21')
SEEDS = [42, 2026, 3407]
ARMS = ['L56_local', 'S59_shared_direct', 'R59_shared_residual', 'L56_residual']
PRIMARY = 'L56_residual'
PLOT_ARMS = ['L56_local', 'R59_shared_residual', PRIMARY]
FOLDS = [('2018', '2018-03-01', '2019-02-28'),
         ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
CODE = dict(zip(ARMS, ['L56-D', 'S59-D', 'S59-R', 'L56-R']))
LABEL = dict(zip(ARMS, ['L56-D 本地直接', 'S59-D 共享直接',
                      'S59-R 共享偏离', 'L56-R 本地偏离']))
COLOR = dict(zip(ARMS, ['#888888', '#009E73', '#0072B2', '#D55E00']))
LINE = dict(zip(ARMS, ['--', ':', '-', '-.']))
FIELDS = ['rmse_all', 'rmse_high', 'rmse_clean', 'weighted_timing_cost',
          'matched_peak_time_mae', 'n_missed_events',
          'n_false_predicted_events', 'event_peak_amplitude_rmse', 'bias_high']
WIDTH_MM, DPI = 180., 600
LABEL_NOTE = '“观测”为最终数据表参考标签；上游无逐单元格标记，不能逐值认证原始实测。'
HASHES = {}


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


def validate(metrics, events, daily, pooled, means, inventory, interaction, interaction_summary):
    for table in [metrics, events, daily, inventory, interaction]:
        table['fold'] = table.fold.astype(str)
    assert len(metrics) == len(inventory) == 36
    assert len(events) == 648 and len(daily) == 13068
    assert len(pooled) == 12 and len(means) == 4
    assert len(interaction) == 3267 and len(interaction_summary) == 36
    assert set(metrics.seed) == set(SEEDS) and set(metrics.arm) == set(ARMS)
    for table, keys in [(metrics, ['seed', 'fold', 'arm']), (inventory, ['seed', 'fold', 'arm']),
                        (pooled, ['seed', 'arm']), (daily, ['seed', 'fold', 'arm', 'date']),
                        (events, ['seed', 'fold', 'arm', 'event_id']),
                        (interaction, ['seed', 'fold', 'date'])]:
        assert not table.duplicated(keys).any()
    assert int(inventory.actual_new_fits.sum()) == 9
    assert (inventory.loc[inventory.arm.ne(PRIMARY), 'actual_new_fits'] == 0).all()
    assert (inventory.loc[inventory.arm.eq(PRIMARY), 'actual_new_fits'] == 1).all()
    daily['date'], interaction['date'] = pd.to_datetime(daily.date), pd.to_datetime(interaction.date)
    assert daily.date.min() == pd.Timestamp(FOLDS[0][1]) and daily.date.max() == CAP
    assert (daily.date <= CAP).all() and (interaction.date <= CAP).all()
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
        same_y, same_events = None, None
        for seed in SEEDS:
            for arm in ARMS:
                key = (seed, fold, arm)
                frame = daily[daily.seed.eq(seed) & daily.fold.eq(fold) & daily.arm.eq(arm)]
                frame = frame.copy().sort_values('date').reset_index(drop=True)
                assert len(frame) == len(expected), key
                np.testing.assert_array_equal(frame.date.to_numpy(), expected.to_numpy())
                y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
                if same_y is None:
                    same_y = y.copy()
                else:
                    np.testing.assert_array_equal(y, same_y)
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
                    start=start, end=end, events=len(ee), saved_RMSE_recomputed=True,
                    missed_count_recomputed=True))
    for seed in SEEDS:
        for arm in ARMS:
            choose = lambda table: table.seed.eq(seed) & table.arm.eq(arm)
            frame, ee, mm = daily[choose(daily)], events[choose(events)], metrics[choose(metrics)]
            y, p = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
            row = pooled[choose(pooled)].iloc[0]
            assert len(frame) == int(row.n) == 1089 and len(ee) == 54
            for suffix, mask in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75)]:
                error = p[mask] - y[mask]
                for prefix, value in [('rmse_', np.sqrt(np.mean(error ** 2))),
                                      ('mae_', np.mean(abs(error))), ('bias_', np.mean(error))]:
                    np.testing.assert_allclose(float(value), float(row[prefix + suffix]), rtol=1e-12, atol=1e-10)
            w = np.maximum(ee.observed_peak.to_numpy(float) - 75., 1.)
            costs = np.array([abs(float(v)) if common.truth(m) else 3.
                              for v, m in zip(ee.peak_offset_days, ee.matched)])
            np.testing.assert_allclose(float(w @ costs / w.sum()),
                                       float(row.weighted_timing_cost), rtol=1e-12, atol=1e-10)
            for name in ['n_missed_events', 'n_false_predicted_events',
                         'matched_peak_time_absolute_error_sum', 'n_matched_events', 'on_time_events']:
                assert int(mm[name].sum()) == int(row[name])
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        source = means[means.arm.eq(arm)].iloc[0]
        for name in FIELDS:
            np.testing.assert_allclose(float(group[name].mean()), float(source[name]), rtol=1e-12, atol=1e-10)
    # Independently reconstruct the prespecified paired, per-date SE contrast.
    dd = daily.copy()
    dd['SE'] = (dd.predicted_pm25 - dd.observed_pm25) ** 2
    expected = dd.pivot(index=['seed', 'fold', 'date'], columns='arm', values='SE').sort_index()
    actual = interaction.set_index(['seed', 'fold', 'date']).sort_index()
    pd.testing.assert_index_equal(expected.index, actual.index)
    for arm in ARMS:
        np.testing.assert_allclose(expected[arm], actual[arm], rtol=1e-12, atol=1e-10)
    shared = expected.R59_shared_residual - expected.S59_shared_direct
    local = expected[PRIMARY] - expected.L56_local
    for col, value in [('coordinate_effect_shared_SE', shared), ('coordinate_effect_local_SE', local),
                       ('sharing_by_coordinate_SE_interaction', shared - local)]:
        np.testing.assert_allclose(value, actual[col], rtol=1e-12, atol=1e-10)
    for row in interaction_summary.to_dict('records'):
        sub = interaction[interaction.seed.eq(int(row['seed']))]
        if row['scope'] == 'fold':
            sub = sub[sub.fold.eq(str(int(row['fold'])))]
        else:
            assert row['scope'] == 'pooled'
        if row['group'] == 'high':
            sub = sub[sub.observed_pm25.gt(75)]
        elif row['group'] == 'ordinary':
            sub = sub[sub.observed_pm25.le(75)]
        else:
            assert row['group'] == 'all'
        assert len(sub) == int(row['n'])
        for a, b in [('coordinate_effect_shared_SE', 'shared_coordinate_mean_SE_difference'),
                     ('coordinate_effect_local_SE', 'local_coordinate_mean_SE_difference'),
                     ('sharing_by_coordinate_SE_interaction', 'sharing_by_coordinate_mean_SE_interaction')]:
            np.testing.assert_allclose(float(sub[a].mean()), float(row[b]), rtol=1e-12, atol=1e-10)
    return frames, checks


def configure_helpers():
    for name, value in dict(OUT=OUT, REPORT=REPORT, CAP=CAP, SEEDS=SEEDS, ARMS=ARMS,
        FOLDS=FOLDS, CODE=CODE, LABEL=LABEL, COLOR=COLOR, LINE=LINE,
        WIDTH_MM=WIDTH_MM, WIDTH_IN=WIDTH_MM / 25.4, DPI=DPI, LABEL_NOTE=LABEL_NOTE).items():
        setattr(common, name, value)


def paired_figure(pooled):
    fields = [('rmse_all', '整体RMSE / (μg·m⁻³)'), ('rmse_high', '高值日RMSE / (μg·m⁻³)'),
              ('rmse_clean', '普通日RMSE / (μg·m⁻³)'), ('weighted_timing_cost', '含漏报峰时 / 天')]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_MM / 25.4, 4.35))
    fig.subplots_adjust(left=.10, right=.985, bottom=.21, top=.935, hspace=.53, wspace=.34)
    markers, jitter, panels = ['o', 's', '^'], [-.07, 0., .07], []
    labels = ['L56-D\n本地直接', 'S59-D\n共享直接', 'S59-R\n共享偏离', 'L56-R\n本地偏离']
    for index, (ax, (name, title)) in enumerate(zip(axes.flat, fields)):
        common.design.axes_style(ax)
        data = np.stack([pooled[pooled.arm.eq(a)].set_index('seed').loc[SEEDS, name].to_numpy(float) for a in ARMS])
        assert data.shape == (4, 3) and np.isfinite(data).all()
        for si, seed in enumerate(SEEDS):
            ax.plot(np.arange(4) + jitter[si], data[:, si], color='#C6C6C6', lw=.6, zorder=1)
        for ai, arm in enumerate(ARMS):
            for si, seed in enumerate(SEEDS):
                ax.scatter(ai + jitter[si], data[ai, si], marker=markers[si], s=17,
                           facecolors=COLOR[arm], edgecolors='white', lw=.3, zorder=3)
            ax.plot([ai - .18, ai + .18], [data[ai].mean()] * 2, color=COLOR[arm], lw=1.3, zorder=4)
        ax.set_xlim(-.38, 3.38)
        ax.set_xticks(range(4), labels, fontproperties=common.design.cjk(6.7))
        ax.set_title(f'({chr(97 + index)}) {title}', loc='left', fontproperties=common.design.cjk(7.4))
        ax.margins(y=.20)
        panels.append(dict(metric=name, seeds=SEEDS, arms=ARMS, source='per-seed three-fold pooled_metrics.csv',
            per_seed_days=1089, paired_by='seed', horizontal_bar='mean of three seed metrics',
            never_computed_from_mean_trajectory=True))
    handles = [Line2D([], [], color='#444444', marker=m, ms=3.5, ls='None', label=f'seed {s}')
               for s, m in zip(SEEDS, markers)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .085), ncol=3,
               prop=common.design.cjk(7.), columnspacing=1.7, handlelength=1.)
    fig.text(.54, .045, '同日浓度估计；点为每seed池化指标，灰线配对同一seed；短横线为指标均值。',
             ha='center', fontproperties=common.design.cjk(6.6))
    fig.text(.54, .012, LABEL_NOTE, ha='center', fontproperties=common.design.cjk(6.3))
    return common.save_figure(fig, 'Fig03_四格方案三个种子池化指标_配对比较', panels)


def main():
    assert not REPORT.exists(), 'Never overwrite delivered reports.'
    complete, decision = read('run_complete.json'), read('screening_decision.json')
    protocol = read('protocol_before_training.json')['protocol']
    assert complete['completed'] is True and complete['primary'] == decision['primary'] == protocol['primary'] == PRIMARY
    assert complete['actual_new_tree_fits'] == 9 and complete['cached_control_models'] == 27
    assert complete['new_GAN_fits'] == complete['new_lowdim_fits'] == complete['actual_refits'] == 0
    assert complete['maximum_numeric_date'] == '2021-02-21'
    assert complete['old_internal_validation_read'] is False and complete['outer_evaluation'] is False
    assert complete['final_problem_solved'] is False and complete['adopted'] is False
    assert decision['primary_passed_all_three'] == complete['primary_passed_all_three']
    assert decision['training_screen_repaired'] == complete['training_screen_repaired']
    assert set(r['seed'] for r in decision['results']) == set(SEEDS)
    assert protocol['arms'] == ARMS and protocol['seeds'] == SEEDS
    metrics, events, daily = csv('fold_metrics.csv'), csv('event_metrics.csv'), csv('all_daily_predictions.csv')
    pooled, means, inventory = csv('pooled_metrics.csv'), csv('three_seed_means.csv'), csv('fit_inventory.csv')
    interaction, interaction_summary = csv('squared_error_interaction_daily.csv'), csv('squared_error_interaction_summary.csv')
    frames, checks = validate(metrics, events, daily, pooled, means, inventory, interaction, interaction_summary)
    configure_helpers()
    groups, mean_curves = common.trajectory_tables(frames)
    highest_all, highest_compact = common.highest_tables(metrics, events)
    assert len(highest_all) == 36 and len(highest_compact) == 12
    means_long = []
    for arm in ARMS:
        group = pooled[pooled.arm.eq(arm)].set_index('seed').loc[SEEDS]
        for field in FIELDS:
            means_long.append(dict(arm=arm, metric=field, mean=float(group[field].mean()),
                sd=float(group[field].std(ddof=1)), n_seeds=3, complete_three_seeds=True,
                scope='mean of per-seed metrics pooled over three folds; not mean-trajectory score'))
    REPORT.mkdir()
    (REPORT / 'figures').mkdir()
    for name, table in [('all_fold_metrics.csv', metrics), ('all_event_metrics.csv', events),
        ('all_daily_predictions.csv', daily), ('all_seed_pooled_metrics.csv', pooled),
        ('three_seed_means.csv', means), ('three_seed_means_sd_long.csv', pd.DataFrame(means_long)),
        ('highest_process_all36_cases.csv', highest_all), ('highest_process_twelve_group_summary.csv', highest_compact),
        ('all_fit_inventory.csv', inventory), ('squared_error_interaction_daily.csv', interaction),
        ('squared_error_interaction_summary.csv', interaction_summary),
        ('mean_trajectory_plot_data_NOT_seed_metric_means.csv', mean_curves)]:
        save(name, table)
    dump(REPORT / 'screening_decision_unchanged.json', decision)
    common.design.style()
    plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 7.5, 'axes.labelsize': 8., 'axes.titlesize': 7.8})
    common.ARMS = PLOT_ARMS
    paths, figure_records = common.plot_trajectories(groups, highest_compact)
    common.ARMS = ARMS
    more_paths, record = paired_figure(pooled)
    paths += more_paths
    figure_records.append(record)
    def mean(arm, field):
        return float(means[means.arm.eq(arm)].iloc[0][field])
    lines = ['# 本地／共享训练与直接／残差坐标：缺失四格检验', '',
        '三个固定seed（42、2026、3407）、三个历史时间折。新增9个本地残差树模型，复用27个原对照；'
        '没有新GAN或低维基准拟合。只评价长沙1089日及54个参考高值过程。', '',
        '|方案|整体RMSE|高值RMSE|普通日RMSE|含漏报峰时/天|匹配MAE/天|漏报/54|误报过程|事件幅度RMSE|高值Bias|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        lines.append('|' + LABEL[arm] + '|' + '|'.join(common.fmt(mean(arm, key)) for key in FIELDS) + '|')
    lines += ['', '浓度误差与Bias单位μg·m⁻³，Bias=预测−参考。表中每seed先池化三折，再求三个seed指标均值；'
        '不对折RMSE直接平均。均值时序只作展示，不用均值曲线评分冒充三个seed指标均值；浅带是三seed范围，不是置信区间。', '',
        '“观测”“真实”均指用户最终数据表参考标签；CTGAN无逐单元格来源标记，不能逐值认证原始实测。', '',
        '## 比较对象', '',
        'L56-D=长沙本地训练、直接预测y；L56-R=完全相同56列/长沙样本/顺序/权重/seed/1200棵树，'
        '只改为学习y−b，再解码b+树，其中b是另外两城同日参考PM均值。'
        'S59-D和S59-R为原三城共享训练的直接/残差两格，含3个城市标识。', '',
        '本地直接→本地残差检验本地策略内部的目标坐标；共享直接→共享残差检验共享策略内部的坐标。'
        '跨本地/共享比较同时改变城市训练任务、辅助记录与城市条件变量，不能称纯样本数消融。'
        '负残差全部保留，不按峰日或异常值事后删样本。', '',
        '## 最高参考过程', '',
        '窗口固定为每折最高参考过程起止前后各5日，图1显示预定的L56-D、S59-R、L56-R；表和CSV保留全部四格。'
        '偏差顺序固定42／2026／3407，漏报使用原事件匹配结果，不以窗口最大值顶替。', '',
        '|时间折|方案|参考峰日|参考峰值|真峰日预测均值|三seed峰日偏差/天|',
        '|---|---|---|---:|---:|---|']
    for row in highest_compact.itertuples(index=False):
        lines.append(f'|{row.fold}|{CODE[row.arm]}|{row.observed_peak_date}|{row.observed_peak:.1f}|'
                     f'{row.true_peak_day_prediction_mean:.1f}|{row.matched_offset_seed_order}|')
    lines += ['', '全部36个最高过程、648条事件、13068条逐日预测、36条折指标和12条seed池化指标保留。'
        '最高过程CSV列出匹配日期/幅度、真峰日预测、漏报以及每折预测全局最大日期与值；没有只挑有利种子或日期。', '',
        '## 逐日平方误差交互', '',
        '每个相同日期、相同seed计算 I=[SE(共享残差)−SE(共享直接)]−[SE(本地残差)−SE(本地直接)]。'
        'I>0表示在该组评价日内，残差坐标对平方误差的影响在共享策略下更不利；I<0表示更有利。'
        '这是最终浓度平方误差的描述性配对差，不能用RMSE的非线性差值作同样加性解释。', '',
        '下表为每seed全部1089日的均方误差差值，单位(μg·m⁻³)²；全部3267条逐日差及36条'
        'seed/折/全体/高值/普通日汇总均另存。训练折历史重叠，seed也非独立新污染过程。'
        '该交互不是随机化因果效应，不证明任何物理机制；也不能仅凭一个交互正负选换主模型。', '',
        '|seed|日组|共享残差−共享直接|本地残差−本地直接|交互I|',
        '|---:|---|---:|---:|---:|']
    for row in interaction_summary[interaction_summary.scope.eq('pooled')].itertuples(index=False):
        lines.append(f'|{row.seed}|{row.group}|{row.shared_coordinate_mean_SE_difference:.2f}|'
                     f'{row.local_coordinate_mean_SE_difference:.2f}|{row.sharing_by_coordinate_mean_SE_interaction:.2f}|')
    lines += ['', '## 固定主门槛', '',
        '唯一主方案L56-R对同seed L56-D：整体/高值/普通RMSE、漏报、误报、匹配时间绝对偏差总和、'
        '事件幅度RMSE均不增，含漏报峰时严格下降且至少两折下降；三个seed全通过。'
        '修复门槛另需九个最高过程峰时偏差0，且每折预测全局最大日期等于参考全局最大日期。', '',
        f'三seed联合主门槛全部通过：{"是" if decision["primary_passed_all_three"] else "否"}；'
        f'训练时期修复判据：{"通过" if decision["training_screen_repaired"] else "未通过"}。'
        '不根据其他格成绩事后更换主方案，不自动采纳或宣布最终解决。', '']
    for row in decision['results']:
        failed = [key for key, passed in row['requirements'].items() if not passed]
        lines.append(f'- seed {row["seed"]}：联合门槛{"通过" if row["primary_passed"] else "未通过"}；'
            f'三个最高过程及全局最大日期全部对齐：{"是" if row["all_three_highest_processes_aligned"] else "否"}。'
            + ('未通过项：' + '、'.join(failed) + '。' if failed else ''))
    lines += ['', '本轮使用推理时同日邻城PM和当天环境，是用户确认的同日估计，不能称提前一天预报。'
        '目标城当天PM不作自己的输入；b只是统计参照，不是区域物理源解析。', '',
        'DI/RI代理仍为既有输入，没有新增物化符号先验或生成器损失；RI=NO₂+MDA8非精确化学守恒。'
        '既有GAN/约束资产保留，本轮未训。此前低维基准条件系数先验与交底书GAN样本边际协方差约束不同，'
        '本轮坐标比较也不能否定原GAN物化机制。', '',
        '历史时间折已经多次查看，此次属于定位检验，不是独立盲验证。'
        '未读2021-02-21以后数值、不碰后续内部验证或外层测试。CTGAN拟合范围/逐单元格来源、'
        '实际观测到达时刻仍未知。报告仅复算完成后的CSV/JSON，不加载模型或拟合，也不替代独立模型审计。', '']
    (REPORT / '本轮结论.md').write_text('\n'.join(lines), encoding='utf-8')
    for source in [__file__, ROOT / 'report_shared_spatial_20261019.py', ROOT / 'report_epl_mlp_20261017.py']:
        track(source)
    for path, digest in HASHES.items():
        assert sha(path) == digest, path
    dump(REPORT / 'report_source_hashes.json', HASHES)
    dump(REPORT / 'figure_manifest.json', dict(paths=paths, figures=figure_records,
        figure_count=3, total_axes=10, width_mm=WIDTH_MM, png_dpi=DPI, formats=['png', 'svg', 'pdf'],
        seeds=SEEDS, all_three_seeds=True, arms=ARMS, trajectory_plot_arms=PLOT_ARMS,
        paired_plot_arms=ARMS, task='user-confirmed same-day concentration estimation',
        primary=PRIMARY, sole_primary_comparator='L56_local',
        date_ranges=[dict(fold=f, start=s, end=e) for f, s, e in FOLDS],
        maximum_numeric_date='2021-02-21', per_seed_days=1089, per_seed_true_events=54,
        band='pointwise min/max of all three seeds; not CI',
        metric_summary='mean of per-seed pooled metrics; not scores of mean prediction',
        reference_label_provenance='Final tables; upstream CTGAN per-cell provenance unavailable',
        interaction='Descriptive paired per-day SE difference of differences, not randomized causal proof',
        render_params=dict(chinese_font='SimSun', latin_font='Times New Roman', base_font_pt=7.5,
            legend_font_pt=7., svg_fonttype='path', pdf_fonttype=42, bbox_inches=None),
        data_hashes={p: h for p, h in HASHES.items() if Path(p).suffix in ['.csv', '.json']},
        no_date_shift=True, no_favourable_seed_selection=True, new_fits=0, model_loads=0,
        visual_QA='Inspect all rendered PNGs before delivery.'))
    dump(REPORT / 'report_receipt.json', dict(completed=True,
        time=datetime.now(timezone(timedelta(hours=8))).isoformat(), new_fits=0, model_loads=0,
        source_files=len(HASHES), figures=3, output_images=len(paths), metric_rows=36,
        event_rows=648, daily_rows=13068, pooled_rows=12, highest_cases=36,
        interaction_rows=3267, interaction_summaries=36, complete_three_seeds=True,
        maximum_numeric_date='2021-02-21', checks=checks, primary=PRIMARY,
        primary_passed_all_three=bool(decision['primary_passed_all_three']),
        training_screen_repaired=bool(decision['training_screen_repaired']),
        actual_experiment_tree_fits=9, control_models_reused=27,
        final_problem_solved=False, adopted=False))
    print(json.dumps(dict(completed=True, figures=3, paths=paths, report=str(REPORT.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
