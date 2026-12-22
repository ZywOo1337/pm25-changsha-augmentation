"""Completed-only report of tail capacity and separately identifiable GAN effects.

This script reads saved predictions only. No fitting, estimator loading, new
selection, old test reads, or incumbent replacement occurs in this report.
"""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import report_high_concentration_optimization as drawing

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/tail_capacity_20261015'
REPORT, FIGURES = OUT / 'report', OUT / 'report/figures'
FOLDS = ('main', 'historical_2020', 'historical_2021')
SEEDS = (42, 2026, 3407)
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
FIXED = ('original_hgb', 'hgb_leaf5', 'extra_trees_leaf2')
OBJECTIVES = (*FIXED, 'training_selected')
KEYS = ('fold', 'seed', 'arm', 'objective')
GROUPS = ('fold', 'arm', 'objective')
LABELS = {'original_hgb': '原HGB叶节点20', 'hgb_leaf5': 'HGB叶节点5',
          'extra_trees_leaf2': 'ExtraTrees叶节点2', 'training_selected': '训练内选定'}
ARM_LABELS = {'real_only': '真实数据', 'bootstrap': '配额重采样', 'parent_epoch100': '物化约束GAN'}
SHORT_LABELS = {'original_hgb': '原HGB', 'hgb_leaf5': 'HGB叶5', 'extra_trees_leaf2': 'ExtraTrees叶2'}
FOLD_LABELS = drawing.FOLD_LABELS
COLORS = ('#4b4b4b', '#0072B2', '#D55E00', '#009E73')
MARKERS = ('o', 's', '^', 'D')
TAGS = ('all', 'high', 'clean', 'gt115', 'gt150')
METRICS = tuple(f'{name}_{tag}' for tag in TAGS for name in ('rmse', 'bias', 'below_fraction')) + ('peak_prediction',)
MM, UNIT, HASHES = 1 / 25.4, 'μg·m⁻³', {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision='round_trip')


def save(name, frame):
    frame.to_csv(REPORT / name, index=False, encoding='utf-8-sig')


def recompute(y, p):
    result = {}
    for tag, mask in [('all', np.ones(len(y), bool)), ('high', y > 75), ('clean', y <= 75),
                      ('gt115', y > 115), ('gt150', y > 150)]:
        e = p[mask] - y[mask]
        result['n_' + tag] = int(mask.sum())
        result['rmse_' + tag] = float(np.sqrt(np.mean(e ** 2)))
        result['bias_' + tag] = float(e.mean())
        result['below_fraction_' + tag] = float((e < 0).mean())
    peak = int(np.argmax(y))
    result.update(peak_observed=float(y[peak]), peak_prediction=float(p[peak]))
    return result


def same_prediction_frame(left, right):
    """Parallel forest sums may differ by roundoff, never by different models."""
    varied = ['predicted_pm25', 'tail_prediction']
    pd.testing.assert_frame_equal(left.drop(columns=varied), right.drop(columns=varied), check_exact=True)
    a, b = left[varied].to_numpy(float), right[varied].to_numpy(float)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    return float(np.max(abs(a - b)))


def completed_data():
    done = read_json(OUT / 'experiment_complete.json')
    assert done['completed'] and done['actual_new_regressor_fits'] == 50
    assert done['new_inner_tail_fits'] == 8 and done['new_outer_tail_fits'] == 42
    assert done['new_GAN_fits'] == done['new_gate_fits'] == 0
    assert done['no_test_scoring'] and not done['old_incumbents_replaced']
    assert done['only_training_inner_selection'] and done['existing_validation_is_exploratory']
    protocol = read_json(OUT / 'protocol_before_fitting.json')
    frozen = read_json(OUT / 'inner_selection_frozen.json')
    assert frozen['no_outer_data_used'] and protocol['no_outer_selection']
    assert protocol['synthetic_weight'] == .25 and protocol['no_incumbent_replacement']
    source = read_csv(OUT / 'validation_metrics.csv')
    bins = read_csv(OUT / 'concentration_bin_metrics.csv')
    inner = read_csv(OUT / 'inner_metrics.csv')
    fit_counts = read_csv(OUT / 'fit_counts.csv')
    assert len(source) == done['outer_prediction_rows'] == 108
    assert len(bins) == done['outer_bin_rows'] == 540
    assert len(inner) == 15 and len(fit_counts) == 50
    assert fit_counts.groupby('stage').actual_new_fits.sum().to_dict() == {'inner': 8, 'outer': 42}
    assert not source.duplicated(list(KEYS)).any()
    assert set(source.fold) == set(FOLDS) and set(source.arm) == set(ARMS)
    assert set(source.seed) == set(SEEDS) and set(source.objective) == set(OBJECTIVES)
    frames, rows, new_bins, peaks, observations = {}, [], [], [], {}
    metric_error = bin_error = selected_roundoff = real_only_roundoff = 0.
    expected_n = {'main': 549, 'historical_2020': 365, 'historical_2021': 365}
    expected_gt150 = {'main': 3, 'historical_2020': 2, 'historical_2021': 7}
    for fold in FOLDS:
        chosen = frozen['decisions'][fold]['selected_candidate']
        assert chosen in FIXED
        assert source.loc[source.fold.eq(fold), 'selected_candidate'].eq(chosen).all()
        for seed in SEEDS:
            for arm in ARMS:
                base = None
                for objective in OBJECTIVES:
                    key = fold, seed, arm, objective
                    record = source.loc[source.fold.eq(fold) & source.seed.eq(seed) & source.arm.eq(arm) & source.objective.eq(objective)]
                    assert len(record) == 1
                    record = record.iloc[0]
                    frame = read_csv(OUT / f'fold_{fold}' / f'seed_{seed}' / arm / objective / 'predictions.csv')
                    assert len(frame) == expected_n[fold] and frame.date.is_unique
                    obs = frame[['date', 'observed_pm25']]
                    if fold in observations:
                        pd.testing.assert_frame_equal(obs, observations[fold], check_exact=True)
                    else:
                        observations[fold] = obs
                    fixed = frame[['base_prediction', 'gate_probability', 'mixing_fraction']]
                    if objective == 'original_hgb':
                        base = fixed
                    else:
                        pd.testing.assert_frame_equal(fixed, base, check_exact=True)
                    if objective == 'training_selected':
                        selected_roundoff = max(selected_roundoff, same_prediction_frame(frame, frames[fold, seed, arm, chosen]))
                    if arm == 'real_only' and seed != 42:
                        real_only_roundoff = max(real_only_roundoff, same_prediction_frame(frame, frames[fold, 42, arm, objective]))
                    y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
                    assert np.isfinite(p).all() and (p >= 0).all()
                    values = recompute(y, p)
                    assert values['n_gt150'] == expected_gt150[fold]
                    for field, value in values.items():
                        metric_error = max(metric_error, abs(float(record[field]) - value))
                        np.testing.assert_allclose(record[field], value, rtol=1e-12, atol=1e-10)
                    row = {k: record[k] for k in KEYS}
                    row.update(selected_candidate=chosen, n_real=int(record.n_real), n_generated=int(record.n_generated),
                               peak_date=frame.date.iloc[int(np.argmax(y))], **values)
                    rows.append(row); frames[key] = frame
                    peaks.append({**{k: record[k] for k in KEYS}, 'date': row['peak_date'],
                                  'observed_pm25': values['peak_observed'], 'predicted_pm25': values['peak_prediction'],
                                  'error': values['peak_prediction'] - values['peak_observed']})
                    reference_bins = bins.loc[bins.fold.eq(fold) & bins.seed.eq(seed) & bins.arm.eq(arm) & bins.objective.eq(objective)]
                    assert len(reference_bins) == 5
                    for index, (lo, hi) in enumerate([(-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf)]):
                        mask = (y > lo) & (y <= hi); e = p[mask] - y[mask]
                        value = dict(bin_index=index, n=int(mask.sum()), rmse=float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan,
                                     bias=float(e.mean()) if len(e) else np.nan)
                        old = reference_bins.loc[reference_bins.bin_index.eq(index)].iloc[0]
                        assert old.n == value['n']
                        for name in ('rmse', 'bias'):
                            if pd.isna(value[name]):
                                assert pd.isna(old[name])
                            else:
                                bin_error = max(bin_error, abs(float(old[name]) - value[name]))
                                np.testing.assert_allclose(old[name], value[name], rtol=1e-12, atol=1e-10)
                        new_bins.append({**{k: record[k] for k in KEYS}, **value})
    rows, bins, peaks = pd.DataFrame(rows), pd.DataFrame(new_bins), pd.DataFrame(peaks)
    save('all_108_prediction_configurations_per_seed.csv', rows)
    save('all_540_concentration_bins_per_seed.csv', bins)
    save('all_fold_peak_dates_per_seed.csv', peaks)
    save('inner_metrics_complete.csv', inner)
    save('actual_fit_counts.csv', fit_counts)
    return rows, bins, peaks, frames, protocol, frozen, done, dict(
        prediction_files_recomputed=108, concentration_bins_recomputed=540,
        maximum_metric_difference=metric_error, maximum_bin_difference=bin_error,
        fixed_base_gate_and_mixing_fraction_exact=True, selected_predictions_equal_frozen_candidate_within_1e_minus9=True,
        selected_maximum_roundoff=selected_roundoff, real_only_maximum_roundoff=real_only_roundoff,
        real_only_three_seed_slots_share_predictions_within_1e_minus9=True,
        observations_same_across_all_configurations=True, no_model_fits_or_model_loads_in_report=True,
        observations_sha256={fold: hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest() for fold, frame in observations.items()})


def summarize(rows, fields=METRICS, groups=GROUPS):
    result = []
    for key, group in rows.groupby(list(groups), sort=False):
        item = dict(zip(groups, key)); item['display_seed_slots'] = len(group)
        item['independent_models'] = 1 if item.get('arm') == 'real_only' else len(group)
        for field in fields:
            item[field + '_mean'] = float(group[field].mean())
            item[field + '_sd'] = float(group[field].std(ddof=1))
        result.append(item)
    return pd.DataFrame(result)


def contrasts(rows):
    capacity = []
    for (fold, seed, arm), group in rows.groupby(['fold', 'seed', 'arm'], sort=False):
        group = group.set_index('objective'); old = group.loc['original_hgb']
        for objective in OBJECTIVES[1:]:
            new = group.loc[objective]
            item = dict(fold=fold, seed=seed, arm=arm, objective=objective)
            for field in METRICS:
                item[field + '_difference'] = float(new[field] - old[field])
                if field.startswith('rmse'):
                    item[field + '_change_pct'] = float(100 * (new[field] / old[field] - 1))
            capacity.append(item)
    capacity = pd.DataFrame(capacity)
    save('tail_capacity_vs_same_arm_original_per_seed.csv', capacity)
    save('tail_capacity_vs_same_arm_original_mean_sd.csv', summarize(capacity, [c for c in capacity if c not in KEYS]))
    increment = []
    for (fold, seed, objective), group in rows.groupby(['fold', 'seed', 'objective'], sort=False):
        group = group.set_index('arm')
        gan = group.loc['parent_epoch100']
        for reference in ('real_only', 'bootstrap'):
            other = group.loc[reference]
            item = dict(fold=fold, seed=seed, objective=objective, reference=reference)
            for field in METRICS:
                item[field + '_difference'] = float(gan[field] - other[field])
                if field.startswith('rmse'):
                    item[field + '_change_pct'] = float(100 * (gan[field] / other[field] - 1))
            increment.append(item)
    increment = pd.DataFrame(increment)
    save('GAN_increment_vs_same_capacity_controls_per_seed.csv', increment)
    save('GAN_increment_vs_same_capacity_controls_mean_sd.csv', summarize(increment,
         [c for c in increment if c not in ('fold', 'seed', 'objective', 'reference')], ('fold', 'objective', 'reference')))


def figure_metrics(summary, frozen):
    drawing.style()
    fig, axes = plt.subplots(4, 3, figsize=(180 * MM, 185 * MM), sharex=True, sharey='row')
    fig.subplots_adjust(left=.10, right=.985, top=.89, bottom=.065, wspace=.18, hspace=.18)
    fields = ('rmse_high', 'rmse_clean', 'bias_high', 'below_fraction_high')
    ylabels = ('>75 RMSE/(' + UNIT + ')', '≤75 RMSE/(' + UNIT + ')', '>75平均偏差/(' + UNIT + ')', '>75在线下日比例/%')
    for i, (field, ylabel) in enumerate(zip(fields, ylabels)):
        scale = 100 if field.startswith('below') else 1
        global_low, global_high = [], []
        for j, fold in enumerate(FOLDS):
            ax = axes[i, j]
            for k, objective in enumerate(OBJECTIVES):
                group = summary.loc[summary.fold.eq(fold) & summary.objective.eq(objective)].set_index('arm').loc[list(ARMS)]
                mean = scale * group[field + '_mean'].to_numpy(float)
                sd = scale * group[field + '_sd'].to_numpy(float)
                ax.errorbar(np.arange(3) + (k - 1.5) * .08, mean, yerr=sd, color=COLORS[k],
                            marker=MARKERS[k], linestyle='none', markerfacecolor='white', markersize=3.0,
                            markeredgewidth=.6, elinewidth=.55, capsize=1.3, capthick=.5)
                global_low.extend(mean - sd); global_high.extend(mean + sd)
            if j == 0:
                ax.set_ylabel(ylabel, labelpad=3)
            if i == 0:
                choice = frozen['decisions'][fold]['selected_candidate']
                ax.set_title(FOLD_LABELS[fold] + '\n训练内选定：' + SHORT_LABELS[choice], fontsize=7, pad=5)
            ax.text(.025, .965, chr(97 + i * 3 + j) + '.', transform=ax.transAxes, va='top', fontsize=7)
            ax.set_xticks(np.arange(3), ['真实', '重采样', 'GAN'])
            ax.set_xlim(-.35, 2.35)
            if field == 'bias_high':
                ax.axhline(0, color='.5', lw=.5, ls='--')
            if field.startswith('below'):
                ax.axhline(50, color='.5', lw=.5, ls='--')
            drawing.open_axes(ax)
        if field.startswith('rmse'):
            axes[i, 0].set_ylim(0, max(global_high) * 1.15)
        elif field == 'bias_high':
            axes[i, 0].set_ylim(min(-5, min(global_low) * 1.17), max(3, max(global_high) * 1.17))
        else:
            axes[i, 0].set_ylim(0, 100)
    handles = [Line2D([], [], color=color, marker=marker, markerfacecolor='white', linestyle='none', markersize=3.2, label=LABELS[obj])
               for obj, color, marker in zip(OBJECTIVES, COLORS, MARKERS)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.55, .99), ncol=2, columnspacing=1.4,
               handletextpad=.5, labelspacing=.6, fontsize=7)
    return fig


def figure_scatter(frames):
    fig, axes = plt.subplots(3, 3, figsize=(180 * MM, 175 * MM), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.98, top=.925, bottom=.105, wspace=.20, hspace=.27)
    exported = []
    for i, objective in enumerate(FIXED):
        for j, arm in enumerate(ARMS):
            ax = axes[i, j]; frame = frames['main', 42, arm, objective]
            y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
            high = y > 75; error = p[high] - y[high]
            ax.scatter(y[~high], p[~high], s=3.8, color='.67', alpha=.65, linewidths=0)
            ax.scatter(y[high], p[high], s=9., facecolors='none', edgecolors='black', linewidths=.5)
            ax.plot([0, 250], [0, 250], color='black', ls='--', lw=.55)
            ax.set(xlim=(0, 250), ylim=(0, 250)); ax.set_aspect('equal', adjustable='box')
            ax.set_xticks([0, 50, 100, 150, 200, 250]); ax.set_yticks([0, 50, 100, 150, 200, 250])
            ax.tick_params(labelsize=6)
            if i == 0:
                ax.set_title(ARM_LABELS[arm], fontsize=7, pad=4)
            if j == 0:
                ax.set_ylabel(SHORT_LABELS[objective] + '\n估计PM₂.₅/(' + UNIT + ')', labelpad=3)
            if i == 2:
                ax.set_xlabel('观测PM₂.₅/(' + UNIT + ')', labelpad=3)
            ax.text(.035, .97, chr(97 + i * 3 + j) + '.', transform=ax.transAxes, va='top', fontsize=7)
            ax.text(.08, .83, f'>75 RMSE={np.sqrt(np.mean(error**2)):.2f}\n偏差={error.mean():.2f}',
                    transform=ax.transAxes, va='top', fontsize=6.2, linespacing=1.2)
            drawing.open_axes(ax)
            exported.append(frame.assign(arm=arm, objective=objective, fixed_seed=42))
    handles = [Line2D([], [], marker='o', color='.67', linestyle='none', markersize=3, label='观测≤75'),
               Line2D([], [], marker='o', color='black', markerfacecolor='white', linestyle='none', markersize=3, label='观测>75'),
               Line2D([], [], color='black', linestyle='--', lw=.55, label='1∶1线')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.54, .01), ncol=3, fontsize=6.5,
               handletextpad=.6, columnspacing=1.5)
    save('main_fixed_seed42_all_nine_scatter_predictions.csv', pd.concat(exported, ignore_index=True))
    return fig


def table(frame, columns, rename):
    return frame.loc[:, columns].rename(columns=rename).round(3).to_markdown(index=False)


def write_reports(summary, rows, peaks, frozen, done):
    work = summary.copy()
    work['验证期'] = work.fold.map(FOLD_LABELS)
    work['数据'] = work.arm.map(ARM_LABELS)
    work['方法'] = work.objective.map(LABELS)
    work['高值线下比例/%'] = 100 * work.below_fraction_high_mean
    fields = ['验证期', '数据', '方法', 'rmse_high_mean', 'rmse_clean_mean', 'bias_high_mean', '高值线下比例/%', 'peak_prediction_mean']
    renames = {'rmse_high_mean': '>75 RMSE', 'rmse_clean_mean': '≤75 RMSE', 'bias_high_mean': '>75偏差', 'peak_prediction_mean': '当期最高日预测'}
    parent = table(work.loc[work.arm.eq('parent_epoch100')], fields, renames)
    all_table = table(work, fields, renames)
    choices = '；'.join(FOLD_LABELS[f] + '：' + LABELS[frozen['decisions'][f]['selected_candidate']] for f in FOLDS)
    guard_rows = []
    for fold in FOLDS:
        decision = frozen['decisions'][fold]
        for candidate in decision['comparisons']:
            for outcome in candidate['outcomes']:
                guard_rows.append(dict(fold=fold, candidate=candidate['candidate'], eligible=candidate['eligible'],
                    selected=candidate['candidate'] == decision['selected_candidate'], fallback=decision['fallback'],
                    mean_high_ratio=candidate['mean_high_ratio'], mean_abs_bias_ratio=candidate['mean_abs_bias_ratio'],
                    mean_overall_ratio=candidate['mean_overall_ratio'], score=candidate['score'], **outcome))
    save('chronological_inner_guards_all_candidates_and_years.csv', pd.DataFrame(guard_rows))
    extreme = table(work, ['验证期', '数据', '方法', 'rmse_gt115_mean', 'rmse_gt150_mean', 'rmse_all_mean'],
                    {'rmse_gt115_mean': '>115 RMSE', 'rmse_gt150_mean': '>150 RMSE', 'rmse_all_mean': '整体RMSE'})
    increments = []
    for fold in FOLDS:
        for objective in OBJECTIVES:
            g = summary.loc[summary.fold.eq(fold) & summary.objective.eq(objective)].set_index('arm')
            item = {'验证期': FOLD_LABELS[fold], '方法': LABELS[objective]}
            for reference, name in [('real_only', '真实'), ('bootstrap', '重采样')]:
                item['高值ΔRMSE vs' + name] = float(g.loc['parent_epoch100', 'rmse_high_mean'] - g.loc[reference, 'rmse_high_mean'])
                item['普通日ΔRMSE vs' + name] = float(g.loc['parent_epoch100', 'rmse_clean_mean'] - g.loc[reference, 'rmse_clean_mean'])
            increments.append(item)
    increments = pd.DataFrame(increments)
    save('GAN_mean_metric_differences_vs_both_controls.csv', increments)
    increment_table = increments.round(3).to_markdown(index=False)
    p = summary.loc[summary.arm.eq('parent_epoch100')].set_index(['fold', 'objective'])
    actual = f'''原GAN臂中，主验证期高值RMSE：原HGB为{p.loc[('main', 'original_hgb'), 'rmse_high_mean']:.3f}，HGB叶节点5为{p.loc[('main', 'hgb_leaf5'), 'rmse_high_mean']:.3f}，ExtraTrees为{p.loc[('main', 'extra_trees_leaf2'), 'rmse_high_mean']:.3f}。缩小HGB叶节点在2021验证期略有改善，在主折和2020折未改善；ExtraTrees三个折的高值RMSE均增加，普通日RMSE均降低，普通日收益伴随高值负偏差加重，不能视为高值问题解决。三个折的两个候选均未满足训练内完整筛选条件，因此全部回退原HGB。'''
    common = f'''# 高浓度预测器容量对照

2026-10-15。本轮完成{done['actual_new_regressor_fits']}次新尾部回归器拟合：按时间前缀的内层8次、三个外层验证折42次。新增GAN和风险分类器均为0。

训练内决定：{choices}。选择在外层预测前冻结，同折各数据臂使用同一方法；其余固定候选保留为消融，外层结果不重新选择方法。

{actual}

每个候选使用相应折的两个更早真实年度核对：任一年度高值RMSE不增加超过5%、两年平均高值RMSE比例≤0.98；任一年度整体RMSE比例≤1.05、普通日RMSE比例≤1.10；两年平均绝对高值偏差比例≤0.95。原绝对偏差<1时改为不恶化并排除该相对偏差比。全部符合后按固定加权分数选择，无合格候选则回退原HGB。逐候选、逐年度guard已完整另存CSV。

固定候选一将HGB最小叶节点样本数20改为5，其他参数不变；候选二用256棵ExtraTrees、最小叶节点样本数2、全部特征、无bootstrap、平方误差替换尾部。两个候选均保留旧base、旧gate、原26列输入、真实flat8归一权重及每条合成样本0.25权重。只改变尾部模型，不增加新的扩充样本或生成器训练。

## 原物化约束GAN臂

以下均为三个显示种子均值，误差与浓度单位μg/m³，偏差定义为预测减观测。主验证期>75共33日；>150三个验证折分别仅3、2、7日。

{parent}

## 应分别判断的两种效果

同一数据臂内比较原HGB与新尾部，可判断预测器容量/模型家族变化。对同一尾部方法再比较真实数据、配额重采样和原物化约束GAN，才能判断合成数据的增量；不能把GAN臂中因替换回归器得到的全部变化归于GAN。完整对照、逐种子配对差异和GAN相对真实/重采样增量分别保存在CSV中。

下面差值为同一尾部方法下“GAN均值减对照均值”；负值表示GAN误差较小，不代表显著性或可采用结论。

{increment_table}

未增强real_only的三个显示种子槽位复用同一实际seed42模型，每折每方法只有1个独立模型，零或数值舍入量级的SD不能表示跨训练重复稳定。其他臂的SD描述种子差异，不是置信区间。训练内选择分支直接复用其选定固定模型，不是再次拟合的新模型；森林并行累加的舍入差按绝对容差10⁻⁹核对。

主验证期最高日2023-01-10观测231.2；各方案该日的三个种子预测均完整保存。减小误差、减少负偏差和普通日成本需一起判断，在线下比例接近50%本身不等于预测准确。ExtraTrees仍是训练标签加权叶均值，不应解释为创造出训练期外新浓度的信息。

## 实验边界

本轮使用此前已查看的验证年份，属于探索性比较，没有新的独立盲测；旧测试集未读取或重评分，原主方案没有替换。原GAN的物化方向、定义一致性、范围、峰值及AP配额验收沿用，统计方向与代理RI不能称为完整化学动力学或守恒。按已观测的t−1及更早历史逐日更新输入，任务仍为同日浓度估计。
'''
    (REPORT / '简短汇报.md').write_text(common, encoding='utf-8')
    (REPORT / '完整结果.md').write_text(common + '\n\n## 全部数据臂与方法\n\n' + all_table + '\n\n## 各阈值与整体误差\n\n' + extreme,
                                     encoding='utf-8')
    captions = f'''图1 三个验证折中预测器容量与数据扩充的完整对照。列依次为主、2020及2021验证期；行依次为观测>75 μg/m³的RMSE、观测≤75的RMSE、观测>75的平均偏差和低估日比例。四种标记对应原HGB、HGB叶节点5、ExtraTrees叶节点2及训练内选定分支。每组为三个显示种子的均值±样本标准差。real_only每折每方法仅一个实际模型，在三个显示槽位复用，不具有三个独立训练重复；SD不是置信区间。最后一行50%虚线只表示误差符号平衡，不是准确率标准。横轴数据臂用于固定尾部下的GAN增量比较。训练内选择：{choices}。

图2 主验证期固定seed42的九组完整散点。列为真实数据、配额重采样和原物化约束GAN；行为原HGB、HGB叶节点5和ExtraTrees叶节点2。灰点为观测≤75 μg/m³，空心点为观测>75，虚线为1∶1线；每图同549日、共用0–250等比例轴。图内误差只针对33个>75日，属于固定seed42而非图1的三槽均值。训练内选定分支严格等于本折选定固定方法，不重复绘制相同散点，其指标完整列于图1与表格。没有挑选外层最好种子。>150仅3日，不能据少量峰值点推断稳定极端污染预测收益。
'''
    (REPORT / '图注.md').write_text(captions, encoding='utf-8')


def main():
    if not (OUT / 'experiment_complete.json').exists():
        raise RuntimeError('Wait for complete training before producing the report.')
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows, bins, peaks, frames, protocol, frozen, done, checks = completed_data()
    summary = summarize(rows)
    save('all_36_groups_three_seed_mean_sd.csv', summary)
    contrasts(rows)
    write_reports(summary, rows, peaks, frozen, done)
    drawing.style()
    figures = [('Fig01_三验证期容量与数据臂完整对照', figure_metrics(summary, frozen)),
               ('Fig02_主验证期固定种子九组共同轴散点', figure_scatter(frames))]
    dimensions = []
    for name, fig in figures:
        for ext in ('png', 'svg'):
            fig.savefig(FIGURES / (name + '.' + ext), dpi=600)
        dimensions.append(dict(name=name, width_mm=fig.get_figwidth() / MM, height_mm=fig.get_figheight() / MM))
        plt.close(fig)
    HASHES[str(Path(__file__))] = sha(__file__)
    assert all(sha(path) == digest for path, digest in HASHES.items())
    audit = dict(status='passed', checks=checks, actual_new_tail_fits=50, new_GAN_fits=0, new_gate_fits=0,
                 source_sha256=HASHES, source_files_unchanged=True,
                 output_sha256={str(p.relative_to(REPORT)): sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name != 'report_integrity_audit.json'},
                 figures=dimensions, font_size_pt=7, raster_dpi=600, pdf_written=False,
                 no_outer_selection=True, no_incumbent_replacement=True,
                 independent_real_only_model_per_fold_method=1, visual_review_required=True)
    (REPORT / 'report_integrity_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(status='passed', predictions_recomputed=108, bins_recomputed=540,
                         maximum_metric_difference=checks['maximum_metric_difference'], figures=2), ensure_ascii=False))


if __name__ == '__main__':
    main()
