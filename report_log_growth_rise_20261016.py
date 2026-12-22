"""Zero-fit report of the frozen absolute-versus-log-growth target experiment.

Reuses pure saved-CSV validation helpers from the preceding independent report.
Only this module's report subdirectory is written. No original workbook, raw
supplied data, old test observations or model objects are read.
"""
from pathlib import Path
import itertools
import json
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import report_peak_rise_process_20261016 as helper

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/log_growth_rise_20261016'
PRIOR = ROOT / 'outputs/peak_rise_process_20261016'
REPORT = OUT / 'report'
FOLDS, ARMS, SEEDS = helper.FOLDS, helper.ARMS, helper.SEEDS
KEYS, GROUPS, METRICS = helper.KEYS, helper.GROUPS, helper.METRICS
NEW = 'log_growth_q75_38_soft'
CONTROL = 'rise_q75_38_soft'
FIXED = ('original_hgb', CONTROL, NEW)
CANDIDATES = (CONTROL, NEW)
METHODS = (*FIXED, 'training_selected')
PLOT_SUBSET = ('rise_q75_26_soft', CONTROL, NEW, 'rise_q90_26_hard')
LABEL = dict(helper.LABEL, log_growth_q75_38_soft='对数增长率q75·38列·软路由')
PLOT_LABEL = {'rise_q75_26_soft': '绝对升幅q75/26软', CONTROL: '绝对升幅q75/38软',
              NEW: '对数增长率q75/38软', 'rise_q90_26_hard': 'q90/26硬（压力对照）'}
HASHES = {}

# Runtime helper context only: no prior script or prior output is modified.
helper.OUT, helper.REPORT, helper.HASHES, helper.CELLS = OUT, REPORT, HASHES, CANDIDATES
sha, track, csv, js, dump = helper.sha, helper.track, helper.csv, helper.js, helper.dump
save, error, recompute, summarize, md_table = helper.save, helper.error, helper.recompute, helper.summarize, helper.md_table


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes()).hexdigest()


def verify_log_prediction(f, mode):
    maximum = helper.verify_routing(f, mode)
    if mode != NEW:
        return maximum
    lag, raw_g = f.observed_lag1.to_numpy(float), f.raw_log_growth.to_numpy(float)
    growth = np.maximum(0., raw_g)
    with np.errstate(over='raise', invalid='raise'):
        raw_up = (lag+1.)*np.expm1(raw_g)
        up = (lag+1.)*np.expm1(growth)
    for name, expected in [('log_growth', growth), ('raw_rise_magnitude', raw_up), ('rise_magnitude', up),
                           ('phase_weight_used', f.rise_probability.to_numpy(float))]:
        maximum = max(maximum, error(f[name], expected))
    np.testing.assert_array_equal(f.log_growth_floor_applied.to_numpy(bool), raw_g < 0)
    np.testing.assert_array_equal(f.rise_floor_applied.to_numpy(bool), raw_g < 0)
    assert np.isfinite(f[['raw_log_growth', 'log_growth', 'raw_rise_magnitude', 'rise_magnitude']]).all().all()
    return maximum


def audit_training_targets(fits):
    rows = []
    for record in fits.itertuples():
        folder = Path(record.folder)
        audit = js(folder / f'{NEW}_fit_audit.json')
        source_path, target_path = track(folder / 'source_fit_arrays.npz'), track(folder / 'log_growth_target_arrays.npz')
        with np.load(source_path, allow_pickle=False) as stored:
            a = {key: stored[key].copy() for key in stored.files}
        with np.load(target_path, allow_pickle=False) as stored:
            t = {key: stored[key].copy() for key in stored.files}
        x, y, mask, weights = a['full_x38'], a['full_y'], a['rise_mask'], a['changed_full_weights']
        assert x.shape == (len(y), 38) and mask.dtype == bool
        np.testing.assert_array_equal(a['full_delta'], y-x[:, 20])
        np.testing.assert_array_equal(mask, a['full_delta'] > 0)
        growth = np.log1p(y)-np.log1p(x[:, 20])
        for key, expected in [('full_log_growth', growth), ('rise_log_growth', growth[mask]),
                              ('source_rise_mask', mask), ('source_full_x38', x),
                              ('source_changed_full_weights', weights)]:
            np.testing.assert_array_equal(t[key], expected)
        assert np.isfinite(growth).all() and (growth[mask] > 0).all()
        np.testing.assert_array_equal(weights[mask], a['rise_weights'])
        inverse_error = float(np.max(np.abs((x[:, 20]+1.)*np.expm1(growth)-a['full_delta'])))
        np.testing.assert_allclose((x[:, 20]+1.)*np.expm1(growth), a['full_delta'], rtol=1e-12, atol=1e-12)
        # The preceding runner's helper includes dtype and shape in its digest.
        for field, value in [('fit_X_sha256', x[mask]), ('fit_y_sha256', growth[mask]),
                              ('fit_weight_sha256', weights[mask]), ('full_log_growth_sha256', growth)]:
            assert array_sha(value) == audit[field], field
        rows.append(dict(stage=record.stage, key=record.key, fit_seed=record.fit_seed,
                         n_real=audit['n_real'], n_generated=audit['n_generated'], n_rise=int(mask.sum()),
                         target_offset_c=1., minimum_positive_log_growth=float(growth[mask].min()),
                         maximum_positive_log_growth=float(growth[mask].max()),
                         inverse_target_max_abs_difference=inverse_error, exact_weight_reuse=True))
    assert len(rows) == 25
    return pd.DataFrame(rows)


def audit_inner(inner, frozen):
    # Reuse the previously audited arithmetic guard rule for the two candidates.
    guards, maximum, formula = helper.audit_inner(inner, frozen)
    log_error = 0.
    for row in inner.itertuples():
        log_error = max(log_error, verify_log_prediction(csv(row.predictions_path), row.candidate))
    return guards, maximum, max(formula, log_error)


def audit_subgroups(frames):
    bins, phases = csv(OUT / 'concentration_bin_metrics.csv'), csv(OUT / 'phase_metrics.csv')
    assert len(bins) == 540 and len(phases) == 648
    max_bin = max_phase = 0.
    for row in bins.itertuples():
        f = frames[row.fold, row.seed, row.arm, row.objective]
        y, e = f.observed_pm25.to_numpy(float), (f.predicted_pm25-f.observed_pm25).to_numpy(float)
        lo, hi = ((-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf))[row.bin_index]
        mask = (y > lo) & (y <= hi)
        assert row.n == int(mask.sum())
        for name, value in [('rmse', helper.rmse(e[mask])), ('bias', float(e[mask].mean()) if mask.any() else np.nan)]:
            max_bin = max(max_bin, error(value, getattr(row, name)))
    for row in phases.itertuples():
        f = frames[row.fold, row.seed, row.arm, row.objective]
        y, delta = f.observed_pm25.to_numpy(float), (f.observed_pm25-f.observed_lag1).to_numpy(float)
        e = (f.predicted_pm25-f.observed_pm25).to_numpy(float)
        phase = {'rise': delta > 0, 'fall': delta < 0, 'unchanged': delta == 0}[row.phase]
        mask = phase & (y > 75 if row.band == 'high' else np.ones(len(y), bool))
        assert row.n == int(mask.sum())
        for name, value in [('rmse', helper.rmse(e[mask])), ('bias', float(e[mask].mean()) if mask.any() else np.nan),
                            ('mae', float(np.abs(e[mask]).mean()) if mask.any() else np.nan)]:
            max_phase = max(max_phase, error(value, getattr(row, name)))
    return max_bin, max_phase


def previous_saved_context(frames, thresholds, current):
    """All prior fixed cells plus two explicitly nonselectable prior candidates."""
    assert js(PRIOR / 'experiment_complete.json')['completed'] is True
    assert js(PRIOR / 'report/report_integrity.json')['verified'] is True
    prior = csv(PRIOR / 'report/all_per_seed_metrics.csv')
    assert len(prior) == 270
    old_table = csv(PRIOR / 'validation_metrics.csv')
    old_frames = {}
    for row in old_table.itertuples():
        if row.objective == 'training_selected':
            continue
        key = (row.fold, row.seed, row.arm, row.objective)
        if row.objective in ('original_hgb', CONTROL, *PLOT_SUBSET):
            f = csv(row.predictions_path)
            old_frames[key] = f
            for field, value in recompute(f, thresholds[row.fold]).items():
                if field in old_table.columns and not isinstance(value, str):
                    error(value, getattr(row, field))
            if row.objective in ('original_hgb', CONTROL):
                pd.testing.assert_frame_equal(frames[key], f, check_exact=True)
    old_fixed = prior[prior.objective.ne('training_selected')].copy()
    added = current[current.objective.isin((NEW, 'training_selected'))].copy()
    combined = pd.concat([old_fixed, added], ignore_index=True)
    assert len(combined) == 297 and not combined.duplicated(KEYS).any()
    prior_context = []
    for source_name, mode in [('phase_weight_fall_20261016', 'density_nonrise_mse_38'),
                              ('guarded_density_20261016', 'density_guarded')]:
        source = ROOT / 'outputs' / source_name
        assert js(source / 'experiment_complete.json')['completed'] is True
        supplied = csv(source / 'validation_metrics.csv')
        chosen = supplied[supplied.objective.eq(mode)]
        assert len(chosen) == 27
        for row in chosen.itertuples():
            f = csv(row.predictions_path)
            baseline = frames[row.fold, row.seed, row.arm, 'original_hgb']
            pd.testing.assert_frame_equal(f[['date', 'observed_pm25', 'observed_lag1']], baseline[['date', 'observed_pm25', 'observed_lag1']], check_exact=True)
            values = recompute(f, thresholds[row.fold])
            for metric in ('rmse_high', 'rmse_clean', 'peak_prediction'):
                error(values[metric], getattr(row, metric))
            prior_context.append(dict(fold=row.fold, seed=row.seed, arm=row.arm, objective=mode,
                                      source_experiment=source_name, selectable_in_this_round=False, **values))
    return combined, pd.DataFrame(prior_context), old_frames


def paired_comparisons(current, combined):
    deltas, gan = [], []
    references = tuple(m for m in combined.objective.unique() if m not in (NEW, 'training_selected'))
    for (fold, seed, arm), group in combined.groupby(['fold', 'seed', 'arm'], sort=False):
        t = group.set_index('objective')
        for reference in references:
            row = dict(fold=fold, seed=seed, arm=arm, new=NEW, reference=reference,
                       causal_single_factor_comparison=reference == CONTROL)
            row.update({'difference_'+m: float(t.loc[NEW, m]-t.loc[reference, m]) for m in METRICS})
            deltas.append(row)
    for (fold, seed, obj), group in current.groupby(['fold', 'seed', 'objective'], sort=False):
        t = group.set_index('arm')
        for reference in ('real_only', 'bootstrap'):
            row = dict(fold=fold, seed=seed, objective=obj, new='parent_epoch100', reference=reference)
            row.update({'difference_'+m: float(t.loc['parent_epoch100', m]-t.loc[reference, m]) for m in METRICS})
            gan.append(row)
    assert len(deltas) == 243 and len(gan) == 72
    save('log_minus_all_nine_prior_fixed_methods_per_seed.csv', pd.DataFrame(deltas))
    save('log_minus_all_nine_prior_fixed_methods_mean_sd.csv', summarize(pd.DataFrame(deltas), ['difference_'+m for m in METRICS], ['fold', 'arm', 'new', 'reference', 'causal_single_factor_comparison']))
    save('GAN_minus_matched_real_and_bootstrap_per_seed.csv', pd.DataFrame(gan))
    save('GAN_minus_matched_real_and_bootstrap_mean_sd.csv', summarize(pd.DataFrame(gan), ['difference_'+m for m in METRICS], ['fold', 'objective', 'new', 'reference']))


def figure_final_peak(frames, old_frames):
    helper.drawing.style()
    mm = 1/25.4
    fig, ax = plt.subplots(figsize=(160*mm, 90*mm))
    fig.subplots_adjust(left=.11, right=.985, bottom=.20, top=.77)
    reference = frames['main', 42, 'parent_epoch100', NEW]
    mask = pd.to_datetime(reference.date).between('2023-01-05', '2023-01-15')
    window = reference.loc[mask, ['date', 'observed_pm25']].reset_index(drop=True)
    assert window.date.tolist() == pd.date_range('2023-01-05', '2023-01-15').strftime('%Y-%m-%d').tolist()
    dates = pd.to_datetime(window.date)
    ax.plot(dates, window.observed_pm25, color='black', lw=1, marker='o', markersize=3, label='观测')
    raw, summaries = [], []
    minimum, maximum = float(window.observed_pm25.min()), float(window.observed_pm25.max())
    colors, markers = ('#0072B2', '#009E73', '#CC79A7', '#D55E00'), ('s', 'D', '^', 'v')
    for mode, color, marker in zip(PLOT_SUBSET, colors, markers):
        predictions = []
        for seed in SEEDS:
            source = frames if mode == NEW else old_frames
            f = source['main', seed, 'parent_epoch100', mode].loc[mask].copy()
            pd.testing.assert_frame_equal(f[['date', 'observed_pm25']].reset_index(drop=True), window, check_exact=True)
            predictions.append(f.predicted_pm25.to_numpy(float))
            raw.append(f.assign(fold='main', seed=seed, arm='parent_epoch100', objective=mode))
        p = np.stack(predictions)
        mean, low, high = p.mean(axis=0), p.min(axis=0), p.max(axis=0)
        minimum, maximum = min(minimum, float(low.min())), max(maximum, float(high.max()))
        ax.fill_between(dates, low, high, color=color, alpha=.13, linewidth=0)
        ax.plot(dates, mean, color=color, lw=.9, ls='--' if mode == 'rise_q90_26_hard' else '-',
                marker=marker, markersize=3, markerfacecolor='white', label=PLOT_LABEL[mode])
        summaries.append(window.assign(objective=mode, prediction_three_seed_mean=mean, prediction_seed_min=low, prediction_seed_max=high))
    ax.axvline(pd.Timestamp('2023-01-10'), color='.55', ls='--', lw=.6)
    ticks = dates.iloc[::2]
    ax.set_xticks(ticks, [d.strftime('%m-%d') for d in ticks])
    upper, lower = np.ceil(maximum/50)*50, min(0, np.floor(minimum/50)*50)
    ax.set_ylim(lower, upper*1.03)
    ax.set_yticks(np.arange(lower, upper+1, 50))
    ax.set_xlabel('日期（2023年）', labelpad=4)
    ax.set_ylabel('PM₂.₅/(μg·m⁻³)', labelpad=4)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.36), ncol=3, frameon=False, fontsize=6.25, columnspacing=.9)
    ax.text(.5, 1.05, '阴影：3种子全范围（非置信区间）；硬路由仅作压力对照',
            transform=ax.transAxes, ha='center', va='bottom', fontsize=8.)
    helper.drawing.open_axes(ax)
    save('fixed_four_method_peak_process_per_seed.csv', pd.concat(raw, ignore_index=True))
    save('fixed_four_method_peak_process_mean_range.csv', pd.concat(summaries, ignore_index=True))
    figures = REPORT / 'figures'
    figures.mkdir()
    fig.savefig(figures / 'Fig01_固定四方案峰值过程总览.png', dpi=600)
    fig.savefig(figures / 'Fig01_固定四方案峰值过程总览.svg')
    plt.close(fig)


def write_reports(summary, combined_summary, previous_summary, endpoints, frozen, event_intervals):
    labels = dict(LABEL, density_nonrise_mse_38='前轮非升专家38列', density_guarded='前轮密度收缩')
    def labeled(frame):
        frame = frame.copy()
        frame['验证期'], frame['数据臂'], frame['方法'] = frame.fold.map(helper.FLABEL), frame.arm.map(helper.ALABEL), frame.objective.map(labels)
        return frame
    full = labeled(summary)
    selected = full[full.objective.eq('training_selected')]
    main = full[full.fold.eq('main') & full.arm.eq('parent_epoch100')].set_index('objective')
    n, control = main.loc[NEW], main.loc[CONTROL]
    fields = ['验证期', '数据臂', '方法', 'rmse_high_mean', 'rmse_clean_mean', 'rmse_high_rise_mean',
              'rmse_high_fall_mean', 'rmse_high_fast_mean', 'false_alarm_count_mean', 'peak_prediction_mean']
    names = dict(rmse_high_mean='高值RMSE', rmse_clean_mean='普通日RMSE', rmse_high_rise_mean='高值上升RMSE',
                 rmse_high_fall_mean='高值下降RMSE', rmse_high_fast_mean='高值快升RMSE',
                 false_alarm_count_mean='误报日数', peak_prediction_mean='最高观测日预测')
    context = pd.concat([combined_summary[combined_summary.objective.isin(PLOT_SUBSET)], previous_summary], ignore_index=True)
    context = labeled(context)
    endpoint = labeled(endpoints)
    guard_rows = []
    for fold in FOLDS:
        decision = frozen['decisions'][fold]
        for candidate in decision['comparisons']:
            status = ('约束通过且选定' if decision['selected_candidate'] == candidate['candidate'] else '约束通过，综合分未胜出') if candidate['eligible'] else '约束未通过'
            guard_rows.append(dict(验证期=helper.FLABEL[fold], 方法=labels[candidate['candidate']],
                                  结果=status, 综合分=candidate['score'],
                                  高值误差平均比=candidate['mean_high_ratio'],
                                  高值绝对偏差平均比=candidate['mean_abs_bias_ratio']))
    main_comparisons = {c['candidate']: c for c in frozen['decisions']['main']['comparisons']}
    if main_comparisons[NEW]['eligible'] and frozen['decisions']['main']['selected_candidate'] != NEW:
        inner_explanation = (f'主期对数目标通过各项约束，但固定综合分为{main_comparisons[NEW]["score"]:.6f}，'
                             f'绝对升幅对照为{main_comparisons[CONTROL]["score"]:.6f}，按较低分规则未胜出；'
                             '这与“约束不通过”不同。')
    else:
        inner_explanation = '候选是否满足约束与是否按综合分选中分别记录在下表。'
    if event_intervals is not None:
        event_intervals = event_intervals.copy()
        event_intervals['验证期'], event_intervals['数据臂'] = event_intervals.fold.map(helper.FLABEL), event_intervals.arm.map(helper.ALABEL)
        interval_text = md_table(event_intervals, ['验证期', '数据臂', 'n_high', 'n_event_clusters',
                    'difference_high_rmse', 'conditional_95pct_lower', 'conditional_95pct_upper'],
                    dict(n_high='高值日数', n_event_clusters='事件簇数', difference_high_rmse='对数减绝对升幅RMSE',
                         conditional_95pct_lower='条件区间下限', conditional_95pct_upper='条件区间上限'))
    else:
        interval_text = '事件抽样结果由独立event_audit另行保存，本报告没有用缺失区间代替显著性证据。'
    lines = ['# 对数增长率升幅对照：同一验证上的后续探索', '',
             f'主期GAN新对数目标的高值RMSE为{n.rmse_high_mean:.3f}，相同38列/q75/软路由的绝对升幅对照为{control.rmse_high_mean:.3f}；普通日RMSE分别为{n.rmse_clean_mean:.3f}/{control.rmse_clean_mean:.3f}。真实峰231.2当天预测分别为{n.peak_prediction_mean:.3f}/{control.peak_prediction_mean:.3f}。这些结果应同时结合误报、回落和历史时期判断，不能只按主期最高点放大预测。', '',
             '2026-10-16。追加25次上升专家拟合：4个内层阶段、21个外层模型阶段，合计25个阶段拟合束；它们不等于25个独立数据集。前一轮75次拟合的9固定方法保持原样。本轮0次新GAN、分类器、非升专家、基础模型或污染门控拟合，报告自身0次拟合。', '',
             '唯一变化是把上升专家训练目标从绝对增量Δ=y−lag改成g=log1p(y)−log1p(lag)，c=1事先固定。反变换raw_up=(lag+1)expm1(raw_g)，安全升幅up=(lag+1)expm1(max(0,raw_g))。q75、38列、正增量训练掩码、联合密度权重、生成样本、p38软路由和其余组件均冻结。指数溢出会报错，不做静默截断。', '',
             '对数变换没有增加新信息或新物理定律；无限灵活的条件分位数模型下单调变换不会凭空产生信息。有限HGB模型下两种表示的损失与拟合近似不同，这只是可检验的表示对照。最终混合浓度不是校准q75，不能把不同量纲下的pinball数值直接横向比较。', '',
             '## 全部方法、数据臂与验证期', '',
             '以下均为三个保存种子的指标均值，RMSE及浓度单位μg/m³。真实数据臂三个展示槽复用同一个实际seed42模型；标准差0不表示三个独立重复。高值>75，真实相位仅用于训练标签和事后分组，快升阈值来自各自训练前缀正增量90%分位数。', '',
             md_table(full, fields, names), '', '## 内层选择', '', '| 验证期 | 冻结选择 |', '|---|---|']
    for fold in FOLDS:
        lines.append(f'| {helper.FLABEL[fold]} | {labels[frozen["decisions"][fold]["selected_candidate"]]} |')
    lines += ['', inner_explanation, '', pd.DataFrame(guard_rows).round(6).to_markdown(index=False), '',
              '候选仅为原绝对升幅q75/38软与新对数目标，继续使用原HGB守门与回退。外层结果不参与本轮选择。既有验证已在多轮实验中反复查看，本轮仍是同一验证上的探索，不能当成新的盲测确认；正式模型未自动替换。', '',
              '## 条件事件抽样：对数目标减同结构绝对升幅', '', interval_text, '',
              '以上若存在区间，来自另存的[独立事件抽样表](../event_audit/all9_event_intervals.csv)，条件于当前固定模型和已经反复查看的验证资料；它不包含重新训练的不确定性，也不构成新的独立盲测或因果保证。跨0的区间不支持稳定方向。真实数据三个展示槽复用同一模型，不能按3个独立模型扩大样本量。', '',
              '## 75次固定因子对照与前轮候选上下文', '',
              '本轮继续使用density源中的旧26列非升专家，未叠加前轮38列非升专家。以下前轮候选与固定压力对照仅用于说明取舍，不参与本轮内层选择；不同结构的差异不能作单一目标变换的因果解释。', '',
              md_table(context, fields, names), '',
              '[前75次的全部9固定方法＋新对数目标＋本轮内层选定：全部297展示组](all_75_fixed_plus_log_and_selected_per_seed.csv) · [全部99期/臂/方法组合均值与标准差](all_75_fixed_plus_log_and_selected_mean_sd.csv) · [新对数目标相对前9固定方法的逐种子差](log_minus_all_nine_prior_fixed_methods_per_seed.csv) · [前75次完整原报告](../../peak_rise_process_20261016/report/完整结果.md)。', '',
              '## 固定峰值过程图', '',
              '![固定四方案峰值过程总览](figures/Fig01_固定四方案峰值过程总览.png)', '',
              '图在本轮拟合前固定为：原q75/26软、绝对升幅q75/38软、新对数增长率q75/38软、q90/26硬路由压力对照；观测为黑线。仅展示主期GAN2023-01-05—15的3种子均值及全范围，阴影不是置信区间。硬路由不是推荐方案，不因它提高某个峰就采用；其历史时期、普通日和误报代价完整保留。纵轴覆盖全部观测和预测，无截断。', '',
              '## 峰日幅度与峰位', '',
              md_table(endpoint[endpoint.arm.eq('parent_epoch100')], ['验证期', '方法', 'observed_mean', 'phase_score_mean',
                       'predicted_rise_magnitude_mean', 'actual_prediction_mean', 'fixed_expert_endpoint_r1_mean'],
                       dict(observed_mean='观测峰', phase_score_mean='连续上升分数', predicted_rise_magnitude_mean='预测升幅',
                            actual_prediction_mean='实际预测', fixed_expert_endpoint_r1_mean='固定专家r=1端点')), '',
              'r=1端点是保持保存专家、基础模型和污染门控不变的代数诊断，不是实际性能、物理上界或推荐路由。全期真实最大日与预测最大日分别保存；它们可能不是同一事件。事件诊断仍将相邻高日间距≤7天归簇，在事件跨度前后各3天内找预测峰，保留窗口边缘标记，不能替代完整事件检测。', '',
              '## 复核与解释范围', '',
              '[108组独立重算指标](all_per_seed_metrics.csv) · [均值与标准差](all_method_arm_mean_sd.csv) · [匹配结构GAN增量](GAN_minus_matched_real_and_bootstrap_mean_sd.csv) · [最高观测日/最高预测日逐种子表](global_peak_amplitude_and_date_per_seed.csv) · [事件峰幅峰时](event_peak_amplitude_and_timing_per_seed.csv) · [25次训练目标及权重复核](training_log_target_and_weight_checks.csv) · [报告完整性核验](report_integrity.json)。', '',
              '新表示的改善若存在，应先归于在相同结构、数据臂与预算下改变目标的影响；不能归因于GAN。GAN贡献只能在同一方法下比较GAN与真实/配额重采样。物化约束、AP与生成样本均未改变，没有新增独立极端事件，不能声称新增物理机理或首创。现有输入仍含当日环境变量，任务为当日浓度估计。', '']
    (REPORT / '完整结果.md').write_text('\n'.join(lines), encoding='utf-8')
    short = ['# 对数增长率追加实验', '',
             f'25次新上升拟合。主期GAN高值RMSE：绝对升幅q75/38软{control.rmse_high_mean:.2f}，对数增长率{n.rmse_high_mean:.2f}；普通日RMSE：{control.rmse_clean_mean:.2f}→{n.rmse_clean_mean:.2f}。231.2真实峰当天预测：{control.peak_prediction_mean:.2f}→{n.peak_prediction_mean:.2f}。', '',
             inner_explanation, '',
             '全部时期/数据臂的内层选定结果如下；这些仍是反复查看过的同一验证上的探索，未自动替换正式模型。', '',
             md_table(selected, ['验证期', '数据臂', 'rmse_high_mean', 'rmse_clean_mean', 'peak_prediction_mean'], names), '',
             '总览图的q90/26硬路由仅作固定压力对照，不能因为某个峰更高就推荐放大。全部误报、回落和峰位结果留在完整报告。']
    (REPORT / '简短汇报.md').write_text('\n'.join(short), encoding='utf-8')


def main():
    complete = js(OUT / 'experiment_complete.json')
    assert complete['completed'] is True and complete['actual_new_rise_regressor_fits'] == 25
    protocol = js(OUT / 'protocol_before_fitting.json')
    frozen = js(OUT / 'inner_selection_frozen.json')
    supplied, inner, fits = csv(OUT / 'validation_metrics.csv'), csv(OUT / 'inner_metrics.csv'), csv(OUT / 'fit_counts.csv')
    assert protocol['no_test_read_or_scoring'] and frozen['no_outer_data_used']
    assert frozen['inner_metrics_sha256'] == sha(OUT / 'inner_metrics.csv')
    assert frozen['protocol_sha256'] == sha(OUT / 'protocol_before_fitting.json')
    assert len(supplied) == 108 and len(inner) == 15 and len(fits) == 25
    assert fits.actual_new_rise_fits.eq(1).all() and fits.stage.value_counts().to_dict() == {'outer': 21, 'inner': 4}
    assert set(fits.kind) == {NEW}
    assert set(map(tuple, supplied[KEYS].to_numpy())) == set(itertools.product(FOLDS, SEEDS, ARMS, METHODS))
    assert not supplied.duplicated(KEYS).any() and not REPORT.exists()
    track(__file__)
    track(helper.__file__)
    guards, max_metric, max_formula = audit_inner(inner, frozen)
    target_checks = audit_training_targets(fits)
    frames, thresholds, rows, events, endpoints = {}, {}, [], [], []
    for fold in FOLDS:
        real = csv(OUT / f'fold_{fold}/real_training_inputs.csv')
        delta = real.PM25.to_numpy(float)-real.PM25_lag1.to_numpy(float)
        thresholds[fold] = float(np.quantile(delta[delta > 0], .9, method='linear'))
    for row in supplied.itertuples():
        key = (row.fold, row.seed, row.arm, row.objective)
        f = csv(row.predictions_path)
        values = recompute(f, thresholds[row.fold])
        for name, value in values.items():
            if name in supplied.columns:
                if isinstance(value, str):
                    assert value == str(getattr(row, name))
                else:
                    max_metric = max(max_metric, error(value, getattr(row, name)))
        mode = frozen['decisions'][row.fold]['selected_candidate'] if row.objective == 'training_selected' else row.objective
        max_formula = max(max_formula, verify_log_prediction(f, mode))
        rows.append(dict(zip(KEYS, key), **values))
        events.extend(helper.event_records(f, key))
        endpoint = helper.actual_peak_endpoints(f, key, mode)
        if endpoint is not None:
            endpoints.append(endpoint)
        frames[key] = f
    for fold, seed, arm in itertools.product(FOLDS, SEEDS, ARMS):
        base = frames[fold, seed, arm, 'original_hgb']
        chosen = frozen['decisions'][fold]['selected_candidate']
        pd.testing.assert_frame_equal(frames[fold, seed, arm, chosen], frames[fold, seed, arm, 'training_selected'], check_exact=True)
        for mode in METHODS:
            pd.testing.assert_frame_equal(frames[fold, seed, arm, mode][['date', 'observed_pm25', 'observed_lag1']], base[['date', 'observed_pm25', 'observed_lag1']], check_exact=True)
        absolute, log = frames[fold, seed, arm, CONTROL], frames[fold, seed, arm, NEW]
        for column in ('rise_probability', 'phase_weight_used', 'raw_nonrise_magnitude', 'nonrise_magnitude',
                       'base_prediction', 'gate_probability', 'mixing_fraction', 'original_prediction'):
            np.testing.assert_array_equal(absolute[column], log[column])
        np.testing.assert_array_equal(absolute.raw_rise_magnitude, log.reference_absolute_raw_rise_magnitude)
    for fold, mode in itertools.product(FOLDS, METHODS):
        for seed in SEEDS[1:]:
            pd.testing.assert_frame_equal(frames[fold, 42, 'real_only', mode], frames[fold, seed, 'real_only', mode], check_exact=True)
    max_bin, max_phase = audit_subgroups(frames)
    assert all(sha(p) == digest for p, digest in HASHES.items())
    REPORT.mkdir()
    table = pd.DataFrame(rows)
    summary = summarize(table)
    save('all_per_seed_metrics.csv', table)
    save('all_method_arm_mean_sd.csv', summary)
    save('training_log_target_and_weight_checks.csv', target_checks)
    save('actual_new_rise_fit_counts.csv', fits)
    save('independently_recomputed_inner_guards.csv', guards)
    peak_fields = KEYS + ['peak_date', 'peak_observed', 'peak_prediction', 'error_at_observed_maximum',
                         'maximum_prediction_date', 'maximum_prediction', 'observed_at_maximum_prediction',
                         'error_at_predicted_maximum', 'global_peak_date_offset_days']
    save('global_peak_amplitude_and_date_per_seed.csv', table[peak_fields])
    save('event_peak_amplitude_and_timing_per_seed.csv', pd.DataFrame(events))
    endpoints = pd.DataFrame(endpoints)
    assert len(endpoints) == 54
    endpoint_fields = ['observed', 'observed_lag1', 'phase_score', 'phase_route', 'predicted_rise_magnitude',
                       'predicted_nonrise_magnitude', 'actual_prediction', 'fixed_expert_endpoint_r0',
                       'fixed_expert_endpoint_r1', 'shortfall_observation_minus_upper_endpoint']
    endpoint_summary = summarize(endpoints, endpoint_fields)
    save('actual_peak_frozen_expert_endpoints_per_seed.csv', endpoints)
    save('actual_peak_frozen_expert_endpoints_mean_sd.csv', endpoint_summary)
    combined, previous, old_frames = previous_saved_context(frames, thresholds, table)
    combined_summary, previous_summary = summarize(combined), summarize(previous)
    save('all_75_fixed_plus_log_and_selected_per_seed.csv', combined)
    save('all_75_fixed_plus_log_and_selected_mean_sd.csv', combined_summary)
    save('two_prior_round_context_per_seed.csv', previous)
    save('two_prior_round_context_mean_sd.csv', previous_summary)
    paired_comparisons(table, combined)
    event_path = OUT / 'event_audit/all9_event_intervals.csv'
    event_intervals = csv(event_path) if event_path.exists() else None
    if event_intervals is not None:
        assert len(event_intervals) == 9
        assert set(event_intervals.method) == {NEW} and set(event_intervals.reference) == {CONTROL}
        for row in event_intervals.itertuples():
            paired = summary[summary.fold.eq(row.fold) & summary.arm.eq(row.arm)].set_index('objective')
            error(row.difference_high_rmse, paired.loc[NEW, 'rmse_high_mean']-paired.loc[CONTROL, 'rmse_high_mean'])
    figure_final_peak(frames, old_frames)
    write_reports(summary, combined_summary, previous_summary, endpoint_summary, frozen, event_intervals)
    assert all(sha(p) == digest for p, digest in HASHES.items())
    dump(REPORT / 'report_integrity.json', dict(verified=True, new_fits=0, outer_rows=108, inner_rows=15,
         fit_records=25, prior_plus_new_display_rows=297, prior_context_rows=54,
         formula_max_abs_difference=max_formula, metric_max_abs_difference=max_metric,
         bin_max_abs_difference=max_bin, phase_max_abs_difference=max_phase,
         conditional_event_intervals_included=event_intervals is not None,
         raw_data_read=False, old_test_read=False, source_unchanged=True, source_sha256=HASHES,
         output_sha256={str(p.relative_to(REPORT)): sha(p) for p in REPORT.rglob('*') if p.is_file()}))
    print(summary[summary.arm.eq('parent_epoch100')][['fold', 'objective', 'rmse_high_mean', 'rmse_clean_mean', 'peak_prediction_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
