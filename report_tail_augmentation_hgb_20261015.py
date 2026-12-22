"""Completed-only, no-fit report for fixed main-fold tail augmentation ablations.

All displayed metrics are recomputed from all saved validation predictions. The
report never ranks or adopts an outer-validation winner and never loads test data.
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
OUT = ROOT / 'outputs/tail_augmentation_hgb_20261015'
REPORT, FIGURES = OUT / 'report', OUT / 'report/figures'
SEEDS = (42, 2026, 3407)
BASE = 'parent_GAN_incumbent'
CONFIG = (
    (BASE, 0., '原GAN', 'common_control'),
    ('matched_anchor_repeat', .25, '重复61行，w=0.25', 'added_rows'),
    ('local_full_window_mix', .25, '局部61行，w=0.25', 'added_rows'),
    ('matched_anchor_repeat', 1., '重复61行，w=1', 'added_rows'),
    ('local_full_window_mix', 1., '局部61行，w=1', 'added_rows'),
    ('GAN_gt150_weight1', 0., 'GAN高尾权重1', 'existing_GAN_weight'),
    ('GAN_equal_mass_uniform', 0., 'GAN等质量均权', 'existing_GAN_weight'),
)
KEYS = ('seed', 'method', 'added_weight')
TAGS = ('all', 'high', 'clean', 'gt115', 'gt150')
METRICS = tuple(f'{name}_{tag}' for tag in TAGS for name in ('rmse', 'bias', 'below_fraction'))
METRICS += ('peak_prediction',)
MM, UNIT, HASHES = 1 / 25.4, 'μg·m⁻³', {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return json.loads(path.read_text(encoding='utf-8'))


def load_csv(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision='round_trip')


def save(name, data):
    data.to_csv(REPORT / name, index=False, encoding='utf-8-sig')


def identifier(method, weight):
    return method + (f'_w{weight:g}' if method in ('matched_anchor_repeat', 'local_full_window_mix') else '')


def recompute(y, p):
    out = {}
    for tag, mask in [('all', np.ones(len(y), bool)), ('high', y > 75),
                      ('clean', y <= 75), ('gt115', y > 115), ('gt150', y > 150)]:
        e = p[mask] - y[mask]
        out['n_' + tag] = int(mask.sum())
        out['rmse_' + tag] = float(np.sqrt(np.mean(e ** 2)))
        out['bias_' + tag] = float(e.mean())
        out['below_fraction_' + tag] = float((e < 0).mean())
    peak = int(np.argmax(y))
    out.update(peak_observed=float(y[peak]), peak_prediction=float(p[peak]))
    return out


def complete_data():
    marker = OUT / 'experiment_complete.json'
    if not marker.exists():
        raise RuntimeError('Training has not completed; refusing to report partial results.')
    done = load_json(marker)
    assert done['completed'] and not done['old_incumbents_replaced'] and done['no_test_scoring']
    assert done['existing_validation_is_exploratory'] and done['new_GAN_fits'] == done['new_gate_fits'] == 0
    protocol = load_json(OUT / 'protocol_before_fitting.json')
    assert protocol['fixed_base_gate'] and protocol['admission_frozen_before_any_fit']
    assert protocol['no_outer_selection'] and protocol['no_incumbent_replacement']
    records = load_csv(OUT / 'fit_records.csv')
    source_metrics = load_csv(OUT / 'validation_metrics.csv')
    source_bins = load_csv(OUT / 'concentration_bin_metrics.csv')
    qualifications = load_json(OUT / 'qualification_before_fitting.json')
    mass = load_csv(OUT / 'training_weight_diagnostics.csv')
    assert len(records) == 21 and len(qualifications) == 18
    assert not records.duplicated(list(KEYS)).any()
    assert int(records.actual_new_fits.sum()) == done['actual_new_HGB_fits']
    assert len(source_metrics) == done['prediction_rows']
    assert len(source_bins) == done['bin_rows'] == 5 * len(source_metrics)
    assert records.status.eq('skipped').sum() == done['skipped_candidates']
    assert len(source_metrics) + done['skipped_candidates'] == 21
    rows, bin_rows, peak_rows, frames = [], [], [], {}
    max_metric_difference = max_bin_difference = 0.
    common_observations = None
    for seed in SEEDS:
        base_components = None
        for method, weight, label, question in CONFIG:
            rec = records.loc[records.seed.eq(seed) & records.method.eq(method) & records.added_weight.eq(weight)]
            assert len(rec) == 1
            status = rec.status.iloc[0]
            folder = OUT / f'seed_{seed}' / identifier(method, weight)
            row = dict(seed=seed, method=method, added_weight=weight, candidate=identifier(method, weight),
                       label=label, question=question, status=status, actual_new_fits=int(rec.actual_new_fits.iloc[0]))
            if method != BASE:
                q = [q for q in qualifications if q['seed'] == seed and q['method'] == method and q['added_weight'] == weight]
                assert len(q) == 1 and bool(q[0]['eligible']) == (status == 'completed')
                row['training_admission_passed'] = bool(q[0]['eligible'])
                row['weighted_synthetic_DI_cov'] = q[0]['weighted_synthetic_physics']['cov_pm_DI']
                row['weighted_synthetic_RI_cov'] = q[0]['weighted_synthetic_physics']['cov_pm_RI_proxy']
            if status == 'skipped':
                skip = load_json(folder / 'skipped.json')
                assert skip['actual_new_fits'] == 0 and not (folder / 'predictions.csv').exists()
                row['skip_reason'] = skip['reason']
                rows.append(row)
                continue
            assert status == 'completed'
            frame = load_csv(folder / 'predictions.csv')
            assert len(frame) == 549 and frame.date.is_unique
            assert pd.to_datetime(frame.date).min() == pd.Timestamp('2022-03-01')
            assert pd.to_datetime(frame.date).max() == pd.Timestamp('2023-08-31')
            observations = frame[['date', 'observed_pm25']]
            if common_observations is None:
                common_observations = observations
            else:
                pd.testing.assert_frame_equal(common_observations, observations, check_exact=True)
            fixed_columns = ['base_prediction', 'gate_probability', 'mixing_fraction']
            if method == BASE:
                base_components = frame[fixed_columns]
            else:
                pd.testing.assert_frame_equal(frame[fixed_columns], base_components, check_exact=True)
            y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
            assert np.isfinite(p).all() and (p >= 0).all()
            expected = recompute(y, p)
            assert expected['n_high'] == 33 and expected['n_gt150'] == 3
            original = source_metrics.loc[source_metrics.seed.eq(seed) & source_metrics.method.eq(method) & source_metrics.added_weight.eq(weight)]
            assert len(original) == 1
            for name, value in expected.items():
                delta = abs(float(original[name].iloc[0]) - value)
                max_metric_difference = max(max_metric_difference, delta)
                np.testing.assert_allclose(original[name].iloc[0], value, rtol=1e-12, atol=1e-10)
            row.update(expected)
            peak = int(np.argmax(y)); row['peak_date'] = frame.date.iloc[peak]
            peak_rows.append({**{k: row[k] for k in (*KEYS, 'candidate', 'label', 'question')},
                              'date': frame.date.iloc[peak], 'observed_pm25': y[peak],
                              'predicted_pm25': p[peak], 'error': p[peak] - y[peak]})
            old_bins = source_bins.loc[source_bins.seed.eq(seed) & source_bins.method.eq(method) & source_bins.added_weight.eq(weight)]
            assert len(old_bins) == 5
            for index, (lo, hi) in enumerate([(-np.inf, 35), (35, 75), (75, 115), (115, 150), (150, np.inf)]):
                mask = (y > lo) & (y <= hi); error = p[mask] - y[mask]
                b = dict(seed=seed, method=method, added_weight=weight, candidate=identifier(method, weight),
                         label=label, question=question, bin_index=index, n=int(mask.sum()),
                         rmse=float(np.sqrt(np.mean(error ** 2))), bias=float(error.mean()))
                before = old_bins.loc[old_bins.bin_index.eq(index)].iloc[0]
                assert before.n == b['n']
                for name in ('rmse', 'bias'):
                    max_bin_difference = max(max_bin_difference, abs(float(before[name]) - b[name]))
                    np.testing.assert_allclose(before[name], b[name], rtol=1e-12, atol=1e-10)
                bin_rows.append(b)
            rows.append(row); frames[(seed, method, weight)] = frame
    result = pd.DataFrame(rows)
    save('all_21_candidate_slots_per_seed.csv', result)
    save('recomputed_concentration_bins_per_seed.csv', pd.DataFrame(bin_rows))
    save('peak_day_all_completed_seeds.csv', pd.DataFrame(peak_rows))
    save('training_weight_diagnostics.csv', mass)
    return result, pd.DataFrame(bin_rows), done, protocol, qualifications, mass, dict(
        validation_prediction_files_recomputed=len(frames), candidate_slots=21, verified_bin_rows=len(bin_rows),
        maximum_metric_difference=max_metric_difference, maximum_bin_difference=max_bin_difference,
        fixed_base_and_gate_predictions_exact=True, common_observations_exact=True,
        observations_sha256=hashlib.sha256(common_observations.to_csv(index=False).encode()).hexdigest(),
        no_model_fit_or_model_load=True, no_test_read=True, no_outer_selection=True)


def summarize(rows):
    summaries = []
    for method, weight, label, question in CONFIG:
        group = rows.loc[rows.method.eq(method) & rows.added_weight.eq(weight)]
        completed = group.loc[group.status.eq('completed')]
        item = dict(method=method, added_weight=weight, candidate=identifier(method, weight), label=label,
                    question=question, completed_seeds=len(completed), skipped_seeds=int(group.status.eq('skipped').sum()))
        for name in METRICS:
            item[name + '_mean'] = float(completed[name].mean()) if len(completed) else np.nan
            item[name + '_sd'] = float(completed[name].std(ddof=1)) if len(completed) > 1 else np.nan
        summaries.append(item)
    summary = pd.DataFrame(summaries)
    save('all_schemes_three_seed_mean_sd.csv', summary)
    pairs = []
    for seed in SEEDS:
        same = rows.loc[rows.seed.eq(seed)].set_index('candidate')
        base = same.loc[BASE]
        for method, weight, label, question in CONFIG[1:]:
            current = same.loc[identifier(method, weight)]
            if current.status != 'completed':
                continue
            r = dict(seed=seed, candidate=identifier(method, weight), method=method, added_weight=weight,
                     label=label, question=question, reference=BASE)
            for name in METRICS:
                r[name + '_difference'] = float(current[name] - base[name])
                if name.startswith('rmse'):
                    r[name + '_change_pct'] = float(100 * (current[name] / base[name] - 1))
            pairs.append(r)
    pairs = pd.DataFrame(pairs); save('paired_differences_vs_same_seed_original.csv', pairs)
    comparisons = []
    for seed in SEEDS:
        for weight in (.25, 1.):
            a = rows.loc[rows.seed.eq(seed) & rows.method.eq('matched_anchor_repeat') & rows.added_weight.eq(weight)].iloc[0]
            b = rows.loc[rows.seed.eq(seed) & rows.method.eq('local_full_window_mix') & rows.added_weight.eq(weight)].iloc[0]
            r = dict(seed=seed, comparison='local_minus_same_mass_anchor_repeat', added_weight=weight,
                     repeat_status=a.status, local_status=b.status)
            if a.status == b.status == 'completed':
                for name in METRICS:
                    r[name + '_difference'] = float(b[name] - a[name])
            comparisons.append(r)
        a = rows.loc[rows.seed.eq(seed) & rows.method.eq('GAN_gt150_weight1')].iloc[0]
        b = rows.loc[rows.seed.eq(seed) & rows.method.eq('GAN_equal_mass_uniform')].iloc[0]
        r = dict(seed=seed, comparison='targeted_minus_same_mass_uniform', added_weight=0.,
                 targeted_status=a.status, uniform_status=b.status)
        if a.status == b.status == 'completed':
            for name in METRICS:
                r[name + '_difference'] = float(a[name] - b[name])
        comparisons.append(r)
    direct = pd.DataFrame(comparisons)
    save('prespecified_direct_contrasts_per_seed.csv', direct)
    direct_rows = []
    for (comparison, weight), group in direct.groupby(['comparison', 'added_weight'], sort=False):
        item = dict(comparison=comparison, added_weight=weight)
        for name in METRICS:
            values = group[name + '_difference'].dropna()
            item[name + '_difference_mean'] = float(values.mean()) if len(values) else np.nan
            item[name + '_difference_sd'] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            item[name + '_paired_seeds'] = len(values)
        direct_rows.append(item)
    save('prespecified_direct_contrasts_mean_sd.csv', pd.DataFrame(direct_rows))
    return summary


def main_figure(rows, summary):
    drawing.style()
    fig, axes = plt.subplots(2, 2, figsize=(180 * MM, 150 * MM), sharey=True)
    fig.subplots_adjust(left=.19, right=.975, top=.94, bottom=.10, wspace=.60, hspace=.30)
    ys = np.array([0., 1.3, 2.3, 3.3, 4.3, 6., 7.])
    panels = [
        ('rmse_high', '高浓度RMSE/(' + UNIT + ')', 'a. 高浓度（>75；33日）'),
        ('rmse_clean', '普通日RMSE/(' + UNIT + ')', 'b. 普通日（≤75；516日）'),
        ('bias_high', '高浓度平均偏差/(' + UNIT + ')', 'c. 高浓度偏差'),
        ('peak_prediction', '峰值日估计浓度/(' + UNIT + ')', 'd. 2023-01-10（观测231.2）'),
    ]
    for ax, (metric, xlabel, title) in zip(axes.ravel(), panels):
        ax.axhspan(.8, 4.8, color='#edf3f7', zorder=0)
        ax.axhspan(5.5, 7.5, color='#f8f1e9', zorder=0)
        original = summary.loc[summary.method.eq(BASE), metric + '_mean'].iloc[0]
        ax.axvline(original, color='.50', lw=.55, ls=':', zorder=1)
        for i, (method, weight, _, _) in enumerate(CONFIG):
            g = rows.loc[rows.method.eq(method) & rows.added_weight.eq(weight) & rows.status.eq('completed')]
            if len(g) == 0:
                ax.text(.5, ys[i], '未准入（0/3）', transform=ax.get_yaxis_transform(), ha='center', va='center', color='.45', fontsize=6.5)
                continue
            values = g.set_index('seed').loc[[s for s in SEEDS if s in set(g.seed)], metric].to_numpy(float)
            offsets = np.linspace(-.12, .12, len(values))
            ax.scatter(values, ys[i] + offsets, s=8, facecolors='white', edgecolors='.5', lw=.5, zorder=3)
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
            ax.errorbar(np.mean(values), ys[i], xerr=sd, fmt='o', color='black', markersize=2.6, capsize=1.5, elinewidth=.65, capthick=.55, zorder=4)
            if len(g) < 3:
                ax.text(.98, ys[i] + .30, f'{len(g)}/3准入', transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=5.8)
        ax.set_ylim(7.65, -.55)
        ax.set_yticks(ys, [c[2] for c in CONFIG])
        ax.set_xlabel(xlabel, labelpad=3); ax.set_title(title, loc='left', pad=5)
        ax.grid(axis='x', color='.9', lw=.35)
        if metric == 'peak_prediction':
            ax.axvline(231.2, color='#9c4f38', ls='--', lw=.65)
            ax.set_xlim(100, 245)
        else:
            vals = rows.loc[rows.status.eq('completed'), metric].to_numpy(float)
            lo, hi = float(vals.min()), float(vals.max()); pad = max((hi-lo)*.20, .04)
            ax.set_xlim(lo-pad, hi+pad)
        drawing.open_axes(ax)
        ax.tick_params(axis='y', length=0, labelsize=6.5)
    handles = [Line2D([], [], color='black', marker='o', linestyle='none', markersize=3, label='三种子均值±标准差'),
               Line2D([], [], color='.5', marker='o', markerfacecolor='white', linestyle='none', markersize=3, label='单个种子'),
               Line2D([], [], color='.5', linestyle=':', lw=.65, label='原GAN均值')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.56, .012), ncol=3, fontsize=6.5, handletextpad=.5, columnspacing=1.4)
    return fig


def markdown_table(summary, fields):
    header = ['方案', '准入种子'] + [label for _, label, _ in fields]
    lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |']
    for row in summary.itertuples(index=False):
        values = [row.label, f'{row.completed_seeds}/3']
        for name, _, scale in fields:
            value = getattr(row, name + '_mean')
            values.append('未准入' if pd.isna(value) else f'{value*scale:.2f}')
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def documents(summary, done, protocol, mass):
    fields = [('rmse_high', '>75 RMSE', 1), ('rmse_clean', '≤75 RMSE', 1), ('bias_high', '>75偏差', 1),
              ('below_fraction_high', '>75在线下/%', 100), ('peak_prediction', '峰值日预测', 1)]
    table = markdown_table(summary, fields)
    extreme = markdown_table(summary, [('rmse_gt150', '>150 RMSE', 1), ('bias_gt150', '>150偏差', 1), ('rmse_all', '整体RMSE', 1)])
    s = summary.set_index('candidate')
    r = s.loc[BASE]
    mix025, mix1 = s.loc['local_full_window_mix_w0.25'], s.loc['local_full_window_mix_w1']
    repeat025 = s.loc['matched_anchor_repeat_w0.25']
    target, uniform = s.loc['GAN_gt150_weight1'], s.loc['GAN_equal_mass_uniform']
    interpretation = f'''本轮未显示稳定的高值预测改进。局部扩充w=0.25的高浓度RMSE均值仅从{r.rmse_high_mean:.3f}变为{mix025.rmse_high_mean:.3f}，普通日从{r.rmse_clean_mean:.3f}变为{mix025.rmse_clean_mean:.3f}；其高浓度平均偏差反而更负。相同61行、相同权重的anchor重复为{repeat025.rmse_high_mean:.3f}，因此不能将局部扩充与原基线之间的微小变化归为新增组合优势。局部扩充w=1的高浓度RMSE为{mix1.rmse_high_mean:.3f}，仍未解决系统低估。

仅提高原GAN>150行权重后，高浓度RMSE为{target.rmse_high_mean:.3f}，同总质量均权为{uniform.rmse_high_mean:.3f}，两者均高于原基线{r.rmse_high_mean:.3f}。定向加权的峰值日均值预测为{target.peak_prediction_mean:.2f}，原基线{r.peak_prediction_mean:.2f}，仍远低于观测231.2。不能据单日的小幅改善宣称高浓度整体准确率提高。'''
    text = f'''# 高浓度小样本扩充与GAN权重对照

2026-10-15。固定主验证期：2022-03-01至2023-08-31，共549日；>75共33日，>150仅3日。所有浓度误差和预测单位均为μg/m³。

本轮完成{done['actual_new_HGB_fits']}次新HGB尾部拟合，复用3个原GAN模型；新增GAN和风险分类器拟合均为0。拟合前固定的18个新候选中有{done['skipped_candidates']}个未通过训练期准入，未补足、未放宽条件。下表为各已准入方案三个固定种子结果的均值；未准入种子不计算伪造结果，种子数单列。标准差与逐种子结果保存在CSV中。

{table}

{interpretation}

## 两个分别回答的问题

**新增组合是否有用：**在原128行GAN、每行权重0.25的基础上，追加61行相同anchor重复或完整8日局部混合。两者新增行数与相应权重相同，权重预先固定0.25和1.0两档。真实2550行flat8权重、原base、原风险gate均冻结。应比较同权重的“局部”与“重复”，不能把增加训练质量的收益全部归因于新组合。局部样本49行位于(75,115]、10行位于(115,150]、2行位于(150,200]、0行>200，不能称为补足了极端浓度样本。

**已有GAN尾部训练影响是否不足：**不追加行，仍使用原128行GAN。定向方案将其中>150行权重设为1，其他行0.25；对照将全部GAN行统一设为q=(32+0.75×n_>150)/128。同一种子的两方案合成权重总量完全相同，因此它们的直接比较考察质量分配，而与原GAN基线比较同时包含合成总质量的变化。

所有候选在拟合前检查新增集合与合并集合的原物化方向、AP每类3Ni容量，以及实际合成权重下cov(PM₂.₅,DI)≤0、cov(PM₂.₅,RI代理)≥0。历史两个验证折的新增集合先前独立方向验收失败，本轮没有为其训练预测器，也不据主折结果重新放宽。统计方向约束与DI/RI定义一致性不能表述为完整化学动力学或守恒。

## 极高浓度与整体误差

{extreme}

>150仅3日，不能据其波动推断稳定的极端污染预测改进。峰值日为2023-01-10，观测231.2；准确率同时看RMSE、偏差与普通日成本，误差符号接近50%不能单独作为达标条件。

## 结果用途

这是已反复查看过的主验证期上的固定消融，不是新的独立盲测。未进行外层择优或采用新模型，原主方案保留。三个种子表示训练/合成随机性，不表示独立观测样本数；图中标准差不是置信区间。原定HGB实验与先前只读会话的纯NumPy回归器试跑分开报告。

全部21个候选槽位、已完成逐种子指标、分浓度段指标、预先规定的直接配对差异、峰值日预测与训练质量统计均在本目录CSV中，可核对未准入和不利结果。
'''
    (REPORT / '简短汇报.md').write_text(text, encoding='utf-8')
    captions = '''图1 高浓度小样本扩充与原GAN权重对照。a，高浓度（观测>75 μg/m³，n=33）RMSE；b，普通日（观测≤75 μg/m³，n=516）RMSE；c，高浓度平均预测偏差（预测−观测）；d，2023年1月10日峰值日估计浓度（观测231.2 μg/m³）。浅蓝区域为追加61行的对照，浅棕区域为仅改变原128行GAN权重的对照；原GAN为共用参照。黑点及横线为固定三个种子的均值及标准差，空心点为逐种子值，竖虚点线为原GAN均值。d中棕色虚线为观测峰值。各面板横轴范围独立；误差面板使用局部范围显示真实的小幅差异，不代表接近零误差。未通过训练期物化/容量/加权方向准入的槽位无预测，保留对应行并标明准入种子数。所有结果来自同一主验证期549个日期；标准差描述随机种子变化，不能作为独立污染过程的置信区间。\n'''
    (REPORT / '图注.md').write_text(captions, encoding='utf-8')
    (REPORT / '完整结果.md').write_text(text + '\n\n' + captions, encoding='utf-8')


def main():
    if not (OUT / 'experiment_complete.json').exists():
        raise RuntimeError('Wait for experiment_complete.json before generating this report.')
    REPORT.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
    rows, bins, done, protocol, quals, mass, checks = complete_data()
    summary = summarize(rows)
    documents(summary, done, protocol, mass)
    fig = main_figure(rows, summary)
    name = 'Fig01_小样本追加与GAN权重对照'
    for ext in ('png', 'svg'):
        fig.savefig(FIGURES / (name + '.' + ext), dpi=600)
    plt.close(fig)
    audit = dict(status='passed', date='2026-10-15', checks=checks, source_sha256=HASHES,
                 actual_new_HGB_fits=done['actual_new_HGB_fits'], skipped_candidates=done['skipped_candidates'],
                 figure_size_mm=[180, 150], raster_dpi=600, font_size_pt=7, pdf_written=False,
                 figure_sha256={str(p.relative_to(REPORT)): sha(p) for p in FIGURES.iterdir() if p.suffix in ('.png', '.svg')},
                 report_only=True, external_validation_winner_selected=False,
                 visual_review_required=True)
    (REPORT / 'report_integrity_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(status='passed', completed_prediction_slots=checks['validation_prediction_files_recomputed'],
                         max_metric_difference=checks['maximum_metric_difference'], figure=str(FIGURES / (name + '.png'))), ensure_ascii=False))


if __name__ == '__main__':
    main()
