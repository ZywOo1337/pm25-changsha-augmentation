"""Zero-fit report of the pre-frozen density-rise comparisons. No raw data."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/density_rise_20261015'
REPORT = OUT / 'report'
METHODS = ('original_hgb', 'rise_fast4', 'q75_process_phase',
           'density_y_q75', 'density_y_delta_q75', 'training_selected')
LABEL = dict(original_hgb='原正式基准', rise_fast4='旧fast4',
             q75_process_phase='冻结过程q75', density_y_q75='浓度密度',
             density_y_delta_q75='浓度—增量联合密度', training_selected='内层选择')
FOLDS = ('main', 'historical_2020', 'historical_2021')
FLABEL = dict(main='主期', historical_2020='2020期', historical_2021='2021期')
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def rmse(error):
    return float(np.sqrt(np.mean(error ** 2))) if len(error) else np.nan


def main():
    assert js(OUT / 'experiment_complete.json')['completed']
    assert not REPORT.exists(), 'Refusing to overwrite report'
    REPORT.mkdir()
    track(__file__)
    table = csv(OUT / 'validation_metrics.csv')
    phase = csv(OUT / 'phase_metrics.csv')
    choices = js(OUT / 'inner_selection_frozen.json')['decisions']
    density = pd.DataFrame(js(OUT / 'density_metadata.json'))
    fits = csv(OUT / 'fit_counts.csv')
    assert len(table) == 162 and len(phase) == 972 and len(fits) == 50
    extras, events = [], []
    for fold in FOLDS:
        train = csv(OUT / f'fold_{fold}/real_training_inputs.csv')
        delta = train.PM25.to_numpy(float) - train.PM25_lag1.to_numpy(float)
        fast = float(np.quantile(delta[delta > 0], .9, method='linear'))
        for row in table[table.fold.eq(fold)].itertuples():
            frame = csv(row.predictions_path)
            y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
            change = y - frame.observed_lag1.to_numpy(float)
            e = p-y
            np.testing.assert_allclose(rmse(e[y > 75]), row.rmse_high, rtol=0, atol=1e-12)
            record = dict(fold=fold, seed=row.seed, arm=row.arm, objective=row.objective,
                          false_alarm_count=int(((y <= 75) & (p > 75)).sum()),
                          missed_high_count=int(((y > 75) & (p <= 75)).sum()),
                          fast_threshold_training_q90=fast)
            for name, mask in [('high_rise', (y > 75) & (change > 0)),
                               ('high_fall', (y > 75) & (change < 0)),
                               ('high_fast', (y > 75) & (change >= fast)),
                               ('gt200', y > 200)]:
                record[f'n_{name}'] = int(mask.sum())
                record[f'rmse_{name}'] = rmse(e[mask])
                record[f'bias_{name}'] = float(e[mask].mean()) if mask.any() else np.nan
            extras.append(record)
            dates = pd.to_datetime(frame.date)
            assert dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
            high = np.flatnonzero(y > 75)
            clusters = np.split(high, np.flatnonzero(np.diff(high) > 7)+1)
            for index, indices in enumerate(clusters):
                span = np.arange(indices[0], indices[-1]+1)
                yi, pi = int(span[np.argmax(y[span])]), int(span[np.argmax(p[span])])
                events.append(dict(fold=fold, seed=row.seed, arm=row.arm, objective=row.objective,
                    event_index=index, start=str(dates.iloc[span[0]].date()), end=str(dates.iloc[span[-1]].date()),
                    high_days=len(indices), span_days=len(span), high_rmse=rmse(e[indices]),
                    observed_peak=float(y[yi]), predicted_at_observed_peak=float(p[yi]),
                    error_at_observed_peak=float(e[yi]), predicted_max_within_span=float(p[pi]),
                    peak_offset_days=int(pi-yi), observed_at_predicted_max=float(y[pi])))
    extras = pd.DataFrame(extras)
    table = table.merge(extras, on=['fold', 'seed', 'arm', 'objective'], validate='one_to_one')
    keys = ['fold', 'arm', 'objective']
    numeric = ['rmse_all', 'rmse_high', 'rmse_clean', 'bias_high', 'rmse_gt115', 'rmse_gt150',
               'r2', 'peak_observed', 'peak_prediction', 'false_alarm_count', 'missed_high_count',
               'rmse_high_rise', 'rmse_high_fall', 'rmse_high_fast', 'rmse_gt200']
    summary = table.groupby(keys, sort=False)[numeric].agg(['mean', 'std'])
    summary.columns = [f'{a}_{b}' for a, b in summary.columns]
    summary = summary.reset_index()
    table.to_csv(REPORT / 'all_per_seed_metrics.csv', index=False)
    summary.to_csv(REPORT / 'all_method_arm_mean_sd.csv', index=False)
    pd.DataFrame(events).to_csv(REPORT / 'event_peak_and_timing_per_seed.csv', index=False)
    density.to_csv(REPORT / 'density_mass_ess_and_factor_diagnostics.csv', index=False)
    event_weights = []
    for item in density.itertuples():
        prefix = (OUT / 'inner' / item.key.replace('inner_', '')
                  if item.key.startswith('inner_') else OUT / f'fold_{item.key[6:]}')
        ledger = csv(prefix / 'density' / f'{item.mode}_weight_ledger.csv')
        indices = np.flatnonzero(ledger.pm25.to_numpy(float) > 75)
        clusters = np.split(indices, np.flatnonzero(np.diff(indices) > 7)+1)
        target = (ledger.pm25.to_numpy(float) > 75) & (ledger.delta.to_numpy(float) > 0)
        old, new = ledger.original_weight.to_numpy(float), ledger.redistributed_weight.to_numpy(float)
        for index, high in enumerate(clusters):
            group = high[target[high]]
            event_weights.append(dict(stage_prefix_key=item.key, mode=item.mode, train_end=item.train_end,
                event_index=index, start=ledger.context_date.iloc[high[0]], end=ledger.context_date.iloc[high[-1]],
                high_days=len(high), high_rise_days=len(group),
                target_group_original_mass=float(old[group].sum()),
                target_group_new_mass=float(new[group].sum()),
                target_group_original_mass_share=float(old[group].sum()/old[target].sum()),
                target_group_new_mass_share=float(new[group].sum()/new[target].sum())))
    pd.DataFrame(event_weights).to_csv(REPORT / 'training_event_cluster_weight_mass.csv', index=False)
    contrasts = []
    for fold in FOLDS:
        for arm in ('real_only', 'bootstrap', 'parent_epoch100'):
            for seed in (42, 2026, 3407):
                t = table[table.fold.eq(fold) & table.arm.eq(arm) & table.seed.eq(seed)].set_index('objective')
                for new, old in [('density_y_q75', 'q75_process_phase'),
                                 ('density_y_delta_q75', 'q75_process_phase'),
                                 ('density_y_delta_q75', 'density_y_q75')]:
                    record = dict(fold=fold, arm=arm, seed=seed, new=new, reference=old)
                    for metric in numeric:
                        record['difference_' + metric] = float(t.loc[new, metric]-t.loc[old, metric])
                    contrasts.append(record)
    pd.DataFrame(contrasts).to_csv(REPORT / 'paired_density_contrasts_per_seed.csv', index=False)
    gan = summary[summary.arm.eq('parent_epoch100')].set_index(['fold', 'objective'])
    lines = ['# 固定预测结构下的密度加权结果', '', '2026-10-15。50次新上升回归拟合：内层8次、外层42次；0次新GAN、分类器、基础模型、污染门控或非升专家拟合。真实数据臂三个展示种子复用一个实际seed42模型，标准差为0不表示独立重复。', '',
             '仅重新分配真实高值上升组的已有权重；浓度一维与浓度—增量二维采用同一组真实参考点、固定Gaussian带宽20、下界镜像、含self项、倍率0.25～4与组内绝对质量守恒。两组均保留q75与相同26列输入，p38和所有其余模型/生成样本冻结。', '',
             '## GAN数据臂：全部固定方法', '',
             '均为三个保存种子的指标均值。浓度与RMSE单位μg/m³；下降只含真实Δ<0的高值日。', '',
             '| 验证期 | 方法 | 高值RMSE | 普通日RMSE | 高值上升RMSE | 高值下降RMSE | 最高观测日预测 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for fold in FOLDS:
        for mode in METHODS:
            r = gan.loc[(fold, mode)]
            lines.append(f'| {FLABEL[fold]} | {LABEL[mode]} | {r.rmse_high_mean:.3f} | {r.rmse_clean_mean:.3f} | {r.rmse_high_rise_mean:.3f} | {r.rmse_high_fall_mean:.3f} | {r.peak_prediction_mean:.3f} |')
    lines += ['', '## 内层选择', '', '| 验证期 | 冻结选择 |', '|---|---|']
    for fold in FOLDS:
        lines.append(f'| {FLABEL[fold]} | {LABEL[choices[fold]["selected_candidate"]]} |')
    lines += ['', '选择仅使用更早年度，原守门门槛和original_hgb回退规则保留；外层数值不参与选择。全部外层已用于过往探索，因此这里仍属于探索性时间验证，正式模型未被自动替换。', '',
              '## 本轮增量：相对完全冻结的同结构对照', '',
              '| 验证期 | 一维减冻结q75的高值RMSE | 二维减冻结q75 | 二维减一维 |', '|---|---:|---:|---:|']
    for fold in FOLDS:
        old = gan.loc[(fold, 'q75_process_phase')].rmse_high_mean
        a = gan.loc[(fold, 'density_y_q75')].rmse_high_mean
        b = gan.loc[(fold, 'density_y_delta_q75')].rmse_high_mean
        lines.append(f'| {FLABEL[fold]} | {a-old:+.3f} | {b-old:+.3f} | {b-a:+.3f} |')
    lines += ['', '负差值表示改进。这里只能把相对冻结同结构q75的差异归于本轮密度权重；与原正式基准的差异还包含以前阶段结构的收益。', '',
              '## 数据臂与诊断记录', '',
              '[全部162组逐种子指标](all_per_seed_metrics.csv)、[全部方法和数据臂均值与标准差](all_method_arm_mean_sd.csv)、[逐种子配对增量](paired_density_contrasts_per_seed.csv)、[事件峰值与峰位](event_peak_and_timing_per_seed.csv)、[密度质量/ESS/倍率诊断](density_mass_ess_and_factor_diagnostics.csv)、[训练事件簇权重分配](training_event_cluster_weight_mass.csv)。', '',
              '密度元数据为4个内层＋3个外层，共7个阶段前缀组、14组方案记录，对应5个唯一训练截止期；不能当成7个独立时期。训练事件簇仅作事后权重诊断，相邻高日间距≤7天归同簇，未作为本轮训练均衡条件。', '',
              '事件峰位只在首个至末个观测高日的跨度内计算；末高日之后的延迟峰可能不在范围内。因此该表是范围内诊断，不能代表完整事件检测或全部滞后误差。全部验证期的最大预测及对应日期仍保存在逐种子指标表中。', '',
              '本轮没有做事件均衡、没有生成新样本，也没有增加真实独立事件。核密度、反密度权重及二维扩展本身不应宣称首创；它们是检验联合稀缺状态是否值得用于后续物化约束增强的机制对照。', '',
              '物化约束继续沿用原GAN的定义恒等式、取值域、AP与统计方向验收；此次固定它们以隔离权重效应，不能据本轮结果推断新增物理约束有效或宣布质量守恒。完整文献与创新边界见[文献对照](../../literature_method_review_20261015/文献对照与创新路线.md)。', '',
              'q75针对加权上升幅度，最终混合浓度不是校准的75%分位数。验证残差均匀分布于1:1线两侧不能替代高值误差、峰幅与峰时评价。', '']
    (REPORT / '完整结果.md').write_text('\n'.join(lines), encoding='utf-8')
    assert all(sha(p) == digest for p, digest in SOURCES.items())
    dump(REPORT / 'report_integrity.json', dict(verified=True, new_fits=0,
        rows=162, contrasts=81, density_records=14, source_unchanged=True,
        source_sha256=SOURCES,
        output_sha256={p.name: sha(p) for p in REPORT.iterdir() if p.is_file()}))
    print(summary[summary.arm.eq('parent_epoch100')][['fold', 'objective', 'rmse_high_mean',
           'rmse_clean_mean', 'peak_prediction_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
