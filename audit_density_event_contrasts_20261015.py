"""Zero-fit, fixed-draw event-resampling audit of saved density predictions.

Reads saved validation predictions and the prior frozen event-draw bank only.
No estimator imports, model loading, raw dataset or old-test numeric reads.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'outputs/density_rise_20261015'
OLD = ROOT / 'outputs/literature_method_review_20261015/gan_event_audit'
OUT = ROOT / 'outputs/literature_method_review_20261015/density_event_audit'
PRIOR = ROOT / 'outputs/process_phase_20261015'
METHODS = ('q75_process_phase', 'density_y_q75', 'density_y_delta_q75')
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
SEEDS = (42, 2026, 3407)
FOLDS = {
    'main': ('2022-03-01', '2023-08-31', 549, 33, 7),
    'historical_2020': ('2020-03-01', '2021-02-28', 365, 47, 7),
    'historical_2021': ('2021-03-01', '2022-02-28', 365, 39, 8),
}
NEW = 'density_y_delta_q75'
B = 5000
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def read_csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def read_json(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def cluster_indices(indices):
    assert len(indices)
    return np.split(indices, np.flatnonzero(np.diff(indices) > 7) + 1)


def main():
    assert not OUT.exists(), 'Refusing to overwrite audit outputs'
    assert OUT.resolve().is_relative_to(ROOT.resolve())
    OUT.mkdir()
    track(__file__)
    old_audit = read_json(OLD / 'integrity_audit.json')
    old_protocol = read_json(OLD / 'protocol_before_audit.json')
    assert old_audit['verified'] and old_protocol['n_bootstrap'] == B
    assert old_protocol['arms'] == list(ARMS)
    assert old_protocol['seeds'] == list(SEEDS)
    for filename in ('bootstrap_event_index_draws.npz', 'event_ledger.csv'):
        source = track(OLD / filename)
        assert sha(source) == old_audit['output_sha256_excluding_audit_itself'][filename]
    draw_path = OLD / 'bootstrap_event_index_draws.npz'
    old_events = read_csv(OLD / 'event_ledger.csv')
    old_per_seed = read_csv(OLD / 'per_seed_high_metrics.csv')
    metrics_table = read_csv(DATA / 'validation_metrics.csv')
    old_metrics = read_csv(PRIOR / 'validation_metrics.csv')
    protocol = dict(
        client_date='2026-10-15', fixed_new_method=NEW,
        fixed_reference_methods=list(METHODS[:2]), arms=list(ARMS), seeds=list(SEEDS),
        folds=FOLDS, high_definition='observed_pm25 > 75 ug/m3',
        event_rule=old_protocol['event_rule'],
        frozen_draw_source=str(draw_path), frozen_draw_sha256=sha(draw_path),
        bootstrap_replicates_per_fold=B, new_random_draws=0,
        primary_statistic='mean_seed(RMSE_high(new)-RMSE_high(reference))',
        pooling='pool resampled event high-day SSE/count before per-seed RMSE; then mean paired seed differences',
        contrasts='18 same-arm 2D minus q75/1D; 6 fixed-2D GAN minus real/bootstrap',
        interval='linear 2.5/97.5 percentiles of the saved 5000 paired draws',
        new_fits=0, new_GAN_fits=0, new_classifier_fits=0, new_regressor_fits=0,
        model_loading=False, raw_numeric_loading=False, old_test_numeric_loading=False,
        parameter_selection=False, method_selection=False, p_values=False,
        uncertainty_scope='conditional event-resampling intervals for fixed saved models and repeatedly viewed exploratory validation; not independent significance or new-test confidence',
        real_only_seed_note='three display slots share actual seed42 predictions; not three independent training fits',
    )
    write_json(OUT / 'protocol_before_audit.json', protocol)
    intervals, contrasts, replicates = [], [], []
    metrics, ledger, daily, event_metrics, checks = [], [], [], [], []
    with np.load(draw_path, allow_pickle=False) as draw_bank:
        assert set(draw_bank.files) == set(FOLDS)
        for fold, (start, stop, expected_n, expected_high, expected_k) in FOLDS.items():
            frames = {}
            metric_error = 0.
            prior_error = 0.
            for method in METHODS:
                for arm in ARMS:
                    for seed in SEEDS:
                        matched = metrics_table[
                            metrics_table.fold.eq(fold) & metrics_table.arm.eq(arm)
                            & metrics_table.seed.eq(seed) & metrics_table.objective.eq(method)]
                        assert len(matched) == 1
                        saved = matched.iloc[0]
                        frame = read_csv(saved.predictions_path)
                        assert len(frame) == expected_n
                        dates = pd.to_datetime(frame.date)
                        assert str(dates.iloc[0].date()) == start
                        assert str(dates.iloc[-1].date()) == stop
                        assert dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
                        assert dates.max() <= pd.Timestamp('2023-08-31')
                        assert np.isfinite(frame[['observed_pm25', 'observed_lag1',
                                                  'predicted_pm25']].to_numpy(float)).all()
                        if frames:
                            ref = next(iter(frames.values()))
                            np.testing.assert_array_equal(
                                frame[['date', 'observed_pm25', 'observed_lag1']].to_numpy(),
                                ref[['date', 'observed_pm25', 'observed_lag1']].to_numpy())
                        frames[(method, arm, seed)] = frame
                        y = frame.observed_pm25.to_numpy(float)
                        p = frame.predicted_pm25.to_numpy(float)
                        high = y > 75
                        e = p[high] - y[high]
                        values = dict(rmse_high=float(np.sqrt(np.mean(e ** 2))),
                                      bias_high=float(e.mean()),
                                      mae_pollution=float(np.mean(abs(e))),
                                      below_fraction_high=float(np.mean(e < 0)))
                        assert int(high.sum()) == int(saved.n_high) == expected_high
                        assert int(saved.n) == expected_n
                        for name, value in values.items():
                            diff = abs(value - float(saved[name]))
                            assert diff <= 1e-12
                            metric_error = max(metric_error, diff)
                        metrics.append(dict(fold=fold, method=method, arm=arm, seed=seed,
                                            n_high=expected_high, n_event_clusters=expected_k,
                                            **values))
                        if method == 'q75_process_phase':
                            prior = old_metrics[old_metrics.fold.eq(fold) & old_metrics.arm.eq(arm)
                                                & old_metrics.seed.eq(seed)
                                                & old_metrics.objective.eq(method)]
                            assert len(prior) == 1
                            old_frame = read_csv(prior.iloc[0].predictions_path)
                            np.testing.assert_array_equal(
                                frame[['date', 'observed_pm25', 'observed_lag1', 'predicted_pm25']].to_numpy(),
                                old_frame[['date', 'observed_pm25', 'observed_lag1', 'predicted_pm25']].to_numpy())
                            om = old_per_seed[old_per_seed.fold.eq(fold)
                                              & old_per_seed.arm.eq(arm) & old_per_seed.seed.eq(seed)]
                            assert len(om) == 1
                            diff = abs(values['rmse_high'] - float(om.iloc[0].rmse))
                            assert diff <= 1e-12
                            prior_error = max(prior_error, diff)
            for method in METHODS:
                p42 = frames[(method, 'real_only', 42)].predicted_pm25.to_numpy(float)
                for seed in SEEDS:
                    np.testing.assert_array_equal(
                        frames[(method, 'real_only', seed)].predicted_pm25.to_numpy(float), p42)
            reference = frames[(METHODS[0], ARMS[0], SEEDS[0])]
            dates = pd.to_datetime(reference.date)
            y = reference.observed_pm25.to_numpy(float)
            high_idx = np.flatnonzero(y > 75)
            clusters = cluster_indices(high_idx)
            assert len(clusters) == expected_k
            old_ledger = old_events[old_events.fold.eq(fold)].sort_values('event_index')
            assert len(old_ledger) == expected_k
            for index, members in enumerate(clusters):
                old = old_ledger.iloc[index]
                assert int(old.event_index) == index
                assert int(old.n_high) == len(members)
                high_dates = ';'.join(str(dates.iloc[j].date()) for j in members)
                assert old.high_dates == high_dates
                assert old.start_date == str(dates.iloc[members[0]].date())
                assert old.end_date == str(dates.iloc[members[-1]].date())
                ledger.append(dict(fold=fold, event_index=index, event_id=old.event_id,
                                   n_high=len(members), start_date=old.start_date,
                                   end_date=old.end_date, high_dates=high_dates,
                                   near_validation_left_boundary=bool(old.near_validation_left_boundary),
                                   near_validation_right_boundary=bool(old.near_validation_right_boundary)))
                daily.extend(dict(fold=fold, event_index=index, day_index=int(j),
                                  date=str(dates.iloc[j].date()), observed_pm25=float(y[j]))
                             for j in members)
            predictions = np.stack([
                [[frames[(method, arm, seed)].predicted_pm25.to_numpy(float)
                  for seed in SEEDS] for arm in ARMS] for method in METHODS])
            errors = predictions - y[None, None, None, :]
            count = np.asarray([len(c) for c in clusters], dtype=np.int64)
            sse = np.stack([np.sum(errors[..., c] ** 2, axis=3) for c in clusters])
            assert sse.shape == (expected_k, 3, 3, 3)
            assert int(count.sum()) == expected_high
            actual = np.sqrt(sse.sum(axis=0) / count.sum())
            for ci, members in enumerate(clusters):
                for mi, method in enumerate(METHODS):
                    for ai, arm in enumerate(ARMS):
                        for si, seed in enumerate(SEEDS):
                            event_metrics.append(dict(fold=fold, event_index=ci, method=method,
                                arm=arm, seed=seed, n_high=len(members),
                                high_SSE=float(sse[ci, mi, ai, si]),
                                high_RMSE=float(np.sqrt(sse[ci, mi, ai, si]/len(members)))))
            draws = draw_bank[fold]
            assert draws.shape == (B, expected_k)
            assert np.issubdtype(draws.dtype, np.integer)
            assert draws.min() >= 0 and draws.max() < expected_k
            denominator = count[draws].sum(axis=1)
            boot = np.sqrt(sse[draws].sum(axis=1) / denominator[:, None, None, None])
            direct_max = 0.
            for di in range(50):
                sampled_days = np.concatenate([clusters[int(j)] for j in draws[di]])
                direct = np.sqrt(np.mean(errors[..., sampled_days] ** 2, axis=3))
                diff = float(np.max(abs(direct - boot[di])))
                assert diff <= 1e-12
                direct_max = max(direct_max, diff)
            definitions = []
            for ai, arm in enumerate(ARMS):
                for reference_method in METHODS[:2]:
                    definitions.append(('same_arm_density', NEW, arm, reference_method, arm,
                                        (2, ai), (METHODS.index(reference_method), ai)))
            for reference_arm in ARMS[:2]:
                definitions.append(('fixed_2D_GAN', NEW, 'parent_epoch100', NEW, reference_arm,
                                    (2, 2), (2, ARMS.index(reference_arm))))
            assert len(definitions) == 8
            for family, new_method, new_arm, ref_method, ref_arm, ix_new, ix_ref in definitions:
                midx, aidx = ix_new
                ridx, raidx = ix_ref
                seed_diff = actual[midx, aidx] - actual[ridx, raidx]
                differences = np.mean(boot[:, midx, aidx] - boot[:, ridx, raidx], axis=1)
                lo, hi = np.quantile(differences, [.025, .975], method='linear')
                key = f'{fold}__{new_arm}__{new_method}__minus__{ref_arm}__{ref_method}'
                common = dict(contrast_id=key, fold=fold, family=family,
                              new_method=new_method, new_arm=new_arm,
                              reference_method=ref_method, reference_arm=ref_arm)
                intervals.append(dict(**common, n_high=expected_high, n_event_clusters=expected_k,
                    n_saved_seed_slots=3, bootstrap_replicates=B,
                    new_high_RMSE_seed_mean=float(actual[midx, aidx].mean()),
                    reference_high_RMSE_seed_mean=float(actual[ridx, raidx].mean()),
                    difference_high_RMSE_seed_mean=float(seed_diff.mean()),
                    conditional_event_bootstrap_95pct_lower=float(lo),
                    conditional_event_bootstrap_95pct_upper=float(hi)))
                contrasts.extend(dict(**common, seed=seed,
                                      new_high_RMSE=float(actual[midx, aidx, si]),
                                      reference_high_RMSE=float(actual[ridx, raidx, si]),
                                      difference_high_RMSE=float(seed_diff[si]))
                                 for si, seed in enumerate(SEEDS))
                replicates.extend(dict(contrast_id=key, fold=fold, replicate=di,
                                       sampled_high_day_count=int(denominator[di]),
                                       mean_seed_high_RMSE_difference=float(value))
                                  for di, value in enumerate(differences))
            checks.append(dict(fold=fold, validation_days=expected_n, high_days=expected_high,
                event_clusters=expected_k, predictions_read=27,
                expected_dates_and_observations_exact=True,
                old_event_ledger_exact=True, frozen_q75_predictions_exact_with_prior=True,
                real_only_three_slots_exact_for_each_method=True,
                source_metric_max_difference=metric_error,
                prior_q75_metric_max_difference=prior_error,
                first50_direct_day_resampling_max_difference=direct_max,
                same_frozen_draws_for_all_methods_arms_seeds_contrasts=True))
    assert len(intervals) == 24
    assert sum(r['family'] == 'same_arm_density' for r in intervals) == 18
    assert sum(r['family'] == 'fixed_2D_GAN' for r in intervals) == 6
    assert len(metrics) == 81 and len(contrasts) == 72
    assert len(replicates) == 120000 and len(ledger) == 22
    assert len(daily) == 119 and len(event_metrics) == 594
    tables = dict(paired_event_bootstrap_intervals=intervals,
                  paired_event_bootstrap_replicates=replicates,
                  per_seed_paired_contrasts=contrasts, per_seed_high_metrics=metrics,
                  event_ledger=ledger, high_day_ledger=daily,
                  per_event_method_arm_seed_SSE=event_metrics)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    lines = ['# 密度加权的固定事件配对核查', '',
        '2026-10-15。0次拟合、0次模型加载、未读取原始数据或2023-09以后数值。固定二维方案，不选择参数或方法。', '',
        '复用先前保存的每期5000次事件簇抽样，未重新抽样。主期/2020期/2021期分别33/47/39个高日、7/7/8个事件簇。高日间距≤7天合为同一簇，误差仅计观测>75的高日。每次抽样对全部方案、数据臂和种子共享；先按被抽事件高日的SSE/天数计算各槽RMSE差，再取三槽均值。', '',
        '下表差值=新方案减对照，负值表示新方案RMSE较低，单位μg/m³；区间为固定保存模型条件下的事件抽样2.5%和97.5%分位数。', '',
        '## 同一数据臂内：固定二维减冻结q75/一维（18项）', '',
        '| 验证期 | 数据臂 | 对照 | 二维RMSE | 对照RMSE | 差值 | 条件事件抽样95%区间 |',
        '|---|---|---|---:|---:|---:|---|']
    for row in intervals:
        if row['family'] == 'same_arm_density':
            lines.append(f"| {row['fold']} | {row['new_arm']} | {row['reference_method']} | {row['new_high_RMSE_seed_mean']:.3f} | {row['reference_high_RMSE_seed_mean']:.3f} | {row['difference_high_RMSE_seed_mean']:+.3f} | [{row['conditional_event_bootstrap_95pct_lower']:+.3f}, {row['conditional_event_bootstrap_95pct_upper']:+.3f}] |")
    lines += ['', '## 固定二维：GAN减真实/配额重复采样（6项）', '',
        '| 验证期 | 对照数据臂 | GAN RMSE | 对照RMSE | GAN减对照 | 条件事件抽样95%区间 |',
        '|---|---|---:|---:|---:|---|']
    for row in intervals:
        if row['family'] == 'fixed_2D_GAN':
            lines.append(f"| {row['fold']} | {row['reference_arm']} | {row['new_high_RMSE_seed_mean']:.3f} | {row['reference_high_RMSE_seed_mean']:.3f} | {row['difference_high_RMSE_seed_mean']:+.3f} | [{row['conditional_event_bootstrap_95pct_lower']:+.3f}, {row['conditional_event_bootstrap_95pct_upper']:+.3f}] |")
    lines += ['',
        '区间只描述这些固定模型在已反复查看验证期中的事件重采样差异；事件簇也不必然独立。未计算p值，不进行独立显著性检验，不用于方法选择，也不是新测试集泛化置信区间。真实数据臂三个展示槽逐元素相同，实际共享seed42，不能当作三次独立训练。', '',
        '完整保存18+6全部区间、每项5000次差值、逐种子差值、事件SSE、事件与高日账本。逐日重新拼接前50次抽样核对全部方法/数据臂/种子，并重算保存高值指标和旧q75预测。全部输入SHA-256和输出完整性另存；未修改旧文件或本轮报告。', '']
    (OUT / '简短结果.md').write_text('\n'.join(lines), encoding='utf-8')
    assert all(sha(path) == digest for path, digest in SOURCES.items())
    assert not any(name.startswith(('sklearn', 'torch', 'joblib')) for name in sys.modules)
    write_json(OUT / 'source_sha256.json', SOURCES)
    output_hashes = {str(p.relative_to(OUT)).replace('\\', '/'): sha(p)
                     for p in OUT.rglob('*') if p.is_file()}
    write_json(OUT / 'integrity_audit.json', dict(
        verified=True, new_fits=0, new_GAN_fits=0, new_classifier_fits=0,
        new_random_draws=0, same_saved_draw_sha256=sha(draw_path),
        interval_rows=24, same_arm_interval_rows=18, GAN_interval_rows=6,
        bootstrap_replicate_rows=120000, per_seed_contrast_rows=72,
        per_seed_metric_rows=81, event_rows=22, event_metric_rows=594,
        source_files_unchanged=True, source_file_count=len(SOURCES),
        no_model_loading=True, no_raw_numeric_loading=True, no_old_test_numeric_loading=True,
        no_estimator_imports=True, no_parameter_selection=True, no_p_values=True,
        checks=checks, output_sha256_excluding_audit_itself=output_hashes))
    print(json.dumps(dict(verified=True, new_fits=0, intervals=intervals,
                          checks=checks, output=str(OUT)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
