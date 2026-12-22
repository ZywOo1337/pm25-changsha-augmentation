"""Zero-fit, fixed-method paired event bootstrap of saved validation predictions.

Only q75_process_phase is read. No model or raw post-2023-08 data is loaded.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/process_phase_20261015'
OUT = ROOT / 'outputs/literature_method_review_20261015/gan_event_audit'
METHOD = 'q75_process_phase'
SEEDS = (42, 2026, 3407)
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
FOLDS = {
    'main': ('2022-03-01', '2023-08-31', 549, 33),
    'historical_2020': ('2020-03-01', '2021-02-28', 365, 47),
    'historical_2021': ('2021-03-01', '2022-02-28', 365, 39),
}
B = 5000
BOOTSTRAP_SEED = 20261015
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    value = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == value
    SOURCES[str(path)] = value
    return path


def read_csv(path, **kwargs):
    return pd.read_csv(track(path), float_precision='round_trip', **kwargs)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')


def scalar_metrics(y, prediction):
    error = prediction - y
    return dict(n=len(y), rmse=float(np.sqrt(np.mean(error ** 2))),
                mae=float(np.mean(abs(error))), bias=float(np.mean(error)),
                below_fraction=float(np.mean(error < 0)))


def event_members(high_indices):
    """Consecutive high dates join if their index gap is <=7 days.

    A gap of 8 means exactly seven consecutive non-high days between highs,
    therefore starts a new cluster. The data must be complete daily dates.
    """
    assert len(high_indices)
    return np.split(high_indices, np.flatnonzero(np.diff(high_indices) > 7) + 1)


def main():
    assert not OUT.exists(), f'Refusing to overwrite {OUT}'
    OUT.mkdir(parents=True)
    track(__file__)
    protocol = dict(
        client_date='2026-10-15', method=METHOD, folds=FOLDS,
        arms=ARMS, seeds=SEEDS, n_bootstrap=B, bootstrap_seed=BOOTSTRAP_SEED,
        high_definition='observed_pm25 > 75 ug/m3',
        event_rule='consecutive high dates with gap <=7 days join one cluster; gap>=8 means >=7 consecutive non-high dates and splits',
        validation_boundaries='events formed strictly within each saved validation interval; edge proximity flagged, unseen outside days not inferred',
        primary_statistic='mean over the three saved seed slots of RMSE_high(GAN)-RMSE_high(comparator)',
        bootstrap='uniformly sample K whole event clusters with replacement; same event multiplicities used for all seeds and arms; pool high-day SSE/count within each replicate before RMSE',
        interval='2.5 and 97.5 percentiles of 5000 paired event bootstrap replicates',
        real_only_seed_note='three display slots share one actual seed42 training; verify identical predictions; they are not independent models',
        uncertainty_scope='fixed saved models and repeatedly viewed exploratory validation periods, conditional event-resampling intervals; not independent seed inference or unbiased new-test confidence',
        method_selection=False, fitting=False, new_GAN_fits=0,
        new_regressor_fits=0, new_classifier_fits=0,
        model_loading=False, raw_dataset_loading=False,
        old_test_numeric_loading=False, p_values=False,
        peak_diagnostics='descriptive: observed peak day and prediction maximum over first-to-last-high span, including any intervening clean days; first date wins ties',
    )
    write_json(OUT / 'protocol_before_audit.json', protocol)
    columns = ['fold', 'seed', 'arm', 'objective', 'n', 'n_high',
               'rmse_high', 'bias_high', 'mae_pollution',
               'below_fraction_high']
    prior = read_csv(SOURCE / 'validation_metrics.csv', usecols=columns)
    prior = prior[prior.objective.eq(METHOD)].copy()
    assert len(prior) == 27
    pairing = json.loads(track(SOURCE / 'outer_pairing_audits.json').read_text(encoding='utf-8'))
    assert len(pairing) == 27
    metrics, contrasts, ledgers, daily, event_rows = [], [], [], [], []
    intervals, replicates, summaries, checks = [], [], [], []
    draw_bank = {}
    for fold_index, (fold, (start, stop, expected_n, expected_high)) in enumerate(FOLDS.items()):
        frames = {}
        for seed in SEEDS:
            for arm in ARMS:
                path = SOURCE / f'fold_{fold}' / f'seed_{seed}' / arm / METHOD / 'predictions.csv'
                f = read_csv(path, usecols=['date', 'observed_pm25', 'observed_lag1', 'predicted_pm25'])
                f['date'] = pd.to_datetime(f.date, format='%Y-%m-%d')
                assert len(f) == expected_n and f.date.iloc[0] == pd.Timestamp(start) and f.date.iloc[-1] == pd.Timestamp(stop)
                assert not f.date.duplicated().any() and f.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
                assert np.isfinite(f[['observed_pm25', 'observed_lag1', 'predicted_pm25']].to_numpy(float)).all()
                assert f.date.max() <= pd.Timestamp('2023-08-31')
                if frames:
                    reference = next(iter(frames.values()))
                    np.testing.assert_array_equal(f[['date', 'observed_pm25', 'observed_lag1']].to_numpy(),
                                                  reference[['date', 'observed_pm25', 'observed_lag1']].to_numpy())
                frames[(seed, arm)] = f
        reference = frames[(42, 'real_only')]
        dates = reference.date
        y = reference.observed_pm25.to_numpy(float)
        high = y > 75
        high_indices = np.flatnonzero(high)
        assert len(high_indices) == expected_high
        clusters = event_members(high_indices)
        k = len(clusters)
        assert np.array_equal(np.concatenate(clusters), high_indices)
        for a, b in zip(clusters[:-1], clusters[1:]):
            assert int(b[0] - a[-1] - 1) >= 7
        assert all(len(c) == 1 or np.diff(c).max() <= 7 for c in clusters)
        # Actual real-only source fit reuse is checked independently of display labels.
        p42 = frames[(42, 'real_only')].predicted_pm25.to_numpy(float)
        for seed in SEEDS:
            np.testing.assert_array_equal(frames[(seed, 'real_only')].predicted_pm25.to_numpy(float), p42)
            pair = [p for p in pairing if p['fold'] == fold and p['seed'] == seed and p['arm'] == 'real_only']
            assert len(pair) == 1 and pair[0]['fit_seed'] == 42
            assert pair[0]['actual_new_classifier_fits'] == (1 if seed == 42 else 0)
        predictions = np.stack([[frames[(seed, arm)].predicted_pm25.to_numpy(float)
                                 for seed in SEEDS] for arm in ARMS])
        errors = predictions - y[None, None, :]
        count = np.asarray([len(c) for c in clusters], dtype=int)
        sse = np.stack([np.sum(errors[:, :, c] ** 2, axis=2) for c in clusters])
        assert sse.shape == (k, 3, 3)
        assert int(count.sum()) == expected_high
        actual_rmse = np.sqrt(sse.sum(axis=0) / count.sum())
        max_metric_error = 0.
        for arm_index, arm in enumerate(ARMS):
            for seed_index, seed in enumerate(SEEDS):
                pred = predictions[arm_index, seed_index]
                v = scalar_metrics(y[high], pred[high])
                np.testing.assert_allclose(v['rmse'], actual_rmse[arm_index, seed_index], rtol=0, atol=1e-13)
                saved = prior[prior.fold.eq(fold) & prior.seed.eq(seed) & prior.arm.eq(arm)]
                assert len(saved) == 1 and int(saved.iloc[0].n_high) == expected_high and int(saved.iloc[0].n) == expected_n
                for here, old in [('rmse', 'rmse_high'), ('bias', 'bias_high'), ('mae', 'mae_pollution'), ('below_fraction', 'below_fraction_high')]:
                    difference = abs(v[here] - float(saved.iloc[0][old]))
                    assert difference <= 1e-12
                    max_metric_error = max(max_metric_error, difference)
                metrics.append(dict(fold=fold, method=METHOD, seed=seed, arm=arm, **v,
                                    actual_real_only_fit_seed=42 if arm == 'real_only' else None,
                                    n_event_clusters=k, validation_days=expected_n))
        for cluster_index, c in enumerate(clusters):
            event_id = f'{fold}_E{cluster_index + 1:03d}'
            first, last = int(c[0]), int(c[-1])
            span = np.arange(first, last + 1)
            observed_peak_idx = int(span[np.argmax(y[span])])
            record = dict(fold=fold, event_id=event_id, event_index=cluster_index,
                          start_date=str(dates.iloc[first].date()), end_date=str(dates.iloc[last].date()),
                          n_high=len(c), span_days=len(span), intervening_nonhigh_days=len(span) - len(c),
                          min_internal_high_gap_days=int(np.diff(c).min()) if len(c) > 1 else None,
                          max_internal_high_gap_days=int(np.diff(c).max()) if len(c) > 1 else None,
                          previous_cluster_clean_gap_days=int(first - clusters[cluster_index - 1][-1] - 1) if cluster_index else None,
                          near_validation_left_boundary=first < 7,
                          near_validation_right_boundary=last >= expected_n - 7,
                          observed_peak_date=str(dates.iloc[observed_peak_idx].date()),
                          observed_peak_pm25=float(y[observed_peak_idx]),
                          high_dates=';'.join(str(dates.iloc[i].date()) for i in c))
            ledgers.append(record)
            for i in span:
                daily.append(dict(fold=fold, event_id=event_id, date=str(dates.iloc[i].date()),
                                  observed_pm25=float(y[i]), high_day=bool(high[i]), day_index=int(i)))
            for arm_index, arm in enumerate(ARMS):
                for seed_index, seed in enumerate(SEEDS):
                    pred = predictions[arm_index, seed_index]
                    predicted_peak_idx = int(span[np.argmax(pred[span])])
                    event_rows.append(dict(fold=fold, event_id=event_id, method=METHOD,
                        seed=seed, arm=arm, **scalar_metrics(y[c], pred[c]),
                        event_high_SSE=float(sse[cluster_index, arm_index, seed_index]),
                        observed_peak_date=str(dates.iloc[observed_peak_idx].date()),
                        observed_peak_pm25=float(y[observed_peak_idx]),
                        prediction_at_observed_peak=float(pred[observed_peak_idx]),
                        predicted_peak_date_within_span=str(dates.iloc[predicted_peak_idx].date()),
                        predicted_peak_pm25_within_span=float(pred[predicted_peak_idx]),
                        observed_at_predicted_peak=float(y[predicted_peak_idx]),
                        predicted_peak_offset_days=int(predicted_peak_idx - observed_peak_idx)))
        rng = np.random.default_rng(BOOTSTRAP_SEED + fold_index)
        draws = rng.integers(0, k, size=(B, k), dtype=np.int64)
        draw_bank[fold] = draws
        denominator = count[draws].sum(axis=1)
        rmse_boot = np.sqrt(sse[draws].sum(axis=1) / denominator[:, None, None])
        # Independent direct indexing recomputation checks the vectorized operation.
        max_direct_boot_error = 0.
        for draw_index in range(min(50, B)):
            sampled_high_indices = np.concatenate([clusters[i] for i in draws[draw_index]])
            direct = np.sqrt(np.mean(errors[:, :, sampled_high_indices] ** 2, axis=2))
            diff = float(np.max(abs(direct - rmse_boot[draw_index])))
            assert diff <= 1e-12
            max_direct_boot_error = max(max_direct_boot_error, diff)
        for comparator in ('real_only', 'bootstrap'):
            ai = ARMS.index(comparator)
            actual_seed_diff = actual_rmse[2] - actual_rmse[ai]
            boot_diff = np.mean(rmse_boot[:, 2, :] - rmse_boot[:, ai, :], axis=1)
            estimate = float(np.mean(actual_seed_diff))
            lo, hi = np.quantile(boot_diff, [.025, .975], method='linear')
            intervals.append(dict(fold=fold, method=METHOD, contrast=f'GAN_minus_{comparator}',
                comparator=comparator, n_validation_days=expected_n, n_high=expected_high,
                n_event_clusters=k, n_saved_seed_slots=3, n_independent_real_only_training_fits=1,
                GAN_high_RMSE_seed_mean=float(actual_rmse[2].mean()),
                comparator_high_RMSE_seed_mean=float(actual_rmse[ai].mean()),
                difference_high_RMSE_seed_mean=estimate,
                conditional_event_bootstrap_95pct_lower=float(lo),
                conditional_event_bootstrap_95pct_upper=float(hi),
                interval_excludes_zero=bool(lo > 0 or hi < 0),
                negative_difference_means='GAN has lower high-day RMSE',
                bootstrap_replicates=B,
                bootstrap_rng_seed=BOOTSTRAP_SEED + fold_index))
            for seed_index, seed in enumerate(SEEDS):
                contrasts.append(dict(fold=fold, method=METHOD, seed=seed, comparator=comparator,
                    GAN_high_RMSE=float(actual_rmse[2, seed_index]),
                    comparator_high_RMSE=float(actual_rmse[ai, seed_index]),
                    difference_high_RMSE=float(actual_seed_diff[seed_index]),
                    n_high=expected_high, n_event_clusters=k))
            replicates.extend(dict(fold=fold, comparator=comparator, replicate=i,
                                   mean_seed_high_RMSE_difference=float(value),
                                   sampled_high_day_count=int(denominator[i]))
                              for i, value in enumerate(boot_diff))
        summaries.append(dict(fold=fold, validation_start=start, validation_end=stop,
            n_validation_days=expected_n, n_high=expected_high, n_event_clusters=k,
            smallest_cluster_high_days=int(count.min()), largest_cluster_high_days=int(count.max()),
            median_cluster_high_days=float(np.median(count)),
            clusters_near_left_edge=sum(int(c[0]) < 7 for c in clusters),
            clusters_near_right_edge=sum(int(c[-1]) >= expected_n - 7 for c in clusters)))
        checks.append(dict(fold=fold, high_day_count_verified=expected_high,
            dates_all_arms_and_seeds_exact=True, three_real_only_predictions_exact=True,
            real_only_single_actual_fit_verified_from_saved_pairings=True,
            event_sse_reconstructs_all_high_day_RMSE=True,
            original_saved_metrics_max_difference=max_metric_error,
            independent_first50_bootstrap_max_difference=max_direct_boot_error,
            same_event_draws_for_all_arms_seeds_and_contrasts=True))
    tables = dict(per_seed_high_metrics=metrics, per_seed_paired_contrasts=contrasts,
                  event_ledger=ledgers, event_span_daily_ledger=daily,
                  per_event_per_seed_metrics_and_peak_descriptions=event_rows,
                  paired_event_bootstrap_intervals=intervals,
                  paired_event_bootstrap_replicates=replicates,
                  fold_event_counts=summaries)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(OUT / 'bootstrap_event_index_draws.npz', **draw_bank)
    assert len(metrics) == 27 and len(contrasts) == 18 and len(intervals) == 6 and len(replicates) == 30000
    assert len(event_rows) == len(ledgers) * 9
    # Source protection is rechecked after all numerical calculations.
    assert all(sha(path) == value for path, value in SOURCES.items())
    assert not any(name.startswith(('sklearn', 'torch', 'joblib')) for name in sys.modules)
    write_json(OUT / 'source_sha256.json', SOURCES)
    lines = [
        '# 固定方法的GAN事件级配对核验', '',
        '2026-10-15。固定读取过程判相q75（q75_process_phase），未按结果挑方法。0次拟合，未加载模型，也未读取原数据或2023-09以后数值。', '',
        '事件规则：观测>75的高日，相邻两个高日间隔≤7天归为同一事件簇；间隔≥8天意味着中间至少7个连续非高日，才分簇。事件在各验证期内部划定，靠近边界的簇已标记。误差只计高日；峰日描述在事件首末高日的完整跨度内计算。', '',
        '| 验证期 | 高日数 | 事件簇数 |',
        '|---|---:|---:|',
    ]
    for row in summaries:
        lines.append(f"| {row['fold']} | {row['n_high']} | {row['n_event_clusters']} |")
    lines += ['', '差值=GAN高值RMSE−对照高值RMSE，负值为GAN较低。单位μg/m³。', '',
              '| 验证期 | 对照 | GAN | 对照 | 差值 | 事件抽样95%区间 |',
              '|---|---|---:|---:|---:|---:|']
    for row in intervals:
        lines.append(f"| {row['fold']} | {row['comparator']} | {row['GAN_high_RMSE_seed_mean']:.3f} | {row['comparator_high_RMSE_seed_mean']:.3f} | {row['difference_high_RMSE_seed_mean']:+.3f} | [{row['conditional_event_bootstrap_95pct_lower']:+.3f}, {row['conditional_event_bootstrap_95pct_upper']:+.3f}] |")
    lines += ['',
        '每个验证期进行5000次事件簇配对bootstrap；每次为所有数据臂和种子使用完全相同的事件抽样，先分别计算各保存种子的高日RMSE差，再取三槽均值。原始真实臂的三个展示种子复用同一个实际seed42训练，预测已核验完全相同，未将它们当作独立训练重复。', '',
        '这些区间仅反映固定模型在已反复查看的验证期上的事件重采样不确定性，不是新测试泛化置信区间，不把三个展示种子当独立显著性证据，也不用于本轮选模。事件级峰值、峰时和偏差只是描述性补充。', '',
        '源文件SHA-256、事件逐日与逐簇ledger、逐种子指标、5000次抽样索引及全部配对差值均已保存。没有修改旧结果。', '',
    ]
    (OUT / '简短结果.md').write_text('\n'.join(lines), encoding='utf-8')
    output_hashes = {str(p.relative_to(OUT)).replace('\\', '/'): sha(p)
                     for p in OUT.rglob('*') if p.is_file()}
    audit = dict(verified=True, fixed_method=METHOD, new_fits=0,
        source_files_unchanged=True, source_file_count=len(SOURCES),
        source_predictions=27, per_seed_metrics=27, paired_contrasts=18,
        interval_rows=6, bootstrap_replicate_rows=30000,
        event_count_rows=len(ledgers), event_prediction_metric_rows=len(event_rows),
        no_model_loading=True, no_raw_numeric_loading=True, no_old_test_numeric_loading=True,
        no_sklearn_torch_joblib_imports=True, no_method_selection=True,
        uncertainty_scope=protocol['uncertainty_scope'], checks=checks,
        output_sha256_excluding_audit_itself=output_hashes)
    write_json(OUT / 'integrity_audit.json', audit)
    print(json.dumps(dict(verified=True, new_fits=0, fold_counts=summaries,
                          intervals=intervals, output=str(OUT)), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
