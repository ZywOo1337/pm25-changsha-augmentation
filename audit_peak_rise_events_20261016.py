"""All fixed rising-expert contrasts using pre-existing event draws; zero fits."""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'outputs/peak_rise_process_20261016'
OUT = RUN / 'event_audit'
BANK = ROOT / 'outputs/literature_method_review_20261015/gan_event_audit/bootstrap_event_index_draws.npz'
EXPECTED_BANK = 'afe1b62791b9f8517aadec97f9880cc20eff0069b200ca46645344b0d86d3c84'
REFERENCE = 'rise_q75_26_soft'
METHODS = [f'rise_q{q}_{d}_{r}' for q, d, r in itertools.product((75, 90), (26, 38), ('soft', 'hard'))]
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest
    HASHES[str(path)] = digest
    return path


def read(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def audit(run_dir=RUN, expected_fits=75, reference=REFERENCE, methods=METHODS):
    out = run_dir / 'event_audit'
    completion = json.loads(track(run_dir / 'experiment_complete.json').read_text(encoding='utf-8'))
    assert completion['completed'] and completion['actual_new_rise_regressor_fits'] == expected_fits
    assert not out.exists()
    assert sha(BANK) == EXPECTED_BANK
    assert reference in methods and len(set(methods)) == len(methods)
    expected_rows = 9 * (len(methods) - 1)
    out.mkdir()
    track(__file__)
    protocol = dict(new_fits=0, new_random_draws=0, reference=reference,
                    comparisons=[m for m in methods if m != reference], expected_rows=expected_rows,
                    sampling='Whole high-day event clusters; adjacent high dates with gap <=7 days share a cluster; only high days enter RMSE.',
                    statistic='Mean of three paired seed-slot RMSE differences, not ensemble RMSE.',
                    uncertainty='Fixed-model conditional event resampling on repeatedly viewed exploratory validation, not independent blind-test confidence; no p-values.',
                    repeated_real_only_seed_slots='Three display slots refer to the same actual seed-42 fitted model; no seed resampling.',
                    all_predeclared_contrasts_retained=True, source_draw_bank_sha256=EXPECTED_BANK)
    (out / 'protocol_before_audit.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = []
    cluster_rows = []
    max_difference = 0.0
    with np.load(track(BANK), allow_pickle=False) as bank:
        for fold in ('main', 'historical_2020', 'historical_2021'):
            base = read(run_dir / f'fold_{fold}/seed_42/real_only/{reference}/predictions.csv')
            y = base.observed_pm25.to_numpy(float)
            dates = base.date.to_numpy()
            assert base.date.is_unique
            assert np.all(np.diff(pd.to_datetime(base.date).to_numpy()) == np.timedelta64(1, 'D'))
            high = np.flatnonzero(y > 75)
            clusters = np.split(high, np.flatnonzero(np.diff(high) > 7) + 1)
            draws = bank[fold]
            assert draws.shape == (5000, len(clusters))
            assert np.issubdtype(draws.dtype, np.integer) and draws.min() >= 0 and draws.max() < len(clusters)
            counts = np.asarray([len(c) for c in clusters])
            denominator = counts[draws].sum(axis=1)
            for index, c in enumerate(clusters):
                cluster_rows.append(dict(fold=fold, cluster_index=index, first_high_day=dates[c[0]],
                                         last_high_day=dates[c[-1]], n_high=len(c)))
            for arm in ('real_only', 'bootstrap', 'parent_epoch100'):
                for method in methods:
                    if method == reference:
                        continue
                    errors = []
                    for seed in (42, 2026, 3407):
                        pair = []
                        for mode in (reference, method):
                            frame = read(run_dir / f'fold_{fold}/seed_{seed}/{arm}/{mode}/predictions.csv')
                            np.testing.assert_array_equal(frame.date, dates)
                            np.testing.assert_array_equal(frame.observed_pm25, y)
                            pair.append(frame.predicted_pm25.to_numpy(float) - y)
                        errors.append(np.stack(pair))
                    errors = np.stack(errors)
                    sse = np.stack([np.sum(errors[:, :, c] ** 2, axis=2) for c in clusters])
                    sampled = np.sqrt(sse[draws].sum(axis=1) / denominator[:, None, None])
                    differences = (sampled[:, :, 1] - sampled[:, :, 0]).mean(axis=1)
                    point_rmse = np.sqrt(sse.sum(axis=0) / counts.sum())
                    point = float((point_rmse[:, 1] - point_rmse[:, 0]).mean())
                    for i in range(50):
                        indices = np.concatenate([clusters[j] for j in draws[i]])
                        direct = np.sqrt(np.mean(errors[:, :, indices] ** 2, axis=2))
                        difference = float(np.max(np.abs(direct - sampled[i])))
                        max_difference = max(max_difference, difference)
                        assert difference < 1e-12
                    lower, upper = np.quantile(differences, [.025, .975], method='linear')
                    rows.append(dict(fold=fold, arm=arm, method=method, reference=reference,
                                     n_high=len(high), n_event_clusters=len(clusters),
                                     difference_high_rmse=point,
                                     conditional_95pct_lower=float(lower), conditional_95pct_upper=float(upper)))
    table = pd.DataFrame(rows)
    assert len(table) == expected_rows
    table.to_csv(out / f'all{expected_rows}_event_intervals.csv', index=False)
    pd.DataFrame(cluster_rows).to_csv(out / 'event_clusters.csv', index=False)
    assert all(sha(path) == digest for path, digest in HASHES.items())
    (out / 'integrity_audit.json').write_text(json.dumps(dict(
        verified=True, new_fits=0, new_random_draws=0, rows=len(table),
        first50_direct_check_max_difference=max_difference, source_unchanged=True, source_sha256=HASHES),
        ensure_ascii=False, indent=2), encoding='utf-8')
    print(table[table.fold.eq('main') & table.arm.eq('parent_epoch100')].to_string(index=False))


if __name__ == '__main__':
    audit()
