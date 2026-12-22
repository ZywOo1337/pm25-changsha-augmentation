"""Predeclared paired event contrasts on the same qualified seed subset."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BANK = ROOT / 'outputs/literature_method_review_20261015/gan_event_audit/bootstrap_event_index_draws.npz'
BANK_SHA = 'afe1b62791b9f8517aadec97f9880cc20eff0069b200ca46645344b0d86d3c84'
SOURCE = ROOT / 'outputs/density_rise_20261015'
SOURCES = {}
CONTRASTS = [('new_GAN_minus_matched_donor', 'context_gan', 'context_donor'),
             ('new_GAN_minus_old_GAN', 'context_gan', 'parent_epoch100'),
             ('matched_donor_minus_old_GAN', 'context_donor', 'parent_epoch100')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def read(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def main(run):
    complete = json.loads(track(run / 'prediction/experiment_complete.json').read_text(encoding='utf-8'))
    assert complete['completed']
    assert sha(BANK) == BANK_SHA
    out = run / 'prediction/event_audit'
    assert not out.exists()
    out.mkdir()
    track(__file__)
    summaries = read(run / 'generation_summary.csv')
    protocol = dict(new_fits=0, new_random_draws=0, contrasts=CONTRASTS,
        all_nine_fixed_contrast_slots_retained=True, failed_seed_pairs_never_imputed_or_silently_dropped=True,
        source_bank_sha256=BANK_SHA, seed_handling='Same qualified seed subset for all three contrasts within a fold; no seed resampling.',
        event_rule='High days observed>75; neighbouring high dates with gap<=7 days share a cluster; only sampled high days enter RMSE.',
        statistic='Mean of per-qualified-seed paired RMSE differences, not ensemble RMSE.',
        interpretation='Conditional on fixed saved models and joint generation qualification; repeated exploratory validation, not independent blind-test confirmation.')
    (out / 'protocol_before_audit.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
    rows, maximum = [], 0.0
    with np.load(track(BANK), allow_pickle=False) as bank:
        for fold in ('main', 'historical_2020', 'historical_2021'):
            all_seed_rows = summaries[summaries.fold.eq(fold)]
            assert set(all_seed_rows.seed) == {42, 2026, 3407} and len(all_seed_rows) == 3
            seeds = all_seed_rows.loc[all_seed_rows.paired_qualified.eq(True), 'seed'].astype(int).tolist()
            frame = read(SOURCE / f'fold_{fold}/seed_42/parent_epoch100/density_y_delta_q75/predictions.csv')
            y, dates = frame.observed_pm25.to_numpy(float), frame.date.to_numpy()
            indices = np.flatnonzero(y > 75)
            clusters = np.split(indices, np.flatnonzero(np.diff(indices) > 7) + 1)
            draws = bank[fold]
            assert draws.shape == (5000, len(clusters))
            counts = np.asarray([len(c) for c in clusters])
            denominator = counts[draws].sum(axis=1)
            for name, new, reference in CONTRASTS:
                result = dict(fold=fold, contrast=name, qualified_seeds=json.dumps(seeds), n_qualified_seeds=len(seeds),
                              n_high=len(indices), n_event_clusters=len(clusters))
                if not seeds:
                    rows.append(dict(**result, status='unavailable_no_qualified_seed_pairs',
                        difference_high_rmse=None, conditional_95pct_lower=None, conditional_95pct_upper=None))
                    continue
                errors = []
                for seed in seeds:
                    pair = []
                    for arm in (reference, new):
                        path = SOURCE / f'fold_{fold}/seed_{seed}/parent_epoch100/density_y_delta_q75/predictions.csv' if arm == 'parent_epoch100' else run / f'prediction/fold_{fold}/seed_{seed}/{arm}/predictor/predictions.csv'
                        f = read(path)
                        np.testing.assert_array_equal(f.date, dates)
                        np.testing.assert_array_equal(f.observed_pm25, y)
                        pair.append(f.predicted_pm25.to_numpy(float) - y)
                    errors.append(np.stack(pair))
                errors = np.stack(errors)
                sse = np.stack([np.sum(errors[:, :, c] ** 2, axis=2) for c in clusters])
                sampled = np.sqrt(sse[draws].sum(axis=1) / denominator[:, None, None])
                difference = (sampled[:, :, 1] - sampled[:, :, 0]).mean(axis=1)
                actual = np.sqrt(sse.sum(axis=0) / counts.sum())
                point = float((actual[:, 1] - actual[:, 0]).mean())
                for i in range(50):
                    selected = np.concatenate([clusters[j] for j in draws[i]])
                    direct = np.sqrt(np.mean(errors[:, :, selected] ** 2, axis=2))
                    gap = float(np.max(np.abs(direct - sampled[i])))
                    maximum = max(maximum, gap)
                    assert gap < 1e-12
                lo, hi = np.quantile(difference, [.025, .975], method='linear')
                rows.append(dict(**result, status='qualified_subset_conditional_estimate', difference_high_rmse=point,
                                 conditional_95pct_lower=float(lo), conditional_95pct_upper=float(hi)))
    table = pd.DataFrame(rows)
    assert len(table) == 9
    table.to_csv(out / 'all9_event_intervals.csv', index=False)
    assert all(sha(path) == digest for path, digest in SOURCES.items())
    (out / 'integrity_audit.json').write_text(json.dumps(dict(verified=True, rows=9, new_fits=0, new_random_draws=0,
         first50_direct_max_abs_difference=maximum, source_unchanged=True, source_sha256=SOURCES),
         ensure_ascii=False, indent=2), encoding='utf-8')
    print(table.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=ROOT / 'outputs/context_expansion_screened_20261016')
    main(parser.parse_args().run_root.resolve())
