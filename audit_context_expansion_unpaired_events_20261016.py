"""Conditional event uncertainty for the separately eligible GAN-only stage."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from audit_context_expansion_events_20261016 import ROOT, BANK, BANK_SHA, SOURCES, sha, track, read

OUT = ROOT / 'outputs/context_expansion_screened_20261016/unpaired_GAN_exploration'


def main():
    completion = json.loads(track(OUT / 'experiment_complete.json').read_text(encoding='utf-8'))
    assert completion['completed'] and not completion['paired_experiment_success']
    eligibility = json.loads(track(OUT / 'eligibility_frozen_before_fitting.json').read_text(encoding='utf-8'))
    metrics = read(OUT / 'validation_metrics.csv')
    assert sha(BANK) == BANK_SHA
    folder = OUT / 'event_audit'; assert not folder.exists(); folder.mkdir()
    track(__file__)
    (folder / 'protocol_before_audit.json').write_text(json.dumps(dict(new_fits=0, new_random_draws=0,
        contrast='Qualified new GAN minus same-seed old GAN', eligible=eligibility['eligible'],
        no_rejected_donor_model=True, paired_generator_contribution_not_identified=True,
        qualification_conditioned_subset_not_all_nine_average=True,
        statistic='Mean of per-eligible-seed high-day RMSE differences on fixed event draws.',
        interpretation='Fixed models, generation-qualified subset, repeated exploratory validation; conditional event intervals, not blind-test confirmation or seed uncertainty.'),
        ensure_ascii=False, indent=2), encoding='utf-8')
    rows, max_error = [], 0.
    with np.load(track(BANK), allow_pickle=False) as bank:
        for fold in ('main', 'historical_2020', 'historical_2021'):
            seeds = [int(s) for f, s in eligibility['eligible'] if f == fold]
            assert seeds
            pairs = []
            for seed in seeds:
                q = metrics[metrics.fold.eq(fold) & metrics.seed.eq(seed)].set_index('arm')
                assert len(q) == 2 and set(q.index) == {'old_GAN_matched', 'qualified_context_gan'}
                old, new = [read(q.loc[a, 'predictions_path']) for a in ('old_GAN_matched', 'qualified_context_gan')]
                np.testing.assert_array_equal(old.date, new.date)
                np.testing.assert_array_equal(old.observed_pm25, new.observed_pm25)
                observed = old.observed_pm25.to_numpy(float)
                pairs.append(np.stack([old.predicted_pm25.to_numpy(float)-observed, new.predicted_pm25.to_numpy(float)-observed]))
            errors = np.stack(pairs)
            high = np.flatnonzero(observed > 75)
            clusters = np.split(high, np.flatnonzero(np.diff(high) > 7)+1)
            draws = bank[fold]; assert draws.shape == (5000, len(clusters))
            counts = np.asarray([len(c) for c in clusters])
            sse = np.stack([np.sum(errors[:, :, c]**2, axis=2) for c in clusters])
            boot = np.sqrt(sse[draws].sum(axis=1)/counts[draws].sum(axis=1)[:, None, None])
            difference = (boot[:, :, 1]-boot[:, :, 0]).mean(axis=1)
            point = np.sqrt(sse.sum(axis=0)/counts.sum())
            lo, hi = np.quantile(difference, [.025, .975], method='linear')
            for i in range(50):
                selected = np.concatenate([clusters[j] for j in draws[i]])
                direct = np.sqrt(np.mean(errors[:, :, selected]**2, axis=2))
                error = float(np.max(np.abs(direct-boot[i]))); max_error = max(max_error, error); assert error < 1e-12
            rows.append(dict(fold=fold, qualified_seeds=json.dumps(seeds), n_qualified_seeds=len(seeds),
                n_high=len(high), n_event_clusters=len(clusters), difference_high_rmse=float((point[:, 1]-point[:, 0]).mean()),
                conditional_95pct_lower=float(lo), conditional_95pct_upper=float(hi)))
    table = pd.DataFrame(rows); assert len(table) == 3
    table.to_csv(folder / 'all3_event_intervals.csv', index=False)
    assert all(sha(p) == h for p, h in SOURCES.items())
    (folder / 'integrity_audit.json').write_text(json.dumps(dict(verified=True, rows=3, new_fits=0,
         new_random_draws=0, first50_direct_max_abs_difference=max_error, source_unchanged=True,
         source_sha256=SOURCES), ensure_ascii=False, indent=2), encoding='utf-8')
    print(table.to_string(index=False))


if __name__ == '__main__': main()
