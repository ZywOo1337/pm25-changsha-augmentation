"""Outcome-aware convex-bound diagnostic; never a deployable prediction score."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/risk_shrink_quantile_20261015'
DEST = OUT / 'diagnostics'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert json.loads((OUT / 'experiment_complete.json').read_text(encoding='utf-8'))['completed']
    DEST.mkdir(exist_ok=True)
    rows, extremes, sources = [], [], {}
    for fold in ('main', 'historical_2020', 'historical_2021'):
        for seed in (42, 2026, 3407):
            for arm in ('real_only', 'bootstrap', 'parent_epoch100'):
                path = OUT / f'fold_{fold}' / f'seed_{seed}' / arm / 'squared_error/predictions.csv'
                sources[str(path)] = sha(path)
                table = pd.read_csv(path, float_precision='round_trip')
                y = table.observed_pm25.to_numpy()
                a, b = table.original_prediction.to_numpy(), table.quantile_prediction.to_numpy()
                low, high = np.minimum(a, b), np.maximum(a, b)
                # These coefficients use observed y. This is a diagnostic bound,
                # explicitly excluded from experiment model selection and metrics.
                nearest = np.minimum(np.maximum(y, low), high)
                r = table.risk_score.to_numpy()
                for threshold in (75, 115, 150):
                    mask = y > threshold
                    rows.append(dict(fold=fold, seed=seed, arm=arm, threshold=threshold,
                        n=int(mask.sum()), mse_rmse=float(np.sqrt(np.mean((a[mask]-y[mask])**2))),
                        q75_rmse=float(np.sqrt(np.mean((b[mask]-y[mask])**2))),
                        outcome_aware_convex_RMSE_lower_bound=float(np.sqrt(np.mean((nearest[mask]-y[mask])**2))),
                        observed_above_both_count=int((y[mask] > high[mask]).sum()),
                        observed_above_both_fraction=float((y[mask] > high[mask]).mean()),
                        mean_risk_score=float(r[mask].mean()),
                        bound_is_outcome_aware_not_model_result=True))
                for index in np.flatnonzero(y > 150):
                    extremes.append(dict(fold=fold, seed=seed, arm=arm, date=table.iloc[index].date,
                        observed=y[index], mse=a[index], q75=b[index], risk_score=r[index],
                        risk_power1=a[index]+r[index]*(b[index]-a[index]),
                        risk_power2=a[index]+r[index]**2*(b[index]-a[index]),
                        convex_upper=high[index], irreducible_under_this_convex_family=max(0., y[index]-high[index]),
                        bound_is_not_predictive_performance=True))
    pd.DataFrame(rows).to_csv(DEST / 'convex_family_lower_bound_diagnostic.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(extremes).to_csv(DEST / 'extreme_day_interval_bounds.csv', index=False, encoding='utf-8-sig')
    assert all(sha(path) == digest for path, digest in sources.items())
    metadata = dict(new_fits=0, outcome_aware_diagnostic_only=True, not_used_for_selection=True,
                    not_a_model_result=True, source_sha256=sources, sources_unchanged=True,
                    no_additional_test_reads=True, diagnostic_rows=len(rows), extreme_rows=len(extremes))
    (DEST / 'convex_bound_audit.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    mean = pd.DataFrame(rows).query("fold=='main' and arm=='parent_epoch100'").groupby('threshold').mean(numeric_only=True)
    print(mean[['n','mse_rmse','q75_rmse','outcome_aware_convex_RMSE_lower_bound','observed_above_both_fraction']].round(4).to_string())


if __name__ == '__main__':
    main()
