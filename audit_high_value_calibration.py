"""Measure the user's high-value 1:1 calibration goal on existing predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/temporal_alignment_factorial_20261014/delivery/high_day_prediction_components.csv'
OUT = ROOT / 'outputs/high_value_calibration_goal_20261014'


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(SOURCE, float_precision='round_trip')
    rows = []
    for (fold, seed, arm), part in data.groupby(['fold','seed','arm'], sort=False):
        for threshold in [75, 115, 150]:
            selected = part[part.observed > threshold]
            error = (selected.predicted - selected.observed).to_numpy(float)
            rows.append(dict(fold=fold, seed=seed, arm=arm, threshold=threshold,
                n_unique_days=selected.date.nunique(),
                below_1to1_count=int((error<0).sum()), above_1to1_count=int((error>0).sum()),
                exact_count=int((error==0).sum()),
                below_1to1_fraction=float(np.mean(error<0)),
                mean_error=float(np.mean(error)), median_error=float(np.median(error)),
                rmse=float(np.sqrt(np.mean(error**2)))))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'high_value_calibration_per_seed.csv', index=False)
    summary = table.groupby(['fold','arm','threshold'],sort=False).agg(
        available_seed_count=('seed','nunique'), n_unique_days=('n_unique_days','first'),
        below_fraction_mean=('below_1to1_fraction','mean'),
        mean_error_mean=('mean_error','mean'), median_error_mean=('median_error','mean'),
        rmse_mean=('rmse','mean')).reset_index()
    # Match already verified metrics, rather than treating seeds as new dates.
    original = pd.read_csv(ROOT / 'outputs/temporal_alignment_factorial_20261014/report/primary_history26_weight0p25.csv')
    for row in summary[summary.threshold.eq(75)].to_dict('records'):
        match = original[original.fold.eq(row['fold']) & original.arm.eq(row['arm'])].iloc[0]
        np.testing.assert_allclose(row['rmse_mean'],match.rmse_pollution_mean,rtol=0,atol=1e-12)
        np.testing.assert_allclose(row['mean_error_mean'],match.bias_pollution_mean,rtol=0,atol=1e-12)
    summary.to_csv(OUT / 'high_value_calibration_seed_mean.csv', index=False)
    spec = dict(status='diagnostic_and_future_design_goal_only', user_goal='high-value points cluster near both sides of y=x',
        primary_scope='observed PM25 >75; >115 and >150 separately reported',
        criteria=['reduce the current excess of negative residuals toward approximate sign balance',
                  'mean and median high-value residuals approach zero',
                  'high-value RMSE decreases; balance alone does not prove accuracy',
                  'retain overall and <=75 day performance guards',
                  'extreme-value sample counts reported; no forced exact half split'],
        parameter_selection='training-only chronological inner windows; never observed validation targets at prediction time',
        no_per_point_adjustment=True, no_manual_scatter_changes=True,
        no_new_fits=True, existing_validation_is_exploratory=True,
        repeated_seeds_are_not_new_independent_dates=True,
        verified_against_previous_RMSE_and_bias=True)
    (OUT / 'calibration_goal.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
    main_summary = summary[summary.fold.eq('main') & summary.threshold.eq(75) &
        summary.arm.isin(['parent_epoch100','continuation_control','raw_transition','training_selected'])]
    print(main_summary.to_string(index=False))


if __name__ == '__main__':
    main()
