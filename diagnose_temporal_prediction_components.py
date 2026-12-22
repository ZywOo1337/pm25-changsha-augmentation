"""Descriptive decomposition of saved predictions; no fits or method selection."""
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import run_temporal_alignment_factorial as run


def main():
    first = run.first
    data = first.prev.load_data()  # canonical rolling features; excludes old test.
    folder = run.OUT / 'delivery'
    folder.mkdir(exist_ok=True)
    rows = []
    max_difference = 0.
    with threadpool_limits(4):
        for fold, (end, val_end, _) in first.prev.FOLDS.items():
            val = data[data.date.gt(end) & data.date.le(val_end)]
            for seed in first.prev.SEEDS:
                for arm in ['parent_epoch100', 'continuation_control'] + run.VARIANTS + ['training_selected', 'bootstrap']:
                    base = run.OUT / f'fold_{fold}' / f'seed_{seed}' / 'predictors' / arm / 'weight_0.25' / 'history26_guarded'
                    if not (base / 'predictor.joblib').exists():
                        assert (fold, seed, arm) == ('historical_2020', 3407, 'raw_prev')
                        continue
                    blob = joblib.load(base / 'predictor.joblib')
                    saved = pd.read_csv(base / 'predictions.csv', float_precision='round_trip')
                    x = val[blob['feature_names']].to_numpy(float)
                    predicted, ordinary, tail, probability, fraction = blob['model'].predict_components(x)
                    diff = float(np.max(np.abs(predicted - saved.predicted_pm25.to_numpy())))
                    max_difference = max(max_difference, diff)
                    np.testing.assert_array_equal(predicted, saved.predicted_pm25.to_numpy())
                    np.testing.assert_allclose(predicted, ordinary + fraction * (tail - ordinary), rtol=0, atol=0)
                    for i in np.flatnonzero(val.PM25.to_numpy() > 75):
                        rows.append(dict(fold=fold, seed=seed, arm=arm,
                            date=val.date.iloc[i].strftime('%Y-%m-%d'), observed=val.PM25.iloc[i],
                            predicted=predicted[i], ordinary_regressor=ordinary[i],
                            high_weight_regressor=tail[i], gate_probability=probability[i],
                            tail_fraction=fraction[i], mode=blob['model'].spec['mode']))
    table = pd.DataFrame(rows)
    table.to_csv(folder / 'high_day_prediction_components.csv', index=False)
    peak = table[table.date.eq('2023-01-10') & table.fold.eq('main') & table.seed.eq(42)]
    peak.to_csv(folder / 'peak_seed42_prediction_components.csv', index=False)
    summary = table.assign(ordinary_error=table.ordinary_regressor-table.observed,
        tail_error=table.high_weight_regressor-table.observed,
        predicted_error=table.predicted-table.observed,
        mixture_change=table.predicted-table.high_weight_regressor).groupby(['fold','arm','seed']).agg(
        n=('observed','size'), ordinary_bias=('ordinary_error','mean'),
        tail_bias=('tail_error','mean'), prediction_bias=('predicted_error','mean'),
        mean_mixture_change_from_tail=('mixture_change','mean')).reset_index()
    summary.to_csv(folder / 'high_day_prediction_components_summary.csv', index=False)
    first.prev.dump(folder / 'prediction_components_integrity.json', dict(
        verified=True, reloaded_saved_models=71, component_rows=len(table),
        saved_prediction_max_abs_difference=max_difference,
        same_frozen_model_predictions=True, no_new_fits=True, no_reselection=True,
        descriptive_validation_diagnostic=True, not_a_counterfactual_model_evaluation=True,
        old_test_targets_excluded_at_read=True))
    print(peak[['arm','observed','predicted','ordinary_regressor','high_weight_regressor','gate_probability']].to_string(index=False))


if __name__ == '__main__':
    main()
