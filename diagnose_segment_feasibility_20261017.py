"""Training-prefix descriptive feasibility checks; zero model fits or updates."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics/hybrid_segment_feasibility_20261017'
SOURCE = ROOT / 'outputs/positive_temporal_20261017'
FOLDS = ['main', 'historical_2020', 'historical_2021']
HASHES = {}


def track(path):
    HASHES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def corr(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def summarize(frame, fold, scope, scheme, group, mask):
    z = frame.loc[mask]
    high = z.y > 75
    return dict(fold=fold, scope=scope, scheme=scheme, group=group, n=len(z),
                n_high=int(high.sum()), n_gt115=int((z.y > 115).sum()),
                n_gt150=int((z.y > 150).sum()),
                n_high_rise=int(((z.y > 75) & (z.delta > 0)).sum()),
                n_high_fall=int(((z.y > 75) & (z.delta < 0)).sum()),
                n_transition_down=int(((z.lag1 > 75) & (z.y <= 75)).sum()),
                n_delta_gt100=int((z.delta > 100).sum()),
                n_high_lag_delta_gt100=int(((z.lag1 > 75) & (z.delta > 100)).sum()),
                high_day_fraction=float(high.mean()),
                high_runs_intersected=int(z.loc[high, 'run_id'].nunique()),
                PM25_mean=float(z.y.mean()),
                corr_PM25_DI=corr(z.y, z.DI), corr_PM25_RI=corr(z.y, z.RI_proxy),
                first_date=str(z.date.min().date()) if len(z) else None,
                last_date=str(z.date.max().date()) if len(z) else None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    track(Path(__file__).resolve())
    rows, metadata = [], []
    for fold in FOLDS:
        base = SOURCE / f'fold_{fold}'
        for scope in ['inner', 'outer']:
            p = base / scope
            ref = json.loads(track(p / 'training_reference.json').read_text(encoding='utf-8'))
            with np.load(track(p / 'training_arrays.npz'), allow_pickle=False) as z:
                x, y, ids = z['X_raw'].copy(), z['y_raw'].copy(), z['endpoint_ids'].copy()
            dates = pd.Timestamp('2015-03-01') + pd.to_timedelta(ids, unit='D')
            assert dates.max() <= pd.Timestamp(ref['train_end']) <= pd.Timestamp('2022-02-28')
            assert np.isfinite(x).all() and np.isfinite(y).all()
            f = pd.DataFrame(x, columns=ref['feature_names'])
            f['y'] = y
            f['date'] = dates
            f['lag1'] = f.PM25_lag1
            f['delta'] = f.y - f.lag1
            high = f.y > 75
            starts = high & (~high.shift(1, fill_value=False) | (f.date.diff().dt.days != 1))
            f['run_id'] = starts.cumsum().where(high, -1)
            # Runs are descriptive contiguous high-day sequences, not independent events.
            seasons = {12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring',
                       5: 'spring', 6: 'summer', 7: 'summer', 8: 'summer',
                       9: 'autumn', 10: 'autumn', 11: 'autumn'}
            f['season'] = f.date.dt.month.map(seasons)
            f['halfyear'] = np.where(f.date.dt.month.isin([10, 11, 12, 1, 2, 3]), 'Oct_Mar', 'Apr_Sep')
            f['previous_state'] = np.where(f.lag1 > 75, 'lag_gt75', 'lag_le75')
            median_DI = float(f.DI.median())
            f['ventilation'] = np.where(f.DI <= median_DI, 'DI_le_train_median', 'DI_gt_train_median')
            f['season_previous_state'] = f.season + '_' + f.previous_state
            f['season_ventilation'] = f.season + '_' + f.ventilation
            f['halfyear_ventilation'] = f.halfyear + '_' + f.ventilation
            rows.append(summarize(f, fold, scope, 'all', 'all', np.ones(len(f), dtype=bool)))
            for scheme in ['season', 'halfyear', 'previous_state', 'ventilation',
                           'season_previous_state', 'season_ventilation', 'halfyear_ventilation']:
                for group in sorted(f[scheme].unique()):
                    rows.append(summarize(f, fold, scope, scheme, group, f[scheme] == group))
            metadata.append(dict(fold=fold, scope=scope, n=len(f), DI_training_median=median_DI,
                                 first_date=str(f.date.min().date()), last_date=str(f.date.max().date()),
                                 n_high_runs=int(f.loc[high, 'run_id'].nunique())))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'training_segment_support.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(metadata).to_csv(OUT / 'training_scope.csv', index=False, encoding='utf-8-sig')
    check = []
    for (fold, scope, scheme), g in table.groupby(['fold', 'scope', 'scheme']):
        total = table[(table.fold == fold) & (table.scope == scope) & (table.scheme == 'all')].iloc[0]
        for col in ['n', 'n_high', 'n_gt115', 'n_gt150', 'n_high_rise', 'n_high_fall',
                    'n_transition_down', 'n_delta_gt100', 'n_high_lag_delta_gt100']:
            assert int(g[col].sum()) == int(total[col])
        check.append(dict(fold=fold, scope=scope, scheme=scheme, partition_verified=True))
    for path, digest in HASHES.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    (OUT / 'segment_input_hashes.json').write_text(json.dumps(HASHES, ensure_ascii=False, indent=2), encoding='utf-8')
    outputs = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in [OUT/'training_segment_support.csv', OUT/'training_scope.csv', OUT/'segment_input_hashes.json']}
    audit = dict(verified=True, time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                 actual_new_fits=0, GAN_fits=0, optimizer_updates=0, models_loaded=0,
                 raw_source_csv_numeric_rows_read=0, maximum_numeric_date='2022-02-28',
                 arrays_loaded=6, descriptive_rows=len(table), input_files=len(HASHES),
                 inputs_unchanged=True, partitions=check, output_sha256=outputs,
                 definitions={'high': 'true y>75 for training descriptive labels only',
                              'previous_state': 'observed lag1>75, available at inference',
                              'ventilation': 'DI compared to each fitting prefix median, operational',
                              'high_runs_intersected': 'runs of consecutive observed high days intersecting a group; not independent events; not additive across groups',
                              'conditional_correlations': 'descriptive unadjusted point correlations, not causal effects or verified sign constraints',
                              'inner_outer': 'overlapping prefixes, not independent evidence'},
                 limitations=['no predictor or regime classifier trained',
                              'no proof that conditioning improves prediction',
                              'group sizes do not certify power or extrapolation support',
                              'DI threshold and calendar schemes are descriptive candidates, not selected by outer errors'])
    (OUT / 'segment_diagnostic_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    display = table[(table.fold == 'main') & (table.scope == 'outer') &
                    table.scheme.isin(['all', 'season', 'previous_state', 'halfyear_ventilation'])]
    print(display[['scheme','group','n','n_high','n_gt150','n_high_rise','n_transition_down',
                   'n_high_lag_delta_gt100','high_runs_intersected','corr_PM25_DI','corr_PM25_RI']].to_string(index=False))
    print('verified', True, 'new_fits', 0, 'rows', len(table), 'input_files', len(HASHES))


if __name__ == '__main__':
    main()
