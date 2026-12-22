"""Post-hoc peak-input analogue diagnostic; no fitting or model selection."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'outputs/density_rise_20261015'
OUT = ROOT / 'diagnostics/peak_analogue_support_20261016'
PROCESS = ['PM25_change1','PM25_change_mean3','DI_lag1','log_DI_ratio1','NO2_lag1',
           'NO2_change1','RI_change1','BLH_change1','RH_change1','TP_past_sum3','doy_sin','doy_cos']
PEAKS = {'main':'2023-01-10','historical_2020':'2021-01-05','historical_2021':'2021-12-08'}
HASHES = {}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in HASHES or HASHES[str(path)] == digest
    HASHES[str(path)] = digest
    return path


def csv(path): return pd.read_csv(track(path),float_precision='round_trip')


def main():
    assert not OUT.exists(), 'Refusing overwrite'
    track(__file__)
    rows, neighbors = [], []
    for fold,peak_date in PEAKS.items():
        parent = SOURCE / f'fold_{fold}'
        audit = json.loads(track(parent / 'seed_42/real_only/fitted_rises/training_audit.json').read_text(encoding='utf-8'))
        names = audit['feature_names'] + PROCESS
        assert len(names) == 38 and len(set(names)) == 38
        train = csv(parent / 'real_training_inputs.csv')
        validation = csv(parent / 'validation_inputs.csv')
        with np.load(track(parent / 'seed_42/real_only/fitted_rises/density_y_delta_q75_fit_arrays.npz'),allow_pickle=False) as z:
            x, y = z['full_x38'].copy(),z['full_y'].copy()
            np.testing.assert_array_equal(x,train[names].to_numpy(float))
            np.testing.assert_array_equal(y,train.PM25.to_numpy(float))
        assert train.context_date.max() == audit['train_end'] and train.context_date.max() < validation.context_date.min()
        assert validation.context_date.max() <= '2023-08-31'
        selected = validation[validation.context_date.eq(peak_date)]
        assert len(selected) == 1 and selected.PM25.iloc[0] == validation.PM25.max()
        xp = selected[names].to_numpy(float)[0]
        peak_y = float(selected.PM25.iloc[0])
        lag_index = names.index('PM25_lag1')
        delta = y-x[:,lag_index]
        std = x.std(axis=0,ddof=0); std[std<1e-8] = 1.
        mean = x.mean(axis=0)
        standardized = (x-mean)/std
        ids = train.context_id.to_numpy(int)
        for profile,columns in [('current_environment20',list(range(20))),
                                ('environment_process30',[i for i,n in enumerate(names) if not n.startswith('PM25_')]),
                                ('full_process38',list(range(38)))]:
            current = (xp[columns]-mean[columns])/std[columns]
            distance = np.sqrt(np.mean((standardized[:,columns]-current)**2,axis=1))
            order = np.argsort(distance,kind='stable')[:20]
            # Training-only reference: nearest other training day at least 8 days away.
            pair_distance = cdist(standardized[:,columns],standardized[:,columns],metric='sqeuclidean')/len(columns)
            pair_distance[np.abs(ids[:,None]-ids[None,:])<=7] = np.inf
            nearest_reference = np.sqrt(pair_distance.min(axis=1))
            quantile = float(np.mean(nearest_reference <= distance[order[0]]))
            rows.append(dict(fold=fold,peak_date=peak_date,profile=profile,dimension=len(columns),
                observed_peak=peak_y,observed_lag1=float(xp[lag_index]),observed_delta=float(peak_y-xp[lag_index]),
                k=20,nearest_standardized_RMS=float(distance[order[0]]),
                training_nearest_reference_median=float(np.median(nearest_reference)),
                training_nearest_reference_q95=float(np.quantile(nearest_reference,.95)),
                reference_percentile=quantile,
                neighbor_y_mean=float(y[order].mean()),neighbor_y_q75=float(np.quantile(y[order],.75)),
                neighbor_y_max=float(y[order].max()),neighbor_delta_max=float(delta[order].max()),
                n_neighbor_high=int((y[order]>75).sum()),n_neighbor_delta_gt100=int((delta[order]>100).sum()),
                n_neighbor_lag_gt75_delta_gt100=int(((x[order,lag_index]>75)&(delta[order]>100)).sum()),
                n_input_columns_outside_training_minmax=int(((xp[columns]<x[:,columns].min(axis=0))|(xp[columns]>x[:,columns].max(axis=0))).sum())))
            for rank,index in enumerate(order,1):
                neighbors.append(dict(fold=fold,peak_date=peak_date,profile=profile,rank=rank,
                    context_id=int(ids[index]),training_date=train.context_date.iloc[index],
                    standardized_RMS=float(distance[index]),training_PM25=float(y[index]),
                    training_lag1=float(x[index,lag_index]),training_delta=float(delta[index])))
    assert len(rows)==9 and len(neighbors)==180
    assert all(sha(path)==digest for path,digest in HASHES.items())
    OUT.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(OUT / 'peak_analogue_summary.csv',index=False)
    pd.DataFrame(neighbors).to_csv(OUT / 'all180_training_analogues.csv',index=False)
    protocol = dict(posthoc_diagnostic=True,new_fits=0,new_GAN_forward=0,no_method_or_hyperparameter_selection=True,
        peak_dates=PEAKS,profiles='fixed current20/environment-process30/full38',k=20,
        scaling='real training eligible-day mean/std ddof0; near-zero std replaced by 1',
        distance='unweighted standardized RMS on the named fixed profile; correlated proxies are not independent evidence',
        reference='train-to-train nearest distance after excluding pairs <=7 days apart; target labels do not select neighbours',
        interpretation='Descriptive training analogue support only. No estimate of Bayes error, physical impossibility, measurement validity or irreducible information limit.',
        repeated_validation_maxima_are_posthoc=True,no_test_numeric_parse_after_20230831=True)
    (OUT / 'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (OUT / 'integrity_audit.json').write_text(json.dumps(dict(verified=True,new_fits=0,new_GAN_forward=0,
        rows=9,neighbor_rows=180,source_unchanged=True,source_sha256=HASHES),ensure_ascii=False,indent=2),encoding='utf-8')
    print(pd.DataFrame(rows)[['fold','profile','observed_peak','reference_percentile','neighbor_y_max','neighbor_delta_max','n_neighbor_high']].to_string(index=False))


if __name__ == '__main__':main()
