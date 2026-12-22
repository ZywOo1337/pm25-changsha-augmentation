"""Independent zero-fit recomputation of the post-hoc real analogue tables.

The diagnostic implementation is never imported. Reference nearest distances
are evaluated with a blocked coordinate accumulator rather than scipy cdist.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'diagnostics/peak_analogue_support_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
ENV=['MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100',
     'U500','V500','U850','V850','TP','WS','DI','RI_proxy']
HISTORY=['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
PROCESS=['PM25_change1','PM25_change_mean3','DI_lag1','log_DI_ratio1','NO2_lag1',
         'NO2_change1','RI_change1','BLH_change1','RH_change1','TP_past_sum3','doy_sin','doy_cos']
NAMES=ENV+HISTORY+PROCESS
REMOVED=HISTORY+PROCESS[:2]
PROFILES={'current_environment20':list(range(20)),
          'environment_process30':[i for i,n in enumerate(NAMES) if n not in REMOVED],
          'full_process38':list(range(38))}
FOLDS={'main':('2022-02-28','2023-08-31','2023-01-10'),
       'historical_2020':('2020-02-29','2021-02-28','2021-01-05'),
       'historical_2021':('2021-02-28','2022-02-28','2021-12-08')}
SOURCES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path=Path(path).resolve();digest=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==digest
    SOURCES[str(path)]=digest;return path


def csv(path):return pd.read_csv(track(path),float_precision='round_trip')


def same(a,b,tolerance=0.):
    a,b=np.asarray(a),np.asarray(b);assert a.shape==b.shape,(a.shape,b.shape)
    if a.dtype.kind in 'OUS' or b.dtype.kind in 'OUS':
        np.testing.assert_array_equal(a,b);return 0.
    error=float(np.max(abs(a.astype(float)-b.astype(float)))) if a.size else 0.
    assert error<=tolerance,(error,tolerance);return error


def train_reference(z,ids):
    result=np.empty(len(z))
    # At most128*n distances in memory; each coordinate is accumulated
    # independently, with the same temporal exclusion applied afterwards.
    for start in range(0,len(z),128):
        stop=min(start+128,len(z));distance=np.zeros((stop-start,len(z)))
        for j in range(z.shape[1]):
            difference=z[start:stop,j,None]-z[None,:,j]
            distance+=difference*difference
        distance[abs(ids[start:stop,None]-ids[None,:])<8]=np.inf
        result[start:stop]=np.sqrt(np.min(distance,axis=1)/z.shape[1])
    assert np.isfinite(result).all();return result


def main():
    assert OUT.is_dir() and not (OUT/'independent_integrity_audit.json').exists(),'Refusing overwrite'
    track(__file__);track(ROOT/'diagnose_peak_analogue_support_20261016.py')
    original=json.loads(track(OUT/'integrity_audit.json').read_text(encoding='utf-8'))
    assert original['verified'] and original['new_fits']==original['new_GAN_forward']==0
    for path,digest in original['source_sha256'].items():assert sha(track(path))==digest
    protocol=json.loads(track(OUT/'protocol.json').read_text(encoding='utf-8'))
    assert protocol['new_fits']==protocol['new_GAN_forward']==0 and protocol['k']==20
    assert protocol['posthoc_diagnostic'] and protocol['no_method_or_hyperparameter_selection']
    stored=csv(OUT/'peak_analogue_summary.csv');neighbors=csv(OUT/'all180_training_analogues.csv')
    assert len(stored)==9 and len(neighbors)==180
    assert not stored[['fold','profile']].duplicated().any()
    verified=[];max_error=0.
    for fold,(cutoff,end,peak) in FOLDS.items():
        folder=SOURCE/f'fold_{fold}';train=csv(folder/'real_training_inputs.csv');val=csv(folder/'validation_inputs.csv')
        assert train.context_date.max()==cutoff and val.context_date.min()>cutoff and val.context_date.max()==end
        assert val.context_date.max()<='2023-08-31'
        metadata=json.loads(track(folder/'seed_42/real_only/fitted_rises/training_audit.json').read_text(encoding='utf-8'))
        assert metadata['feature_names']==ENV+HISTORY and metadata['train_end']==cutoff and metadata['n_generated']==0
        with np.load(track(folder/'seed_42/real_only/fitted_rises/density_y_delta_q75_fit_arrays.npz'),allow_pickle=False) as z:
            x=z['full_x38'].copy();y=z['full_y'].copy();delta=z['full_delta'].copy()
        same(x,train[NAMES].to_numpy(float));same(y,train.PM25.to_numpy(float));same(delta,y-x[:,20])
        ids=train.context_id.to_numpy(int);dates=pd.to_datetime(train.context_date)
        same(np.diff(ids),np.diff(dates.to_numpy())/np.timedelta64(1,'D'))
        peakrow=val.loc[val.context_date.eq(peak)];assert len(peakrow)==1 and peakrow.PM25.iloc[0]==val.PM25.max()
        xp=peakrow[NAMES].to_numpy(float)[0];yp=float(peakrow.PM25.iloc[0])
        mean=np.mean(x,axis=0);std=np.sqrt(np.mean((x-mean)**2,axis=0));std[std<1e-8]=1.
        for profile,cols in PROFILES.items():
            z=(x[:,cols]-mean[cols])/std[cols];q=(xp[cols]-mean[cols])/std[cols]
            # np.linalg.norm is independent of the original mean-square call.
            distances=np.linalg.norm(z-q,axis=1)/np.sqrt(len(cols))
            ranked=np.lexsort((np.arange(len(x)),distances))[:20]
            reference=train_reference(z,ids)
            stats=dict(dimension=len(cols),observed_peak=yp,observed_lag1=xp[20],observed_delta=yp-xp[20],k=20,
                nearest_standardized_RMS=distances[ranked[0]],
                training_nearest_reference_median=np.quantile(reference,.5),
                training_nearest_reference_q95=np.quantile(reference,.95),
                reference_percentile=np.count_nonzero(reference<=distances[ranked[0]])/len(reference),
                neighbor_y_mean=np.average(y[ranked]),neighbor_y_q75=np.quantile(y[ranked],.75),
                neighbor_y_max=np.max(y[ranked]),neighbor_delta_max=np.max(delta[ranked]),
                n_neighbor_high=np.count_nonzero(y[ranked]>75),n_neighbor_delta_gt100=np.count_nonzero(delta[ranked]>100),
                n_neighbor_lag_gt75_delta_gt100=np.count_nonzero((x[ranked,20]>75)&(delta[ranked]>100)),
                n_input_columns_outside_training_minmax=np.count_nonzero((xp[cols]<x[:,cols].min(axis=0))|(xp[cols]>x[:,cols].max(axis=0))))
            row=stored.loc[stored.fold.eq(fold)&stored.profile.eq(profile)];assert len(row)==1;row=row.iloc[0]
            assert row.peak_date==peak
            for key,value in stats.items():max_error=max(max_error,same(row[key],value,1e-11))
            nn=neighbors.loc[neighbors.fold.eq(fold)&neighbors.profile.eq(profile)].sort_values('rank')
            assert len(nn)==20 and nn.peak_date.eq(peak).all();same(nn['rank'],np.arange(1,21))
            same(nn.context_id,ids[ranked]);same(nn.training_date,train.context_date.iloc[ranked])
            max_error=max(max_error,same(nn.standardized_RMS,distances[ranked],1e-11))
            same(nn.training_PM25,y[ranked]);same(nn.training_lag1,x[ranked,20]);same(nn.training_delta,delta[ranked])
            verified.append(dict(fold=fold,profile=profile,peak_date=peak,**stats,
                exact_same20_training_neighbor_ids=True,independent_temporal_reference_recomputed=True))
    assert len(verified)==9 and all(sha(p)==h for p,h in SOURCES.items())
    pd.DataFrame(verified).to_csv(OUT/'independently_recomputed_summary.csv',index=False,encoding='utf-8-sig')
    result=dict(verified=True,status='passed',new_fits=0,GAN_forward_calls=0,summary_rows=9,neighbor_rows=180,
        all180_neighbor_ids_dates_and_labels_exact=True,mean_std_ddof0_and_20_30_38_feature_profiles_verified=True,
        all_training_references_excluding_7day_neighborhood_independently_recomputed=True,
        maximum_numeric_difference=max_error,no_numeric_parse_after_20230831=True,source_unchanged=True,
        interpretation='Descriptive support in fixed standardized distance only; not Bayes error, data validity or physical impossibility.',
        source_sha256=SOURCES,auditor_sha256=sha(__file__))
    (OUT/'independent_integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
