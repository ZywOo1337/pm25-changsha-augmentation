"""Training-only fixed positive-jump diagnostic of saved q75 rise estimators."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'outputs/environment_trajectory_20261016'
OUT=ROOT/'diagnostics/environment_trajectory_result_review_20261016/training_only'
FOLDS=('main','historical_2020','historical_2021')
SEEDS=(42,2026,3407)
METHODS=('baseline','stats_rise','raw_rise')
HASHES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path=Path(path).resolve();digest=sha(path)
    assert str(path) not in HASHES or HASHES[str(path)]==digest
    HASHES[str(path)]=digest
    return path


def js(path):return json.loads(track(path).read_text(encoding='utf-8'))


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main():
    assert js(RUN/'experiment_complete.json')['completed']
    assert not OUT.exists(),'Refusing overwrite'
    OUT.mkdir()
    track(__file__)
    write(OUT/'protocol_before_training_diagnosis.json',dict(
        training_only=True,new_fits=0,new_draws=0,threadpool_limit=1,
        folds=FOLDS,seeds=SEEDS,arm='parent_epoch100',
        heads=METHODS,group_definitions=dict(extreme_delta_gt100='real delta>100',
            high_rise='real y>75 and delta>0',high_rise_delta_le100='real y>75 and 0<delta<=100'),
        target='positive daily delta; not whole concentration or mixed endpoint',
        predicted_up='max(0, saved q75 head prediction)',
        reporting='Real rows only. All 9 source bundles retained. No uncertainty or selection.',
        caveat='Training error is optimistic. q75 heads use altered tail/density sample weights; this is not ordinary mean regression. Better training fit cannot imply validation improvement.',
        no_numeric_parse_after_20230831=True))
    summaries,detail=[] ,[]
    pairings=js(RUN/'pairing_audits.json')
    for fold in FOLDS:
        for seed in SEEDS:
            folder=RUN/f'fold_{fold}/seed_{seed}/parent_epoch100/fitted_heads'
            audit=js(folder/'training_audit.json')
            assert audit['fit_seed']==seed and audit['train_end']<='2023-08-31'
            original=track(folder/'source_fit_arrays.npz')
            assert sha(original)==audit['source_npz_sha256']
            with np.load(original,allow_pickle=False) as f:
                n=int(audit['n_real'])
                y=f['full_y'][:n].copy();delta=f['full_delta'][:n].copy()
                x=f['full_x38'][:n].copy();ids=f['context_id'][:n].copy()
                weights=f['changed_full_weights'][:n].copy()
            with np.load(track(folder/'trajectory_arrays.npz'),allow_pickle=False) as f:
                stats=f['full_x_stats'][:n].copy();raw=f['full_x_raw'][:n].copy()
                np.testing.assert_array_equal(f['context_id'][:n],ids)
            np.testing.assert_array_equal(stats[:,:38],x)
            np.testing.assert_array_equal(raw[:,:38],x)
            pair=[p for p in pairings if p['fold']==fold and p['seed']==seed and p['arm']=='parent_epoch100']
            assert len(pair)==1
            paths={m:track(pair[0]['model_paths']['old_rise' if m=='baseline' else m]) for m in METHODS}
            for mode in METHODS:
                estimator=joblib.load(paths[mode])
                assert isinstance(estimator,HistGradientBoostingRegressor)
                assert estimator.loss=='quantile' and estimator.quantile==.75 and estimator.random_state==seed
                XX={'baseline':x,'stats_rise':stats,'raw_rise':raw}[mode]
                up_raw=estimator.predict(XX)
                up=np.maximum(0.,up_raw)
                masks={'extreme_delta_gt100':delta>100,
                       'high_rise':(y>75)&(delta>0),
                       'high_rise_delta_le100':(y>75)&(delta>0)&(delta<=100)}
                for group,mask in masks.items():
                    error=up[mask]-delta[mask]
                    total_weight=float(weights[mask].sum())
                    row=dict(fold=fold,seed=seed,mode=mode,group=group,n_real_group=int(mask.sum()),
                             n_real_total=n,train_end=audit['train_end'],weight_sum=total_weight)
                    if len(error):
                        row.update(observed_delta_mean=float(np.mean(delta[mask])),
                            observed_delta_min=float(np.min(delta[mask])),observed_delta_max=float(np.max(delta[mask])),
                            predicted_up_mean=float(np.mean(up[mask])),predicted_up_min=float(np.min(up[mask])),
                            predicted_up_max=float(np.max(up[mask])),bias=float(np.mean(error)),
                            rmse=float(np.sqrt(np.mean(error**2))),mae=float(np.mean(np.abs(error))),
                            below_fraction=float(np.mean(error<0)),above_fraction=float(np.mean(error>0)),
                            equal_fraction=float(np.mean(error==0)),
                            weighted_bias=float(np.average(error,weights=weights[mask])),
                            weighted_rmse=float(np.sqrt(np.average(error**2,weights=weights[mask]))))
                    summaries.append(row)
                selected=masks['high_rise']|masks['extreme_delta_gt100']
                for i in np.flatnonzero(selected):
                    detail.append(dict(fold=fold,seed=seed,mode=mode,context_id=int(ids[i]),
                        observed_pm25=float(y[i]),observed_delta=float(delta[i]),
                        predicted_up_raw=float(up_raw[i]),predicted_up=float(up[i]),
                        residual=float(up[i]-delta[i]),below=bool(up[i]<delta[i]),
                        weight=float(weights[i]),extreme_delta_gt100=bool(delta[i]>100),
                        high_rise=bool(y[i]>75 and delta[i]>0)))
    table=pd.DataFrame(summaries)
    assert len(table)==81
    table.to_csv(OUT/'all81_training_group_metrics.csv',index=False)
    detail=pd.DataFrame(detail)
    detail.to_csv(OUT/'all_selected_real_training_rows.csv',index=False)
    detail[detail.extreme_delta_gt100].to_csv(OUT/'all_real_extreme_rows.csv',index=False)
    mean=table.groupby(['fold','mode','group'],sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    mean.to_csv(OUT/'all27_training_group_seed_means.csv',index=False)
    assert all(sha(path)==digest for path,digest in HASHES.items())
    write(OUT/'integrity_audit.json',dict(verified=True,new_fits=0,new_draws=0,
        saved_rise_heads_predicted=27,source_bundles=9,summary_rows=81,
        no_validation_inputs_read=True,no_test_numeric_parse_after_20230831=True,
        source_unchanged=True,source_sha256=HASHES))
    print(mean[['fold','mode','group','n_real_group','bias','rmse','below_fraction','predicted_up_mean','observed_delta_mean']].to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
