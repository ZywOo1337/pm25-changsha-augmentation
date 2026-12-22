"""Independent, no-fit addendum for outcome-aware convex-family diagnostics."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/risk_shrink_quantile_20261015'
DEST=OUT/'diagnostics'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(values,row):
    maximum=0.
    for key,value in values.items():
        assert key in row,key
        difference=abs(float(value)-float(row[key]))
        assert difference<=1e-10,(key,value,row[key])
        maximum=max(maximum,difference)
    return maximum


def main():
    metadata=json.loads((DEST/'convex_bound_audit.json').read_text(encoding='utf-8'))
    main_audit=json.loads((OUT/'integrity_audit.json').read_text(encoding='utf-8'))
    assert main_audit['verified']
    assert metadata['new_fits']==0 and metadata['outcome_aware_diagnostic_only']
    assert metadata['not_used_for_selection'] and metadata['not_a_model_result']
    assert metadata['no_additional_test_reads'] and metadata['sources_unchanged']
    rows=pd.read_csv(DEST/'convex_family_lower_bound_diagnostic.csv',float_precision='round_trip')
    days=pd.read_csv(DEST/'extreme_day_interval_bounds.csv',float_precision='round_trip')
    assert len(rows)==metadata['diagnostic_rows']==81
    assert len(days)==metadata['extreme_rows']==108
    assert rows.bound_is_outcome_aware_not_model_result.all()
    assert days.bound_is_not_predictive_performance.all()
    maximum=0.; recomputed=[];sources={}
    for fold in ['main','historical_2020','historical_2021']:
        for seed in [42,2026,3407]:
            for arm in ['real_only','bootstrap','parent_epoch100']:
                path=OUT/f'fold_{fold}'/f'seed_{seed}'/arm/'squared_error'/'predictions.csv'
                digest=sha(path);sources[str(path)]=digest
                assert metadata['source_sha256'][str(path)]==digest
                assert main_audit['source_sha256'][str(path.resolve())]==digest
                frame=pd.read_csv(path,float_precision='round_trip')
                assert pd.to_datetime(frame.date).max()<=pd.Timestamp('2023-08-31')
                y=frame.observed_pm25.to_numpy()
                a=frame.original_prediction.to_numpy();b=frame.quantile_prediction.to_numpy()
                risk=frame.risk_score.to_numpy()
                # Independent interval-distance calculation rather than clipping
                # outcomes to a fitted prediction. This uses y only to diagnose
                # what no convex mixture of these two estimates can improve.
                endpoints=np.vstack([a,b])
                low=endpoints.min(axis=0);high=endpoints.max(axis=0)
                distances=np.where(y<low,low-y,np.where(y>high,y-high,0.))
                assert np.all(distances>=0)
                for threshold in [75,115,150]:
                    mask=y>threshold
                    expected=dict(n=int(mask.sum()),mse_rmse=float(np.linalg.norm(a[mask]-y[mask])/np.sqrt(mask.sum())),
                                  q75_rmse=float(np.linalg.norm(b[mask]-y[mask])/np.sqrt(mask.sum())),
                                  outcome_aware_convex_RMSE_lower_bound=float(np.linalg.norm(distances[mask])/np.sqrt(mask.sum())),
                                  observed_above_both_count=int(np.sum(y[mask]>high[mask])),
                                  observed_above_both_fraction=float(np.mean(y[mask]>high[mask])),
                                  mean_risk_score=float(risk[mask].mean()))
                    row=rows.loc[rows.fold.eq(fold)&rows.seed.eq(seed)&rows.arm.eq(arm)&rows.threshold.eq(threshold)]
                    assert len(row)==1
                    maximum=max(maximum,check(expected,row.iloc[0]))
                    bound=expected['outcome_aware_convex_RMSE_lower_bound']
                    assert bound<=min(expected['mse_rmse'],expected['q75_rmse'])+1e-10
                    for k in [1,2]:
                        p=a+risk**k*(b-a)
                        assert np.all(np.abs(p-y)+1e-10>=distances)
                    recomputed.append(dict(fold=fold,seed=seed,arm=arm,threshold=threshold,**expected))
                for i in np.flatnonzero(y>150):
                    row=days.loc[days.fold.eq(fold)&days.seed.eq(seed)&days.arm.eq(arm)&days.date.eq(frame.iloc[i].date)]
                    assert len(row)==1
                    expected=dict(observed=y[i],mse=a[i],q75=b[i],risk_score=risk[i],
                                  risk_power1=a[i]+risk[i]*(b[i]-a[i]),
                                  risk_power2=a[i]+risk[i]**2*(b[i]-a[i]),
                                  convex_upper=high[i],irreducible_under_this_convex_family=max(0.,y[i]-high[i]))
                    maximum=max(maximum,check(expected,row.iloc[0]))
    assert len(sources)==27 and all(sha(path)==digest for path,digest in sources.items())
    assert sha(OUT/'inner_selection_frozen.json')==main_audit['source_sha256'][str((OUT/'inner_selection_frozen.json').resolve())]
    summary=pd.DataFrame(recomputed).query("fold=='main' and arm=='parent_epoch100' and threshold==150")
    result=dict(verified=True,status='passed',diagnostic_rows=81,extreme_day_rows=108,
                max_abs_difference=maximum,new_model_fits_by_audit=0,
                outcome_aware_lower_bound_only_not_a_prediction_result=True,
                no_diagnostic_used_for_training_or_selection=True,
                main_parent100_gt150_n=int(summary.n.iloc[0]),
                main_parent100_gt150_mean_oracle_bound=float(summary.outcome_aware_convex_RMSE_lower_bound.mean()),
                main_parent100_gt150_observed_above_both_fraction=float(summary.observed_above_both_fraction.mean()),
                all_source_and_selection_hashes_unchanged=True,source_sha256=sources,
                auditor_script_sha256=sha(__file__))
    (DEST/'convex_bound_independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
