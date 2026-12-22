"""Paired fixed-model error decomposition, without fitting or new data reads."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/epl_mlp_20261017'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert (OUT/'run_complete.json').is_file()
    metrics=pd.read_csv(OUT/'validation_metrics.csv',float_precision='round_trip')
    sources={str(OUT/'validation_metrics.csv'):sha(OUT/'validation_metrics.csv')}
    groups=[];comparisons=[];max_residual=0.
    for fold in ('main','historical_2020','historical_2021'):
        for seed in (42,2026,3407):
            frames={}
            for loss in ('MSE','EPL'):
                path=OUT/f'fold_{fold}/seed_{seed}/{loss}/predictions.csv'
                sources[str(path)]=sha(path)
                frames[loss]=pd.read_csv(path,float_precision='round_trip')
            a,b=frames['MSE'],frames['EPL']
            pd.testing.assert_frame_equal(a[['date','observed_pm25','observed_lag1']],b[['date','observed_pm25','observed_lag1']])
            y=a.observed_pm25.to_numpy(float)
            delta=y-a.observed_lag1.to_numpy(float)
            p0,p1=a.predicted_pm25.to_numpy(float),b.predicted_pm25.to_numpy(float)
            e0,e1=p0-y,p1-y
            masks={'clean':y<=75,'high_rise':(y>75)&(delta>0),
                   'high_fall':(y>75)&(delta<0),'high_equal':(y>75)&(delta==0)}
            assert np.all(sum(mask.astype(int) for mask in masks.values())==1)
            total_change=float(np.mean(e1**2-e0**2));pieces=[]
            for name,mask in masks.items():
                n=int(mask.sum())
                sse_change=float(np.sum(e1[mask]**2-e0[mask]**2))
                contribution=sse_change/len(y);pieces.append(contribution)
                groups.append(dict(fold=fold,seed=seed,group=name,n=n,
                    MSE_rmse=float(np.sqrt(np.mean(e0[mask]**2))) if n else None,
                    EPL_rmse=float(np.sqrt(np.mean(e1[mask]**2))) if n else None,
                    EPL_minus_MSE_SSE=sse_change,contribution_to_overall_MSE_change=contribution,
                    total_overall_MSE_change=total_change))
            residual=total_change-sum(pieces);max_residual=max(max_residual,abs(residual))
            assert abs(residual)<1e-10
            r0=metrics.loc[(metrics.fold==fold)&(metrics.seed==seed)&(metrics.loss=='MSE')].iloc[0]
            r1=metrics.loc[(metrics.fold==fold)&(metrics.seed==seed)&(metrics.loss=='EPL')].iloc[0]
            peak=int(y.argmax())
            comparisons.append(dict(fold=fold,seed=seed,
                delta_rmse_all=float(r1.rmse_all-r0.rmse_all),delta_rmse_high=float(r1.rmse_high-r0.rmse_high),
                delta_rmse_clean=float(r1.rmse_clean-r0.rmse_clean),
                delta_rmse_high_rise=float(r1.rmse_high_rise-r0.rmse_high_rise),
                delta_rmse_high_fall=float(r1.rmse_high_fall-r0.rmse_high_fall),
                pointwise_guard_passed=bool(r1.rmse_high<r0.rmse_high and r1.rmse_all<=r0.rmse_all and r1.rmse_clean<=r0.rmse_clean),
                peak_date=a.date.iloc[peak],peak_observed=float(y[peak]),MSE_peak_prediction=float(p0[peak]),
                EPL_peak_prediction=float(p1[peak]),peak_abs_error_improved=bool(abs(e1[peak])<abs(e0[peak])),
                MSE_maximum_prediction_date=a.date.iloc[int(p0.argmax())],
                EPL_maximum_prediction_date=a.date.iloc[int(p1.argmax())],
                MSE_negative_predictions=int((p0<0).sum()),EPL_negative_predictions=int((p1<0).sum()),
                MSE_minimum_prediction=float(p0.min()),EPL_minimum_prediction=float(p1.min())))
    group_frame=pd.DataFrame(groups);comparison_frame=pd.DataFrame(comparisons)
    group_frame.to_csv(OUT/'paired_stage_SSE_decomposition.csv',index=False)
    comparison_frame.to_csv(OUT/'paired_peak_and_stage_diagnostics.csv',index=False)
    for p,digest in sources.items():assert sha(p)==digest
    receipt=dict(verified=True,new_fits=0,GAN_forward_calls=0,source_hashes=sources,
        paired_models=9,decomposition_rows=len(group_frame),
        maximum_MSE_identity_residual=max_residual,
        point_estimate_guard_passes=int(comparison_frame.pointwise_guard_passed.sum()),
        negative_predictions_retained=True,
        note='Post-run descriptive fixed-model diagnosis, not a new selection rule or causal attribution.')
    (OUT/'stage_diagnosis_audit.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(comparison_frame.to_string(index=False))


if __name__=='__main__':main()
