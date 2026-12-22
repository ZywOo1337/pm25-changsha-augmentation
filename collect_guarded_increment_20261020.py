from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'.venv_tabpfn_v2/Lib/site-packages'))
import numpy as np,pandas as pd
import run_guarded_increment_20261020 as r
import audit_shared_spatial_20261019 as shared
import audit_local_residual_factorial_20261019 as audit
import run_peak_timing_priority_20261018 as original
O=r.O
def main():
    r.check();assert r.read(O/'fit_complete.json')['fits']==18
    source=r.csv(ROOT/'outputs/copollutant_availability_route_20261020/all_daily_predictions.csv')
    parts=[source];cols=list(source.columns)
    for fold,_,_ in r.FOLDS:
        for seed in r.SEEDS:
            base=source[(source.arm=='C_oof_simplex')&(source.seed==seed)&(source.fold==int(fold))].sort_values('date')
            for arm in r.ARMS:
                p=r.csv(O/f'fits/{fold}/{seed}/{arm}/predictions_NO_LABELS.csv');np.testing.assert_array_equal(p.date,base.date)
                d=base.copy();d['predicted_pm25']=p.predicted_pm25.to_numpy();d['arm']=arm;parts.append(d[cols])
    d=pd.concat(parts,ignore_index=True);d.to_csv(O/'all_daily_predictions.csv',index=False)
    fm=[];ev=[]
    for (seed,arm,fold),g in d.groupby(['seed','arm','fold']):
        args=(g.date.to_numpy(str),g.observed_pm25.to_numpy(),g.observed_lag1.to_numpy(),g.predicted_pm25.to_numpy())
        m,e=shared.metric_oracle.scores(*args);m2,e2=original.scores(*args,seed,arm,'guarded_update')
        assert len(e)==len(e2)
        for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost','event_peak_amplitude_rmse']:
            np.testing.assert_allclose(m[k],m2[k],atol=1e-10,rtol=1e-10)
        for u,v in zip(e,e2):
            for k in ['observed_peak','prediction_at_observed_peak','matched','peak_offset_days']:
                if u[k] is None:assert v[k] is None or pd.isna(v[k])
                else:np.testing.assert_allclose(u[k],v[k],atol=1e-10)
        fm.append(dict(seed=int(seed),arm=arm,fold=int(fold),**m));ev.extend([dict(seed=int(seed),arm=arm,fold=int(fold),**x) for x in e])
    fm=pd.DataFrame(fm);ev=pd.DataFrame(ev);pool=[]
    for scope,folds in [('all1089',[2018,2019,2020]),('active724',[2019,2020])]:
        for (seed,arm),g in d[d.fold.isin(folds)].groupby(['seed','arm']):
            f=fm[(fm.seed==seed)&(fm.arm==arm)&fm.fold.isin(folds)];e=ev[(ev.seed==seed)&(ev.arm==arm)&ev.fold.isin(folds)]
            pool.append(dict(scope=scope,seed=int(seed),arm=arm,**audit.pool(g,e.to_dict('records'),f.to_dict('records'))))
    pool=pd.DataFrame(pool);mean=pool.groupby(['scope','arm']).mean(numeric_only=True).drop(columns='seed')
    for n,f in [('fold_metrics',fm),('event_metrics',ev),('pooled_metrics',pool)]:f.to_csv(O/f'{n}.csv',index=False)
    mean.to_csv(O/'three_seed_means.csv')
    decisions=[]
    for scope in ['all1089','active724']:
        for seed in r.SEEDS:
            m=pool[(pool.scope==scope)&(pool.seed==seed)].set_index('arm')
            for arm in r.ARMS:
                p=m.loc[arm];c=m.loc['C_oof_simplex'];req={k:bool(p[k]<c[k]-1e-10) for k in ['rmse_all','rmse_high']}
                req.update({k:bool(p[k]<=c[k]+1e-10) for k in ['rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']})
                f=fm[(fm.arm==arm)&(fm.seed==seed)]
                peaks=bool((f.highest_event_matched&f.highest_event_offset_days.eq(0)&f.maximum_prediction_date.eq(f.peak_date)).all())
                decisions.append(dict(scope=scope,seed=seed,arm=arm,checks=req,progress_passed=all(req.values()),all_annual_peaks_correct=peaks,complete_repair_passed=all(req.values()) and peaks))
    primary=[x for x in decisions if x['scope']=='active724' and x['arm']=='P_signed_physics']
    r.dump(O/'screening_decision.json',dict(primary='P_signed_physics',scope='active724',progress_passed=all(x['progress_passed'] for x in primary),problem_solved=all(x['complete_repair_passed'] for x in primary),adopted=False,results=decisions))
    r.dump(O/'collection_complete.json',dict(verified=True,independent_scorers_agree=True,all_dates=1089,active_dates=724,tree_fits=0,guarded_fits=18,GAN_fits=0))
    print(mean[['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']].to_string())
if __name__=='__main__':main()
