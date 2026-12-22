"""Collect fixed arms; no selection or model fitting."""
import run_tabpfn_increment_20261020 as r
import numpy as np,pandas as pd
import audit_shared_spatial_20261019 as shared
import audit_local_residual_factorial_20261019 as audit
import run_peak_timing_priority_20261018 as original
O=r.OUT
def main():
    r.check();assert r.read(O/'meta_complete.json')['meta_fits']==18
    a=r.bank(r.BANK);old=r.frame(r.OLD/'all_daily_predictions.csv')
    cols=['date','observed_pm25','observed_lag1','predicted_pm25','seed','fold','arm']
    old=old[old.arm.isin(['C_oof_simplex','L56_local'])][cols].copy()
    new=[]
    for fold,start,end in r.FOLDS:
        vi=np.flatnonzero((a['dates']>=start)&(a['dates']<=end))
        for seed in r.SEEDS:
            for arm,loc in [('PFN_D_direct',f'fits/{fold}/{seed}/D'),('PFN_R_increment',f'fits/{fold}/{seed}/R'),
                            ('PFN_A_calibrated',f'meta/{fold}/{seed}/A'),('PFN_P_softphysics',f'meta/{fold}/{seed}/P')]:
                p=r.frame(O/loc/'predictions_NO_LABELS.csv');np.testing.assert_array_equal(p.date,a['dates'][vi])
                new.append(pd.DataFrame(dict(date=p.date,observed_pm25=a['y'][vi,0],observed_lag1=a['X'][vi,0,20],
                  predicted_pm25=p.predicted_pm25,seed=seed,fold=int(fold),arm=arm)))
        new.append(pd.DataFrame(dict(date=a['dates'][vi],observed_pm25=a['y'][vi,0],observed_lag1=a['X'][vi,0,20],
          predicted_pm25=np.maximum(a['base'][vi,0],0),seed=0,fold=int(fold),arm='B0_neighbour_mean')))
    daily=pd.concat([old]+new,ignore_index=True);daily.to_csv(O/'all_daily_predictions.csv',index=False)
    fm=[];ee=[];verification=[]
    for (seed,arm,fold),d in daily.groupby(['seed','arm','fold'],sort=False):
        args=(d.date.to_numpy(str),d.observed_pm25.to_numpy(),d.observed_lag1.to_numpy(),d.predicted_pm25.to_numpy())
        m,e=shared.metric_oracle.scores(*args)
        m2,e2=original.scores(*args,seed,arm,'fixed_tabpfn_v2')
        for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost','event_peak_amplitude_rmse']:
            np.testing.assert_allclose(m[k],m2[k],atol=1e-10,rtol=1e-10)
        assert len(e)==len(e2)
        for u,v in zip(e,e2):
            for k in ['observed_peak','prediction_at_observed_peak','matched','peak_offset_days']:
                if u[k] is None:assert v[k] is None or pd.isna(v[k])
                else:np.testing.assert_allclose(u[k],v[k],atol=1e-10)
        fm.append(dict(seed=seed,arm=arm,fold=fold,**m));ee.extend([dict(seed=seed,arm=arm,fold=fold,**v) for v in e])
        verification.append(dict(seed=seed,fold=fold,arm=arm,dual_scorers_agree=True))
    fm=pd.DataFrame(fm);events=pd.DataFrame(ee);po=[]
    for (seed,arm),d in daily.groupby(['seed','arm'],sort=False):
        ff=fm[(fm.seed==seed)&(fm.arm==arm)];ev=events[(events.seed==seed)&(events.arm==arm)]
        po.append(dict(seed=seed,arm=arm,**audit.pool(d,ev.to_dict('records'),ff.to_dict('records'))))
    po=pd.DataFrame(po)
    for name,d in [('fold_metrics',fm),('event_metrics',events),('pooled_metrics',po),('scorer_crosscheck',pd.DataFrame(verification))]:d.to_csv(O/(name+'.csv'),index=False)
    po.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(O/'three_seed_means.csv')
    b=po[po.arm=='B0_neighbour_mean'].iloc[0];gates=[]
    for arm in ['PFN_D_direct','PFN_R_increment','PFN_A_calibrated',r.PRIMARY]:
        for seed in r.SEEDS:
            p=po[(po.arm==arm)&(po.seed==seed)].iloc[0];l=po[(po.arm=='L56_local')&(po.seed==seed)].iloc[0];c=po[(po.arm=='C_oof_simplex')&(po.seed==seed)].iloc[0]
            f=fm[(fm.arm==arm)&(fm.seed==seed)].set_index('fold');lf=fm[(fm.arm=='L56_local')&(fm.seed==seed)].set_index('fold')
            keys=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']
            req={k:bool(p[k]<=l[k]) for k in keys+['matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
            req.update(weighted_timing_lower=bool(p.weighted_timing_cost<l.weighted_timing_cost),timing_two_folds=bool((f.weighted_timing_cost<lf.weighted_timing_cost).sum()>=2))
            br={k:bool(p[k]<=b[k]) for k in keys};cr={k:bool(p[k]<=c[k]) for k in keys}
            peaks=bool((f.highest_event_matched&f.highest_event_offset_days.eq(0)&f.maximum_prediction_date.eq(f.peak_date)).all())
            gates.append(dict(arm=arm,seed=seed,L56=req,B0=br,C=cr,peaks=peaks,passed=all(req.values()) and all(br.values()) and all(cr.values()) and peaks))
    primarypass=all(g['passed'] for g in gates if g['arm']==r.PRIMARY)
    r.dump(O/'screening_decision.json',dict(primary=r.PRIMARY,passed=primarypass,all_arms=gates,adopted=False,problem_solved=False,historical_exploratory=True))
    fm.to_csv(O/'all_fold_peak_dates.csv',index=False)
    dates=a['dates'];ids=np.searchsorted(dates,daily.date.to_numpy(str));tail=a['y'][ids,0]-a['base'][ids,0]>25
    daily.loc[tail].to_csv(O/'all_eight_local_excursions.csv',index=False)
    r.dump(O/'collection_complete.json',dict(foundation_conditioning_fits=21,gradient_updates=0,meta_fits=18,GAN_fits=0,synthetic_rows=0,
      numeric_cap='2021-02-21',evaluation_dates=1089,not_independent_3267_days=True,dual_score_checks=len(fm)))
    print(po.groupby('arm')[['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']].mean().to_string())
if __name__=='__main__':main()
