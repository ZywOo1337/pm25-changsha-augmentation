"""Fixed complete-date comparisons; no fits and no model selection."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'.venv_tabpfn_v2/Lib/site-packages'))
import run_copollutants_20261020 as r
import numpy as np,pandas as pd
import audit_shared_spatial_20261019 as shared
import audit_local_residual_factorial_20261019 as audit
import run_peak_timing_priority_20261018 as original
O=r.OUT
ARMS=['Q68_coverage','E83_copollutants','E83_A_calibrated','E83_P_softphysics']
def main():
    r.check();assert r.read(O/'meta_complete.json')['fits']==18
    a=r.bank(r.BANK);old=r.csv(r.OLD/'all_daily_predictions.csv');local=r.csv(r.LOCAL/'all_daily_predictions.csv')
    cols=['date','observed_pm25','observed_lag1','predicted_pm25','seed','fold','arm']
    parts=[old[old.arm.isin(['C_oof_simplex','L56_local'])][cols].copy(),local[local.arm.eq('L56_residual')][cols].copy()]
    for fold,start,end in r.FOLDS:
        vi=np.flatnonzero((a['dates']>=start)&(a['dates']<=end))
        for seed in r.SEEDS:
            for arm,loc in zip(ARMS,[f'fits/{fold}/{seed}/Q',f'fits/{fold}/{seed}/E',f'meta/{fold}/{seed}/A',f'meta/{fold}/{seed}/P']):
                p=r.csv(O/loc/'predictions_NO_LABELS.csv');np.testing.assert_array_equal(p.date,a['dates'][vi])
                parts.append(pd.DataFrame(dict(date=p.date,observed_pm25=a['y'][vi,0],observed_lag1=a['X'][vi,0,20],predicted_pm25=p.predicted_pm25,seed=seed,fold=int(fold),arm=arm)))
        parts.append(pd.DataFrame(dict(date=a['dates'][vi],observed_pm25=a['y'][vi,0],observed_lag1=a['X'][vi,0,20],predicted_pm25=np.maximum(a['base'][vi,0],0),seed=0,fold=int(fold),arm='B0_neighbour_mean')))
    daily=pd.concat(parts,ignore_index=True);daily.to_csv(O/'all_daily_predictions.csv',index=False)
    fm=[];events=[]
    for (seed,arm,fold),d in daily.groupby(['seed','arm','fold'],sort=False):
        args=(d.date.to_numpy(str),d.observed_pm25.to_numpy(),d.observed_lag1.to_numpy(),d.predicted_pm25.to_numpy())
        m,e=shared.metric_oracle.scores(*args);m2,e2=original.scores(*args,seed,arm,'fixed_copollutants')
        for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost','event_peak_amplitude_rmse']:
            np.testing.assert_allclose(m[k],m2[k],atol=1e-10,rtol=1e-10)
        for u,v in zip(e,e2):
            for k in ['observed_peak','prediction_at_observed_peak','matched','peak_offset_days']:
                if u[k] is None:assert v[k] is None or pd.isna(v[k])
                else:np.testing.assert_allclose(u[k],v[k],atol=1e-10)
        fm.append(dict(seed=seed,arm=arm,fold=fold,**m));events.extend([dict(seed=seed,arm=arm,fold=fold,**v) for v in e])
    fm=pd.DataFrame(fm);events=pd.DataFrame(events);pool=[]
    for (seed,arm),d in daily.groupby(['seed','arm'],sort=False):
        ff=fm[(fm.seed==seed)&(fm.arm==arm)];ev=events[(events.seed==seed)&(events.arm==arm)]
        pool.append(dict(seed=seed,arm=arm,**audit.pool(d,ev.to_dict('records'),ff.to_dict('records'))))
    pool=pd.DataFrame(pool)
    for n,f in [('fold_metrics',fm),('event_metrics',events),('pooled_metrics',pool)]:f.to_csv(O/(n+'.csv'),index=False)
    pool.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(O/'three_seed_means.csv')
    B=pool[pool.arm=='B0_neighbour_mean'].iloc[0];gates=[]
    for arm in ARMS:
        for seed in r.SEEDS:
            t=pool[pool.seed==seed].set_index('arm');p=t.loc[arm];d=t.loc['L56_local'];c=t.loc['C_oof_simplex']
            f=fm[(fm.seed==seed)&(fm.arm==arm)].set_index('fold');df=fm[(fm.seed==seed)&(fm.arm=='L56_local')].set_index('fold')
            keys=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']
            req={k:bool(p[k]<=d[k]) for k in keys+['matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
            req.update(weighted_timing_lower=bool(p.weighted_timing_cost<d.weighted_timing_cost),timing_two_folds=bool((f.weighted_timing_cost<df.weighted_timing_cost).sum()>=2))
            br={k:bool(p[k]<=B[k]) for k in keys};cr={k:bool(p[k]<=c[k]) for k in keys}
            peaks=bool((f.highest_event_matched&f.highest_event_offset_days.eq(0)&f.maximum_prediction_date.eq(f.peak_date)).all())
            attrib={k:bool(t.loc['E83_copollutants',k]<=t.loc['Q68_coverage',k]) for k in ['rmse_all','rmse_high']}
            gates.append(dict(arm=arm,seed=seed,L56=req,B0=br,C=cr,peak_gate=peaks,gas_contribution=attrib,passed=all(req.values()) and all(br.values()) and all(cr.values()) and peaks and all(attrib.values())))
    r.dump(O/'screening_decision.json',dict(primary=r.PRIMARY,passed=all(x['passed'] for x in gates if x['arm']==r.PRIMARY),results=gates,adopted=False,problem_solved=False))
    idx=np.searchsorted(a['dates'],daily.date.to_numpy(str));tail=a['y'][idx,0]-a['base'][idx,0]>25
    daily[tail].to_csv(O/'all_eight_local_excursions.csv',index=False)
    r.dump(O/'collection_complete.json',dict(tree_fits=21,meta_fits=18,GAN_fits=0,target_changes=0,n_dates=1089,n_high=122,max_date='2021-02-21',independent_scorers_agree=True))
    print(pool.groupby('arm')[['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events']].mean().to_string())
if __name__=='__main__':main()
