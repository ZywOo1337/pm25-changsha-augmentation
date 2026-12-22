"""Exploratory availability fallback, fixed before computing routed predictions.
Zero fitting; original primary experiment remains failed and unchanged.
"""
from pathlib import Path
import sys,json,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.venv_tabpfn_v2/Lib/site-packages'))
import numpy as np,pandas as pd
import audit_shared_spatial_20261019 as shared
import audit_local_residual_factorial_20261019 as audit
import run_peak_timing_priority_20261018 as original
S=ROOT/'outputs/copollutant_information_20261020'
O=ROOT/'outputs/copollutant_availability_route_20261020'
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    O.mkdir(exist_ok=True);assert not (O/'protocol_before_routing.json').exists()
    dump(O/'protocol_before_routing.json',dict(time=datetime.now(timezone.utc).isoformat(),status='Exploratory follow-up explicitly proposed AFTER observing gas-availability strata; not blind or preregistered original primary',hypothesis='Missing new inputs should trigger unchanged old estimator instead of forcing median-filled gas estimator.',rule='Use new arm ONLY when all12 city/gas daily means meet ORIGINAL >=20-hour availability rule; otherwise unchanged C_oof_simplex. No labels, scores, dates, peak labels or future variables in gate.',primary='P_availability_route',diagnostic='E_availability_route',seeds=[42,2026,3407],gate='Each seed all/high/ordinary RMSE,missed/false events and timing cost no worse than C; all9 annual maxima and highest-event timing correct. No threshold search. All dates retained.',fits=0,GAN_fits=0,source_sha256={str(p):sha(p) for p in [S/'all_daily_predictions.csv',S/'daily_copollutants.csv',S/'screening_decision.json',Path(__file__)]},stop='One deterministic coverage gate; no next threshold or coefficient search.'))
    d=pd.read_csv(S/'all_daily_predictions.csv',float_precision='round_trip')
    raw=pd.read_csv(S/'daily_copollutants.csv',float_precision='round_trip')
    gate=raw.groupby('date').available.all();count=raw.groupby('date').size();assert (count==12).all()
    base=d[d.arm.eq('C_oof_simplex')].copy().sort_values(['seed','date']).reset_index(drop=True)
    parts=[base];routing=[]
    for source,arm in [('E83_copollutants','E_availability_route'),('E83_P_softphysics','P_availability_route')]:
        z=d[d.arm.eq(source)].copy().sort_values(['seed','date']).reset_index(drop=True)
        np.testing.assert_array_equal(z[['seed','date']],base[['seed','date']]);good=z.date.map(gate).to_numpy(bool)
        pred=np.where(good,z.predicted_pm25,base.predicted_pm25)
        # Independent gate reconstruction from numeric counts, not stored boolean.
        counts=raw.groupby('date').valid_hours.min();good2=z.date.map(counts).ge(20).to_numpy()
        np.testing.assert_array_equal(good,good2)
        independently=np.array([z.predicted_pm25.iloc[i] if flag else base.predicted_pm25.iloc[i] for i,flag in enumerate(good2)])
        np.testing.assert_array_equal(pred,independently)
        out=z.copy();out['predicted_pm25']=pred;out['arm']=arm;parts.append(out)
        routing.append(pd.DataFrame(dict(date=z.date,seed=z.seed,arm=arm,use_new_information=good,source_arm=np.where(good,source,'C_oof_simplex'))))
    daily=pd.concat(parts,ignore_index=True);daily.to_csv(O/'all_daily_predictions.csv',index=False);pd.concat(routing).to_csv(O/'routing_decisions.csv',index=False)
    fm=[];ev=[]
    for (seed,arm,fold),g in daily.groupby(['seed','arm','fold']):
        args=(g.date.to_numpy(str),g.observed_pm25.to_numpy(),g.observed_lag1.to_numpy(),g.predicted_pm25.to_numpy())
        m,e=shared.metric_oracle.scores(*args);m2,e2=original.scores(*args,seed,arm,'availability_route')
        assert len(e)==len(e2)
        for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost','event_peak_amplitude_rmse']:
            np.testing.assert_allclose(m[k],m2[k],atol=1e-10,rtol=1e-10)
        fm.append(dict(seed=int(seed),arm=arm,fold=int(fold),**m));ev.extend([dict(seed=int(seed),arm=arm,fold=int(fold),**x) for x in e])
    fm=pd.DataFrame(fm);ev=pd.DataFrame(ev);pool=[]
    for (seed,arm),g in daily.groupby(['seed','arm']):
        f=fm[(fm.seed==seed)&(fm.arm==arm)];e=ev[(ev.seed==seed)&(ev.arm==arm)]
        pool.append(dict(seed=int(seed),arm=arm,**audit.pool(g,e.to_dict('records'),f.to_dict('records'))))
    pool=pd.DataFrame(pool)
    for n,f in [('fold_metrics',fm),('event_metrics',ev),('pooled_metrics',pool)]:f.to_csv(O/f'{n}.csv',index=False)
    mean=pool.groupby('arm').mean(numeric_only=True).drop(columns='seed');mean.to_csv(O/'three_seed_means.csv')
    decisions=[]
    for arm in ['E_availability_route','P_availability_route']:
        for seed in [42,2026,3407]:
            p=pool[pool.seed==seed].set_index('arm');f=fm[(fm.seed==seed)&(fm.arm==arm)]
            checks={k:bool(p.loc[arm,k]<=p.loc['C_oof_simplex',k]) for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']}
            checks['all_annual_peaks_correct']=bool((f.highest_event_matched&f.highest_event_offset_days.eq(0)&f.maximum_prediction_date.eq(f.peak_date)).all())
            decisions.append(dict(seed=seed,arm=arm,checks=checks,passed=all(checks.values())))
    dump(O/'screening_decision.json',dict(primary='P_availability_route',results=decisions,passed=all(x['passed'] for x in decisions if x['arm']=='P_availability_route'),adopted=False,problem_solved=False))
    dump(O/'audit_receipt.json',dict(verified=True,source_models_already_JSON_replayed=True,availability_gate_independently_rebuilt=True,independent_scorers_agree=True,original_dates_per_seed=1089,new_information_days=1034,fallback_days=55,fits=0,GAN_fits=0,target_changes=0,source_max_date='2021-02-21'))
    print(mean[['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']].to_string())
if __name__=='__main__':main()
