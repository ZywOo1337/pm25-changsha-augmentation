"""Recover post-fit reporting only after numpy.str_ timestamp conversion failure."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import run_forecast_recency_sensitivity_20261024 as r

def main():
    out=r.OUT
    assert not (out/'completion.json').exists()
    ledger=json.loads((out/'fit_ledger.json').read_text(encoding='utf-8'))
    assert len(ledger)==6
    before={v['path']:r.sha(v['path']) for v in ledger}
    r.dump(out/'postfit_recovery.json',dict(original_error='TypeError: Expected unicode, got numpy.str_ when pandas.Timestamp constructed on fixedpeak date',stage='Post-fitting fixed-anchor report;6models and predictions already saved',recovery='Load savedCSV with native date strings, recompute metrics and replay saved models; no sourcechange or fitting',new_fits=0,script=str(Path(__file__).resolve()),sha256=r.sha(__file__)))
    pred=pd.read_csv(out/'predictions_full_calendar.csv',dtype={'fold':str,'date':str},float_precision='round_trip')
    cal=pd.read_csv(out/'calendar_manifest.csv',dtype={'date':str})
    lookup={v:i for i,v in enumerate(cal.date)}
    replay_max=0.
    for item in ledger:
        assert r.sha(item['path'])==item['sha256']
        g=pred[(pred.fold==item['fold'])&(pred.arm==item['arm'])];x=pd.read_csv(out/f"features_{item['arm']}.csv",float_precision='round_trip')
        ids=np.array([lookup[day] for day in g.date]);ok=g.input_available.to_numpy(bool)
        model=joblib.load(item['path'])
        with threadpool_limits(limits=2):pp=np.maximum(model.predict(x.iloc[ids[ok]]),0)
        replay_max=max(replay_max,float(np.max(abs(pp-g.loc[ok,'predicted_pm25']))))
    metrics=[];events=[];peaks=[]
    for arm,g in pred.groupby('arm'):
        g=g.sort_values('date')
        for label,gf in [('pooled',g)]+list(g.groupby('fold')):
            gf=gf.sort_values('date')
            for scope,col in [('all_paired','paired_evaluable'),('common1033','common1033'),('common834','common834')]:
                ok=gf[col].to_numpy(bool);pp=gf.predicted_pm25.to_numpy().copy();pp[~ok]=np.nan
                m,ee=r.ref.evaluate_calendar(gf.date,gf.reference_pm25,pp,ok)
                key=dict(arm=arm,seed=42,fold=label,scope=scope)
                metrics.append(dict(**key,**m));events.extend(dict(**key,**e) for e in ee)
        for anchor in r.ANCHORS:
            a=g[g.date==anchor].iloc[0];lo=str((pd.Timestamp(anchor)-pd.Timedelta(days=5)).date());hi=str((pd.Timestamp(anchor)+pd.Timedelta(days=5)).date())
            win=g[g.date.between(lo,hi)&g.predicted_pm25.notna()];peak=win.loc[win.predicted_pm25.idxmax()]
            peaks.append(dict(anchor_date=anchor,arm=arm,seed=42,reference_at_anchor=a.reference_pm25,prediction_at_anchor=a.predicted_pm25,error_at_anchor=a.predicted_pm25-a.reference_pm25,
              window_max_prediction_date=peak.date,window_max_prediction=peak.predicted_pm25,window_max_offset_from_anchor_days=(pd.Timestamp(str(peak.date))-pd.Timestamp(anchor)).days,
              window_definition='fixed +/-5calendar days; not confirmed event timing if anchor reference missing'))
    table=pd.DataFrame(metrics);table.to_csv(out/'metrics.csv',index=False);pd.DataFrame(events).to_csv(out/'events.csv',index=False);pd.DataFrame(peaks).to_csv(out/'fixed_five_peaks.csv',index=False)
    protected=json.loads((out/'protected_sources.json').read_text(encoding='utf-8'))
    assert all(r.sha(p)==digest for p,digest in protected.items()) and all(r.sha(p)==h for p,h in before.items())
    assert replay_max<1e-9
    r.dump(out/'completion.json',dict(completed=True,HGB_fits=6,GAN_fits=0,seed=42,replay_max_difference=replay_max,original_sources_unchanged=True,outer_test_accessed=False,operational_latency_verified=False,eligible_for_final_method_promotion=False,postfit_recovery=True,no_retraining=True))
    print(table[table.fold=='pooled'][['arm','scope','n','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']].to_string(index=False))
    print(pd.DataFrame(peaks).to_string(index=False))

if __name__=='__main__':main()
