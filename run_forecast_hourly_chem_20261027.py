"""Frozen candidate: added historical co-pollutants for retention forecasting."""
from pathlib import Path
import json,hashlib,shutil,sys
import numpy as np
import pandas as pd
import joblib,sklearn
from threadpoolctl import threadpool_limits
import forecast_hourly_chem_20261027 as d
import run_forecast_retention_20261026 as priorrun

def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    out=d.OUT;out.mkdir(exist_ok=False)
    protocol=dict(status='frozen_before_fitting',date='2026-10-27',cap=d.retention.prior.daily.CAP,
      hypothesis='Historic co-pollutant variations may add leading-state information for local pollution growth, persistence or clearing. Their association is empirical; no chemical direction or causality is imposed.',
      task='D00 issue forecasts D01..D+1 00 daily PM; pollutant observations timestamped up to D-1 21:00 with a hypothetical 3h release delay. NO2 and archived O3_8h have unknown upstream provenance, units/window/timestamp and true publication delay not independently verified.',
      arms=dict(RATIO_SHAPE='reused frozen 90feature retention baseline',CHEM_LOCAL='same90 plus 12 recent local NO2/O3_8h features',CHEM_REGION='same90 plus 36 recent threecity NO2/O3_8h features',ENV_BLOCK6='reused frozen absolute 6h baseline'),
      feature_definition='per city/pollutant past24h ending D-1 21:00: recent6mean >=4 valid, 24mean >=20 valid, recent6 minus preceding6 if both >=4, counts6/24, hours since latest valid; NO2 and O3_8h treated as recorded and not summed to claim RI conservation. Gaps never compressed.',
      information_availability='Missing co-pollutants remain NaN; forecast readiness identical frozen PM baseline, no target/future values required. 3h assumed operational for all archived fields; O3_8h output could be delayed; no causal/timezone verification.',
      training='same trainingids 772/1058/1352, complete24 label only for fit, not infer, same source cutoff and gaps as Oct26. Same 4 HGB heads, A-squared normalized weights, L2=1, seed42; 24new fits. No GAN/refit.',
      scoring='all1036 primary, complete24 904 and common834 sensitivity, all fixedfive anchors, RMSE all/high/ordinary, high-day detection, per-event miss/false/matched timing; all folds. Unavailable references remain unscored.',
      acceptance='Each candidate must improve pooled overall RMSE >=2%, high RMSE >=5%, ordinary worsen <=1%, event misses/false/matched timing not worse, and nofold high RMSE worsens >5%, all vs RATIO_SHAPE and ENV_BLOCK6. Hypothesis only; no operational promotion.',
      physics='Only historical NO2 and archived O3_8h data added as predictors, no newly imposed physical constraint; existing patent-inspired GAN/constraints and failures remain separate, no GAN gain claim.',
      limits=['Repeated historical development folds; not independent validation','3h latency and timezone assumed','O3_8h daily window/provenance unknown','Weather upstream CTGAN training scope unknown','archive aggregate is a research reference, not certified daily observations','No post-2021-02-21 numerical data'],
      references=['https://acp.copernicus.org/articles/20/569/2020/','https://proceedings.mlr.press/v32/taieb14.html'],runtime=dict(python=sys.executable,sklearn=sklearn.__version__,numpy=np.__version__))
    dump(out/'protocol_before_training.json',protocol)
    paths=[Path(__file__),Path(d.__file__),Path(d.retention.__file__),Path(d.retention.prior.__file__),Path(d.retention.prior.rec.__file__),d.retention.prior.rec.SRC,
           d.retention.OUT/'independent_verification.json',d.retention.OUT/'predictions_full_calendar.csv',d.retention.OUT/'fit_ledger.json']
    paths+=list(d.retention.OUT.glob('fold_*/*joblib'))+[d.retention.prior.daily.prior.REF/f'{c}.csv' for c in d.retention.prior.daily.prior.CITIES]+[d.retention.prior.daily.prior.OLD/'长沙.csv']
    protected={str(p):sha(p) for p in paths};dump(out/'protected_sources.json',protected)
    snap=out/'code_snapshot';snap.mkdir()
    for p in paths:
        if p.suffix=='.py':shutil.copy2(p,snap/p.name)
    dates,pm,target,frame,oldsets,cal,hours,anchor,src=d.retention.load();hdates,chemarray=d.load_hourly();assert np.array_equal(dates,hdates)
    chem=pd.DataFrame([d.feature_row(chemarray,i) for i in range(len(dates))]);sets=d.feature_sets(chem,oldsets['SHAPE']);ready=cal.paired_input_available.to_numpy(bool)
    y=target.PM25_archived_mean.to_numpy(float);cal.to_csv(out/'calendar_manifest.csv',index=False)
    chem.to_csv(out/'hourly_chem_features.csv',index=False)
    dump(out/'feature_sets.json',{k:list(v.columns) for k,v in sets.items()})
    for arm,x in sets.items():x.to_csv(out/f'features_{arm}.csv',index=False)
    queries=sorted(set(np.linspace(9,len(dates)-1,9,dtype=int).tolist()+[int(np.flatnonzero(dates==s)[0]) for s in d.retention.prior.rec.ANCHORS]))
    for i in queries:
        for fill in [np.nan,987654.321]:
            altered=chemarray.copy();altered[i*24-2:]=fill
            np.testing.assert_allclose(list(d.feature_row(altered,i).values()),chem.iloc[i],atol=0,rtol=0,equal_nan=True)
    dump(out/'causality_checks.json',dict(passed=True,mutation_checks=2*len(queries),latest_source='D-1 21:00',ready_condition='frozen paired PM baseline only',cap=dates[-1]))
    ledger=[];records=[];hourmetrics=[];fitted=0
    for name,cut,start,stop in d.retention.prior.daily.FOLDS:
        fd=out/f'fold_{name}';fd.mkdir()
        tr=np.flatnonzero(ready&np.isfinite(y)&cal.complete24_target.to_numpy()&(dates<=cut)&(pd.to_datetime(cal.target_source_last)<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        np.testing.assert_array_equal(tr,np.load(d.retention.OUT/f'fold_{name}/training_calendar_ids.npy'))
        np.save(fd/'training_calendar_ids.npy',tr);ev=np.flatnonzero((dates>=start)&(dates<=stop));infer=ev[ready[ev]]
        labels=hours[tr].reshape(-1,4,6).mean(2);w=anchor[tr]**2/np.mean(anchor[tr]**2);trajectories={}
        for arm in d.ARMS:
            x=sets[arm];models=[];entries=[]
            for j in range(4):
                m=priorrun.hgb()
                with threadpool_limits(limits=2):m.fit(x.iloc[tr],labels[:,j]/anchor[tr],sample_weight=w)
                path=fd/f'{arm}_head{j}.joblib';joblib.dump(m,path);models.append(m);entries.append(dict(path=str(path),sha256=sha(path)));fitted+=1
            with threadpool_limits(limits=2):p,th=d.retention.predict(models,x.iloc[infer],anchor[infer],'RATIO_SHAPE')
            whole=np.full(len(ev),np.nan);whole[ready[ev]]=p;hourwhole=np.full((len(ev),24),np.nan);hourwhole[ready[ev]]=th;trajectories[arm]=hourwhole
            records.extend(dict(fold=name,arm=arm,seed=42,date=str(dates[j]),reference_pm25=float(y[j]),predicted_pm25=float(v),input_available=bool(ready[j]),evaluable=bool(cal.paired_evaluable.iloc[j]),complete24=bool(cal.paired_evaluable.iloc[j]&cal.complete24_target.iloc[j]),common834=bool(cal.paired_evaluable.iloc[j]&cal.old834_evaluable.iloc[j]),preissue_anchor=anchor[j]) for j,v in zip(ev,whole))
            for scope,mask in [('all_available',cal.paired_evaluable.iloc[ev].to_numpy()),('complete24',(cal.paired_evaluable&cal.complete24_target).iloc[ev].to_numpy())]:
                valid=np.isfinite(hours[ev])&np.isfinite(hourwhole)&mask[:,None]
                for h in range(24):
                    ok=valid[:,h];err=hourwhole[ok,h]-hours[ev[ok],h]
                    hourmetrics.append(dict(fold=name,arm=arm,scope=scope,horizon=h+1,n=int(ok.sum()),rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean())))
            ledger.append(dict(fold=name,arm=arm,seed=42,columns=list(x.columns),models=entries,training_n=len(tr),training_ids_sha256=sha(fd/'training_calendar_ids.npy')))
            print(f'Completed {name} {arm}; {fitted}/24 fitted heads',flush=True)
        np.savez_compressed(fd/'predicted_hour_trajectories.npz',dates=dates[ev],reference_hours=hours[ev],**trajectories)
        pd.DataFrame(records).to_csv(out/'predictions_partial.csv',index=False);dump(out/'fit_ledger_partial.json',ledger)
    pred=pd.DataFrame(records);old=pd.read_csv(d.retention.OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip');old=old[old.arm.isin(['RATIO_SHAPE','ENV_BLOCK6'])]
    pred=pd.concat([pred,old[pred.columns]],ignore_index=True);pred.to_csv(out/'predictions_full_calendar.csv',index=False)
    dump(out/'fit_ledger.json',ledger);pd.DataFrame(hourmetrics).to_csv(out/'hourly_metrics.csv',index=False)
    metrics=[];events=[];peaks=[]
    for arm,g in pred.groupby('arm'):
        for fold,gf in [('pooled',g)]+list(g.groupby('fold')):
            gf=gf.sort_values('date')
            for scope,col in [('all_available','evaluable'),('complete24','complete24'),('common834','common834')]:
                mask=gf[col].to_numpy(bool);pp=gf.predicted_pm25.to_numpy().copy();pp[~mask]=np.nan
                m,ee=d.retention.prior.daily.evaluate_calendar(gf.date,gf.reference_pm25,pp,mask);key=dict(arm=arm,fold=str(fold),seed=42,scope=scope)
                metrics.append(dict(**key,**m));events.extend(dict(**key,**e) for e in ee)
        for date in d.retention.prior.rec.ANCHORS:
            row=g[g.date==date].iloc[0];q=pd.Timestamp(date);w=g[g.date.between(str((q-pd.Timedelta(days=5)).date()),str((q+pd.Timedelta(days=5)).date()))&g.predicted_pm25.notna()]
            top=w.loc[w.predicted_pm25.idxmax()];known=bool(np.isfinite(row.reference_pm25))
            peaks.append(dict(arm=arm,anchor_date=date,reference_at_anchor=row.reference_pm25,prediction_at_anchor=row.predicted_pm25,window_max_prediction_date=top.date,window_max_prediction=top.predicted_pm25,window_max_offset_from_anchor_days=(pd.Timestamp(str(top.date))-q).days if known else np.nan,reference_anchor_available=known))
    met=pd.DataFrame(metrics);met.to_csv(out/'metrics.csv',index=False);pd.DataFrame(events).to_csv(out/'events.csv',index=False);pd.DataFrame(peaks).to_csv(out/'fixed_five_peaks.csv',index=False)
    pool=met[(met.fold=='pooled')&(met.scope=='all_available')].set_index('arm');checks=[]
    for arm in d.ARMS:
        for baseline in ['RATIO_SHAPE','ENV_BLOCK6']:
            a,b=pool.loc[arm],pool.loc[baseline]
            flags=dict(all_gain2pct=bool(a.rmse_all<=.98*b.rmse_all),high_gain5pct=bool(a.rmse_high<=.95*b.rmse_high),ordinary_no_over1pct=bool(a.rmse_clean<=1.01*b.rmse_clean),misses_not_worse=bool(a.n_missed_events<=b.n_missed_events),false_not_worse=bool(a.n_false_predicted_events<=b.n_false_predicted_events),timing_not_worse=bool(a.matched_peak_time_mae<=b.matched_peak_time_mae))
            fa=met[(met.arm==arm)&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold');fb=met[(met.arm==baseline)&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
            flags['no_fold_high_over5pct_worse']=bool((fa.rmse_high<=1.05*fb.rmse_high).all());checks.append(dict(arm=arm,baseline=baseline,**flags,passed=all(flags.values())))
    accepted=[a for a in d.ARMS if all(c['passed'] for c in checks if c['arm']==a)]
    dump(out/'adoption_decision.json',dict(accepted_candidates=accepted,checks=checks,operational_model_adopted=False,latency_verified=False))
    assert fitted==24 and all(sha(p)==digest for p,digest in protected.items())
    dump(out/'completion.json',dict(completed=True,HGB_fits=24,new_GAN_fits=0,original_sources_unchanged=True,outer_test_accessed=False,numeric_cap=d.retention.prior.daily.CAP,independent_validation_pending=True))
    print(pool[['n','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']].round(4).to_string(),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
