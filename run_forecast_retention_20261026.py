"""Fixed structural test: concentration leaves, state retention, linear ARX."""
from pathlib import Path
import json,hashlib,sys,shutil
import numpy as np
import pandas as pd
import sklearn,joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import forecast_retention_20261026 as d

def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def hgb():return HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=42)

def summarize(out,pred):
    metrics=[];events=[];peaks=[]
    for arm,g in pred.groupby('arm'):
        for fold,gf in [('pooled',g)]+list(g.groupby('fold')):
            gf=gf.sort_values('date')
            for scope,col in [('all_available','evaluable'),('complete24','complete24'),('common834','common834')]:
                mask=gf[col].to_numpy(bool);p=gf.predicted_pm25.to_numpy().copy();p[~mask]=np.nan
                m,ee=d.prior.daily.evaluate_calendar(gf.date,gf.reference_pm25,p,mask)
                key=dict(arm=arm,fold=str(fold),seed=42,scope=scope)
                metrics.append(dict(**key,**m));events.extend(dict(**key,**e) for e in ee)
        for anchor in d.prior.rec.ANCHORS:
            row=g[g.date==anchor].iloc[0];q=pd.Timestamp(anchor)
            w=g[g.date.between(str((q-pd.Timedelta(days=5)).date()),str((q+pd.Timedelta(days=5)).date()))&g.predicted_pm25.notna()]
            top=w.loc[w.predicted_pm25.idxmax()];known=bool(np.isfinite(row.reference_pm25))
            peaks.append(dict(arm=arm,anchor_date=anchor,reference_at_anchor=row.reference_pm25,prediction_at_anchor=row.predicted_pm25,
                window_max_prediction_date=top.date,window_max_prediction=top.predicted_pm25,
                window_max_offset_from_anchor_days=(pd.Timestamp(str(top.date))-q).days if known else np.nan,reference_anchor_available=known))
    met=pd.DataFrame(metrics);met.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(events).to_csv(out/'events.csv',index=False);pd.DataFrame(peaks).to_csv(out/'fixed_five_peaks.csv',index=False)
    pool=met[(met.fold=='pooled')&(met.scope=='all_available')].set_index('arm');checks=[]
    for arm in [a for a in d.ARMS if a!='PERSIST_6h']:
        for baseline in ['ENV_BLOCK6','PM_DAILY','OLD_PM3h']:
            a,b=pool.loc[arm],pool.loc[baseline]
            flags=dict(all_gain2pct=bool(a.rmse_all<=.98*b.rmse_all),high_gain5pct=bool(a.rmse_high<=.95*b.rmse_high),ordinary_no_over1pct=bool(a.rmse_clean<=1.01*b.rmse_clean),
                misses_not_worse=bool(a.n_missed_events<=b.n_missed_events),false_not_worse=bool(a.n_false_predicted_events<=b.n_false_predicted_events),timing_not_worse=bool(a.matched_peak_time_mae<=b.matched_peak_time_mae))
            fa=met[(met.arm==arm)&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
            fb=met[(met.arm==baseline)&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
            flags['no_fold_high_over5pct_worse']=bool((fa.rmse_high<=1.05*fb.rmse_high).all())
            checks.append(dict(arm=arm,baseline=baseline,**flags,passed=all(flags.values())))
    accepted=[a for a in d.ARMS if a!='PERSIST_6h' and all(c['passed'] for c in checks if c['arm']==a)]
    dump(out/'adoption_decision.json',dict(accepted_candidates=accepted,checks=checks,operational_model_adopted=False,latency_verified=False))
    return pool

def main():
    out=d.OUT;out.mkdir(exist_ok=False)
    protocol=dict(status='frozen_before_fitting',date='2026-10-26',numeric_cap=d.prior.daily.CAP,folds=d.prior.daily.FOLDS,
      purpose='Test whether fixed absolute-concentration leaves underestimate sustained extremes and whether a state-retention or linear-extrapolation structure helps. Training-only diagnostics, not validation selection, motivated this contrast.',
      task='At D00 issue forecast D01..D+1 00. PM history endsD-1 21:00; daily weather latestD-2. 3hPM/24hweather release and archive timezone unverified.',
      inputs='Same90 pre-issue ENV features asOct25. RAW unchanged; SHAPE divides concentration-valued PM features by pre-issue anchor, preserving counts/ages/NaNs. No new inference information.',
      anchor='max(5, local recent6hmean if>=4valid else last local24hvalue else any local168hmean else regional24hmean else anyregional168hmean else5). Exact timestamp gaps retained. All units ug/m3.',
      arms=dict(RATIO_RAW='4HGB heads fit future6hmean/anchor, original90features',RATIO_SHAPE='same4HGB heads and targets with concentration features normalized by anchor',LINEAR_ARX='SimpleImputer(trainingmedian+indicator,keepempty)+StandardScaler+Ridge(alpha100),joint4future6hmeans',PERSIST_6h='Fourblocks all equal observable anchor; no fits'),
      retention_loss='sample_weight=anchor^2/mean_training(anchor^2). Then sum w*(q-y/anchor)^2 is constant times raw-concentration SSE. This is NOT extra high-pollution weighting in raw-error units. Fixed L2 numeric scale is not an exactly invariant reparameterization.',
      models='HGB200/lr.05/leaves15/L2=1/no early stop/seed42. LinearRidge alpha100 fixed, no hyperparameter search.',
      training='Exactly samecomplete24 cohort asOct25 for ALL fittedarms, 772/1058/1352, no new/old generatedbank. Fitted training targets only.',
      baselines='Reused frozenOct25 ENV_BLOCK6,PM_BLOCK6,PM_DAILY,OLD_PM3h; identical prediction date keys and labels, never refit.',
      evaluation='all1036 primary; complete24 904 and common834 sensitivity; preserve1089calendar and unknown references; equalmeanALL24h independent of reference valid-hour mask.',
      acceptance='Candidate must meet pooledall>=2% andhigh>=5%improvement,ordinary<=1%worse,miss/false/matchedtimingno worse andno foldhigh>5%worse against ALL ENV_BLOCK6,PM_DAILY,OLD_PM3h; fixed5peaks allreported. No automatic operational adoption.',
      new_fits=dict(HGB=24,multioutput_Ridge=3,GAN=0),physics='HistoricalDI/RI inputs only; separate matched-context joint-clip GAN experiment, not these structural fits. RI proxy notconservation; no future measured weather.',
      limits=['Repeateddevelopmentyears; not independent test','Traininghighanchors>=200 only4-6daysperfold and mostlydecay','2019-09-21no reference; never reconstructed','WeatherupstreamCTGANunknown','No observationsafter2021-02-21'],
      references=['https://proceedings.mlr.press/v32/taieb14.html'],runtime=dict(python=sys.executable,numpy=np.__version__,sklearn=sklearn.__version__))
    dump(out/'protocol_before_training.json',protocol)
    paths=[Path(__file__),Path(d.__file__),Path(d.prior.__file__),Path(d.prior.rec.__file__),Path(d.prior.daily.__file__),d.prior.rec.SRC,
      d.prior.OUT/'protocol_before_training.json',d.prior.OUT/'fit_ledger.json',d.prior.OUT/'predictions_full_calendar.csv',d.prior.OUT/'independent_verification.json']
    paths+=list(d.prior.OUT.glob('fold_*/*joblib'))
    paths += [d.prior.daily.prior.REF/f'{c}.csv' for c in d.prior.daily.prior.CITIES]+[d.prior.daily.prior.OLD/'长沙.csv']
    protected={str(p):sha(p) for p in paths};dump(out/'protected_sources.json',protected)
    snap=out/'code_snapshot';snap.mkdir()
    for p in paths:
        if p.suffix=='.py':shutil.copy2(p,snap/p.name)
    dates,pm,target,frame,sets,cal,hours,anchor,asource=d.load();y=target.PM25_archived_mean.to_numpy(float)
    ready=cal.paired_input_available.to_numpy(bool)
    cal=cal.copy();cal['preissue_anchor']=anchor;cal['anchor_source']=asource;cal.to_csv(out/'calendar_manifest.csv',index=False)
    for k,x in sets.items():x.to_csv(out/f'features_{k}.csv',index=False)
    dump(out/'feature_sets.json',{k:list(x.columns) for k,x in sets.items()})
    queries=sorted(set(np.linspace(9,len(dates)-1,9,dtype=int).tolist()+[int(np.flatnonzero(dates==a)[0]) for a in d.prior.rec.ANCHORS]))
    for i in queries:
        for fill in [np.nan,987654.321]:
            changed=pm.copy();changed[i*24-2:]=fill
            assert d.anchor_row(changed,i)==(anchor[i],asource[i])
            row=d.prior.rec.feature_row(changed,i,3)[0]
            np.testing.assert_allclose(list(row.values()),sets['RAW'].iloc[i,:69],rtol=0,atol=0,equal_nan=True)
    dump(out/'causality_checks.json',dict(passed=True,queries=len(queries)*2,source_after_issue_minus3h_never_changes_anchor_or_PM_features=True,target_masks_never_enter_prediction=True))
    records=[];ledger=[];fitted=0;hourmetrics=[]
    for name,cut,start,stop in d.prior.daily.FOLDS:
        fd=out/f'fold_{name}';fd.mkdir()
        tr=np.flatnonzero(ready&np.isfinite(y)&cal.complete24_target.to_numpy()&(dates<=cut)&(pd.to_datetime(cal.target_source_last)<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        oldtr=np.load(d.prior.OUT/f'fold_{name}'/'training_calendar_ids.npy');np.testing.assert_array_equal(tr,oldtr)
        ev=np.flatnonzero((dates>=start)&(dates<=stop));inf=ev[ready[ev]]
        np.save(fd/'training_calendar_ids.npy',tr)
        labels=hours[tr].reshape(-1,4,6).mean(axis=2);weights=anchor[tr]**2/np.mean(anchor[tr]**2)
        np.savez_compressed(fd/'training_supervision.npz',calendar_ids=tr,anchor=anchor[tr],future_block_means=labels,ratio_target=labels/anchor[tr,None],ratio_weights=weights)
        # Algebra check uses arbitrary candidate ratios, not predictions or validation.
        q=np.linspace(.1,2.,len(tr))[:,None]+np.arange(4)[None,:]*.01
        np.testing.assert_allclose(np.sum(weights[:,None]*(q-labels/anchor[tr,None])**2)*np.mean(anchor[tr]**2),np.sum((anchor[tr,None]*q-labels)**2),rtol=1e-13)
        trajectories={}
        for arm in d.ARMS:
            family='SHAPE' if arm=='RATIO_SHAPE' else 'RAW';x=sets[family];models=[];entries=[]
            if arm.startswith('RATIO'):
                for j in range(4):
                    m=hgb()
                    with threadpool_limits(limits=2):m.fit(x.iloc[tr],labels[:,j]/anchor[tr],sample_weight=weights)
                    mp=fd/f'{arm}_head{j}.joblib';joblib.dump(m,mp);models.append(m);entries.append(dict(path=str(mp),sha256=sha(mp)));fitted+=1
            elif arm=='LINEAR_ARX':
                m=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),Ridge(alpha=100.))
                with threadpool_limits(limits=2):m.fit(x.iloc[tr],labels)
                mp=fd/f'{arm}.joblib';joblib.dump(m,mp);models.append(m);entries.append(dict(path=str(mp),sha256=sha(mp)));fitted+=1
            with threadpool_limits(limits=2):p,th=d.predict(models,x.iloc[inf],anchor[inf],arm)
            whole=np.full(len(ev),np.nan);whole[ready[ev]]=p;hourwhole=np.full((len(ev),24),np.nan);hourwhole[ready[ev]]=th;trajectories[arm]=hourwhole
            ledger.append(dict(fold=name,arm=arm,seed=42,family=family,columns=list(x.columns),models=entries,training_n=len(tr),training_ids_sha256=sha(fd/'training_calendar_ids.npy')))
            records.extend(dict(fold=name,arm=arm,seed=42,date=str(dates[j]),reference_pm25=float(y[j]),predicted_pm25=float(pp),input_available=bool(ready[j]),evaluable=bool(cal.paired_evaluable.iloc[j]),complete24=bool(cal.paired_evaluable.iloc[j]&cal.complete24_target.iloc[j]),common834=bool(cal.paired_evaluable.iloc[j]&cal.old834_evaluable.iloc[j]),preissue_anchor=anchor[j]) for j,pp in zip(ev,whole))
            for scope,mask in [('all_available',cal.paired_evaluable.iloc[ev].to_numpy()),('complete24',(cal.paired_evaluable&cal.complete24_target).iloc[ev].to_numpy())]:
                valid=np.isfinite(hours[ev])&np.isfinite(hourwhole)&mask[:,None]
                for h in range(24):
                    ok=valid[:,h];err=hourwhole[ok,h]-hours[ev[ok],h]
                    hourmetrics.append(dict(fold=name,arm=arm,scope=scope,horizon=h+1,n=int(ok.sum()),rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean())))
            print(f'Completed {name} {arm}; fitted estimators={fitted}',flush=True)
        np.savez_compressed(fd/'predicted_hour_trajectories.npz',dates=dates[ev],reference_hours=hours[ev],**trajectories)
        pd.DataFrame(records).to_csv(out/'predictions_partial.csv',index=False);dump(out/'fit_ledger_partial.json',ledger)
    pred=pd.DataFrame(records);old=pd.read_csv(d.prior.OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    old=old[old.arm.isin(['ENV_BLOCK6','PM_BLOCK6','PM_DAILY','OLD_PM3h'])].copy();old['preissue_anchor']=old.date.map(dict(zip(dates,anchor)))
    pred=pd.concat([pred,old[pred.columns]],ignore_index=True);pred.to_csv(out/'predictions_full_calendar.csv',index=False)
    dump(out/'fit_ledger.json',ledger);pd.DataFrame(hourmetrics).to_csv(out/'hourly_metrics.csv',index=False)
    pool=summarize(out,pred)
    assert fitted==27 and all(sha(p)==digest for p,digest in protected.items())
    dump(out/'completion.json',dict(completed=True,HGB_fits=24,multioutput_Ridge_fits=3,new_GAN_fits=0,original_sources_unchanged=True,outer_test_accessed=False,numeric_cap=d.prior.daily.CAP,independent_validation_pending=True))
    print(pool[['n','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']].round(4).to_string(),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
