"""Frozen direct-day versus independent multi-horizon head experiment."""
from pathlib import Path
import json,sys,hashlib,shutil
import numpy as np
import pandas as pd
import sklearn,joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import forecast_trajectory_20261025 as d

def dump(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def model():return HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=42)

def main():
    out=d.OUT;out.mkdir(exist_ok=False)
    protocol=dict(status='frozen_before_fitting',date='2026-10-25',numeric_cap=d.daily.CAP,
      task='D00 issue next24h dailyPM, archived target stampsD01..D+1 00',
      hypothesis='Independent horizon models and equal averaging may change finite-model bias/variance relative to direct daily training. No extra inference information is created; not joint dependency learning.',
      delays=dict(hourly_PM_hours=3,daily_environment_hours=24),availability='3hPM and24h daily release delays are assumptions; operational delay/timezone not certified',
      inputs='Same frozen69 pre-issue hourlyPM features from3cities; ENV adds21 historical DI/RI/NO2/MDA8/BLH/WS/RH lag2,lag3,andmeanlag2to8; no season/calendar added',
      outputs=d.ARMS,model='FixedHGB200/lr.05/leaves15/L2=1/no early stop/seed42',
      training='ALL new arms same pairedinput dates, finite daily reference, COMPLETE24 futurePM labels, unchanged fold cutoff and target source cutoff. Futurehours are supervised labels only.',
      folds=d.daily.FOLDS,new_HGB_fits=102,new_GAN_fits=0,
      forecast='Predict all24h equally (4blocks repeated6each or24heads); clip each component nonnegative before fixed equalmean; no target validhourmask used for averaging. Daily-only repeats its scalar for diagnostic references, not an hourly model.',
      evaluation='Same full1036 reference dates primary, complete24target904 sensitivity, oldcommon834 sensitivity; full1089calendar retained. Future completeness never conditions inference. Known-hour masks used only to score hourly errors.',
      baselines='New PM_DAILY matched complete training cohort; OLD_PM3h trained on allvalid daily labels, frozenmodel/predictions reused, not retrained',
      adoption='Each candidate improves pooledallRMSE>=2% andhigh>=5%,ordinary<=1%worse,missed/false/matchedtiming no worse against BOTH PM_DAILY and OLD_PM3h on all1036; nofoldhigh>5%worse against either. All results retained; no seed selection.',
      physics='ENV represents historical DI/RI proxies, not physical constraints. Weather upstream CTGAN scope unverified. RI=NO2daily+MDA8 mixed-operator proxy, not conservation. This diagnoses trajectory before new matched-context GAN; oldGANbanks are incompatible and NOT reused.',
      limits=['Repeateddevelopmentyears, not independent test','Source reference not officialcertified daily','No future weather forecast','2019-09-21 lacksreference andisnotfilled','No targetdaypollution orenvironment inputs','Hour models not claimed novel'],
      references=['https://doi.org/10.1016/j.atmosres.2024.107459'],
      runtime=dict(python=sys.executable,sklearn=sklearn.__version__,numpy=np.__version__))
    dump(out/'protocol_before_training.json',protocol)
    paths=[Path(__file__),Path(d.__file__),Path(d.rec.__file__),Path(d.daily.__file__),Path(d.daily.prior.__file__),d.rec.SRC,
      d.OLD/'features_PM_history_3h.csv',d.OLD/'calendar_manifest.csv',d.OLD/'predictions_full_calendar.csv',d.OLD/'fit_ledger.json',d.OLD/'independent_verification.json']
    paths += [d.daily.prior.REF/f'{c}.csv' for c in d.daily.prior.CITIES]+[d.daily.prior.OLD/'长沙.csv']
    paths += list(d.OLD.glob('fold_*/PM_history_3h.joblib'))
    protected={str(p):sha(p) for p in paths};dump(out/'protected_sources.json',protected)
    snap=out/'code_snapshot';snap.mkdir()
    for p in paths:
        if p.suffix=='.py':shutil.copy2(p,snap/p.name)
    dates,pm,targets,frame,sets,cal,yy24=d.load();y=targets.PM25_archived_mean.to_numpy(float)
    cal.to_csv(out/'calendar_manifest.csv',index=False)
    np.savez_compressed(out/'future_label_audit.npz',dates=dates,hourly_pm25=yy24,daily_pm25=y,complete24=cal.complete24_target.to_numpy())
    dump(out/'feature_sets.json',{k:list(v.columns) for k,v in sets.items()})
    for k,v in sets.items():v.to_csv(out/f'features_{k}.csv',index=False)
    ready=cal.paired_input_available.to_numpy(bool)
    queries=sorted(set(np.linspace(9,len(dates)-1,7,dtype=int).tolist()+[int(np.flatnonzero(dates==a)[0]) for a in d.rec.ANCHORS]))
    for i in queries:
        # Hide ALL unavailable PM hours and ALL daily values more recent than lag2.
        altered=pm.copy();altered[i*24-2:]=987654.321
        z=d.rec.feature_row(altered,i,3)[0]
        np.testing.assert_allclose(list(z.values()),sets['PM'].iloc[i],rtol=0,atol=0,equal_nan=True)
        f=frame.copy();f.loc[i-1:,d.daily.FULL+d.daily.NEIGH]=987654.321
        np.testing.assert_allclose(d.environment_inputs(f).iloc[i],d.environment_inputs(frame).iloc[i],rtol=0,atol=0,equal_nan=True)
    dump(out/'causality_checks.json',dict(passed=True,query_dates=[str(dates[i]) for i in queries],unavailable_PM_and_daily_values_never_change_features=True,future_reference_mask_never_used_at_inference=True))
    records=[];ledger=[];availability=[];fits=0;hourmetrics=[]
    for fold in d.daily.FOLDS:
        name,cut,start,stop=fold;fd=out/f'fold_{name}';fd.mkdir()
        src=pd.to_datetime(cal.target_source_last)
        tr=np.flatnonzero(ready&np.isfinite(y)&cal.complete24_target.to_numpy()&(dates<=cut)&(src<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        ev=np.flatnonzero((dates>=start)&(dates<=stop));inf=ev[ready[ev]]
        expected={'2018':772,'2019':1058,'2020':1352};assert len(tr)==expected[name]
        assert np.isfinite(yy24[tr]).all();np.testing.assert_allclose(yy24[tr].mean(1),y[tr],atol=1e-12,rtol=0)
        np.save(fd/'training_calendar_ids.npy',tr)
        pd.DataFrame(dict(date=dates[tr],calendar_id=tr,daily_target=y[tr],source_last=cal.target_source_last.iloc[tr])).to_csv(fd/'training_manifest.csv',index=False)
        availability.append(dict(fold=name,n_train=len(tr),calendar_n=len(ev),evaluable=int(cal.paired_evaluable.iloc[ev].sum()),complete24_eval=int((cal.paired_evaluable&cal.complete24_target).iloc[ev].sum())))
        trajectories={}
        for arm,(family,width) in d.ARMS.items():
            x=sets[family];labels=d.make_model_targets(yy24[tr],width);models=[];paths=[]
            for j in range(labels.shape[1]):
                m=model()
                with threadpool_limits(limits=2):m.fit(x.iloc[tr],labels[:,j])
                path=fd/f'{arm}_head{j:02d}.joblib';joblib.dump(m,path);models.append(m);paths.append(dict(path=str(path),sha256=sha(path)));fits+=1
            with threadpool_limits(limits=2):p,trajectory=d.predict_components(models,x.iloc[inf],width)
            whole=np.full(len(ev),np.nan);whole[np.isin(ev,inf)]=p
            th=np.full((len(ev),24),np.nan);th[np.isin(ev,inf)]=trajectory;trajectories[arm]=th
            ledger.append(dict(fold=name,arm=arm,seed=42,family=family,width=width,columns=list(x.columns),models=paths,training_n=len(tr),training_ids_sha256=sha(fd/'training_calendar_ids.npy')))
            records.extend(dict(fold=name,arm=arm,seed=42,date=str(dates[j]),reference_pm25=float(y[j]),predicted_pm25=float(pp),
               input_available=bool(ready[j]),evaluable=bool(cal.paired_evaluable.iloc[j]),complete24=bool(cal.paired_evaluable.iloc[j] and cal.complete24_target.iloc[j]),
               common834=bool(cal.paired_evaluable.iloc[j] and cal.old834_evaluable.iloc[j]),reference_hours=int(cal.future_hours_available.iloc[j])) for j,pp in zip(ev,whole))
            for scope,mask in [('all_available',cal.paired_evaluable.iloc[ev].to_numpy()),('complete24',(cal.paired_evaluable&cal.complete24_target).iloc[ev].to_numpy())]:
                valid=np.isfinite(yy24[ev])&np.isfinite(th)&mask[:,None]
                for h in range(24):
                    ok=valid[:,h]
                    if ok.any():hourmetrics.append(dict(fold=name,arm=arm,scope=scope,horizon=h+1,n=int(ok.sum()),rmse=float(np.sqrt(np.mean((th[ok,h]-yy24[ev[ok],h])**2))),bias=float(np.mean(th[ok,h]-yy24[ev[ok],h]))))
            print(f'Completed {name} {arm}, {len(models)} heads, totalfits={fits}',flush=True)
        np.savez_compressed(fd/'predicted_hour_trajectories.npz',dates=dates[ev],reference_hours=yy24[ev],**trajectories)
        pd.DataFrame(records).to_csv(out/'predictions_partial.csv',index=False)
        dump(out/'fit_ledger_partial.json',ledger)
    assert fits==102
    pred=pd.DataFrame(records)
    old=pd.read_csv(d.OLD/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    old=old[old.arm=='PM_history_3h'].copy();old['arm']='OLD_PM3h';old['evaluable']=old.paired_evaluable
    cc=dict(zip(dates,cal.complete24_target));old['complete24']=old.evaluable&old.date.map(cc)
    old['reference_hours']=old.date.map(dict(zip(dates,cal.future_hours_available)))
    pred=pd.concat([pred,old[pred.columns]],ignore_index=True)
    pred.to_csv(out/'predictions_full_calendar.csv',index=False)
    dump(out/'fit_ledger.json',ledger);pd.DataFrame(availability).to_csv(out/'availability.csv',index=False)
    pd.DataFrame(hourmetrics).to_csv(out/'hourly_metrics.csv',index=False)
    metric=[];events=[];peaks=[]
    for arm,g in pred.groupby('arm'):
        for name,gf in [('pooled',g)]+list(g.groupby('fold')):
            gf=gf.sort_values('date')
            for scope,col in [('all_available','evaluable'),('complete24','complete24'),('common834','common834')]:
                ok=gf[col].to_numpy(bool);p=gf.predicted_pm25.to_numpy().copy();p[~ok]=np.nan
                m,ee=d.daily.evaluate_calendar(gf.date,gf.reference_pm25,p,ok)
                key=dict(fold=str(name),arm=arm,seed=42,scope=scope)
                metric.append(dict(**key,**m));events.extend(dict(**key,**e) for e in ee)
        for anchor in d.rec.ANCHORS:
            row=g[g.date==anchor].iloc[0];lo=str((pd.Timestamp(anchor)-pd.Timedelta(days=5)).date());hi=str((pd.Timestamp(anchor)+pd.Timedelta(days=5)).date())
            w=g[g.date.between(lo,hi)&g.predicted_pm25.notna()];top=w.loc[w.predicted_pm25.idxmax()];known=np.isfinite(row.reference_pm25)
            peaks.append(dict(arm=arm,seed=42,anchor_date=anchor,reference_at_anchor=row.reference_pm25,prediction_at_anchor=row.predicted_pm25,
               window_max_prediction_date=str(top.date),window_max_prediction=top.predicted_pm25,
               window_max_offset_from_anchor_days=(pd.Timestamp(str(top.date))-pd.Timestamp(anchor)).days if known else np.nan,
               reference_anchor_available=bool(known),definition='Fixed +/-5day diagnostic, not event matching; no offset if anchor reference unavailable'))
    met=pd.DataFrame(metric);met.to_csv(out/'metrics.csv',index=False);pd.DataFrame(events).to_csv(out/'events.csv',index=False);pd.DataFrame(peaks).to_csv(out/'fixed_five_peaks.csv',index=False)
    checks=[];pool=met[(met.fold=='pooled')&(met.scope=='all_available')].set_index('arm')
    for arm in [a for a in d.ARMS if a!='PM_DAILY']:
        for baseline in ['PM_DAILY','OLD_PM3h']:
            a,b=pool.loc[arm],pool.loc[baseline]
            flags=dict(all_gain2pct=bool(a.rmse_all<=.98*b.rmse_all),high_gain5pct=bool(a.rmse_high<=.95*b.rmse_high),
                ordinary_no_over1pct=bool(a.rmse_clean<=1.01*b.rmse_clean),misses_not_worse=bool(a.n_missed_events<=b.n_missed_events),
                false_not_worse=bool(a.n_false_predicted_events<=b.n_false_predicted_events),timing_not_worse=bool(a.matched_peak_time_mae<=b.matched_peak_time_mae))
            fa=met[(met.arm==arm)&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
            fb=met[(met.arm==baseline)&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
            flags['no_fold_high_over5pct_worse']=bool((fa.rmse_high<=1.05*fb.rmse_high).all())
            checks.append(dict(arm=arm,baseline=baseline,**flags,passed=all(flags.values())))
    accepted=[a for a in d.ARMS if a!='PM_DAILY' and all(r['passed'] for r in checks if r['arm']==a)]
    dump(out/'adoption_decision.json',dict(accepted_candidates=accepted,checks=checks,operational_model_adopted=False,reason='3h availability unverified; development-only conditional comparisons'))
    assert all(sha(p)==h for p,h in protected.items())
    dump(out/'completion.json',dict(completed=True,HGB_fits=fits,GAN_fits=0,old_GAN_banks_reused=0,seed=42,original_sources_unchanged=True,
       outer_test_accessed=False,numeric_cap=d.daily.CAP,new_training_cohorts=[772,1058,1352],independent_validation_pending=True))
    print(pool[['n','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']].round(4).to_string())

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
