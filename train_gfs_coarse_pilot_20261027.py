"""One fixed-fold forecast contrast after all prescribed GFS dates are fetched."""
from pathlib import Path
import json,hashlib,sys,shutil
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import gfs_coarse_pilot_20261027 as gfs
import forecast_hourly_chem_20261027 as old
import run_forecast_retention_20261026 as oldrun

OUT=gfs.OUT
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def main():
    done=js(OUT/'download_run_complete.json');assert done['all_first_fold_dates_requested'] and done['complete_receipts']==done['requested_days']==781
    if (OUT/'training_completion.json').exists():raise FileExistsError('Already fitted; preserve previous run')
    assert sha(gfs.__file__)==js(OUT/'corrected_script_manifest.json')['corrected_script_sha256']
    previous=js(OUT/'protected_sources.json')
    for p,h in previous.items():
        if Path(p).resolve()==Path(gfs.__file__).resolve():assert sha(OUT/'pre_amendment_download_script.py')==h
        else:assert sha(p)==h
    requests=js(OUT/'requested_dates.json');assert done['requested_days']==len(requests)==781
    names=[f'GFS_{col}_{part}' for col in ['BLH','U10','V10','RH2','WS10','DI_forecast_hour_product'] for part in ['block1_mean','block2_mean','block3_mean','block4_mean','mean24']]
    rows=[];n_verified=0
    for req in requests:
        r=js(OUT/'day_receipts'/f"{req['target_date']}.json");assert r['target_date']==req['target_date']
        issue=pd.Timestamp(req['target_date'],tz='Asia/Shanghai');cycle=issue.tz_convert('UTC')-pd.Timedelta(hours=16)
        assert pd.Timestamp(r['cycle_utc'])==cycle and len(r['leads'])==4
        row=dict(date=req['target_date'],phase=req['phase'],gfs_available=bool(r['complete']))
        for e,lead in zip(r['leads'],gfs.LEADS):
            assert e['lead']==lead and pd.Timestamp(e['valid_utc'])==cycle+pd.Timedelta(hours=lead)
            assert pd.Timestamp(e['valid_utc']).tz_convert('Asia/Shanghai')<=pd.Timestamp(gfs.CAP,tz='Asia/Shanghai')
            if e['status']=='verified':
                f=OUT/e['file'];assert sha(f)==e['sha256'];assert pd.Timestamp(e['valid_local'])==pd.Timestamp(e['valid_utc'])
                n_verified+=1
        if r['complete']:
            assert set(r['features'])==set(names);row.update({n:r['features'][n] for n in names})
        else:row.update({n:np.nan for n in names})
        rows.append(row)
    weather=pd.DataFrame(rows);weather.to_csv(OUT/'gfs_features_by_target_date.csv',index=False)
    dates,pm,target,frame,sets,cal,hours,anchor,_=old.retention.load();cd,co=old.load_hourly();assert np.array_equal(dates,cd)
    co=pd.DataFrame([old.feature_row(co,i) for i in range(len(dates))]);base=old.feature_sets(co,sets['SHAPE'])['CHEM_REGION']
    lookup=weather.set_index('date');history=pd.DataFrame({'date':dates}).join(lookup,on='date');features=pd.concat([base,history[names]],axis=1)
    ready=cal.paired_input_available.to_numpy(bool);targetv=target.PM25_archived_mean.to_numpy(float)
    gready=history.gfs_available.fillna(False).to_numpy(bool)
    source=pd.to_datetime(cal.target_source_last);train=np.flatnonzero(ready&gready&np.isfinite(targetv)&cal.complete24_target.to_numpy()&(dates>=gfs.TRAIN_START)&(dates<=gfs.TRAIN_END)&(source<=pd.Timestamp('2018-02-21 23:00')))
    ev=np.flatnonzero((dates>=gfs.EVAL_START)&(dates<=gfs.EVAL_END));infer=ev[ready[ev]&gready[ev]]
    # Do not change predetermined procedure based on measured performance.
    if len(train)<100 or len(infer)<100:raise RuntimeError(f'Insufficient usable data, fixed threshold 100 each: train={len(train)}, inference={len(infer)}')
    fd=OUT/'fold_2018';fd.mkdir();np.save(fd/'training_ids.npy',train)
    target6=hours[train].reshape(-1,4,6).mean(axis=2);weight=anchor[train]**2/np.mean(anchor[train]**2)
    old_names=base.columns.tolist();modelsets={'NO_GFS':base,'WITH_GFS':features}
    ledger=[];records=[];hourly={};nfit=0
    for arm,x in modelsets.items():
        entries=[];heads=[]
        for k in range(4):
            m=oldrun.hgb()
            with threadpool_limits(limits=2):m.fit(x.iloc[train],target6[:,k]/anchor[train],sample_weight=weight)
            path=fd/f'{arm}_head{k}.joblib';joblib.dump(m,path);entries.append(dict(path=str(path),sha256=sha(path)));heads.append(m);nfit+=1
        with threadpool_limits(limits=2):p,h=old.retention.predict(heads,x.iloc[infer],anchor[infer],'RATIO_SHAPE')
        prediction=np.full(len(ev),np.nan);prediction[np.isin(ev,infer)]=p;traj=np.full((len(ev),24),np.nan);traj[np.isin(ev,infer)]=h;hourly[arm]=traj
        for i,v in zip(ev,prediction):records.append(dict(date=dates[i],arm=arm,reference_pm25=targetv[i],prediction=v,gfs_available=bool(gready[i]),pm_available=bool(ready[i]),evaluable=bool(gready[i] and ready[i] and np.isfinite(targetv[i])),complete24=bool(gready[i] and ready[i] and np.isfinite(targetv[i]) and cal.complete24_target.iloc[i]),preissue_anchor=anchor[i]))
        ledger.append(dict(arm=arm,columns=x.columns.tolist(),models=entries,training_ids_sha256=sha(fd/'training_ids.npy'),train_n=len(train)))
    assert nfit==8
    np.savez_compressed(fd/'hourly_trajectories.npz',dates=dates[ev],reference_hours=hours[ev],**hourly)
    pred=pd.DataFrame(records);pred.to_csv(OUT/'predictions.csv',index=False);dump(OUT/'fit_ledger.json',ledger)
    metrics=[];events=[]
    for arm,group in pred.groupby('arm'):
        group=group.sort_values('date')
        for scope,col in [('all_available','evaluable'),('complete24','complete24')]:
            mask=group[col].to_numpy(bool);p=group.prediction.to_numpy().copy();p[~mask]=np.nan
            m,es=old.retention.prior.daily.evaluate_calendar(group.date,group.reference_pm25,p,mask)
            metrics.append(dict(arm=arm,scope=scope,**m));events.extend(dict(arm=arm,scope=scope,**e) for e in es)
    met=pd.DataFrame(metrics);met.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(events).to_csv(OUT/'events.csv',index=False)
    m=met[met.scope=='all_available'].set_index('arm');a=m.loc['WITH_GFS'];b=m.loc['NO_GFS']
    flags=dict(all_gain2pct=bool(a.rmse_all<=.98*b.rmse_all),high_gain5pct=bool(a.rmse_high<=.95*b.rmse_high),ordinary_no_over1pct=bool(a.rmse_clean<=1.01*b.rmse_clean),misses_not_worse=bool(a.n_missed_events<=b.n_missed_events),false_not_worse=bool(a.n_false_predicted_events<=b.n_false_predicted_events),timing_not_worse=bool(a.matched_peak_time_mae<=b.matched_peak_time_mae))
    dump(OUT/'adoption_decision.json',dict(all_flags=flags,passed=all(flags.values()),operational_model_adopted=False,reason='single repeatedly-used development fold; publication latency unknown'))
    dump(OUT/'training_completion.json',dict(completed=True,HGB_fits=8,GAN_fits=0,old_models_refitted=False,original_model_files_unchanged=True,cap=gfs.CAP,
      train_dates=len(train),evaluation_calendar_dates=len(ev),inference_dates=len(infer),evaluation_reference_dates=int(pred[(pred.arm=='WITH_GFS')].evaluable.sum()),valid_GFS_lead_files=n_verified,independent_audit_pending=True))
    print(m[['n','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']].to_string(),flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
