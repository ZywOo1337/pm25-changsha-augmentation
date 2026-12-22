"""Independent GFS archive, fixed-cycle forecast and paired-model audit.

Only reads completed local raw cache; makes no network requests or model fits.
"""
from pathlib import Path
import json,hashlib,sys
from io import BytesIO
from datetime import timedelta,timezone
import numpy as np,pandas as pd,xarray as xr,joblib
from threadpoolctl import threadpool_limits
from audit_forecast_repair_20261024 import segment_metrics
from audit_forecast_retention_20261026 import event_rows,compare_scalar
import aligned_reference_pipeline_20261021 as ref

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/forecast_gfs_coarse_pilot_20261027'
PREV=ROOT/'outputs/forecast_hourly_chem_20261027';OLD=ROOT/'outputs/forecast_retention_20261026';TRAJ=ROOT/'outputs/forecast_trajectory_20261025'
LEADS=[15,24,33,42];NAMES=['BLH','U10','V10','RH2','WS10','DI_forecast_hour_product']
VARS=['Planetary_Boundary_Layer_Height_surface','u-component_of_wind_height_above_ground','v-component_of_wind_height_above_ground','Relative_humidity_height_above_ground']
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b,tol=1e-8):np.testing.assert_allclose(a,b,rtol=1e-12,atol=tol,equal_nan=True)

def raw_values(file,cycle,lead):
    valid=cycle+pd.Timedelta(hours=lead)
    # Check the temporal bound BEFORE accessing numerical data.
    assert valid.tz_convert('Asia/Shanghai')<=pd.Timestamp('2021-02-21 23:00',tz='Asia/Shanghai')
    with xr.open_dataset(file,engine='scipy') as ds:
        assert ds.attrs.get('Type_of_generating_process')=='Forecast'
        assert pd.Timestamp(ds.reftime.values,tz='UTC')==cycle
        rows=[]
        for var,unit,height in zip(VARS,['m','m/s','m/s','%'],[None,10,10,2]):
            da=ds[var];assert da.attrs.get('units')==unit
            time_names=[x for x in da.dims if x.startswith('time')];assert len(time_names)==1
            assert pd.Timestamp(da[time_names[0]].values[0],tz='UTC')==valid
            assert np.any(np.isclose(da.latitude.values,28.25)) and np.any(np.isclose(da.longitude.values,113.))
            da=da.sel(latitude=28.25,longitude=113.)
            h=[x for x in da.dims if x.startswith('height_above_ground')]
            if height is not None:assert len(h)==1;da=da.sel({h[0]:height})
            assert da.size==1 and np.isfinite(da.values).all();rows.append(float(da.values.item()))
        assert rows[0]>=0 and 0<=rows[3]<=100
        return rows

def forecast_features(values):
    # Explicit linear weights, independent of production np.interp.
    values=np.asarray(values);times=np.arange(17,41);hourly=np.empty((24,4))
    for i,h in enumerate(times):
        j=max(k for k in range(3) if LEADS[k]<=h);weight=(h-LEADS[j])/(LEADS[j+1]-LEADS[j])
        hourly[i]=values[j]*(1-weight)+values[j+1]*weight
    speed=np.sqrt(hourly[:,1]**2+hourly[:,2]**2);f=np.column_stack([hourly,speed,hourly[:,0]*speed]);d={}
    for k,name in enumerate(NAMES):
        for block in range(4):d[f'GFS_{name}_block{block+1}_mean']=float(np.mean(f[6*block:6*(block+1),k]))
        d[f'GFS_{name}_mean24']=float(np.mean(f[:,k]))
    return d

def main():
    completion=js(OUT/'training_completion.json');assert completion['completed']
    assert js(PREV/'independent_verification.json')['passed']
    protocol=js(OUT/'protocol_before_download.json');amend=js(OUT/'pre_fit_circuit_safety_amendment.json');policy=js(OUT/'pre_fit_final_missing_policy.json');done=js(OUT/'download_run_complete.json')
    assert protocol['leads']==LEADS and amend['model_fits_before_amendment']==0 and policy['model_fits_before_amendment']==0 and not policy['evaluation_scored_before_amendment']
    assert done['all_first_fold_dates_requested'] and done['complete_receipts']==done['requested_days']==781
    protected=js(OUT/'protected_sources.json')
    for p,h in protected.items():
        if Path(p).name=='gfs_coarse_pilot_20261027.py':assert sha(OUT/'pre_amendment_download_script.py')==h
        else:assert sha(p)==h
    req=js(OUT/'requested_dates.json');assert len(req)==781 and len({r['target_date'] for r in req})==781
    train_days=pd.date_range('2017-01-01','2018-02-20').strftime('%Y-%m-%d').tolist()
    eval_days=pd.date_range('2018-03-01','2019-02-28').strftime('%Y-%m-%d').tolist()
    assert [x['target_date'] for x in req]==train_days+eval_days
    saved=pd.read_csv(OUT/'gfs_features_by_target_date.csv',float_precision='round_trip');assert saved.date.tolist()==train_days+eval_days
    check_rows=[];rawcount=0;max_feature_diff=0.;available=[]
    for i,r in enumerate(req):
        day=pd.Timestamp(r['target_date']);issue=day.tz_localize('Asia/Shanghai').tz_convert('UTC');cycle=(day-pd.Timedelta(days=1)).tz_localize('UTC')
        assert issue-cycle==pd.Timedelta(hours=16) and pd.Timestamp(r['cycle_utc'])==cycle and pd.Timestamp(r['issue_utc'])==issue
        assert r['requested_leads']==LEADS;path=OUT/'day_receipts'/f'{r["target_date"]}.json'
        assert path.exists(), 'Final policy requires a complete terminal receipt for all 781 planned dates'
        row=js(path);assert row['target_date']==r['target_date'] and pd.Timestamp(row['cycle_utc'])==cycle and pd.Timestamp(row['issue_utc'])==issue
        vals=[];valid_flags=[]
        assert len(row['leads'])==4
        for entry,lead in zip(row['leads'],LEADS):
            assert entry['status'] in ['verified','failed'], 'Interrupted/unattempted leads cannot enter fitting'
            assert entry['lead']==lead and pd.Timestamp(entry['valid_utc'])==cycle+pd.Timedelta(hours=lead)
            assert pd.Timestamp(entry['valid_utc']).tz_convert('Asia/Shanghai')<=pd.Timestamp('2021-02-21 23:00',tz='Asia/Shanghai')
            valid=entry['status']=='verified';valid_flags.append(valid)
            if valid:
                path=OUT/entry['file'];assert sha(path)==entry['sha256'];v=raw_values(path,cycle,lead);close(v,entry['values'],0);vals.append(v);rawcount+=1
                assert pd.Timestamp(entry['valid_local'])==pd.Timestamp(entry['valid_utc'])
        ok=len(valid_flags)==4 and all(valid_flags);assert row['complete']==ok==bool(saved.gfs_available.iloc[i]);available.append(ok)
        if ok:
            actual=forecast_features(vals);assert set(actual)==set(row['features'])
            for k,v in actual.items():
                delta=abs(v-float(row['features'][k]));max_feature_diff=max(delta,max_feature_diff);assert delta<1e-8
                close(v,saved.loc[i,k]);check_rows.append(v)
        else:
            assert saved.loc[i,[x for x in saved if x.startswith('GFS_')]].isna().all()
    assert len(available)==781 and sum(available)==done['successful_days']
    names=[f'GFS_{name}_{part}' for name in NAMES for part in ['block1_mean','block2_mean','block3_mean','block4_mean','mean24']]
    with np.load(TRAJ/'future_label_audit.npz',allow_pickle=False) as z:
        dates=z['dates'];assert dates[-1]==ref.CAP and np.all(dates<=ref.CAP);hours=z['hourly_pm25'];target=z['daily_pm25'];complete=z['complete24']
    cal=pd.read_csv(OLD/'calendar_manifest.csv',float_precision='round_trip');assert cal.date.tolist()==dates.tolist()
    base=pd.read_csv(PREV/'features_CHEM_REGION.csv',float_precision='round_trip');anchor=cal.preissue_anchor.to_numpy(float);ready=cal.paired_input_available.to_numpy(bool)
    daily=pd.DataFrame({'date':dates}).join(saved.set_index('date'),on='date');gready=daily.gfs_available.fillna(False).to_numpy(bool)
    x={'NO_GFS':base,'WITH_GFS':pd.concat([base,daily[names]],axis=1)}
    source=pd.to_datetime(cal.target_source_last);tr=np.flatnonzero(ready&gready&np.isfinite(target)&complete&(dates>='2017-01-01')&(dates<='2018-02-20')&(source<=pd.Timestamp('2018-02-21 23:00')))
    fd=OUT/'fold_2018';np.testing.assert_array_equal(tr,np.load(fd/'training_ids.npy'));assert len(tr)>=100
    ev=np.flatnonzero((dates>='2018-03-01')&(dates<='2019-02-28'));infer=ev[ready[ev]&gready[ev]];assert len(infer)>=100
    blocks=np.column_stack([hours[tr,k:k+6].mean(1) for k in [0,6,12,18]]);weights=anchor[tr]**2/np.mean(anchor[tr]**2)
    pred=pd.read_csv(OUT/'predictions.csv',float_precision='round_trip');ledger=js(OUT/'fit_ledger.json');max_pred_diff=0.;modelcount=0;loaded_models={}
    with np.load(fd/'hourly_trajectories.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['dates'],dates[ev]);close(z['reference_hours'],hours[ev],0)
        for item in ledger:
            arm=item['arm'];features=x[arm];assert item['columns']==list(features.columns) and item['train_n']==len(tr) and item['training_ids_sha256']==sha(fd/'training_ids.npy')
            outcomes=[];models=[]
            for j,entry in enumerate(item['models']):
                assert sha(entry['path'])==entry['sha256'];model=joblib.load(entry['path']);modelcount+=1;models.append(model)
                assert list(model.feature_names_in_)==list(features.columns);close(model._baseline_prediction.item(),np.average(blocks[:,j]/anchor[tr],weights=weights))
                with threadpool_limits(limits=2):outcomes.append(np.maximum(model.predict(features.iloc[infer]),0)*anchor[infer])
            loaded_models[arm]=models
            trajectory=np.repeat(np.column_stack(outcomes),6,axis=1);whole=np.full((len(ev),24),np.nan);whole[ready[ev]&gready[ev]]=trajectory
            close(whole,z[arm]);g=pred[pred.arm==arm].sort_values('date');assert g.date.tolist()==dates[ev].tolist()
            close(g.reference_pm25,target[ev]);np.testing.assert_array_equal(g.gfs_available,gready[ev]);np.testing.assert_array_equal(g.pm_available,ready[ev])
            ok=ready[ev]&gready[ev]&np.isfinite(target[ev]);np.testing.assert_array_equal(g.evaluable,ok);np.testing.assert_array_equal(g.complete24,ok&complete[ev])
            np.testing.assert_array_equal(np.isfinite(g.prediction),ready[ev]&gready[ev]);diff=float(np.max(abs(g.loc[g.gfs_available&g.pm_available,'prediction']-trajectory.mean(1))));assert diff<1e-8;max_pred_diff=max(max_pred_diff,diff)
    assert modelcount==8
    # Reconstruct independently from archived histories, mutate only unavailable
    # observations; fixed-cycle GFS forecasts are held unchanged.
    from audit_forecast_trajectory_20261025 import independent_data
    from audit_forecast_hourly_chem_20261027 import independent_chem
    from audit_gate_future_mutation_20261027 import build
    idates,days,hourly,_,_,_,_,_,env=independent_data();cdates,stamps,chem=independent_chem()
    np.testing.assert_array_equal(idates,dates);np.testing.assert_array_equal(cdates,dates)
    mutations=0;skipped=[]
    for date in ['2018-03-01','2018-12-01','2019-02-28']:
        day=pd.Timestamp(date);i=int(np.flatnonzero(dates==date)[0])
        if not (ready[i] and gready[i]):skipped.append(date);continue
        oldanchor,base_row=build(day,hourly,chem,stamps,env);base_row=base_row[base.columns]
        close(oldanchor,anchor[i],0);close(base_row,base.iloc[[i]])
        wx=daily.loc[[i],names].reset_index(drop=True)
        baseline={'NO_GFS':base_row,'WITH_GFS':pd.concat([base_row.reset_index(drop=True),wx],axis=1)}
        def score(arm,feature,a):
            with threadpool_limits(limits=2):return np.array([max(m.predict(feature)[0],0)*a for m in loaded_models[arm]])
        original={arm:score(arm,xx,oldanchor) for arm,xx in baseline.items()}
        for fill in [np.nan,987654.321]:
            ph=hourly.copy();ph.loc[ph.index>day-pd.Timedelta(hours=3),:]=fill
            changed=chem.copy();changed[stamps>day-pd.Timedelta(hours=3)]=fill
            ed=env.copy();ed.loc[ed.index>=day-pd.Timedelta(days=1),:]=fill
            newanchor,newbase=build(day,ph,changed,stamps,ed);newbase=newbase[base.columns]
            close(newanchor,oldanchor,0);close(newbase,base_row)
            mutated={'NO_GFS':newbase,'WITH_GFS':pd.concat([newbase.reset_index(drop=True),wx],axis=1)}
            for arm in loaded_models:close(score(arm,mutated[arm],newanchor),original[arm],0)
            mutations+=1
    assert mutations>0, 'No fixed query has available inputs; cannot certify observed-data mutation independently'
    met=pd.read_csv(OUT/'metrics.csv',float_precision='round_trip');actual=pd.read_csv(OUT/'events.csv',float_precision='round_trip');expected=[];max_metric_diff=0.
    for row in met.to_dict('records'):
        g=pred[pred.arm==row['arm']].sort_values('date').rename(columns={'prediction':'predicted_pm25'});mask=g['evaluable' if row['scope']=='all_available' else 'complete24'].to_numpy(bool)
        for k,v in segment_metrics(g,mask).items():
            if k in row:
                compare_scalar(v,row[k])
                if v is not None and not isinstance(v,str) and np.isfinite(v):max_metric_diff=max(max_metric_diff,abs(float(v)-float(row[k])))
        expected.extend(dict(arm=row['arm'],scope=row['scope'],**e) for e in event_rows(g,mask))
    expected=pd.DataFrame(expected);sort=['arm','scope','observed_start','observed_end'];aa=actual.sort_values(sort).reset_index(drop=True);bb=expected.sort_values(sort).reset_index(drop=True)
    assert len(aa)==len(bb) and set(aa.columns)==set(bb.columns)
    for col in bb:
        for a,b in zip(bb[col],aa[col]):compare_scalar(a,b)
    a=met[(met.arm=='WITH_GFS')&(met.scope=='all_available')].iloc[0];b=met[(met.arm=='NO_GFS')&(met.scope=='all_available')].iloc[0]
    flags=dict(all_gain2pct=bool(a.rmse_all<=.98*b.rmse_all),high_gain5pct=bool(a.rmse_high<=.95*b.rmse_high),ordinary_no_over1pct=bool(a.rmse_clean<=1.01*b.rmse_clean),misses_not_worse=bool(a.n_missed_events<=b.n_missed_events),false_not_worse=bool(a.n_false_predicted_events<=b.n_false_predicted_events),timing_not_worse=bool(a.matched_peak_time_mae<=b.matched_peak_time_mae))
    decision=js(OUT/'adoption_decision.json');assert decision['all_flags']==flags and decision['passed']==all(flags.values()) and not decision['operational_model_adopted']
    result=dict(passed=True,all781_prescribed_date_receipts_terminal=True,gfs_days_available=int(sum(available)),gfs_days_missing=int(len(available)-sum(available)),raw_forecast_files_independently_reconstructed=rawcount,model_replays=modelcount,model_prediction_max_difference=max_pred_diff,feature_max_difference=max_feature_diff,training_n=len(tr),evaluable=int(pred[pred.arm=='WITH_GFS'].evaluable.sum()),daily_metric_groups=len(met),daily_metric_max_difference=max_metric_diff,event_rows=len(aa),preissue_history_independent_audit=js(PREV/'independent_verification.json')['passed'],future_observation_mutation_checks=mutations,mutation_queries_skipped_for_unavailable_GFS=skipped,numeric_cap_local='2021-02-21 23:00',operational_publication_verified=False,latency_assumed_hours=16,leads=LEADS,coarse_interpolation_hours=9,statistical_type_verified=False,spatial_representativeness_verified=False,limitations=['prior validation year repeatedly used','future GFS forecast valid times are model outputs not future observations','DI is 10m near-surface wind proxy','no new GAN or physical loss'])
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
