"""Independent time-indexed chemical features, model replay, scores and events."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import aligned_reference_pipeline_20261021 as ref
import forecast_hourly_chem_20261027 as production
from audit_forecast_trajectory_20261025 import independent_data,independent_environment
from audit_forecast_retention_20261026 import anchor_from_clock,explicit_concentration_columns,event_rows,compare_scalar
from audit_forecast_repair_20261024 import segment_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_hourly_chem_20261027'
OLD=ROOT/'outputs/forecast_retention_20261026'
SOURCE=ROOT/'diagnostics/daily_provenance_20261021/source_arrays.npz'
ARMS=['CHEM_LOCAL','CHEM_REGION'];BASELINES=['RATIO_SHAPE','ENV_BLOCK6']
ANCHORS=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']

def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b,tol=1e-8):np.testing.assert_allclose(a,b,atol=tol,rtol=1e-12,equal_nan=True)

def independent_chem():
    with np.load(SOURCE,allow_pickle=False) as z:
        dates=z['dates'];assert dates[-1]==ref.CAP and np.all(dates<=ref.CAP)
        assert z['cities'].tolist()==ref.CITIES
        fields=z['fields'].tolist();h=z['hourly']; assert h.shape[0]==len(dates)
        values=h[:,:,:,[fields.index('NO2'),fields.index('O3_8h')]].reshape(-1,3,2)
    stamps=pd.date_range(str(dates[0]),periods=len(values),freq='h')
    assert stamps[-1]==pd.Timestamp(ref.CAP)+pd.Timedelta(hours=23)
    return dates,stamps,values

def chem_from_clock(stamps,values,day):
    finish=day-pd.Timedelta(hours=3);start=finish-pd.Timedelta(hours=23)
    # Do not compress missing hours or retain partial archive-boundary window.
    if start<stamps[0] or finish>stamps[-1]:window=np.full((24,3,2),np.nan)
    else:
        frame=pd.DataFrame(values.reshape(len(stamps),6),index=stamps)
        window=frame.reindex(pd.date_range(start,finish,freq='h')).to_numpy().reshape(24,3,2)
    result={}
    for c,city in enumerate(['CS','XT','ZZ']):
        for f,field in enumerate(['NO2','O3_8h']):
            b=window[:,c,f];r=b[-6:];q=b[-12:-6]
            mean=lambda v,k:float(v[np.isfinite(v)].mean()) if np.isfinite(v).sum()>=k else np.nan
            m=mean(r,4);previous=mean(q,4);valid=np.flatnonzero(np.isfinite(b))
            prefix=f'{city}_{field}_hist_'
            result[prefix+'mean6']=m;result[prefix+'mean24']=mean(b,20);result[prefix+'delta6']=m-previous
            result[prefix+'count6']=int(np.isfinite(r).sum());result[prefix+'count24']=int(np.isfinite(b).sum())
            result[prefix+'last_age']=float((day-(start+pd.Timedelta(hours=int(valid[-1]))))/pd.Timedelta(hours=1)) if len(valid) else np.nan
    return result

def main():
    assert js(OUT/'completion.json')['completed'] and js(OLD/'independent_verification.json')['passed']
    protected=js(OUT/'protected_sources.json');assert all(sha(p)==v for p,v in protected.items())
    dates,days,hourly,labels,target,complete,pm_features,paired,daily=independent_data()
    chem_dates,stamps,chem_values=independent_chem();np.testing.assert_array_equal(chem_dates,dates)
    raw=pd.concat([pm_features,independent_environment(days,daily)],axis=1)
    anchors=[anchor_from_clock(hourly,day) for day in days];a=np.array([p[0] for p in anchors]);shape=raw.copy()
    normalized=explicit_concentration_columns();assert len(normalized)==45
    for c in normalized:shape[c]=raw[c].to_numpy()/a
    reference_rows=[chem_from_clock(stamps,chem_values,day) for day in days]
    chem=pd.DataFrame(reference_rows);assert chem.shape==(len(dates),36)
    local=[c for c in chem if c.startswith('CS_')]
    sets={'CHEM_LOCAL':pd.concat([shape,chem[local]],axis=1),'CHEM_REGION':pd.concat([shape,chem],axis=1)}
    cols=js(OUT/'feature_sets.json');saved_chem=pd.read_csv(OUT/'hourly_chem_features.csv',float_precision='round_trip')
    assert saved_chem.columns.tolist()==chem.columns.tolist();close(saved_chem,chem)
    np.testing.assert_array_equal(np.isnan(saved_chem),np.isnan(chem))
    max_diff=0.
    for arm,x in sets.items():
        saved=pd.read_csv(OUT/f'features_{arm}.csv',float_precision='round_trip');assert cols[arm]==list(x.columns)==list(saved.columns)
        close(saved,x);np.testing.assert_array_equal(np.isnan(saved),np.isnan(x))
        v=np.isfinite(x.to_numpy());max_diff=max(max_diff,float(np.max(abs(saved.to_numpy()[v]-x.to_numpy()[v]))))
    cal=pd.read_csv(OUT/'calendar_manifest.csv',float_precision='round_trip');oldcal=pd.read_csv(OLD/'calendar_manifest.csv',float_precision='round_trip')
    assert cal.date.tolist()==dates.tolist();np.testing.assert_array_equal(cal.paired_input_available,paired)
    evaluable=paired&np.isfinite(target);np.testing.assert_array_equal(cal.paired_evaluable,evaluable)
    queries=sorted(set(np.flatnonzero(paired)[np.linspace(0,paired.sum()-1,9,dtype=int)].tolist()+[int(np.flatnonzero(dates==s)[0]) for s in ANCHORS]));mutations=0
    for i in queries:
        finish=days[i]-pd.Timedelta(hours=3)
        for fill in [np.nan,987654.321]:
            changed=chem_values.copy();changed[stamps>finish]=fill
            expected=chem_from_clock(stamps,changed,days[i]);actual=production.feature_row(changed,i)
            close(list(expected.values()),chem.iloc[i]);close(list(actual.values()),chem.iloc[i]);mutations+=1
    # An internal missing hour remains at its original timestamp and reduces counts.
    i=queries[-1];changed=chem_values.copy();j=stamps.get_loc(days[i]-pd.Timedelta(hours=8));changed[j,0,0]=np.nan
    close(list(chem_from_clock(stamps,changed,days[i]).values()),list(production.feature_row(changed,i).values()))
    ledger=js(OUT/'fit_ledger.json');assert len(ledger)==6
    pred=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    previous=pd.read_csv(OLD/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    hourmet=pd.read_csv(OUT/'hourly_metrics.csv',dtype={'fold':str},float_precision='round_trip')
    models=0;max_pred_diff=0.;hours_count=0;train_info=[]
    for name,cut,start,stop in ref.FOLDS:
        src=days+pd.Timedelta(hours=24)
        tr=np.flatnonzero(paired&np.isfinite(target)&complete&(dates<=cut)&(src<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        fd=OUT/f'fold_{name}';np.testing.assert_array_equal(tr,np.load(fd/'training_calendar_ids.npy'));np.testing.assert_array_equal(tr,np.load(OLD/f'fold_{name}/training_calendar_ids.npy'))
        assert len(tr)=={'2018':772,'2019':1058,'2020':1352}[name]
        block=np.column_stack([labels[tr,k:k+6].mean(axis=1) for k in [0,6,12,18]]);weight=a[tr]**2/np.mean(a[tr]**2)
        ev=np.flatnonzero((dates>=start)&(dates<=stop));infer=ev[paired[ev]]
        train_info.append(dict(fold=name,n_train=len(tr),latest_training_label=str(dates[tr[-1]]),latest_target_source=str(src[tr[-1]])))
        with np.load(fd/'predicted_hour_trajectories.npz',allow_pickle=False) as z:
            assert z['dates'].tolist()==dates[ev].tolist();close(z['reference_hours'],labels[ev],0)
            for item in [x for x in ledger if x['fold']==name]:
                arm=item['arm'];assert arm in ARMS and item['columns']==cols[arm] and item['training_n']==len(tr) and item['training_ids_sha256']==sha(fd/'training_calendar_ids.npy') and len(item['models'])==4
                components=[]
                for k,entry in enumerate(item['models']):
                    assert Path(entry['path']).parent==fd and sha(entry['path'])==entry['sha256'];m=joblib.load(entry['path']);models+=1
                    assert list(m.feature_names_in_)==cols[arm]
                    params=m.get_params();assert params['max_iter']==200 and params['learning_rate']==.05 and params['max_leaf_nodes']==15 and params['l2_regularization']==1 and params['early_stopping'] is False and params['random_state']==42
                    close(m._baseline_prediction.item(),np.average(block[:,k]/a[tr],weights=weight))
                    with threadpool_limits(limits=2):components.append(np.maximum(m.predict(sets[arm].iloc[infer]),0))
                trajectory=np.repeat(np.column_stack(components)*a[infer,None],6,axis=1);whole=np.full((len(ev),24),np.nan);whole[paired[ev]]=trajectory
                close(z[arm],whole);g=pred[(pred.fold==name)&(pred.arm==arm)].sort_values('date');assert g.date.tolist()==dates[ev].tolist()
                close(g.reference_pm25,target[ev]);close(g.preissue_anchor,a[ev]);np.testing.assert_array_equal(g.input_available,paired[ev]);np.testing.assert_array_equal(g.evaluable,evaluable[ev])
                np.testing.assert_array_equal(g.complete24,(evaluable&complete)[ev]);np.testing.assert_array_equal(g.common834,(evaluable&oldcal.old834_evaluable.to_numpy())[ev]);np.testing.assert_array_equal(np.isfinite(g.predicted_pm25),paired[ev])
                diff=float(np.max(abs(g.loc[g.input_available,'predicted_pm25'].to_numpy()-trajectory.mean(1))));assert diff<1e-8;max_pred_diff=max(max_pred_diff,diff)
                for row in hourmet[(hourmet.fold==name)&(hourmet.arm==arm)].itertuples():
                    h=row.horizon-1;mask=evaluable[ev] if row.scope=='all_available' else (evaluable&complete)[ev];ok=mask&np.isfinite(labels[ev,h])&np.isfinite(whole[:,h]);err=whole[ok,h]-labels[ev[ok],h]
                    assert len(err)==row.n;close([np.sqrt(np.mean(err**2)),err.mean()],[row.rmse,row.bias]);hours_count+=1
    assert models==24 and hours_count==288
    for arm in BASELINES:
        before=previous[previous.arm==arm].sort_values('date').reset_index(drop=True);after=pred[pred.arm==arm].sort_values('date').reset_index(drop=True)
        assert before.date.tolist()==after.date.tolist()
        for c in ['predicted_pm25','reference_pm25','preissue_anchor']:close(before[c],after[c],0)
        for c in ['fold','seed','input_available','evaluable','complete24','common834']:np.testing.assert_array_equal(before[c],after[c])
    met=pd.read_csv(OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip');actual=pd.read_csv(OUT/'events.csv',dtype={'fold':str},float_precision='round_trip');expected=[];max_metric_diff=0.
    for row in met.to_dict('records'):
        g=pred[pred.arm==row['arm']]
        if row['fold']!='pooled':g=g[g.fold==row['fold']]
        g=g.sort_values('date');mask=g[{'all_available':'evaluable','complete24':'complete24','common834':'common834'}[row['scope']]].to_numpy(bool);calculated=segment_metrics(g,mask)
        for key,value in calculated.items():
            if key not in row:continue
            compare_scalar(value,row[key])
            if value is not None and not isinstance(value,str) and np.isfinite(value):max_metric_diff=max(max_metric_diff,float(abs(float(value)-float(row[key]))))
        expected.extend(dict(**{k:row[k] for k in ['arm','fold','seed','scope']},**e) for e in event_rows(g,mask))
    assert len(met)==48;expected=pd.DataFrame(expected);sort=['arm','fold','seed','scope','observed_start','observed_end'];aa=actual.sort_values(sort).reset_index(drop=True);bb=expected.sort_values(sort).reset_index(drop=True)
    assert len(aa)==len(bb) and set(aa.columns)==set(bb.columns)
    for c in bb:
        for v,w in zip(bb[c],aa[c]):compare_scalar(v,w)
    peaks=pd.read_csv(OUT/'fixed_five_peaks.csv',float_precision='round_trip');assert len(peaks)==20
    for row in peaks.itertuples():
        g=pred[pred.arm==row.arm];p=g[g.date==row.anchor_date].iloc[0];close([row.reference_at_anchor,row.prediction_at_anchor],[p.reference_pm25,p.predicted_pm25]);day=pd.Timestamp(row.anchor_date)
        w=g[g.date.between(str((day-pd.Timedelta(days=5)).date()),str((day+pd.Timedelta(days=5)).date()))&g.predicted_pm25.notna()];top=w.loc[w.predicted_pm25.idxmax()]
        assert top.date==row.window_max_prediction_date;close(top.predicted_pm25,row.window_max_prediction)
        if np.isfinite(p.reference_pm25):assert row.window_max_offset_from_anchor_days==(pd.Timestamp(top.date)-day).days and row.reference_anchor_available
        else:assert pd.isna(row.window_max_offset_from_anchor_days) and not row.reference_anchor_available
    decision=js(OUT/'adoption_decision.json');pool=met[(met.fold=='pooled')&(met.scope=='all_available')].set_index('arm');passes=[]
    for item in decision['checks']:
        u,v=pool.loc[item['arm']],pool.loc[item['baseline']]
        flags=dict(all_gain2pct=bool(u.rmse_all<=.98*v.rmse_all),high_gain5pct=bool(u.rmse_high<=.95*v.rmse_high),ordinary_no_over1pct=bool(u.rmse_clean<=1.01*v.rmse_clean),misses_not_worse=bool(u.n_missed_events<=v.n_missed_events),false_not_worse=bool(u.n_false_predicted_events<=v.n_false_predicted_events),timing_not_worse=bool(u.matched_peak_time_mae<=v.matched_peak_time_mae))
        uf=met[(met.arm==item['arm'])&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold');vf=met[(met.arm==item['baseline'])&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
        flags['no_fold_high_over5pct_worse']=bool((uf.rmse_high<=1.05*vf.rmse_high).all())
        for k,v in flags.items():assert item[k]==v
        assert item['passed']==all(flags.values());passes.append((item['arm'],item['passed']))
    accepted=[arm for arm in ARMS if all(v for a,v in passes if a==arm)];assert decision['accepted_candidates']==accepted and len(decision['checks'])==4
    assert all(sha(p)==h for p,h in protected.items())
    result=dict(passed=True,numeric_cap=ref.CAP,latest_hour=str(stamps[-1]),independent_raw_co_pollutants=['NO2','O3_8h'],independent_chem_features=36,independent_chem_rows=len(dates),independent_feature_max_difference=max_diff,full_missing_patterns_verified=True,
        historical_PM_and_anchor_features_from_independent_prior_audit=True,training_folds=train_info,cohorts_identical_to_retention=True,preissue_co_pollutant_mutation_checks=mutations,missing_hour_position_verified=True,
        model_replays=models,model_prediction_max_difference=max_pred_diff,all24_fixed_averaging_verified=True,target_mask_not_used_for_prediction=True,
        daily_metrics_groups=len(met),daily_metric_max_difference=max_metric_diff,hourly_metrics_groups=hours_count,event_rows=len(aa),fixed_peaks=len(peaks),old_baselines_unchanged=True,adoption_checks_verified=True,accepted_candidates=accepted,
        protected_sources_unchanged=True,new_GAN_fits=0,limitations=['3h timestamp/release and timezone not verified; O3_8h actual averaging window and upstream provenance unknown','prior development years repeatedly used','no future inputs, no prediction of exceptional values implied','no physical soft constraint added this round'])
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
