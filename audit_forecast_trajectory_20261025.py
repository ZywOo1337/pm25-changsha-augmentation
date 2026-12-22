"""Independent timestamp/target aggregation audit for the fixed trajectory round."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import aligned_reference_pipeline_20261021 as ref
import forecast_trajectory_20261025 as production
from audit_forecast_recency_sensitivity_20261024 import one_row
from audit_forecast_repair_20261024 import segment_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_trajectory_20261025'
PREVIOUS=ROOT/'outputs/forecast_recency_sensitivity_20261024'
SOURCE=ROOT/'diagnostics/daily_provenance_20261021/source_arrays.npz'
ENV=['DI','RI_proxy','NO2','MDA8','BLH','WS','RH']

def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def independent_data():
    # The date metadata is inspected before numerical data are loaded.
    with np.load(SOURCE,allow_pickle=False) as z:
        dates=z['dates'];days=pd.to_datetime(dates)
        assert str(dates[-1])==ref.CAP and np.all(dates<=ref.CAP)
        assert np.array_equal(days,pd.date_range(days[0],ref.CAP))
        assert z['cities'].tolist()==ref.CITIES
        fields=z['fields'].tolist()
        pm=z['hourly'][:,:,:,fields.index('PM2.5')].reshape(-1,3)
    hours=pd.date_range(days[0],days[-1]+pd.Timedelta(hours=23),freq='h')
    assert len(hours)==len(pm) and hours[-1]<=pd.Timestamp(ref.CAP)+pd.Timedelta(hours=23)
    hourly=pd.DataFrame(pm,index=hours,columns=['CS','XT','ZZ'])
    future=np.full((len(days),24),np.nan);target=np.full(len(days),np.nan)
    for i,day in enumerate(days):
        stamps=pd.date_range(day+pd.Timedelta(hours=1),periods=24,freq='h')
        future[i]=hourly.CS.reindex(stamps).to_numpy()
        if stamps[-1]<=hours[-1] and np.isfinite(future[i]).sum()>=20:
            target[i]=np.nanmean(future[i])
    complete=np.isfinite(future).all(axis=1)
    records=[];valid=[];valid24=[]
    for day in days:
        row,ok,_,_=one_row(hourly,day,3);records.append(row);valid.append(ok)
        _,ok24,_,_=one_row(hourly,day,24);valid24.append(ok24)
    x=pd.DataFrame(records);paired=np.asarray(valid)&np.asarray(valid24)
    observed=ref.read_prefix(ref.REF/'长沙.csv')
    np.testing.assert_allclose(target,observed.PM25_archived_mean,rtol=1e-12,atol=1e-10,equal_nan=True)
    weather=ref.read_prefix(ref.OLD/'长沙.csv').set_index('Date')
    obs=observed.set_index('Date')
    daily=pd.DataFrame(index=days)
    daily['NO2']=obs.NO2_archived_mean.to_numpy()
    daily['MDA8']=obs.MDA8_published_end.to_numpy()
    daily['RI_proxy']=daily.NO2+daily.MDA8
    daily['BLH']=weather.BLH.to_numpy()
    daily['WS']=np.hypot(weather.U10.to_numpy(),weather.V10.to_numpy())
    daily['DI']=daily.BLH*daily.WS
    daily['RH']=weather.RH.clip(0,100).to_numpy()
    return dates,days,hourly,future,target,complete,x,paired,daily

def independent_environment(days,daily):
    rows=[]
    for day in days:
        r={}
        for variable in ENV:
            for lag in [2,3]:
                date=day-pd.Timedelta(days=lag)
                value=daily.loc[date,variable] if date in daily.index else np.nan
                r[f'env_{variable}_lag{lag}']=value
            dates=pd.date_range(day-pd.Timedelta(days=8),day-pd.Timedelta(days=2))
            r[f'env_{variable}_mean_lag2to8']=daily[variable].reindex(dates).mean()
        rows.append(r)
    out=pd.DataFrame(rows)
    return out

def main():
    assert js(OUT/'completion.json')['completed']
    protected=js(OUT/'protected_sources.json')
    assert all(sha(p)==h for p,h in protected.items())
    old_receipt=sha(PREVIOUS/'independent_verification.json')
    protocol=js(OUT/'protocol_before_training.json')
    assert protocol['new_HGB_fits']==102 and protocol['new_GAN_fits']==0
    dates,days,hourly,labels,target,complete,x,paired,daily=independent_data()
    columns=js(OUT/'feature_sets.json')
    x=x[columns['PM']]
    environment=independent_environment(days,daily)
    xx=pd.concat([x,environment],axis=1)[columns['ENV']]
    features={'PM':x,'ENV':xx}
    max_feature_diff=0.
    for family,features_frame in features.items():
        saved=pd.read_csv(OUT/f'features_{family}.csv',float_precision='round_trip')
        assert list(saved.columns)==list(features_frame.columns)
        np.testing.assert_allclose(saved,features_frame,rtol=1e-12,atol=1e-8,equal_nan=True)
        ok=np.isfinite(saved.to_numpy())
        max_feature_diff=max(max_feature_diff,float(np.max(abs(saved.to_numpy()[ok]-features_frame.to_numpy()[ok]))))
    with np.load(OUT/'future_label_audit.npz',allow_pickle=False) as z:
        assert z['dates'].tolist()==dates.tolist()
        np.testing.assert_allclose(z['hourly_pm25'],labels,rtol=0,atol=0,equal_nan=True)
        np.testing.assert_allclose(z['daily_pm25'],target,rtol=1e-12,atol=1e-10,equal_nan=True)
        np.testing.assert_array_equal(z['complete24'],complete)
    cal=pd.read_csv(OUT/'calendar_manifest.csv',float_precision='round_trip')
    oldcal=pd.read_csv(PREVIOUS/'calendar_manifest.csv',float_precision='round_trip')
    assert cal.date.tolist()==dates.tolist()
    np.testing.assert_array_equal(cal.paired_input_available,paired)
    evaluable=paired&np.isfinite(target)
    np.testing.assert_array_equal(cal.paired_evaluable,evaluable)
    np.testing.assert_array_equal(cal.complete24_target,complete)
    np.testing.assert_array_equal(cal.future_hours_available,np.isfinite(labels).sum(axis=1))
    np.testing.assert_array_equal(pd.to_datetime(cal.latest_env_input_day),days-pd.Timedelta(days=2))
    np.testing.assert_array_equal(pd.to_datetime(cal.latest_env_source_stamp)[2:],days[2:]-pd.Timedelta(days=1))
    np.testing.assert_array_equal(pd.to_datetime(cal.latest_env_buffered_available)[2:],days[2:])
    assert (pd.to_datetime(cal.latest_env_buffered_available[paired])<=days[paired]).all()

    # Mutation checks cover the two forbidden pre-issue PM hours, the target day,
    # every future hour, and all unavailable daily environmental rows.
    pm=hourly.to_numpy()
    queries=sorted(set(np.flatnonzero(paired)[np.linspace(0,paired.sum()-1,9,dtype=int)].tolist()+
                       [int(np.flatnonzero(dates==a)[0]) for a in production.rec.ANCHORS]))
    mutation_count=0
    for i in queries:
        finish=days[i]-pd.Timedelta(hours=3)
        last_index=hourly.index.get_loc(finish)
        for fill in [np.nan,987654.321]:
            altered=pm.copy();altered[last_index+1:]=fill
            row,ready,_,_=production.rec.feature_row(altered,i,3)
            np.testing.assert_allclose([row[c] for c in columns['PM']],x.iloc[i],rtol=1e-12,atol=1e-9,equal_nan=True)
            assert ready
            env_frame=daily.reset_index(names='Date')
            env_frame.loc[i-1:,ENV]=fill
            generated=production.environment_inputs(env_frame)
            np.testing.assert_allclose(generated.iloc[i],environment.iloc[i],rtol=1e-12,atol=1e-8,equal_nan=True)
            mutation_count+=1
    # A missing hour remains at its original calendar position, not compressed.
    i=queries[-1];changed=pm.copy();j=hourly.index.get_loc(days[i]-pd.Timedelta(hours=13));changed[j,0]=np.nan
    row,_,_,_=production.rec.feature_row(changed,i,3)
    independently,_,_,_=one_row(pd.DataFrame(changed,index=hourly.index,columns=hourly.columns),days[i],3)
    np.testing.assert_allclose([row[c] for c in columns['PM']],[independently[c] for c in columns['PM']],rtol=1e-12,atol=1e-9,equal_nan=True)
    ledger=js(OUT/'fit_ledger.json')
    predictions=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    old_predictions=pd.read_csv(PREVIOUS/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    max_prediction_difference=0.;model_count=0;split_checks=[];hour_metric_checks=0
    hourly_metrics=pd.read_csv(OUT/'hourly_metrics.csv',dtype={'fold':str},float_precision='round_trip')
    for name,cutoff,start,stop in ref.FOLDS:
        source=days+pd.Timedelta(hours=24)
        train=np.flatnonzero(paired&np.isfinite(target)&complete&(dates<=cutoff)&(source<=pd.Timestamp(cutoff)+pd.Timedelta(hours=23)))
        fd=OUT/f'fold_{name}'
        np.testing.assert_array_equal(np.load(fd/'training_calendar_ids.npy'),train)
        assert source[train].max()<pd.Timestamp(start)
        training_manifest=pd.read_csv(fd/'training_manifest.csv',float_precision='round_trip')
        assert training_manifest.date.tolist()==dates[train].tolist()
        np.testing.assert_array_equal(training_manifest.calendar_id,train)
        np.testing.assert_allclose(training_manifest.daily_target,target[train],rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(labels[train].mean(axis=1),target[train],rtol=0,atol=1e-12)
        ev=np.flatnonzero((dates>=start)&(dates<=stop));infer=ev[paired[ev]]
        split_checks.append(dict(fold=name,training_rows=len(train),last_training_label=str(dates[train[-1]]),last_training_source=str(source[train[-1]])))
        with np.load(fd/'predicted_hour_trajectories.npz',allow_pickle=False) as z:
            assert z['dates'].tolist()==dates[ev].tolist()
            np.testing.assert_allclose(z['reference_hours'],labels[ev],rtol=0,atol=0,equal_nan=True)
            for item in [r for r in ledger if r['fold']==name]:
                arm=item['arm'];family=item['family'];width=item['width']
                assert (family,width)==production.ARMS[arm]
                assert item['columns']==columns[family] and item['training_n']==len(train)
                assert item['training_ids_sha256']==sha(fd/'training_calendar_ids.npy')
                assert len(item['models'])==24//width
                training_labels=np.column_stack([labels[train,j:j+width].mean(axis=1) for j in range(0,24,width)])
                np.testing.assert_allclose(production.make_model_targets(labels[train],width),training_labels,rtol=0,atol=0)
                components=[];models=[]
                for entry in item['models']:
                    assert sha(entry['path'])==entry['sha256'];m=joblib.load(entry['path']);models.append(m)
                    assert list(m.feature_names_in_)==columns[family]
                    p=m.get_params()
                    assert p['max_iter']==200 and p['learning_rate']==.05 and p['max_leaf_nodes']==15
                    assert p['l2_regularization']==1 and p['early_stopping'] is False and p['random_state']==42
                    with threadpool_limits(limits=2):components.append(np.maximum(m.predict(features[family].iloc[infer]),0))
                    model_count+=1
                trajectory=np.repeat(np.column_stack(components),width,axis=1)
                expected_mean=trajectory.sum(axis=1)/24
                whole=np.full((len(ev),24),np.nan);whole[paired[ev]]=trajectory
                np.testing.assert_allclose(z[arm],whole,rtol=0,atol=1e-9,equal_nan=True)
                g=predictions[(predictions.fold==name)&(predictions.arm==arm)].sort_values('date')
                assert g.date.tolist()==dates[ev].tolist()
                np.testing.assert_allclose(g.reference_pm25,target[ev],rtol=1e-12,atol=1e-10,equal_nan=True)
                np.testing.assert_array_equal(g.input_available,paired[ev])
                np.testing.assert_array_equal(g.evaluable,evaluable[ev])
                np.testing.assert_array_equal(g.complete24,(evaluable&complete)[ev])
                np.testing.assert_array_equal(g.common834,(evaluable&oldcal.old834_evaluable.to_numpy())[ev])
                np.testing.assert_array_equal(np.isfinite(g.predicted_pm25),paired[ev])
                diff=float(np.max(abs(g.loc[g.input_available,'predicted_pm25']-expected_mean)))
                assert diff<1e-9;max_prediction_difference=max(max_prediction_difference,diff)
                # No observed target mask is consulted: complete24 and partial targets
                # use exactly the same fixed averaging, including unknown-target dates.
                with threadpool_limits(limits=2):direct,prodtrajectory=production.predict_components(models,features[family].iloc[infer],width)
                np.testing.assert_allclose(direct,expected_mean,rtol=0,atol=1e-9)
                np.testing.assert_allclose(prodtrajectory,trajectory,rtol=0,atol=1e-9)
                for row in hourly_metrics[(hourly_metrics.fold==name)&(hourly_metrics.arm==arm)].itertuples():
                    h=row.horizon-1;mask=evaluable[ev] if row.scope=='all_available' else (evaluable&complete)[ev]
                    keep=mask&np.isfinite(labels[ev,h])&np.isfinite(whole[:,h])
                    err=whole[keep,h]-labels[ev[keep],h]
                    assert keep.sum()==row.n
                    np.testing.assert_allclose([np.sqrt(np.mean(err**2)),err.mean()],[row.rmse,row.bias],rtol=1e-12,atol=1e-9)
                    hour_metric_checks+=1
        old=old_predictions[(old_predictions.fold==name)&(old_predictions.arm=='PM_history_3h')].sort_values('date')
        copied=predictions[(predictions.fold==name)&(predictions.arm=='OLD_PM3h')].sort_values('date')
        assert old.date.tolist()==copied.date.tolist()
        np.testing.assert_allclose(old.predicted_pm25,copied.predicted_pm25,rtol=0,atol=0,equal_nan=True)
    assert model_count==102 and len(ledger)==15
    metrics=pd.read_csv(OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip');max_metric_difference=0.
    for row in metrics.to_dict('records'):
        g=predictions[predictions.arm==row['arm']]
        if row['fold']!='pooled':g=g[g.fold==row['fold']]
        g=g.sort_values('date');col={'all_available':'evaluable','complete24':'complete24','common834':'common834'}[row['scope']]
        calculated=segment_metrics(g,g[col].to_numpy(bool))
        for key,value in calculated.items():
            if key not in row or isinstance(value,str):continue
            if value is None:assert pd.isna(row[key])
            else:
                diff=abs(float(row[key])-float(value));assert diff<1e-8,(row['arm'],row['scope'],key)
                max_metric_difference=max(max_metric_difference,diff)
    peaks=pd.read_csv(OUT/'fixed_five_peaks.csv',float_precision='round_trip')
    for row in peaks.itertuples():
        g=predictions[predictions.arm==row.arm];observed=g[g.date==row.anchor_date].iloc[0]
        np.testing.assert_allclose([row.reference_at_anchor,row.prediction_at_anchor],[observed.reference_pm25,observed.predicted_pm25],equal_nan=True)
        lo=str((pd.Timestamp(row.anchor_date)-pd.Timedelta(days=5)).date());hi=str((pd.Timestamp(row.anchor_date)+pd.Timedelta(days=5)).date())
        w=g[g.date.between(lo,hi)&g.predicted_pm25.notna()];top=w.loc[w.predicted_pm25.idxmax()]
        assert row.window_max_prediction_date==top.date
        assert abs(row.window_max_prediction-top.predicted_pm25)<1e-9
        if pd.isna(row.reference_at_anchor):assert pd.isna(row.window_max_offset_from_anchor_days) and not row.reference_anchor_available
        else:assert row.window_max_offset_from_anchor_days==(pd.Timestamp(top.date)-pd.Timestamp(row.anchor_date)).days
    assert all(sha(p)==h for p,h in protected.items())
    assert old_receipt==sha(PREVIOUS/'independent_verification.json')
    result=dict(passed=True,numeric_cap=ref.CAP,latest_hour=str(hourly.index[-1]),
        independently_reconstructed_hour_targets=int(labels.size),independent_daily_targets=len(target),
        independently_reconstructed_PM_features=len(columns['PM']),independently_reconstructed_ENV_features=len(columns['ENV']),
        feature_rows=len(dates),feature_max_difference=max_feature_diff,forbidden_input_mutation_checks=mutation_count,
        matched_complete24_training_verified=True,training_folds=split_checks,
        prediction_aggregation_always_all24_equal_weights=True,target_hour_availability_never_used_for_inference=True,
        missing_hour_positions_preserved=True,new_model_replays=model_count,model_replay_max_difference=max_prediction_difference,
        recomputed_daily_metric_groups=len(metrics),daily_metric_max_difference=max_metric_difference,
        recomputed_hourly_metric_groups=hour_metric_checks,fixed_peak_rows_verified=len(peaks),
        missing_reference_peak_offsets_not_scored=True,old_PM3h_predictions_unchanged=True,protected_sources_unchanged=True,
        new_GAN_fits=0,old_GAN_banks_reused=0,operational_latency_verified=False,
        limitation='3hPM and24h daily environmental availability assumptions; weather CTGAN provenance and archive timezone unverified; reused development years; historical DI/RI inputs are not physical constraints; no full-patent efficacy claim')
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
