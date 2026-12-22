"""Independent timestamp-window and paired-cohort audit of six recency diagnostic fits."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import run_forecast_recency_sensitivity_20261024 as run
from audit_forecast_repair_20261024 import segment_metrics


def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def one_row(hourly,issue,delay):
    """Datetime-labelled slicing, without production flattened hour arithmetic."""
    finish=issue-pd.Timedelta(hours=delay)
    begin=finish-pd.Timedelta(hours=167)
    inside=begin>=hourly.index[0] and finish<=hourly.index[-1]
    if inside:
        block=hourly.loc[begin:finish]
        assert len(block)==168 and (block.index.to_series().diff().iloc[1:]==pd.Timedelta(hours=1)).all()
    else:
        block=pd.DataFrame(np.nan,index=pd.date_range(begin,finish,freq='h'),columns=run.CODES)
    result={}
    for city in run.CODES:
        series=block[city]
        for age in range(7):
            last=finish-pd.Timedelta(hours=age*24)
            values=series.loc[last-pd.Timedelta(hours=23):last].dropna()
            result[f'{city}_mean24_age{age}']=float(values.mean()) if len(values)>=20 else np.nan
            result[f'{city}_count24_age{age}']=len(values)
        recent=series.loc[finish-pd.Timedelta(hours=23):finish].dropna()
        result[f'{city}_last_PM24']=float(recent.iloc[-1]) if len(recent) else np.nan
        result[f'{city}_last_age_hours']=float((issue-recent.index[-1])/pd.Timedelta(hours=1)) if len(recent) else np.nan
        six=series.loc[finish-pd.Timedelta(hours=5):finish].dropna()
        before=series.loc[finish-pd.Timedelta(hours=11):finish-pd.Timedelta(hours=6)].dropna()
        long=series.loc[finish-pd.Timedelta(hours=71):finish].dropna()
        sixmean=float(six.mean()) if len(six)>=4 else np.nan
        daymean=float(recent.mean()) if len(recent)>=20 else np.nan
        result.update({f'{city}_mean6':sixmean,
                       f'{city}_max6':float(six.max()) if len(six)>=4 else np.nan,
                       f'{city}_min6':float(six.min()) if len(six)>=4 else np.nan,
                       f'{city}_delta6_previous6':sixmean-(float(before.mean()) if len(before)>=4 else np.nan),
                       f'{city}_mean24':daymean,
                       f'{city}_mean72':float(long.mean()) if len(long)>=60 else np.nan,
                       f'{city}_delta6_24':sixmean-daymean})
    return result,bool(inside and block.notna().to_numpy().any()),begin,finish


def main():
    assert js(run.OUT/'completion.json')['completed']
    protected=js(run.OUT/'protected_sources.json')
    assert all(sha(p)==h for p,h in protected.items())
    prior_receipt=sha(run.REPAIR/'independent_verification.json')
    # Inspect the archived date metadata before touching any numeric arrays.
    with np.load(run.SRC,allow_pickle=False) as z:
        dates=z['dates']
        assert dates[-1]==run.ref.CAP and (dates<=run.ref.CAP).all()
        days=pd.to_datetime(dates)
        assert np.array_equal(days,pd.date_range(days[0],run.ref.CAP))
        assert z['cities'].tolist()==run.ref.CITIES
        field=z['fields'].tolist().index('PM2.5')
        pm=z['hourly'][:,:,:,field].reshape(-1,3)
    hours=pd.date_range(days[0],days[-1]+pd.Timedelta(hours=23),freq='h')
    assert len(hours)==len(pm) and hours[-1]<=pd.Timestamp(run.ref.CAP)+pd.Timedelta(hours=23)
    assert not np.isinf(pm).any() and (pm[np.isfinite(pm)]>=0).all()
    hourly=pd.DataFrame(pm,index=hours,columns=run.CODES)
    target=run.ref.read_prefix(run.ref.REF/'长沙.csv')
    assert target.Date.tolist()==dates.tolist()
    # Independently verify interval-ending daily target D01..D+1 00 from raw PM.
    expected=[]
    for day in days:
        start=day+pd.Timedelta(hours=1);end=day+pd.Timedelta(days=1)
        values=hourly.CS.loc[start:end]
        expected.append(float(values.mean()) if len(values)==24 and values.notna().sum()>=20 else np.nan)
    y=np.asarray(expected)
    np.testing.assert_allclose(y,target.PM25_archived_mean,rtol=1e-12,atol=1e-10,equal_nan=True)
    np.testing.assert_array_equal(pd.to_datetime(target.source_stamp_last),days+pd.Timedelta(hours=24))
    columns=js(run.OUT/'feature_names.json');features={};ready={};max_feature_error=0.
    for arm,delay in run.ARMS.items():
        values=[];valid=[]
        for day in days:
            row,ok,begin,end=one_row(hourly,day,delay)
            assert end<day and end+pd.Timedelta(hours=delay)==day
            assert end-begin==pd.Timedelta(hours=167)
            values.append([row[k] for k in columns]);valid.append(ok)
        features[arm]=pd.DataFrame(values,columns=columns);ready[arm]=np.asarray(valid)
        saved=pd.read_csv(run.OUT/f'features_{arm}.csv',float_precision='round_trip')
        assert list(saved.columns)==columns
        np.testing.assert_allclose(features[arm],saved,rtol=1e-12,atol=1e-10,equal_nan=True)
        finite=np.isfinite(saved.to_numpy())
        max_feature_error=max(max_feature_error,float(np.max(abs(features[arm].to_numpy()[finite]-saved.to_numpy()[finite]))))
    paired=ready['PM_history_24h']&ready['PM_history_3h'];targetok=np.isfinite(y)
    cal=pd.read_csv(run.OUT/'calendar_manifest.csv')
    repair=pd.read_csv(run.REPAIR/'calendar_manifest.csv')
    np.testing.assert_array_equal(cal.paired_input_available,paired)
    np.testing.assert_array_equal(cal.paired_evaluable,paired&targetok)
    assert cal.date.tolist()==dates.tolist()==repair.date.tolist()
    for arm,delay in run.ARMS.items():
        np.testing.assert_array_equal(cal[arm+'_available'],ready[arm])
        np.testing.assert_array_equal(pd.to_datetime(cal[arm+'_source_last']),days-pd.Timedelta(hours=delay))
        np.testing.assert_array_equal(pd.to_datetime(cal[arm+'_source_first']),days-pd.Timedelta(hours=delay+167))
    queries=sorted(set(np.flatnonzero(paired)[np.linspace(0,paired.sum()-1,9,dtype=int)].tolist()+
                       [int(np.flatnonzero(dates==a)[0]) for a in run.ANCHORS]))
    mutation_checks=0
    for i in queries:
        for arm,delay in run.ARMS.items():
            # Even observations prior to issue but newer than the declared delay are forbidden.
            end=hours.get_loc(days[i]-pd.Timedelta(hours=delay))
            for value in [np.nan,987654.321]:
                changed=pm.copy();changed[end+1:]=value
                row,ok,begin_idx,end_idx=run.feature_row(changed,i,delay)
                np.testing.assert_allclose([row[k] for k in columns],features[arm].iloc[i],rtol=1e-12,atol=1e-10,equal_nan=True)
                assert ok==ready[arm][i] and hours[end_idx]==days[i]-pd.Timedelta(hours=delay)
                assert hours[begin_idx]==days[i]-pd.Timedelta(hours=delay+167)
                mutation_checks+=1
    # Remove one observed interior hour; it must remain a gap at its original stamp.
    i=queries[-1];delay=3;end=hours.get_loc(days[i]-pd.Timedelta(hours=delay));changed=pm.copy()
    changed[end-10,0]=np.nan;hour_changed=pd.DataFrame(changed,index=hours,columns=run.CODES)
    row,_,_,_=one_row(hour_changed,days[i],delay);actual,_,_,_=run.feature_row(changed,i,delay)
    np.testing.assert_allclose([row[k] for k in columns],[actual[k] for k in columns],rtol=1e-12,atol=1e-10,equal_nan=True)

    ledger=js(run.OUT/'fit_ledger.json')
    pred=pd.read_csv(run.OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    max_replay=0.;split_checks=[]
    for fold in run.ref.FOLDS:
        name,cutoff,start,stop=fold
        label_source=days+pd.Timedelta(hours=24)
        tr=np.flatnonzero(paired&targetok&(dates<=cutoff)&(label_source<=pd.Timestamp(cutoff)+pd.Timedelta(hours=23)))
        np.testing.assert_array_equal(np.load(run.OUT/f'fold_{name}/training_calendar_ids.npy'),tr)
        assert label_source[tr].max()<pd.Timestamp(start)
        ev=np.flatnonzero((dates>=start)&(dates<=stop))
        for item in [v for v in ledger if v['fold']==name]:
            arm=item['arm'];delay=item['delay_hours'];assert delay==run.ARMS[arm]
            assert item['training_n']==len(tr) and item['features']==columns
            assert (days[tr]-pd.Timedelta(hours=delay)<days[tr]).all()
            g=pred[(pred.fold==name)&(pred.arm==arm)].sort_values('date')
            assert g.date.tolist()==dates[ev].tolist() and len(g)==len(ev)
            np.testing.assert_allclose(g.reference_pm25,y[ev],rtol=1e-12,atol=1e-10,equal_nan=True)
            np.testing.assert_array_equal(g.input_available,ready[arm][ev])
            np.testing.assert_array_equal(g.paired_evaluable,(paired&targetok)[ev])
            np.testing.assert_array_equal(g.common1033,(paired&targetok&repair.evaluable.to_numpy())[ev])
            np.testing.assert_array_equal(g.common834,(paired&targetok&repair.previous_evaluable.to_numpy())[ev])
            np.testing.assert_array_equal(np.isfinite(g.predicted_pm25),ready[arm][ev])
            assert sha(item['path'])==item['sha256'];model=joblib.load(item['path'])
            assert list(model.feature_names_in_)==columns
            params=model.get_params()
            assert params['max_iter']==200 and params['max_leaf_nodes']==15 and params['learning_rate']==.05
            assert params['l2_regularization']==1 and params['early_stopping'] is False and params['random_state']==42
            with threadpool_limits(limits=2):p=np.maximum(model.predict(features[arm].iloc[ev[ready[arm][ev]]]),0)
            difference=float(np.max(abs(p-g.loc[g.input_available,'predicted_pm25'].to_numpy())))
            max_replay=max(max_replay,difference);assert difference<1e-9
        split_checks.append(dict(fold=name,paired_training_rows=len(tr),last_training_label=str(dates[tr[-1]]),
                                 last_training_source_stamp=str(label_source[tr[-1]])))
    saved=pd.read_csv(run.OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip')
    max_metric=0.
    for row in saved.to_dict('records'):
        g=pred[pred.arm==row['arm']]
        if row['fold']!='pooled':g=g[g.fold==row['fold']]
        g=g.sort_values('date');column={'all_paired':'paired_evaluable','common1033':'common1033','common834':'common834'}[row['scope']]
        calculated=segment_metrics(g,g[column].to_numpy(bool))
        for key,value in calculated.items():
            if key not in row or isinstance(value,str):continue
            if value is None:assert pd.isna(row[key])
            else:
                difference=abs(float(value)-float(row[key]));max_metric=max(max_metric,difference)
                assert difference<1e-8,(row['arm'],row['scope'],key,value,row[key])
    peaks=pd.read_csv(run.OUT/'fixed_five_peaks.csv',float_precision='round_trip')
    for row in peaks.itertuples():
        g=pred[pred.arm==row.arm];a=g[g.date==row.anchor_date].iloc[0]
        np.testing.assert_allclose([row.reference_at_anchor,row.prediction_at_anchor],
                                   [a.reference_pm25,a.predicted_pm25],equal_nan=True)
        low=str((pd.Timestamp(row.anchor_date)-pd.Timedelta(days=5)).date())
        high=str((pd.Timestamp(row.anchor_date)+pd.Timedelta(days=5)).date())
        window=g[g.date.between(low,high)&g.predicted_pm25.notna()]
        highest=window.loc[window.predicted_pm25.idxmax()]
        assert row.window_max_prediction_date==highest.date
        assert abs(row.window_max_prediction-highest.predicted_pm25)<1e-9
        if pd.isna(row.reference_at_anchor):
            assert pd.isna(row.error_at_anchor) and pd.isna(row.window_max_offset_from_anchor_days)
            assert not row.reference_anchor_available
        else:
            assert row.reference_anchor_available
            assert row.window_max_offset_from_anchor_days==(pd.Timestamp(highest.date)-pd.Timestamp(row.anchor_date)).days
    assert all(sha(p)==h for p,h in protected.items())
    assert sha(run.REPAIR/'independent_verification.json')==prior_receipt
    result=dict(passed=True,numeric_cap=run.ref.CAP,latest_numeric_hour=str(hours[-1]),
                independently_rebuilt_daily_targets=len(y),independently_timestamp_reconstructed_feature_rows=len(days)*2,
                n_features=len(columns),feature_max_difference=max_feature_error,
                timestamp_interval_ending_math_verified=True,paired_train_and_evaluation_membership_verified=True,
                per_fold_training_source_boundaries=split_checks,forbidden_hour_mutation_checks=mutation_checks,
                missing_hour_keeps_calendar_position=True,model_replay_count=len(ledger),model_replay_max_difference=max_replay,
                recomputed_metric_groups=len(saved),metric_max_difference=max_metric,fixed_peak_rows_verified=len(peaks),
                missing_reference_anchor_error_and_peak_offset_not_scored=True,
                original_42_fit_audit_receipt_unchanged=True,protected_sources_unchanged=True,
                operating_latency_verified=False,valid_for_patent_full_model_claim=False,
                limitation='Paired assumed24h versus3h availability diagnostic on reused development years; archive timezone/actual publication latency unverified; no GAN in these six fits')
    (run.OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
