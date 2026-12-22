"""Independent clock-key, target, normalization, saved-model and metric audit."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from pm25_evaluation import scores
import aligned_reference_pipeline_20261021 as ref
import forecast_retention_20261026 as production
from audit_forecast_trajectory_20261025 import independent_data,independent_environment
from audit_forecast_repair_20261024 import segment_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_retention_20261026'
PREVIOUS=ROOT/'outputs/forecast_trajectory_20261025'
ANCHORS=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']
ARMS=['RATIO_RAW','RATIO_SHAPE','LINEAR_ARX','PERSIST_6h']
BASELINES=['ENV_BLOCK6','PM_BLOCK6','PM_DAILY','OLD_PM3h']

def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b,tol=1e-8):np.testing.assert_allclose(a,b,rtol=1e-12,atol=tol,equal_nan=True)

def anchor_from_clock(hourly,day):
    """An independently indexed 168-hour window, without production offsets."""
    finish=day-pd.Timedelta(hours=3)
    stamps=pd.date_range(finish-pd.Timedelta(hours=167),finish,freq='h')
    if stamps[0]<hourly.index[0] or stamps[-1]>hourly.index[-1]:return 5.,'floor_no_full_window'
    w=hourly.reindex(stamps)
    local6=w.CS.iloc[-6:]
    if local6.notna().sum()>=4:
        value=local6.mean();source='local_recent6_mean'
    elif w.CS.iloc[-24:].notna().any():
        value=w.CS.iloc[-24:].dropna().iloc[-1];source='local_last24_value'
    elif w.CS.notna().any():
        value=w.CS.dropna().mean();source='local_past168_partial_mean'
    elif w[['XT','ZZ']].iloc[-24:].notna().to_numpy().any():
        values=w[['XT','ZZ']].iloc[-24:].to_numpy().ravel();value=values[np.isfinite(values)].mean();source='regional_recent24_partial_mean'
    elif w.notna().to_numpy().any():
        values=w.to_numpy().ravel();value=values[np.isfinite(values)].mean();source='regional_past168_partial_mean'
    else:return 5.,'floor_no_observation'
    return float(max(value,5.)),source

def explicit_concentration_columns():
    suffixes=[f'mean24_age{k}' for k in range(7)]+['last_PM24','mean6','max6','min6','delta6_previous6','mean24','mean72','delta6_24']
    return [f'{city}_{suffix}' for city in ['CS','XT','ZZ'] for suffix in suffixes]

def check_synthetic_fallbacks():
    dates=pd.date_range('2020-01-01',periods=240,freq='h');day=pd.Timestamp('2020-01-10');i=9
    cases=[]
    # A strict full history window is available for every fallback branch below.
    for name,items in [
      ('local_recent6_mean',[(-4,0,12),(-5,0,14),(-6,0,16),(-7,0,18)]),
      ('local_last24_value',[(-9,0,24)]),
      ('local_past168_partial_mean',[(-40,0,36)]),
      ('regional_recent24_partial_mean',[(-8,1,28),(-10,2,32)]),
      ('regional_past168_partial_mean',[(-45,2,40)]),
      ('floor_no_observation',[]),
      ('local_recent6_mean_floor',[(-4,0,1),(-5,0,2),(-6,0,3),(-7,0,4)]),
    ]:
        values=np.full((240,3),np.nan)
        for offset,city,value in items:values[i*24+offset,city]=value
        frame=pd.DataFrame(values,index=dates,columns=['CS','XT','ZZ'])
        expected=anchor_from_clock(frame,day);actual=production.anchor_row(values,i)
        close(actual[0],expected[0]);assert actual[1]==expected[1]
        cases.append(name)
    empty=np.full((240,3),9.)
    assert production.anchor_row(empty,1)==anchor_from_clock(pd.DataFrame(empty,index=dates,columns=['CS','XT','ZZ']),pd.Timestamp('2020-01-02'))
    return cases+['floor_no_full_window']

def event_rows(g,mask):
    ids=np.flatnonzero(mask);segments=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1);events=[]
    for number,ids in enumerate(segments):
        q=g.iloc[ids]
        _,ee=scores(q.date,q.reference_pm25,q.predicted_pm25,reference_kind='archive_hourly_aggregate',day_window='D01 through D+1 00')
        for event in ee:
            event['segment']=number;event['segment_start']=str(q.date.iloc[0]);event['segment_end']=str(q.date.iloc[-1])
            event['boundary_censored']=event['observed_start']==str(q.date.iloc[0]) or event['observed_end']==str(q.date.iloc[-1])
        events.extend(ee)
    return events

def compare_scalar(expected,actual):
    if expected is None or (not isinstance(expected,str) and pd.isna(expected)):
        assert pd.isna(actual)
    elif isinstance(expected,str):assert str(actual)==expected
    else:close(float(expected),float(actual))

def main():
    completion=js(OUT/'completion.json');assert completion['completed']
    protocol=js(OUT/'protocol_before_training.json')
    assert protocol['new_fits']==dict(HGB=24,multioutput_Ridge=3,GAN=0)
    protected=js(OUT/'protected_sources.json');assert all(sha(p)==h for p,h in protected.items())
    dates,days,hourly,labels,target,complete,pm_features,paired,daily=independent_data()
    assert str(dates[-1])=='2021-02-21'
    raw=pd.concat([pm_features,independent_environment(days,daily)],axis=1)
    columns=js(OUT/'feature_sets.json');assert columns['RAW']==list(raw.columns)==columns['SHAPE']
    anchors=[anchor_from_clock(hourly,day) for day in days]
    a=np.array([r[0] for r in anchors]);sources=[r[1] for r in anchors]
    shape=raw.copy();concentrations=explicit_concentration_columns();assert len(concentrations)==45
    for column in concentrations:shape[column]=raw[column].to_numpy()/a
    sets={'RAW':raw,'SHAPE':shape};feature_difference=0.
    for family,frame in sets.items():
        saved=pd.read_csv(OUT/f'features_{family}.csv',float_precision='round_trip')
        assert list(saved.columns)==list(frame.columns);close(saved,frame)
        np.testing.assert_array_equal(np.isnan(saved),np.isnan(frame))
        valid=np.isfinite(saved.to_numpy());feature_difference=max(feature_difference,float(np.max(abs(saved.to_numpy()[valid]-frame.to_numpy()[valid]))))
    untouched=[c for c in raw if c not in concentrations]
    close(shape[untouched],raw[untouched],0)
    cal=pd.read_csv(OUT/'calendar_manifest.csv',float_precision='round_trip')
    oldcal=pd.read_csv(PREVIOUS/'calendar_manifest.csv',float_precision='round_trip')
    assert cal.date.tolist()==dates.tolist()
    close(cal.preissue_anchor,a);assert cal.anchor_source.tolist()==sources
    np.testing.assert_array_equal(cal.paired_input_available,paired)
    evaluable=paired&np.isfinite(target)
    np.testing.assert_array_equal(cal.paired_evaluable,evaluable)
    np.testing.assert_array_equal(cal.complete24_target,complete)
    for i in range(len(days)):
        value,kind=production.anchor_row(hourly.to_numpy(),i)
        close(value,a[i]);assert kind==sources[i]
    fallback_cases=check_synthetic_fallbacks()
    queries=sorted(set(np.flatnonzero(paired)[np.linspace(0,paired.sum()-1,9,dtype=int)].tolist()+[int(np.flatnonzero(dates==day)[0]) for day in ANCHORS]))
    mutation_count=0
    for i in queries:
        finish=days[i]-pd.Timedelta(hours=3)
        for value in [np.nan,987654.321]:
            changed=hourly.copy();changed.loc[changed.index>finish,:]=value
            independently=anchor_from_clock(changed,days[i]);actual=production.anchor_row(changed.to_numpy(),i)
            close(independently[0],a[i]);close(actual[0],a[i]);assert independently[1]==actual[1]==sources[i]
            row,ready,_,_=production.prior.rec.feature_row(changed.to_numpy(),i,3)
            close([row[c] for c in pm_features],pm_features.iloc[i]);assert ready
            actual_shape=production.shape_inputs(raw.iloc[[i]].reset_index(drop=True),np.array([a[i]]))
            close(actual_shape,shape.iloc[[i]])
            # Available historical environment cannot depend on lag1 or newer daily rows.
            env=daily.reset_index(names='Date');env.loc[i-1:,production.prior.ENV]=value
            close(production.prior.environment_inputs(env).iloc[i],raw.iloc[i,69:])
            mutation_count+=1
    ledger=js(OUT/'fit_ledger.json');assert len(ledger)==12
    pred=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    assert set(pred.arm)==set(ARMS+BASELINES)
    oldpred=pd.read_csv(PREVIOUS/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    hourmet=pd.read_csv(OUT/'hourly_metrics.csv',dtype={'fold':str},float_precision='round_trip')
    max_prediction_difference=0.;models_count=0;hour_metric_checks=0;train_info=[];loss_difference=0.;imputation_checks=0
    for name,cut,start,stop in ref.FOLDS:
        source=days+pd.Timedelta(hours=24)
        tr=np.flatnonzero(paired&np.isfinite(target)&complete&(dates<=cut)&(source<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        fd=OUT/f'fold_{name}'
        np.testing.assert_array_equal(tr,np.load(fd/'training_calendar_ids.npy'))
        np.testing.assert_array_equal(tr,np.load(PREVIOUS/f'fold_{name}/training_calendar_ids.npy'))
        assert len(tr)=={'2018':772,'2019':1058,'2020':1352}[name]
        block=np.column_stack([labels[tr,k:k+6].mean(axis=1) for k in [0,6,12,18]])
        weight=a[tr]**2/np.mean(a[tr]**2);ratio=block/a[tr,None]
        with np.load(fd/'training_supervision.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['calendar_ids'],tr);close(z['anchor'],a[tr]);close(z['future_block_means'],block)
            close(z['ratio_target'],ratio);close(z['ratio_weights'],weight)
        q=np.random.default_rng(20261026).normal(1,.6,block.shape)
        left=np.sum(weight[:,None]*(q-ratio)**2)*np.mean(a[tr]**2);right=np.sum((a[tr,None]*q-block)**2)
        close(left,right,1e-6);loss_difference=max(loss_difference,float(abs(left-right)))
        ev=np.flatnonzero((dates>=start)&(dates<=stop));infer=ev[paired[ev]]
        train_info.append(dict(fold=name,n_train=len(tr),latest_training_label=str(dates[tr[-1]]),latest_source=str(source[tr[-1]])))
        with np.load(fd/'predicted_hour_trajectories.npz',allow_pickle=False) as z:
            assert z['dates'].tolist()==dates[ev].tolist();close(z['reference_hours'],labels[ev],0)
            for item in [entry for entry in ledger if entry['fold']==name]:
                arm=item['arm'];family=item['family'];assert family==('SHAPE' if arm=='RATIO_SHAPE' else 'RAW')
                assert item['columns']==columns[family] and item['training_n']==len(tr)
                assert item['training_ids_sha256']==sha(fd/'training_calendar_ids.npy')
                expected_count=4 if arm.startswith('RATIO') else (1 if arm=='LINEAR_ARX' else 0)
                assert len(item['models'])==expected_count
                models=[];outputs=[]
                for entry in item['models']:
                    assert Path(entry['path']).parent==fd and sha(entry['path'])==entry['sha256']
                    model=joblib.load(entry['path']);models.append(model);models_count+=1
                    assert list(model.feature_names_in_)==columns[family]
                    if arm.startswith('RATIO'):
                        params=model.get_params()
                        assert params['max_iter']==200 and params['learning_rate']==.05 and params['max_leaf_nodes']==15
                        assert params['l2_regularization']==1 and params['early_stopping'] is False and params['random_state']==42
                        close(model._baseline_prediction.item(),np.average(ratio[:,len(models)-1],weights=weight))
                        with threadpool_limits(limits=2):outputs.append(np.maximum(model.predict(sets[family].iloc[infer]),0))
                    else:
                        imp,scaler,ridge=[entry[1] for entry in model.steps]
                        assert imp.strategy=='median' and imp.add_indicator and imp.keep_empty_features and ridge.alpha==100
                        xx=sets[family].iloc[tr].to_numpy()
                        med=np.nanmedian(xx,axis=0);med[~np.isfinite(med)]=0
                        close(imp.statistics_,med)
                        indicator=np.flatnonzero(np.isnan(xx).any(axis=0));np.testing.assert_array_equal(imp.indicator_.features_,indicator)
                        filled=np.where(np.isnan(xx),med[None,:],xx)
                        transformed=np.column_stack([filled,np.isnan(xx[:,indicator])])
                        close(scaler.mean_,transformed.mean(axis=0));close(scaler.var_,transformed.var(axis=0));imputation_checks+=1
                        with threadpool_limits(limits=2):linear=np.maximum(model.predict(sets[family].iloc[infer]),0)
                if arm.startswith('RATIO'):expected_blocks=np.column_stack(outputs)*a[infer,None]
                elif arm=='LINEAR_ARX':expected_blocks=linear
                else:expected_blocks=np.repeat(a[infer,None],4,axis=1)
                trajectory=np.repeat(expected_blocks,6,axis=1);expected_mean=trajectory.sum(axis=1)/24
                whole=np.full((len(ev),24),np.nan);whole[paired[ev]]=trajectory;close(z[arm],whole)
                g=pred[(pred.fold==name)&(pred.arm==arm)].sort_values('date');assert g.date.tolist()==dates[ev].tolist()
                close(g.reference_pm25,target[ev]);close(g.preissue_anchor,a[ev]);np.testing.assert_array_equal(g.input_available,paired[ev])
                np.testing.assert_array_equal(g.evaluable,evaluable[ev]);np.testing.assert_array_equal(g.complete24,(evaluable&complete)[ev])
                np.testing.assert_array_equal(g.common834,(evaluable&oldcal.old834_evaluable.to_numpy())[ev])
                np.testing.assert_array_equal(np.isfinite(g.predicted_pm25),paired[ev])
                diff=float(np.max(abs(g.loc[g.input_available,'predicted_pm25'].to_numpy()-expected_mean)));assert diff<1e-8
                max_prediction_difference=max(max_prediction_difference,diff)
                with threadpool_limits(limits=2):prodmean,prodtrajectory=production.predict(models,sets[family].iloc[infer],a[infer],arm)
                close(prodmean,expected_mean);close(prodtrajectory,trajectory)
                for row in hourmet[(hourmet.fold==name)&(hourmet.arm==arm)].itertuples():
                    h=row.horizon-1;mask=evaluable[ev] if row.scope=='all_available' else (evaluable&complete)[ev]
                    ok=mask&np.isfinite(labels[ev,h])&np.isfinite(whole[:,h]);err=whole[ok,h]-labels[ev[ok],h]
                    assert len(err)==row.n;close([np.sqrt(np.mean(err**2)),err.mean()],[row.rmse,row.bias]);hour_metric_checks+=1
    assert models_count==27 and hour_metric_checks==576
    for arm in BASELINES:
        before=oldpred[oldpred.arm==arm].sort_values('date').reset_index(drop=True)
        after=pred[pred.arm==arm].sort_values('date').reset_index(drop=True)
        assert before.date.tolist()==after.date.tolist()
        for c in ['predicted_pm25','reference_pm25']:close(before[c],after[c],0)
        for c in ['fold','seed','input_available','evaluable','complete24','common834']:np.testing.assert_array_equal(before[c],after[c])
    met=pd.read_csv(OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip')
    actual_events=pd.read_csv(OUT/'events.csv',dtype={'fold':str},float_precision='round_trip');expected_events=[];maximum_metric_difference=0.
    for row in met.to_dict('records'):
        g=pred[pred.arm==row['arm']]
        if row['fold']!='pooled':g=g[g.fold==row['fold']]
        g=g.sort_values('date');mask=g[{'all_available':'evaluable','complete24':'complete24','common834':'common834'}[row['scope']]].to_numpy(bool)
        calculated=segment_metrics(g,mask)
        for key,value in calculated.items():
            if key not in row:continue
            compare_scalar(value,row[key])
            if value is not None and not isinstance(value,str) and np.isfinite(value):maximum_metric_difference=max(maximum_metric_difference,float(abs(float(value)-float(row[key]))))
        key={k:row[k] for k in ['arm','fold','seed','scope']}
        expected_events.extend(dict(**key,**e) for e in event_rows(g,mask))
    assert len(met)==96
    expected_events=pd.DataFrame(expected_events)
    event_keys=['arm','fold','seed','scope','observed_start','observed_end']
    aa=actual_events.sort_values(event_keys).reset_index(drop=True);bb=expected_events.sort_values(event_keys).reset_index(drop=True)
    assert len(aa)==len(bb) and set(aa.columns)==set(bb.columns)
    for c in bb:
        for expected,actual in zip(bb[c],aa[c]):compare_scalar(expected,actual)
    peaks=pd.read_csv(OUT/'fixed_five_peaks.csv',float_precision='round_trip');assert len(peaks)==40
    for row in peaks.itertuples():
        g=pred[pred.arm==row.arm];at=g[g.date==row.anchor_date].iloc[0]
        close([row.reference_at_anchor,row.prediction_at_anchor],[at.reference_pm25,at.predicted_pm25])
        day=pd.Timestamp(row.anchor_date);win=g[g.date.between(str((day-pd.Timedelta(days=5)).date()),str((day+pd.Timedelta(days=5)).date()))&g.predicted_pm25.notna()]
        top=win.loc[win.predicted_pm25.idxmax()];assert top.date==row.window_max_prediction_date;close(top.predicted_pm25,row.window_max_prediction)
        if np.isfinite(at.reference_pm25):assert row.window_max_offset_from_anchor_days==(pd.Timestamp(top.date)-day).days and row.reference_anchor_available
        else:assert pd.isna(row.window_max_offset_from_anchor_days) and not row.reference_anchor_available
    decision=js(OUT/'adoption_decision.json');pool=met[(met.fold=='pooled')&(met.scope=='all_available')].set_index('arm');passes=[]
    for item in decision['checks']:
        ac,base=pool.loc[item['arm']],pool.loc[item['baseline']]
        flags=dict(all_gain2pct=bool(ac.rmse_all<=.98*base.rmse_all),high_gain5pct=bool(ac.rmse_high<=.95*base.rmse_high),ordinary_no_over1pct=bool(ac.rmse_clean<=1.01*base.rmse_clean),misses_not_worse=bool(ac.n_missed_events<=base.n_missed_events),false_not_worse=bool(ac.n_false_predicted_events<=base.n_false_predicted_events),timing_not_worse=bool(ac.matched_peak_time_mae<=base.matched_peak_time_mae))
        acf=met[(met.arm==item['arm'])&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
        baf=met[(met.arm==item['baseline'])&(met.fold!='pooled')&(met.scope=='all_available')].set_index('fold')
        flags['no_fold_high_over5pct_worse']=bool((acf.rmse_high<=1.05*baf.rmse_high).all())
        for k,v in flags.items():assert item[k]==v
        assert item['passed']==all(flags.values());passes.append((item['arm'],all(flags.values())))
    accepted=[arm for arm in ARMS if arm!='PERSIST_6h' and all(p for a,p in passes if a==arm)]
    assert decision['accepted_candidates']==accepted and len(decision['checks'])==9
    assert all(sha(p)==h for p,h in protected.items())
    receipt=dict(passed=True,numeric_cap='2021-02-21',latest_loaded_hour=str(hourly.index[-1]),training_folds=train_info,
        independent_hourly_target_count=int(labels.size),independent_anchor_rows=len(a),anchor_source_counts=pd.Series(sources).value_counts().to_dict(),synthetic_fallback_branches=fallback_cases,
        independent_RAW_features=90,independent_SHAPE_features=90,normalized_PM_concentration_features=concentrations,unchanged_count_age_environment_features=untouched,
        feature_max_difference=feature_difference,unavailable_PM_and_environment_mutations=mutation_count,anchor_squared_loss_identity_max_absolute_difference=loss_difference,
        same_complete24_training_cohorts=True,train_only_imputer_scaler_statistics_verified=imputation_checks,
        model_replays=models_count,model_prediction_max_difference=max_prediction_difference,all24_fixed_averaging_verified=True,reference_masks_not_used_for_inference=True,
        independently_recomputed_daily_metric_groups=len(met),daily_metric_max_difference=maximum_metric_difference,independently_recomputed_event_rows=len(aa),independently_recomputed_hourly_metric_groups=hour_metric_checks,
        fixed_peak_rows_verified=len(peaks),all_four_previous_baselines_unchanged=True,protected_sources_unchanged=True,adoption_checks_verified=True,accepted_candidates=accepted,new_GAN_fits=0,
        limitations=['3hPM/24hweather publication delays and archive timezone unverified','Reused development years; not independent generalization proof','RI mixed-operator proxy; no physical soft constraints in these structural arms','No inference access to future observed values'])
    (OUT/'independent_verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
