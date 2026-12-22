"""Zero-fit audit with a standalone float32-split/float64-leaf JSON oracle.

Does not import the new runner or use CatBoost predictions to certify output.
Greedy training decisions are not retrained; fitted trees, fixed parameters,
input provenance, temporal splits, prediction formulas and metrics are checked.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import audit_peak_window_timing_20261018 as metrics
import numpy as np
import pandas as pd
import catboost

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/tabular_signal_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'
REVIEW=ROOT/'diagnostics/tabular_signal_review_20261018'
SEEDS=[42,2026,3407]
ARMS={'C46_real':(False,False),'C46_GAN':(False,True),'C50_real':(True,False),'C50_GAN':(True,True)}
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
SOURCES={}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def write(p,v):
    assert not Path(p).exists(),p
    Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def calendar(dates):
    result=[]
    for value in dates:
        d=pd.Timestamp(str(value));jan=pd.Timestamp(year=d.year,month=1,day=1);nextjan=pd.Timestamp(year=d.year+1,month=1,day=1)
        annual=2*np.pi*(d-jan).days/(nextjan-jan).days;weekly=2*np.pi*d.dayofweek/7
        result.append([np.sin(annual),np.cos(annual),np.sin(weekly),np.cos(weekly)])
    return np.asarray(result)


def json_predict(model,X):
    """Evaluate all oblivious trees, independent of the CatBoost runtime."""
    x=np.asarray(X,dtype=np.float32)
    assert np.isfinite(x).all() and 'oblivious_trees' in model
    features={f['feature_index']:f['flat_feature_index'] for f in model['features_info']['float_features']}
    prediction=np.zeros(len(x),dtype=np.float64)
    for tree in model['oblivious_trees']:
        index=np.zeros(len(x),dtype=np.int64)
        for j,split in enumerate(tree.get('splits') or []):
            assert split['split_type']=='FloatFeature'
            col=features[split['float_feature_index']]
            index|=(x[:,col]>np.float32(split['border'])).astype(np.int64)<<j
        leaves=np.asarray(tree['leaf_values'],dtype=np.float64)
        assert len(leaves)==2**len(tree.get('splits') or [])
        prediction+=leaves[index]
    scale,bias=model['scale_and_bias'];assert len(bias)==1
    return prediction*scale+bias[0]


def check_prediction(frame,dates,y,lag,pred):
    assert frame.date.tolist()==list(dates)
    np.testing.assert_array_equal(frame.observed_pm25,y);np.testing.assert_array_equal(frame.observed_lag1,lag)
    np.testing.assert_allclose(frame.unclipped_prediction,pred,atol=1e-9,rtol=1e-12)
    np.testing.assert_allclose(frame.predicted_pm25,np.maximum(pred,0),atol=1e-9,rtol=1e-12)
    return float(np.max(abs(frame.unclipped_prediction.to_numpy()-pred)))


def check_fit(folder,X,y,weight,VX,dates,vy,lag,protocol):
    actual=bank(folder/'fit_arrays.npz')
    np.testing.assert_array_equal(actual['X'][:,:46],X[:,:46])
    if X.shape[1]>46:np.testing.assert_allclose(actual['X'][:,46:],X[:,46:],atol=1e-14,rtol=1e-12)
    for key,expected in [('y',y),('weight',weight)]:np.testing.assert_array_equal(actual[key],expected)
    receipt=js(folder/'fit_receipt.json');assert receipt['actual_new_fits']==1 and receipt['trees']==1200
    assert not receipt['validation_passed_to_fit'] and not receipt['early_stopping'] and not receipt['best_iteration_selection']
    model=js(folder/'model.json');track(folder/'model.cbm')
    assert len(model['oblivious_trees'])==1200
    names=[f['feature_id'] for f in model['features_info']['float_features']]
    assert names==actual['feature_names'].tolist()
    effective=js(folder/'effective_parameters.json')
    for key,value in protocol['hyperparameters'].items():
        if key in effective:
            if isinstance(value,float):np.testing.assert_allclose(effective[key],value,rtol=1e-6,atol=1e-9)
            else:assert effective[key]==value,(key,effective[key],value)
    assert effective['random_seed']==receipt['seed'] and not effective['use_best_model']
    learn=js(folder/'learn_metrics.json');assert set(learn)=={'learn'} and len(learn['learn']['RMSE'])==1200
    pred=json_predict(model,VX);frame=csv(folder/'predictions.csv')
    error=check_prediction(frame,dates,vy,lag,pred)
    # The pointwise oracle can evaluate an endpoint without any other day's data.
    np.testing.assert_array_equal(json_predict(model,VX[:1]),pred[:1])
    return dict(folder=str(folder),passed=True,trees=1200,forward_error=error),frame


def main():
    assert not REVIEW.exists(),'Do not overwrite an audit.'
    # Explicitly disable fitting in this process; CBM replay is unnecessary.
    catboost.CatBoostRegressor.fit=lambda *a,**k:(_ for _ in ()).throw(AssertionError('No fits in audit'))
    completed=js(OUT/'run_complete.json');assert completed['completed'] and completed['actual_new_predictor_fits']==18
    assert completed['training_OOF_fits']==6 and completed['full_prefix_fits']==12 and completed['new_GAN_fits']==0
    protocol=js(OUT/'protocol_before_training.json')['protocol']
    assert protocol['primary']=='H_half' and protocol['hyperparameters']['iterations']==1200
    assert js(OUT/'training_started.json')['protocol_sha256']==sha(OUT/'protocol_before_training.json')
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz')
    assert max(a['dates'])=='2021-02-21' and v['dates'].tolist()==pd.date_range('2021-03-01','2022-02-28').strftime('%Y-%m-%d').tolist()
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json']:
        assert sha(track(OUT/name))==sha(track(OLD/name))
    cal=calendar(a['dates']);vc=calendar(v['dates']);cc=bank(OUT/'training_calendar.npz')
    np.testing.assert_allclose(cc['calendar'],cal,atol=1e-14,rtol=1e-12)
    checks=[];frames={}
    for fold,start,end in FOLDS:
        split=bank(OUT/f'oof/fold_{fold}/split.npz');dates=a['dates'].astype('datetime64[D]')
        ti=np.flatnonzero(dates<=np.datetime64(start)-np.timedelta64(8,'D'))
        vi=np.flatnonzero((dates>=np.datetime64(start))&(dates<=np.datetime64(end)))
        np.testing.assert_array_equal(ti,split['train_positions']);np.testing.assert_array_equal(vi,split['validation_positions'])
        assert dates[vi].max()<=np.datetime64('2021-02-21')
        for arm in ['C46_real','C50_real']:
            X=np.column_stack([a['X_raw'],cal]) if ARMS[arm][0] else a['X_raw']
            c,f=check_fit(OUT/f'oof/fold_{fold}/{arm}',X[ti],a['y_raw'][ti],np.ones(len(ti)),X[vi],
                a['dates'][vi],a['y_raw'][vi],a['X_raw'][vi,20],protocol)
            checks.append(c);frames[(fold,arm)]=f
    oof=csv(OUT/'training_OOF_metrics.csv');assert len(oof)==6
    for row in oof.itertuples():
        frame=frames[(str(row.fold),row.arm)]
        m,_=metrics.scores(frame.date.to_numpy(str),frame.observed_pm25.to_numpy(),frame.observed_lag1.to_numpy(),frame.predicted_pm25.to_numpy())
        for key,value in m.items():
            if hasattr(row,key):metrics.field_error(getattr(row,key),value)
    table=csv(OUT/'validation_metrics.csv');events=csv(OUT/'event_metrics.csv');assert len(table)==18 and len(events)==216
    daily=[];event_error=0.
    for seed in SEEDS:
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz')
        assert sha(OUT/f'generation/seed_{seed}/accepted.npz')==sha(track(OLD/f'generation/seed_{seed}/accepted.npz'))
        aux_cal=calendar(a['dates'][aux['source_positions']])
        p=csv(OUT/f'cached/seed_{seed}/predictions.csv')
        original=csv(OLD/f'predictor/seed_{seed}/arm_P_pool/rmse_selected/predictions.csv')
        pd.testing.assert_frame_equal(p,original,check_exact=True)
        for arm,(use_calendar,use_gan) in ARMS.items():
            X=np.column_stack([a['X_raw'],cal]) if use_calendar else a['X_raw']
            VX=np.column_stack([v['X_raw'],vc]) if use_calendar else v['X_raw']
            target=a['y_raw'];weight=np.ones(len(target))
            if use_gan:
                AX=np.column_stack([aux['X_raw'],aux_cal]) if use_calendar else aux['X_raw']
                X=np.concatenate([X,AX]);target=np.r_[target,aux['y_raw']];weight=np.r_[weight,np.full(109,.1)]
            c,f=check_fit(OUT/f'final/seed_{seed}/{arm}',X,target,weight,VX,v['dates'],v['y_raw'],v['observed_lag1'],protocol)
            checks.append(c)
        tree=csv(OUT/f'final/seed_{seed}/C50_GAN/predictions.csv');blend=csv(OUT/f'final/seed_{seed}/H_half/predictions.csv')
        expected=.5*p.predicted_pm25.to_numpy()+.5*tree.predicted_pm25.to_numpy()
        check_prediction(blend,v['dates'],v['y_raw'],v['observed_lag1'],expected)
    for row in table.itertuples():
        f=csv(row.prediction_path)
        assert f.date.tolist()==v['dates'].tolist()
        np.testing.assert_array_equal(f.observed_pm25,v['y_raw']);np.testing.assert_array_equal(f.observed_lag1,v['observed_lag1'])
        m,ee=metrics.scores(v['dates'],v['y_raw'],v['observed_lag1'],f.predicted_pm25.to_numpy())
        for key,val in m.items():
            if hasattr(row,key):event_error=max(event_error,metrics.field_error(getattr(row,key),val))
        actual=events[events.seed.eq(row.seed)&events.arm.eq(row.arm)].sort_values('event_id')
        assert len(actual)==12
        for (_,rr),expected in zip(actual.iterrows(),ee):
            for key,value in expected.items():event_error=max(event_error,metrics.field_error(rr[key],value))
        d,_=metrics.detection_diagnostics(v['dates'],v['y_raw'],f.predicted_pm25.to_numpy(),ee,row.seed,row.arm,row.policy,row.arm=='P_pool')
        daily.append(d)
    decision=js(OUT/'screening_decision.json');outcomes=[];solved=[]
    for row in decision['results']:
        c=table[table.seed.eq(row['seed'])&table.arm.eq('P_pool')].iloc[0]
        q=table[table.seed.eq(row['seed'])&table.arm.eq('H_half')].iloc[0]
        req=dict(weighted_timing_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            all_RMSE_not_more=q.rmse_all<=c.rmse_all,high_RMSE_not_more=q.rmse_high<=c.rmse_high,
            ordinary_RMSE_not_more=q.rmse_clean<=c.rmse_clean,event_amplitude_RMSE_not_more=q.event_peak_amplitude_rmse<=c.event_peak_amplitude_rmse)
        ok=all(req.values());done=bool(ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        assert row['requirements']==req and row['improved']==ok and row['solved']==done
        outcomes.append(ok);solved.append(done)
    assert decision['improved_all_three']==all(outcomes)==completed['primary_improved']
    assert decision['solved_all_three']==all(solved)==completed['lag_solved']
    inventory=csv(OUT/'fit_inventory.csv');assert len(inventory)==18 and inventory.actual_new_fits.sum()==18
    assert inventory.phase.eq('training_OOF').sum()==6 and inventory.phase.eq('full_prefix').sum()==12
    support=csv(OUT/'training_augmentation_support.csv')
    support_receipt=js(OUT/'training_augmentation_support_receipt.json')
    assert support_receipt['new_model_fits']==support_receipt['optimizer_steps']==0
    assert support_receipt['script_sha256']==sha(track(ROOT/'diagnose_tabular_augmentation_support_20261018.py'))
    for row in support.itertuples():
        if row.source=='real':yy,ll,ww=a['y_raw'],a['X_raw'][:,20],1.
        else:
            gg=bank(OUT/f'generation/seed_{row.seed}/accepted.npz');yy,ll,ww=gg['y_raw'],gg['X_raw'][:,20],.1
        assert row.rows==len(yy) and row.high_rows==np.sum(yy>75) and row.gt150==np.sum(yy>150)
        np.testing.assert_allclose(row.weighted_mass,len(yy)*ww,atol=1e-12,rtol=1e-12)
        assert row.steep_high_rise_rows==np.sum((yy>75)&(yy-ll>20))
    incident=js(OUT/'preparatory_metadata_scope_incident.json');assert incident['occurred'] and not incident['used_for_current_model_inputs_or_diagnosis']
    for path,h in js(OUT/'source_hashes.json').items():assert sha(track(path))==h,path
    legacy=js(OUT/'legacy_protection_hashes.json')
    for path,h in legacy.items():assert sha(path)==h,path
    for name in ['audit_tabular_signal_20261018.py','audit_peak_window_timing_20261018.py','audit_seasonal_pilot_20261017.py']:track(ROOT/name)
    REVIEW.mkdir(parents=True)
    pd.DataFrame(daily).to_csv(REVIEW/'independent_daily_detection.csv',index=False)
    receipt=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),new_predictor_fits=18,training_OOF_fits=6,
        full_prefix_fits=12,new_GAN_fits=0,blend_fits=0,audit_fits=0,audit_optimizer_steps=0,
        independent_JSON_tree_prediction_reconstruction=True,max_JSON_forward_error=max(x['forward_error'] for x in checks),
        fitted_tree_count_each=1200,validation_not_used_in_fit_or_iteration_selection=True,calendar_and_synthetic_provenance_checked=True,
        event_metric_error=event_error,evaluation_rows=18,event_rows=216,legacy_files_unchanged=len(legacy),
        maximum_model_training_numeric_date='2021-02-21',maximum_evaluation_numeric_date='2022-02-28',no_outer_evaluation=True,
        metadata_scope_incident_documented=True,primary_solved=completed['lag_solved'],adopted=False,checks=checks)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',receipt)
    summary={k:v for k,v in receipt.items() if k!='checks'}
    summary.update(auditor_sha256=sha(__file__),integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
