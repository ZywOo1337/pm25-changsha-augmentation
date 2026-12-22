"""Independent replay of natural-state mixture, supervision and metrics."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from audit_forecast_repair_20261024 import segment_metrics
from audit_forecast_retention_20261026 import event_rows,compare_scalar
import aligned_reference_pipeline_20261021 as ref

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/forecast_regime_gate_20261027';PREV=ROOT/'outputs/forecast_hourly_chem_20261027';OLD=ROOT/'outputs/forecast_retention_20261026';TRAJ=ROOT/'outputs/forecast_trajectory_20261025'
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b,tol=1e-8):np.testing.assert_allclose(a,b,rtol=1e-12,atol=tol,equal_nan=True)

def main():
    assert js(OUT/'completion.json')['completed'] and js(PREV/'independent_verification.json')['passed']
    protected=js(OUT/'protected_sources.json');assert all(sha(p)==v for p,v in protected.items())
    with np.load(TRAJ/'future_label_audit.npz',allow_pickle=False) as z:
        dates=z['dates'];assert dates[-1]==ref.CAP and np.all(dates<=ref.CAP)
        hours=z['hourly_pm25'];y=z['daily_pm25'];complete=z['complete24']
    x=pd.read_csv(PREV/'features_CHEM_REGION.csv',float_precision='round_trip');cal=pd.read_csv(OLD/'calendar_manifest.csv',float_precision='round_trip')
    assert dates.tolist()==cal.date.tolist() and x.columns.tolist()==js(OUT/'feature_names.json') and len(x.columns)==126
    ready=cal.paired_input_available.to_numpy(bool);a=cal.preissue_anchor.to_numpy();pred=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip');probs=pd.read_csv(OUT/'gate_probabilities_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    hm=pd.read_csv(OUT/'hourly_metrics.csv',dtype={'fold':str},float_precision='round_trip');ledger=js(OUT/'fit_ledger.json');nmodels=0;maxdiff=0.;hourcheck=0
    for name,cut,start,stop in ref.FOLDS:
        ids=np.load(OLD/f'fold_{name}/training_calendar_ids.npy');fd=OUT/f'fold_{name}';np.testing.assert_array_equal(ids,np.load(fd/'training_calendar_ids.npy'))
        source=pd.to_datetime(cal.target_source_last);expected=np.flatnonzero(ready&np.isfinite(y)&complete&(dates<=cut)&(source<=pd.Timestamp(cut)+pd.Timedelta(hours=23)))
        np.testing.assert_array_equal(ids,expected);assert np.isfinite(hours[ids]).all()
        cl=(hours[ids].mean(1)>75).astype(int);prev=float(cl.mean());four=np.column_stack([hours[ids,h:h+6].mean(1) for h in [0,6,12,18]]);weights=a[ids]**2/np.mean(a[ids]**2)
        with np.load(fd/'training_supervision.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['calendar_ids'],ids);np.testing.assert_array_equal(z['class_label'],cl);close(z['anchor'],a[ids],0);close(z['future_block_means'],four,0);close(z['ratio_weights'],weights,0)
        item=next(z for z in ledger if z['fold']==name);assert item['train_n']==len(ids) and item['low_n']==int((cl==0).sum()) and item['high_n']==int((cl==1).sum());close(item['train_frequency'],prev,0)
        assert sha(fd/'training_calendar_ids.npy')==item['training_ids_sha256'] and item['feature_columns']==list(x.columns)
        assert sha(item['classifier']['path'])==item['classifier']['sha256'];model=joblib.load(item['classifier']['path']);nmodels+=1
        assert model.classes_.tolist()==[0,1] and list(model.feature_names_in_)==list(x.columns)
        close(model._baseline_prediction.item(),np.log(prev/(1-prev)))
        params=model.get_params();assert params['max_iter']==200 and params['learning_rate']==.05 and params['max_leaf_nodes']==15 and params['l2_regularization']==1 and params['early_stopping'] is False and params['random_state']==42
        ev=np.flatnonzero((dates>=start)&(dates<=stop));inf=ev[ready[ev]]
        with threadpool_limits(limits=2):p=model.predict_proba(x.iloc[inf])[:,1]
        assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
        outputs=np.empty((len(inf),2,4))
        for entry in item['experts']:
            state,head=entry['state'],entry['head'];mask=cl==state
            assert entry['training_n']==int(mask.sum()) and sha(entry['path'])==entry['sha256']
            m=joblib.load(entry['path']);nmodels+=1;assert list(m.feature_names_in_)==list(x.columns)
            params=m.get_params();assert params['max_iter']==200 and params['learning_rate']==.05 and params['max_leaf_nodes']==15 and params['l2_regularization']==1 and params['early_stopping'] is False and params['random_state']==42
            close(m._baseline_prediction.item(),np.average(four[mask,head]/a[ids[mask]],weights=weights[mask]))
            with threadpool_limits(limits=2):outputs[:,state,head]=np.maximum(m.predict(x.iloc[inf]),0)*a[inf]
        with np.load(fd/'predicted_hour_trajectories.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['dates'],dates[ev]);np.testing.assert_array_equal(z['inference_calendar_ids'],inf);close(z['reference_hours'],hours[ev],0);close(z['probability'],p);close(z['training_frequency'],prev);close(z['expert_blocks'],outputs)
            gp=probs[probs.fold==name].sort_values('date');assert gp.date.tolist()==dates[ev].tolist()
            close(gp.loc[ready[ev],'natural_probability'],p);close(gp.train_frequency,prev);close(gp.reference_pm25,y[ev]);np.testing.assert_array_equal(gp.evaluable,cal.paired_evaluable.iloc[ev])
            for arm,gate in [('GATE_MODEL',p),('GATE_CONSTANT',np.full(len(inf),prev))]:
                blocks=outputs[:,0,:]*(1-gate[:,None])+outputs[:,1,:]*gate[:,None];trajectory=np.repeat(blocks,6,axis=1);whole=np.full((len(ev),24),np.nan);whole[ready[ev]]=trajectory
                close(z[arm],whole);g=pred[(pred.fold==name)&(pred.arm==arm)].sort_values('date');assert g.date.tolist()==dates[ev].tolist();close(g.reference_pm25,y[ev]);close(g.preissue_anchor,a[ev]);np.testing.assert_array_equal(g.input_available,ready[ev]);np.testing.assert_array_equal(g.evaluable,cal.paired_evaluable.iloc[ev]);np.testing.assert_array_equal(g.complete24,(cal.paired_evaluable&cal.complete24_target).iloc[ev]);np.testing.assert_array_equal(g.common834,(cal.paired_evaluable&cal.old834_evaluable).iloc[ev]);np.testing.assert_array_equal(np.isfinite(g.predicted_pm25),ready[ev])
                diff=float(np.max(abs(g.loc[g.input_available,'predicted_pm25'].to_numpy()-trajectory.mean(1))));assert diff<1e-8;maxdiff=max(maxdiff,diff)
                for row in hm[(hm.fold==name)&(hm.arm==arm)].itertuples():
                    mask=(cal.paired_evaluable if row.scope=='all_available' else cal.paired_evaluable&cal.complete24_target).iloc[ev].to_numpy();h=row.horizon-1;ok=mask&np.isfinite(hours[ev,h])&np.isfinite(whole[:,h]);err=whole[ok,h]-hours[ev[ok],h];assert len(err)==row.n;close([np.sqrt(np.mean(err**2)),err.mean()],[row.rmse,row.bias]);hourcheck+=1
    assert nmodels==27 and hourcheck==288
    old=pd.read_csv(PREV/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    for arm in ['CHEM_REGION','ENV_BLOCK6','RATIO_SHAPE']:
        before=old[old.arm==arm].sort_values('date').reset_index(drop=True);after=pred[pred.arm==arm].sort_values('date').reset_index(drop=True)
        assert before.date.tolist()==after.date.tolist()
        for col in ['predicted_pm25','reference_pm25','preissue_anchor']:close(before[col],after[col],0)
        for col in ['fold','seed','input_available','evaluable','complete24','common834']:np.testing.assert_array_equal(before[col],after[col])
    metrics=pd.read_csv(OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip');actual=pd.read_csv(OUT/'events.csv',dtype={'fold':str},float_precision='round_trip');expected=[];metricdiff=0.
    for row in metrics.to_dict('records'):
        g=pred[pred.arm==row['arm']]
        if row['fold']!='pooled':g=g[g.fold==row['fold']]
        g=g.sort_values('date');mask=g[{'all_available':'evaluable','complete24':'complete24','common834':'common834'}[row['scope']]].to_numpy(bool);scores=segment_metrics(g,mask)
        for k,v in scores.items():
            if k in row:
                compare_scalar(v,row[k])
                if v is not None and not isinstance(v,str) and np.isfinite(v):metricdiff=max(metricdiff,abs(float(v)-float(row[k])))
        expected.extend(dict(**{k:row[k] for k in ['arm','fold','seed','scope']},**e) for e in event_rows(g,mask))
    assert len(metrics)==60;expected=pd.DataFrame(expected);order=['arm','fold','seed','scope','observed_start','observed_end'];aa=actual.sort_values(order).reset_index(drop=True);bb=expected.sort_values(order).reset_index(drop=True)
    assert len(aa)==len(bb) and set(aa.columns)==set(bb.columns)
    for col in bb:
        for u,v in zip(bb[col],aa[col]):compare_scalar(u,v)
    pm=pd.read_csv(OUT/'probability_metrics.csv',dtype={'fold':str},float_precision='round_trip')
    rel=pd.read_csv(OUT/'probability_reliability.csv',dtype={'fold':str},float_precision='round_trip')
    for fold,g in [('pooled',probs)]+list(probs.groupby('fold')):
        g=g[g.evaluable];truth=(g.reference_pm25.to_numpy()>75).astype(int)
        for kind in ['natural_probability','train_frequency']:
            values=g[kind].to_numpy();row=pm[(pm.fold==fold)&(pm.kind==kind)].iloc[0];assert row.n==len(g) and row.n_high==truth.sum();close(row.brier,np.mean((values-truth)**2));close(row.mean_probability,values.mean());close(row.observed_frequency,truth.mean())
            groups=np.minimum((values*10).astype(int),9)
            for k in range(10):
                rr=rel[(rel.fold==fold)&(rel.kind==kind)&(rel.bin==k)].iloc[0];mask=groups==k;assert rr.n==mask.sum()
                if mask.any():close(rr.mean_probability,values[mask].mean());close(rr.observed_frequency,truth[mask].mean())
                else:assert pd.isna(rr.mean_probability) and pd.isna(rr.observed_frequency)
    peaks=pd.read_csv(OUT/'fixed_five_peaks.csv',float_precision='round_trip');assert len(peaks)==25
    for row in peaks.itertuples():
        g=pred[pred.arm==row.arm];p=g[g.date==row.anchor_date].iloc[0];close([row.reference_at_anchor,row.prediction_at_anchor],[p.reference_pm25,p.predicted_pm25]);day=pd.Timestamp(row.anchor_date)
        w=g[g.date.between(str((day-pd.Timedelta(days=5)).date()),str((day+pd.Timedelta(days=5)).date()))&g.predicted_pm25.notna()];top=w.loc[w.predicted_pm25.idxmax()];assert top.date==row.window_max_prediction_date;close(top.predicted_pm25,row.window_max_prediction)
        if np.isfinite(p.reference_pm25):assert row.window_max_offset_from_anchor_days==(pd.Timestamp(top.date)-day).days and row.reference_anchor_available
        else:assert pd.isna(row.window_max_offset_from_anchor_days) and not row.reference_anchor_available
    assert all(sha(p)==v for p,v in protected.items())
    result=dict(passed=True,cap=ref.CAP,previous_input_independent_audit_passed=True,model_replays=nmodels,model_prediction_max_difference=maxdiff,training_labels_rebuilt_from_24hours=True,training_natural_probability_verified=True,expert_weight_means_verified=True,probability_metrics_recomputed=len(pm),reliability_bins_recomputed=len(rel),no_true_label_at_inference_verified=True,fixed_24hour_average_verified=True,old_predictions_unchanged=True,daily_metric_groups=len(metrics),daily_metric_max_difference=metricdiff,hourly_metric_groups=hourcheck,event_rows=len(aa),fixed_peak_rows=len(peaks),protected_sources_unchanged=True,limitations=['inherited3h source latency and time zone unverified','already reused development years','no new GAN or physics loss'])
    (OUT/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
