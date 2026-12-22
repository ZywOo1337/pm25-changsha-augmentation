"""Zero-fit replay; independently builds inputs, probabilities, objective and metrics."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import average_precision_score, log_loss
from catboost import CatBoostClassifier
import audit_shared_spatial_20261019 as shared
import audit_local_residual_factorial_20261019 as pool_audit
import audit_context_pair_repaired_20261019 as obj_audit

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rethink_identifiability_20261020'
SRC=ROOT/'outputs/context_pair_correction_20261019_repaired'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def close(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-11,equal_nan=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert read(OUT/'complete.json')['completed']
    assert not (OUT/'audit_receipt.json').exists()
    for manifest in ['source_hashes.json','input_hashes.json']:
        for p,h in read(OUT/manifest).items():assert sha(p)==h,p
    # Rebuild raw features from capped CSVs rather than trusting cached tensors.
    data=shared.build([csv(ROOT/f'data/multicity_training_prefix_20261018/{c}.csv') for c in shared.CITIES])
    x=data['X'];dates=data['dates'];assert dates[-1]=='2021-02-21'
    current=np.c_[x[:,0,:56],np.stack([x[:,j][:,[1,18,19]] for j in [1,2]],axis=1).mean(1)]
    extended=np.concatenate([current]+[np.concatenate([x[:,j,:20],x[:,j,26:46]],axis=1) for j in [1,2]],axis=1)
    all_views=dict(current59=current,peer_environment139=extended)
    predictions=csv(OUT/'probe_all_dates.csv');metrics=csv(OUT/'probe_pooled_metrics.csv')
    inventories=read(OUT/'fit_inventory.json');replays=[]
    for fold,start,end in shared.FOLDS:
        ti=np.flatnonzero(dates<=str(np.datetime64(start)-np.timedelta64(8,'D')));vi=np.flatnonzero((dates>=start)&(dates<=end))
        train=bank(OUT/f'probe_inputs/{fold}/train.npz');ev=bank(OUT/f'probe_inputs/{fold}/evaluation_NO_LABELS.npz')
        residual=data['y'][ti,0]-data['base'][ti,0];target=np.ones(len(ti),int);target[residual<-25]=0;target[residual>25]=2
        np.testing.assert_array_equal(train['target'],target)
        np.testing.assert_array_equal(train['dates'],dates[ti]);np.testing.assert_array_equal(ev['dates'],dates[vi])
        assert not set(ev)&{'target','y','residual'}
        prior=np.bincount(target,minlength=3)/len(target)
        for view,v in all_views.items():
            close(train[view],v[ti]);close(ev[view],v[vi])
            for seed in [0,42,2026,3407]:
                learner='logistic' if seed==0 else 'catboost';folder=OUT/f'probe_fits/{fold}/{view}/{learner}_{seed}'
                if seed==0:
                    model=bank(folder/'model.npz');close(model['mean'],v[ti].mean(0))
                    scale=v[ti].std(0);scale[scale==0]=1;close(model['scale'],scale)
                    proba=softmax(((v[vi]-model['mean'])/model['scale'])@model['coef'].T+model['intercept'],axis=1)
                else:
                    model=CatBoostClassifier();model.load_model(str(folder/'model.cbm'))
                    proba=model.predict_proba(v[vi]);assert model.tree_count_==400
                    params=model.get_all_params();assert params['random_seed']==seed
                    assert params['class_weights']==[1.,1.,1.] if 'class_weights' in params else True
                pred=csv(folder/'predictions_NO_LABELS.csv');saved=pred[['p_negative','p_middle','p_positive']].to_numpy()
                close(saved,proba);close(saved.sum(1),np.ones(len(saved)))
                close(pred[['prior_negative','prior_middle','prior_positive']],np.tile(prior,(len(saved),1)))
                replays.append(dict(kind='classifier',fold=fold,view=view,seed=seed,max_forward_error=float(abs(proba-saved).max())))
    # Independently score classification probabilities (no runner import).
    for (view,learner,seed),d in predictions.groupby(['view','learner','seed']):
        row=metrics[(metrics.view==view)&(metrics.learner==learner)&(metrics.seed==seed)].iloc[0]
        ids=np.searchsorted(dates,d.date);r=data['y'][ids,0]-data['base'][ids,0]
        target=np.where(r<-25,0,np.where(r>25,2,1));np.testing.assert_array_equal(target,d.target)
        p=d[['p_negative','p_middle','p_positive']].to_numpy();prior=d[['prior_negative','prior_middle','prior_positive']].to_numpy()
        close(row.logloss,log_loss(target,p,labels=[0,1,2]));close(row.prior_logloss,log_loss(target,prior,labels=[0,1,2]))
        for label,name in [(0,'negative'),(2,'positive')]:
            positive=target==label;close(row[name+'_AP'],average_precision_score(positive,p[:,label]));close(row[name+'_brier'],((p[:,label]-positive)**2).mean())
            close(row[name+'_prior_brier'],((prior[:,label]-positive)**2).mean())
            for th in [.1,.5]:
                flag=p[:,label]>=th;tp=np.sum(flag&positive);fp=np.sum(flag&~positive);stem=f'{name}_t{th}'
                close(row[stem+'_tp'],tp);close(row[stem+'_fp'],fp);close(row[stem+'_recall'],tp/positive.sum());close(row[stem+'_fpr'],fp/(~positive).sum())
    daily=csv(OUT/'all_daily_predictions.csv');fm=csv(OUT/'fold_metrics.csv');pm=csv(OUT/'pooled_metrics.csv');event_saved=csv(OUT/'event_metrics.csv')
    newarms=['BK_bounded_pair','BKP_bounded_pair_soft']; independent_folds=[];independent_events=[]
    for seed in [42,2026,3407]:
        for fold,_,_ in shared.FOLDS:
            old=bank(SRC/f'inputs/seed_{seed}/fold_{fold}/fit_arrays.npz');oe=bank(SRC/f'inputs/seed_{seed}/fold_{fold}/evaluation_inputs_NO_LABELS.npz')
            tr=bank(OUT/f'repair_inputs/seed_{seed}/fold_{fold}/train.npz');ev=bank(OUT/f'repair_inputs/seed_{seed}/fold_{fold}/evaluation_NO_LABELS.npz')
            z=(old['kappa']-old['kappa_mean'])/old['kappa_scale'];u=z/np.hypot(1,z);mean=u.mean(0);scale=u.std(0)
            ze=(oe['kappa']-old['kappa_mean'])/old['kappa_scale'];ue=ze/np.hypot(1,ze)
            h=old['H_K_pair_context'].copy();he=oe['H_K_pair_context'].copy();h[:,-3:]=(u-mean)/scale;he[:,-3:]=(ue-mean)/scale
            close(tr['H'],h);close(ev['H'],he);close(tr['center'],mean);close(tr['scale'],scale)
            assert np.max(abs(u))<=1 and np.max(abs(ue))<=1
            for arm in newarms:
                kind='K_pair_context' if arm==newarms[0] else 'KP_pair_context_soft'
                folder=OUT/f'repair_fits/seed_{seed}/fold_{fold}/{arm}';model=bank(folder/'model.npz');rec=read(folder/'fit_receipt.json');theta=model['theta']
                # Prior audit's independently derived objective, no optimization.
                value=obj_audit.objective(theta,h,old['q'],kind)
                for k in ['objective','mse','ridge_term','sign_penalty','gradient','KKT_Linf']:close(value[k],rec[k])
                assert value['KKT_Linf']<=rec['KKT_limit'] and min(theta[0],theta[1],1-theta[:2].sum())>=-1e-9
                raw=oe['base']+float(old['s'])*(he@theta);pred=np.maximum(raw,0)
                d=daily[(daily.seed==seed)&(daily.fold==int(fold))&(daily.arm==arm)]
                close(d.predicted_pm25,pred);close(d.unclipped_prediction,raw)
                metric,events=shared.metric_oracle.scores(d.date.to_numpy(str),d.observed_pm25.to_numpy(),d.observed_lag1.to_numpy(),pred)
                saved=fm[(fm.seed==seed)&(fm.fold==int(fold))&(fm.arm==arm)].iloc[0]
                for key in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost','matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']:
                    close(metric[key],saved[key])
                # Compare all event assignments, not just aggregate counts.
                se=event_saved[(event_saved.seed==seed)&(event_saved.fold==int(fold))&(event_saved.arm==arm)].sort_values('event_id')
                assert len(se)==len(events)
                for (_,sr),er in zip(se.iterrows(),events):
                    for key in ['observed_peak','prediction_at_observed_peak','amplitude_error_at_observed_peak','matched','peak_offset_days']:
                        close(sr[key],np.nan if er[key] is None else er[key])
                independent_folds.append(dict(seed=seed,fold=fold,arm=arm,**metric));independent_events.extend([dict(seed=seed,fold=fold,arm=arm,**e) for e in events])
                replays.append(dict(kind='repair',seed=seed,fold=fold,arm=arm,max_forward_error=float(abs(pred-d.predicted_pm25.to_numpy()).max()),KKT_Linf=value['KKT_Linf']))
        for arm in newarms:
            d=daily[(daily.seed==seed)&(daily.arm==arm)];m=[v for v in independent_folds if v['seed']==seed and v['arm']==arm];e=[v for v in independent_events if v['seed']==seed and v['arm']==arm]
            pool=pool_audit.pool(d,e,m);saved=pm[(pm.seed==seed)&(pm.arm==arm)].iloc[0]
            for k,v in pool.items():
                if k in saved:close(saved[k],v)
    assert len(replays)==42
    # Existing daily results must remain exact when carried forward.
    original=csv(SRC/'all_daily_predictions.csv');cached=daily[~daily.arm.isin(newarms)]
    pd.testing.assert_frame_equal(original,cached.reset_index(drop=True),check_dtype=False)
    for p,h in read(OUT/'source_hashes.json').items():assert sha(p)==h,p
    pd.DataFrame(replays).to_csv(OUT/'audit_replays.csv',index=False)
    receipt=dict(verified=True,new_fits=0,replayed_classifier_models=24,replayed_concentration_models=18,feature_rebuild_from_capped_CSV=True,
        numerical_date_cap='2021-02-21',old_results_unchanged=True,all_new_events_checked=True,
        max_forward_error=max(x['max_forward_error'] for x in replays),audit_script_sha256=sha(__file__))
    (OUT/'audit_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(receipt)
if __name__=='__main__':main()
