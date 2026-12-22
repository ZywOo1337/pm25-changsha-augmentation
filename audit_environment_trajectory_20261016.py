"""Independent zero-fit audit of the two observed environmental trajectories.

No fitting runner or its prefix/history/encoding constructors are imported.
Original daily values are read with the existing independently capped loader.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import audit_context_expansion_predictions_20261016 as P

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/environment_trajectory_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
BASELINE=ROOT/'outputs/peak_rise_process_20261016'
ORIGINAL=ROOT/'outputs/class_consistency_20261013'
A=P.A;NAMES=list(A.NAMES);BASE=list(A.BASE);LAG=BASE.index('PM25_lag1');FOLDS=A.FOLDS
ENV=['MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP']
CELLS={'baseline':('baseline',False,False),
       'stats_rise':('stats',True,False),'stats_phase':('stats',False,True),'stats_both':('stats',True,True),
       'raw_rise':('raw',True,False),'raw_phase':('raw',False,True),'raw_both':('raw',True,True)}
ENCODINGS=('stats','raw');ROLES=('rise','phase');ARMS=('real_only','bootstrap','parent_epoch100')
FEATURE_SHA='5c1ad32329564d7d0e5f2a192c71fe58baf63ee256a5b21159a80d4c76c9dfd3'
SOURCES={};P.SOURCES=SOURCES;A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;js=A.js;csv=A.csv;load=A.load;npz=A.npz;same=A.same
FIT_CHECKS=[];PRED_CHECKS=[];FEATURE_CHECKS=[]


def names_for(encoding):
    if encoding=='baseline':return list(NAMES)
    extra=([f'{n}_environment_lag{k}' for k in (7,6,5,4,3,2,1) for n in ENV] if encoding=='raw' else
           [f'{n}_environment_past_mean3' for n in ENV[:-1]]+[f'{n}_environment_past_slope7' for n in ENV])
    return NAMES+extra


def rebuild_windows(data,ids):
    ids=np.asarray(ids);assert ids.ndim==1 and np.issubdtype(ids.dtype,np.integer)
    assert ids.min()>=7 and ids.max()<len(data)
    assert data.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    windows=[]
    for endpoint in ids:
        frame=data.iloc[int(endpoint)-7:int(endpoint)]
        assert len(frame)==7 and frame.date.iloc[-1]==data.date.iloc[endpoint]-pd.Timedelta(days=1)
        assert frame.date.iloc[0]==data.date.iloc[endpoint]-pd.Timedelta(days=7)
        windows.append(frame[ENV].to_numpy(float))
    return np.asarray(windows,dtype=np.float64)


def encode_independently(x38,history,encoding):
    assert x38.shape[1]==38 and history.shape==(len(x38),7,17)
    if encoding=='raw':extra=history.reshape(len(history),119)
    else:
        mean=(history[:,4,:]+history[:,5,:]+history[:,6,:])/3.
        # Explicit seven-day OLS formula, independent of the module's einsum.
        slope=(-3.*history[:,0,:]-2.*history[:,1,:]-history[:,2,:]+history[:,4,:]+2.*history[:,5,:]+3.*history[:,6,:])/28.
        extra=np.concatenate([mean[:,:16],slope],axis=1)
    return np.concatenate([x38,extra],axis=1)


def check_features(saved,data,x38,ids,validation=False):
    assert set(saved)==({'history7_raw17','full_x38','full_x_stats','full_x_raw','context_id'} if validation else
                        {'history7_raw17','full_x_stats','full_x_raw','context_id'})
    same(saved['context_id'],ids)
    history=rebuild_windows(data,ids)
    same(saved['history7_raw17'],history)
    same(history[:,-1,1],x38[:,NAMES.index('NO2_lag1')])
    same(history[:,-3:,16].mean(axis=1),x38[:,NAMES.index('TP_past_sum3')]/3,1e-12)
    if validation:same(saved['full_x38'],x38)
    encoded={};error=0.
    for encoding in ENCODINGS:
        expected=encode_independently(x38,history,encoding)
        actual=saved['full_x_'+encoding]
        assert actual.shape==(len(x38),71 if encoding=='stats' else 157)
        same(actual[:,:38],x38)
        # Only the statistics' floating arithmetic may differ by roundoff.
        tolerance=2e-11 if encoding=='stats' else 0.
        error=max(error,same(actual,expected,tolerance))
        encoded[encoding]=actual
    FEATURE_CHECKS.append(dict(validation=validation,n_rows=len(ids),raw_history_and_raw119_exact=True,
        independent_stats33_max_abs_error=error,prefix38_unchanged=True))
    return history,encoded


def params(role,seed):
    p=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15 if role=='rise' else 7,
        min_samples_leaf=20,l2_regularization=1.,early_stopping=False,random_state=seed)
    if role=='rise':p.update(loss='quantile',quantile=.75)
    return p


def check_heads(folder,parent,real,extra,data,cutoff,seed,source):
    source_path=parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz'
    arrays=A.check_source_arrays(source_path,real,extra,cutoff)
    source_audit=js(parent/'fitted_rises/training_audit.json')
    source_fit=js(parent/'fitted_rises/density_y_delta_q75_fit_audit.json')
    assert source_fit['full_weights_sha256']==A.core.array_sha(arrays['changed_full_weights'])
    assert A.core.sha(track(folder/'source_fit_arrays.npz'))==A.core.sha(source_path)
    audit=js(folder/'training_audit.json')
    assert audit['fit_seed']==seed and audit['train_end']==cutoff
    assert audit['n_real']==len(real) and audit['n_generated']==(0 if extra is None else len(extra))
    assert audit['frozen_hashes']==A.frozen_hashes(source)
    assert Path(audit['source_npz_path']).resolve()==source_path.resolve()
    assert audit['source_npz_sha256']==A.core.sha(source_path)
    for key,value in arrays.items():assert audit['full_array_sha256'][key]==A.core.array_sha(value)
    assert source_audit['train_end']==cutoff and source_audit['fit_seed']==seed
    phase_audit=js(source_audit['source_match']['prior_audit_path'])
    assert phase_audit['sample_weight_sha256']==A.core.array_sha(arrays['original_full_weights'])
    mask=arrays['rise_mask'];ids=arrays['context_id'];x38=arrays['full_x38']
    assert phase_audit['phase_labels_sha256']==A.core.array_sha(mask.astype(int))
    histories,encoded=check_features(npz(folder/'trajectory_arrays.npz'),data,x38,ids)
    assert audit['history_sha256']==A.core.array_sha(histories)
    models={}
    for encoding in ENCODINGS:
        assert audit['encoded_sha256'][encoding]==A.core.array_sha(encoded[encoding])
        for role in ROLES:
            mode=encoding+'_'+role
            record=js(folder/f'{mode}_fit_audit.json');model=load(folder/f'{mode}.joblib')
            xx=encoded[encoding][mask] if role=='rise' else encoded[encoding]
            target=arrays['full_delta'][mask] if role=='rise' else mask.astype(int)
            weight=arrays['changed_full_weights'][mask] if role=='rise' else arrays['original_full_weights']
            assert record['mode']==mode and record['encoding']==encoding and record['role']==role
            assert record['parameters']==params(role,seed) and record['feature_names']==names_for(encoding)
            assert record['fit_seed']==seed and record['actual_new_fits']==1 and record['n_train']==len(target)
            assert record['frozen_hashes']==A.frozen_hashes(source)
            for key,value in [('fit_X',xx),('fit_y',target),('fit_weight',weight)]:
                assert record[key+'_sha256']==A.core.array_sha(value)
            same(record['fit_weight_sum'],weight.sum())
            expected_type=HistGradientBoostingRegressor if role=='rise' else HistGradientBoostingClassifier
            assert type(model) is expected_type and model.n_features_in_==xx.shape[1] and model.n_iter_==200
            assert len(model._predictors)==200 and not model.do_early_stopping_ and not model.warm_start
            for key,value in params(role,seed).items():assert model.get_params()[key]==value
            old=source.rise if role=='rise' else source.reference.classifier
            assert model.get_params()==old.get_params()
            if role=='rise':
                initial=A.quantile(target,weight,.75)
                leaf_error,leaves=A.check_pinball_leaves(model,xx,target,weight)
            else:
                same(model.classes_,np.array([0,1]));positive=float(np.average(target,weights=weight))
                initial=float(np.log(positive/(1-positive)))
                leaf_error,leaves=A.core.check_first_five_newton_steps(model,xx,target,weight,'classifier')
            baseline_error=same(model._baseline_prediction.ravel()[0],initial,1e-10)
            bin_error=A.check_bins(model,xx)
            FIT_CHECKS.append(dict(folder=str(folder),mode=mode,role=role,dimension=xx.shape[1],fit_seed=seed,
                true_past_encoding_and_original_role_specific_X_y_mask_weights_exact=True,
                weighted_initial_abs_error=baseline_error,all_bin_threshold_max_abs_error=bin_error,
                first5_leaf_equation_max_abs_error=leaf_error,first5_leaves=leaves))
            models[mode]=model
    return models,arrays


def phase_metrics(val,p):
    truth=(val.PM25.to_numpy(float)>val.PM25_lag1.to_numpy(float)).astype(int);pred=p>=.5
    n1=int(truth.sum());n0=len(truth)-n1;rank=rankdata(p,method='average')
    auc=float((rank[truth==1].sum()-n1*(n1+1)/2)/(n1*n0))
    clipped=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
    mm=dict(n=len(truth),n_rise=n1,brier_natural=float(np.mean((truth-p)**2)),
        logloss_natural=float(-np.mean(truth*np.log(clipped)+(1-truth)*np.log1p(-clipped))),
        auc_natural=auc,accuracy_threshold_0p5=float((pred==truth).mean()),
        true_positive=int((pred&(truth==1)).sum()),false_positive=int((pred&(truth==0)).sum()),
        true_negative=int((~pred&(truth==0)).sum()),false_negative=int((~pred&(truth==1)).sum()))
    y=val.PM25.to_numpy(float)
    for name,mask in [('all_rise',truth==1),('all_nonrise',truth==0),('high_rise',(y>75)&(truth==1)),('high_nonrise',(y>75)&(truth==0))]:
        mm['n_'+name]=int(mask.sum());mm['mean_probability_'+name]=float(p[mask].mean()) if mask.any() else None
    return mm


def prediction(folder,mode,val,encoded,source_path,models,paths):
    encoding,new_rise,new_phase=CELLS[mode]
    xx=encoded[encoding];x38=encoded['baseline'];lag=x38[:,LAG]
    blob=load(folder/'predictor.joblib');model=blob['model'];saved=csv(folder/'predictions.csv')
    assert blob['feature_names']==model.feature_names==names_for(encoding)
    assert blob['task']=='same_day' and not blob['formally_adopted'] and blob['source_referenced_not_standalone']
    assert model.base_names==BASE and model.encoding==encoding and model.mode==mode
    assert model.use_new_rise==new_rise and model.use_new_phase==new_phase
    assert Path(model.source_path).resolve()==source_path.resolve() and model.source_sha256==A.core.sha(source_path)
    rise_key=encoding+'_rise' if new_rise else 'old_rise'
    assert Path(model.rise_path).resolve()==Path(paths[rise_key]).resolve()
    assert model.rise_sha256==A.core.sha(model.rise_path)
    assert A.core.semantic_hash(model.rise)==A.core.semantic_hash(models[rise_key])
    if new_phase:
        phase_key=encoding+'_phase'
        assert Path(model.phase_path).resolve()==Path(paths[phase_key]).resolve()
        assert model.phase_sha256==A.core.sha(model.phase_path)
        assert A.core.semantic_hash(model.phase)==A.core.semantic_hash(models[phase_key])
    else:assert model.phase_path is None and model.phase_sha256 is None and model.phase is None
    same(saved.date,val.context_date);same(saved.observed_pm25,val.PM25);same(saved.observed_lag1,lag)
    source=load(source_path)['model'];ref=source.predict_details(x38)
    p=models[encoding+'_phase'].predict_proba(xx)[:,1] if new_phase else ref['rise_probability']
    raw_up=models[rise_key].predict(xx if new_rise else x38);up=np.maximum(0.,raw_up)
    raw=lag+p*raw_up-(1-p)*ref['raw_nonrise_magnitude']
    unbounded=lag+p*up-(1-p)*ref['nonrise_magnitude'];tail=np.maximum(0.,unbounded)
    result=ref['base_prediction']+ref['mixing_fraction']*(tail-ref['base_prediction'])
    expected=dict(ref)
    expected.update(predicted_pm25=result,tail_prediction=tail,raw_tail_prediction=raw,
        raw_phase_tail_prediction=raw,phase_tail_prediction=tail,raw_rise_magnitude=raw_up,rise_magnitude=up,
        rise_floor_applied=raw_up<0,rise_probability=p,phase_class_prediction=p>=.5,phase_weight_used=p.copy(),
        source_process_rise_probability=ref['rise_probability'].copy(),
        source_density_raw_rise_magnitude=ref['raw_rise_magnitude'].copy(),
        predicted_tail_increment=tail-lag,phase_predicted_increment=tail-lag,phase_q75_prediction=result,
        correction_weight=np.ones(len(xx)),correction_before_shrink=result-ref['original_prediction'],
        correction_after_shrink=result-ref['original_prediction'],tail_floor_applied=np.zeros(len(xx),bool),
        phase_tail_floor_applied=unbounded<0)
    actual=model.predict_details(xx);assert actual.keys()==expected.keys()
    for key,value in expected.items():same(actual[key],value);same(saved[key],value)
    same(model.predict(xx),result)
    for key,value in zip(('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'),model.predict_components(xx)):
        same(value,expected[key])
    assert np.isfinite(result).all() and (result>=0).all()
    PRED_CHECKS.append(dict(folder=str(folder),mode=mode,n=len(val),independent_components_formula_and_reload_exact=True))
    return result,p


def smoke():
    data=A.core.load_data('2022-02-28')
    path=SOURCE/'fold_main/seed_42/real_only/fitted_rises/density_y_delta_q75_fit_arrays.npz'
    arrays=npz(path);x38=arrays['full_x38'];ids=arrays['context_id'];history=rebuild_windows(data,ids)
    assert NAMES[:17]==ENV and len(names_for('raw'))==157 and len(names_for('stats'))==71
    # New module is only the object under test in this smoke comparison;
    # independent windows and encodings above supply the expected values.
    import environment_trajectory_features_20261016 as subject
    same(subject.history_windows(data,ids),history)
    errors={}
    for encoding in ENCODINGS:
        same(subject.feature_names(NAMES,encoding),names_for(encoding))
        errors[encoding]=same(subject.augment(x38,history,encoding),encode_independently(x38,history,encoding),2e-11)
    return dict(verified=True,new_fits=0,GAN_forward_calls=0,outer_numeric_inputs_read=False,
        independent_history_and_feature_values_verified=True,maximum_encoding_errors=errors)


def main():
    assert OUT.is_dir() and js(OUT/'experiment_complete.json')['completed']
    assert not (OUT/'integrity_audit.json').exists(),'Refusing overwrite'
    track(__file__);track(A.__file__);track(P.__file__)
    assert A.core.sha(track(ROOT/'environment_trajectory_features_20261016.py'))==FEATURE_SHA
    complete=js(OUT/'experiment_complete.json')
    assert complete['actual_new_fits']==84 and complete['new_rise_fits']==complete['new_phase_fits']==42
    assert complete['actual_training_bundles']==21 and complete['prediction_collections']==complete['phase_metric_rows']==189
    assert complete['baseline_collections_exactly_reproduced']==27
    assert complete['new_GAN_fits']==complete['new_generated_rows']==complete['new_base_gate_nonrise_fits']==0
    assert complete['no_selection'] and complete['no_incumbent_replacement'] and complete['no_test_numeric_parse_after_20230831']
    protocol=js(OUT/'protocol_before_fitting.json')
    assert protocol['dimensions']==dict(stats=71,raw=157) and protocol['raw_environment_names']==ENV
    assert protocol['cells']=={k:dict(encoding=e,new_rise=r,new_phase=p) for k,(e,r,p) in CELLS.items()}
    assert protocol['no_method_or_seed_selection'] and protocol['no_incumbent_replacement']
    assert protocol['new_RNN_or_GAN_fits']==protocol['new_generated_rows']==0
    for source in (SOURCE,BASELINE):
        audit=js(source/'integrity_audit.json');assert audit['verified'] and audit['status']=='passed'
    integrity=js(OUT/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():assert A.core.sha(track(path))==digest
    for path,digest in js(OUT/'code_snapshot_hashes.json').items():
        assert A.core.sha(path)==digest and A.core.sha(OUT/'code_snapshot'/Path(path).name)==digest
    fits=csv(OUT/'fit_counts.csv');assert len(fits)==84 and fits.actual_new_fits.eq(1).all()
    assert fits.role.eq('rise').sum()==fits.role.eq('phase').sum()==42
    assert fits.encoding.eq('stats').sum()==fits.encoding.eq('raw').sum()==42
    assert fits.model_path.is_unique and fits.source_npz_path.nunique()==21
    metrics=csv(OUT/'validation_metrics.csv');phase_rows=csv(OUT/'phase_classifier_metrics.csv')
    assert len(metrics)==len(phase_rows)==189
    for frame in (metrics,phase_rows):assert not frame[['fold','seed','arm','mode']].duplicated().any()
    pairings=js(OUT/'pairing_audits.json');assert len(pairings)==27 and sum(p['actual_new_fits'] for p in pairings)==84
    assert not (OUT/'inner_selection_frozen.json').exists() and not (OUT/'inner').exists()
    assert not list(OUT.glob('fold_*/seed_*/*/training_selected'))
    data=A.core.load_data('2023-08-31');physical=[];aliases=baseline_checks=0;metric_error=phase_error=0.
    for fold,(cutoff,end,_) in FOLDS.items():
        inv=csv(ORIGINAL/f'fold_{fold}/eligible_training_clusters.csv');ids=inv.endpoint_id.to_numpy(int)
        real=A.process.frame38(data.iloc[ids],data,ids)
        v0=data.loc[data.date.gt(cutoff)&data.date.le(end)];val=A.process.frame38(v0,data,v0.index.to_numpy(int))
        folder=OUT/f'fold_{fold}';A.process.input_file(folder/'validation_inputs.csv',val,data)
        assert A.core.sha(folder/'validation_inputs.csv')==A.core.sha(track(SOURCE/f'fold_{fold}/validation_inputs.csv'))
        _,encoded=check_features(npz(folder/'validation_trajectory_arrays.npz'),data,val[NAMES].to_numpy(float),val.context_id.to_numpy(int),True)
        encoded['baseline']=val[NAMES].to_numpy(float)
        quota=js(ORIGINAL/f'fold_{fold}/quota_capped_inverse.json');prep=js(ORIGINAL/f'fold_{fold}/fold_preprocessing.json')
        centers=csv(ORIGINAL/f'fold_{fold}/cluster_centers.csv')
        delta_real=real.PM25.to_numpy(float)-real.PM25_lag1.to_numpy(float);fast=float(np.quantile(delta_real[delta_real>0],.9))
        real_models=real_arrays=real_predictions=None
        for seed in (42,2026,3407):
            for arm in ARMS:
                actual_seed=42 if arm=='real_only' else seed
                parent=SOURCE/f'fold_{fold}/seed_{actual_seed}/{arm}'
                source_path=SOURCE/f'fold_{fold}/seed_{seed}/{arm}/density_y_delta_q75/predictor.joblib'
                source=load(source_path)['model'];dest=folder/f'seed_{seed}'/arm
                pair=next(p for p in pairings if p['fold']==fold and p['seed']==seed and p['arm']==arm)
                assert pair['fit_seed']==actual_seed and pair['frozen_hashes']==A.frozen_hashes(source)
                assert Path(pair['source_training_parent']).resolve()==parent.resolve()
                assert Path(pair['source_density_model']).resolve()==source_path.resolve()
                extra=A.core.generated(data,fold,actual_seed,arm,cutoff)
                if extra is not None:
                    extra=A.process.frame38(extra,data,extra.context_id.to_numpy(int))
                    if arm=='parent_epoch100':
                        quality=A.core.physical_quality(extra,data.loc[data.date.le(cutoff)],quota['total'])
                        A.core.check_numbers(quality,js(parent/'generator_quality.json'));assert quality['passed']
                        same(A.core.classify(extra,prep['selection']['selected'],centers,prep['clustering']),extra.assigned_cluster.to_numpy(int))
                        counts=np.bincount(extra.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
                        same(counts,np.asarray(quota['quotas']));assert (counts<=3*np.asarray(quota['ap_counts'])).all()
                        physical.append(dict(fold=fold,seed=seed,AP_and_original_physics_unchanged=True,**quality))
                reused=arm=='real_only' and seed!=42
                assert pair['cache_reused']==reused and pair['actual_new_fits']==(0 if reused else 4)
                if reused:
                    aliases+=1;assert not (dest/'fitted_heads').exists();models,arrays=real_models,real_arrays
                else:
                    models,arrays=check_heads(dest/'fitted_heads',parent,real,extra,data,cutoff,actual_seed,source)
                    models['old_rise']=load(BASELINE/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/rise_q75_38.joblib')
                    if arm=='real_only':real_models,real_arrays=models,arrays
                paths=pair['model_paths'];assert set(paths)=={'old_rise',*(e+'_'+r for e in ENCODINGS for r in ROLES)}
                assert Path(paths['old_rise']).resolve()==(BASELINE/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/rise_q75_38.joblib').resolve()
                group=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)&metrics.arm.eq(arm)]
                pg=phase_rows[phase_rows.fold.eq(fold)&phase_rows.seed.eq(seed)&phase_rows.arm.eq(arm)]
                assert len(group)==len(pg)==7 and set(group['mode'])==set(pg['mode'])==set(CELLS)
                predictions={}
                for mode,(encoding,new_rise,new_phase) in CELLS.items():
                    row=group[group['mode'].eq(mode)].iloc[0];pr=pg[pg['mode'].eq(mode)].iloc[0]
                    assert row.encoding==encoding and row.new_rise==new_rise and row.new_phase==new_phase
                    assert row.n_real==len(real) and row.n_generated==(0 if extra is None else len(extra))
                    assert Path(row.predictions_path).resolve()==(dest/mode/'predictions.csv').resolve()
                    pred,p=prediction(dest/mode,mode,val,encoded,source_path,models,paths);predictions[mode]=pred
                    mm=P.independent_metrics(val,pred,fast)
                    metric_error=max(metric_error,A.core.check_numbers({k:v for k,v in mm.items() if k in row},row))
                    phase_error=max(phase_error,A.core.check_numbers(phase_metrics(val,p),pr))
                    if mode=='baseline':
                        old=csv(BASELINE/f'fold_{fold}/seed_{seed}/{arm}/rise_q75_38_soft/predictions.csv')
                        same(old.date,val.context_date);same(old.observed_pm25,val.PM25);same(old.predicted_pm25,pred);baseline_checks+=1
                if arm=='real_only':
                    if real_predictions is None:real_predictions=predictions
                    else:
                        for mode in CELLS:same(predictions[mode],real_predictions[mode])
                print(f'Environment-trajectory audit passed {fold}/{seed}/{arm}: independent windows, 4 heads and 7 predictions.',flush=True)
    assert len(FIT_CHECKS)==84 and len(PRED_CHECKS)==189 and len(FEATURE_CHECKS)==24
    assert len(physical)==9 and aliases==6 and baseline_checks==27
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_heads/*_fit_audit.json')))==84
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==189
    expected_models={str(Path(r['folder'])/(r['mode']+'.joblib')) for r in FIT_CHECKS}
    assert {str(Path(p)) for p in fits.model_path}==expected_models
    progress=[json.loads(s) for s in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[r for r in progress if r['event']=='learner_fitted']
    assert len(fitted)==84 and [r['cumulative_fits'] for r in fitted]==list(range(1,85))
    assert len([r for r in progress if r['event']=='arm_complete'])==27 and progress[-1]['event']=='experiment_complete'
    assert all(A.core.sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,GAN_forward_calls_by_audit=0,
        actual_new_fits=84,new_rise_fits_verified=42,new_phase_fits_verified=42,actual_training_bundles=21,
        predictions_verified=189,phase_metric_rows_verified=189,
        original_NPZ_bytecopies_X38_rows_delta_and_role_specific_weights_exact=True,
        real_tminus7_to_tminus1_history157_and_stats71_independently_reconstructed=True,
        maximum_stats_formula_rounding_difference=max(r['independent_stats33_max_abs_error'] for r in FEATURE_CHECKS),
        all_q75_and_phase_logit_baselines_bins_and_first5_pinball_or_classification_Newton_leaves_verified=True,
        all_frozen_nuisance_components_role_switches_formulas_and_reload_details_exact=True,
        original_9_GAN_physics_AP_quotas_recomputed=True,old_baseline_predictions_exactly_reproduced=27,
        real_only_shared_seed42_aliases=6,metrics_max_abs_error=metric_error,phase_metrics_max_abs_error=phase_error,
        no_method_selection_or_incumbent_replacement=True,no_numeric_parse_after_20230831=True,
        existing_validation_is_exploratory=True,source_snapshots_unchanged=True,
        fit_checks=FIT_CHECKS,prediction_checks=PRED_CHECKS,feature_checks=FEATURE_CHECKS,physical_checks=physical,
        source_sha256=SOURCES,auditor_script_sha256=A.core.sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','fit_checks','prediction_checks','feature_checks','physical_checks')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    with threadpool_limits(4):
        if args.smoke:print(json.dumps(smoke(),ensure_ascii=False,indent=2))
        else:main()
