"""Independent zero-fit audit of MSE / GAI-KDE conditional-rise heads.

The fitting runner and its construction helpers are not imported. Existing
independent source reconstruction and binning are reused. GAI-KDE gradients,
curvature, intercept and Newton leaves are independently evaluated below.
"""
from pathlib import Path
import argparse
import json
import traceback
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
import audit_context_expansion_predictions_20261016 as P

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rise_balanced_kde_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
BASELINE=ROOT/'outputs/peak_rise_process_20261016'
ORIGINAL=ROOT/'outputs/class_consistency_20261013'
A=P.A;NAMES=list(A.NAMES);BASE=list(A.BASE);LAG=BASE.index('PM25_lag1');FOLDS=A.FOLDS
CELLS={mode:('delta',list(range(38))) for mode in ('delta38','mse38','balanced_kde38')}
NEW=('mse38','balanced_kde38');ARMS=('real_only','bootstrap','parent_epoch100')
SOURCES={};P.SOURCES=SOURCES;A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;js=A.js;csv=A.csv;load=A.load;npz=A.npz;same=A.same
FIT_CHECKS=[];PRED_CHECKS=[]


def parameters(seed):
    return dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,
        l2_regularization=1.,early_stopping=False,random_state=seed,quantile=None)


def independently_aggregate_prior(target,weight):
    # Sequential Python accumulation, independent of the builder's bincount.
    mass={}
    for value,w in zip(target,weight):mass[float(value)]=mass.get(float(value),0.)+float(w)
    centers=np.asarray(sorted(mass),dtype=np.float64)
    total=np.asarray([mass[float(v)] for v in centers],dtype=np.float64)
    return centers,total/total.sum()


def independently_loss_g_h(mu,y,centers,probability,weight=None):
    mu,y=np.asarray(mu,float).reshape(-1),np.asarray(y,float).reshape(-1)
    assert mu.shape==y.shape
    w=np.ones(len(mu)) if weight is None else np.asarray(weight,float)
    score=np.log(probability)[None,:]-(mu[:,None]-centers[None,:])**2/1600.
    top=score.max(axis=1);unnormalized=np.exp(score-top[:,None]);normalizer=unnormalized.sum(axis=1)
    posterior=unnormalized/normalizer[:,None]
    mean=np.sum(posterior*centers[None,:],axis=1)
    variance=np.sum(posterior*(centers[None,:]-mean[:,None])**2,axis=1)
    loss=w*(.5*(mu-y)**2+400.*(top+np.log(normalizer)))
    gradient=w*(.5*mu+.5*mean-y)
    hessian=w*(.5+400.*variance/800.**2)
    return loss,gradient,hessian


def independently_intercept(y,w,centers,probability):
    mean=float(np.average(y,weights=w))
    def gradient(location):
        return float(independently_loss_g_h([location],[mean],centers,probability)[1][0])
    lo=float(centers.min())-1.;hi=float(centers.max())+1.
    assert gradient(lo)<0 and gradient(hi)>0
    return float(brentq(gradient,lo,hi,xtol=1e-12,rtol=1e-14))


def check_loss_methods(loss,centers,probability):
    assert type(loss).__name__=='BalancedKDELoss' and type(loss).__module__=='balanced_kde_loss_20261016'
    same(loss.centers,centers);same(loss.probabilities,probability)
    same(loss.log_probabilities,np.log(probability))
    assert loss.sigma==loss.bandwidth==20. and loss.variance==800. and loss.alpha==loss.beta==.5
    assert not loss.constant_hessian and loss.differentiable
    mu=np.array([-120.,0.,43.,190.,600.]);y=np.array([2.,8.,20.,100.,175.]);w=np.array([1.,.25,0.,3.,2.])
    expected,g,h=independently_loss_g_h(mu,y,centers,probability,w)
    loss_error=same(loss.loss(y,mu,w),expected,2e-9)
    gradient_error=same(loss.gradient(y,mu,w),g,2e-10)
    hessian_error=same(loss.hessian(y,mu,w),h,2e-10)
    assert (h>=.5*w).all()
    gg,hh=loss.gradient_hessian(y,mu,w)
    same(gg,g,2e-10);same(hh,h,2e-10)
    ll,gg=loss.loss_gradient(y,mu,w);same(ll,expected,2e-9);same(gg,g,2e-10)
    gb,hb=np.empty((len(y),1),np.float32),np.empty((len(y),1),np.float32)
    loss.gradient_hessian(y,mu,w,gradient_out=gb,hessian_out=hb)
    same(gb[:,0],g.astype(np.float32));same(hb[:,0],h.astype(np.float32))
    # Numerical differentiation uses independent scalar equations, not checker.
    epsilon=1e-3
    plus,gplus,_=independently_loss_g_h(mu+epsilon,y,centers,probability,w)
    minus,gminus,_=independently_loss_g_h(mu-epsilon,y,centers,probability,w)
    fdg_error=same((plus-minus)/(2*epsilon),g,2e-6)
    fdh_error=same((gplus-gminus)/(2*epsilon),h,2e-7)
    return dict(independent_loss_max_abs_error=loss_error,independent_gradient_max_abs_error=gradient_error,
        independent_hessian_max_abs_error=hessian_error,finite_difference_gradient_max_abs_error=fdg_error,
        finite_difference_hessian_max_abs_error=fdh_error,weighted_float32_output_buffers_exact=True)


def check_newton_leaves(model,x,y,w,mode,centers=None,probability=None):
    raw=np.full(len(y),float(model._baseline_prediction.ravel()[0]));maximum=0.;leaves=0
    for trees in model._predictors[:5]:
        nodes=trees[0].nodes
        if mode=='mse38':gradient=((raw-y)*w).astype(np.float32);hessian=w.astype(np.float32)
        else:
            _,g,h=independently_loss_g_h(raw,y,centers,probability,w)
            gradient,hessian=g.astype(np.float32),h.astype(np.float32)
        step=np.empty(len(y));stack=[(0,np.arange(len(y)))]
        while stack:
            index,ids=stack.pop();node=nodes[index]
            assert int(node['count'])==len(ids) and node['is_categorical']==0
            if node['is_leaf']:
                expected=-model.learning_rate*gradient[ids].sum(dtype=np.float64)/(hessian[ids].sum(dtype=np.float64)+model.l2_regularization)
                error=abs(float(node['value'])-expected)
                assert error<=2e-6*max(1.,abs(expected)),(mode,index,error,expected,float(node['value']))
                maximum=max(maximum,error);leaves+=1;step[ids]=node['value']
            else:
                left=x[ids,int(node['feature_idx'])]<=node['num_threshold']
                stack.extend([(int(node['left']),ids[left]),(int(node['right']),ids[~left])])
        raw+=step
    return maximum,leaves


def check_training(folder,parent,real,extra,cutoff,seed,source):
    source_path=parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz'
    arrays=A.check_source_arrays(source_path,real,extra,cutoff)
    old=js(parent/'fitted_rises/training_audit.json')
    old_fit=js(parent/'fitted_rises/density_y_delta_q75_fit_audit.json')
    assert old['train_end']==cutoff and old['fit_seed']==seed
    assert old_fit['full_weights_sha256']==A.core.array_sha(arrays['changed_full_weights'])
    for key,name in [('full_x38','full_x38_sha256'),('full_x26','full_x26_sha256'),
                     ('full_y','full_y_sha256'),('full_delta','full_delta_sha256'),
                     ('rise_mask','rise_mask_sha256'),('context_id','context_id_sha256')]:
        assert A.core.array_sha(arrays[key])==old[name]
    copied=folder/'source_fit_arrays.npz'
    assert A.core.sha(track(copied))==A.core.sha(source_path)
    shared=js(folder/'training_audit.json')
    assert Path(shared['source_npz_path']).resolve()==source_path.resolve()
    assert shared['source_npz_sha256']==A.core.sha(source_path)
    assert shared['fit_seed']==seed and shared['train_end']==cutoff
    assert shared['n_real']==len(real) and shared['n_generated']==(0 if extra is None else len(extra))
    assert shared['frozen_hashes']==A.frozen_hashes(source)
    for key,value in arrays.items():assert shared['all_array_sha256'][key]==A.core.array_sha(value)
    x,y,delta,mask,w=(arrays[k] for k in ('full_x38','full_y','full_delta','rise_mask','changed_full_weights'))
    same(delta,y-x[:,LAG]);same(mask,delta>0)
    assert shared['n_rise']==int(mask.sum())
    models={}
    for mode in NEW:
        target,columns=CELLS[mode]
        xx=x[mask][:,columns];yy=(y if target=='endpoint' else delta)[mask];ww=w[mask]
        audit=js(folder/f'{mode}_fit_audit.json');model=load(folder/f'{mode}.joblib')
        assert audit['mode']==mode and audit['target']==target and audit['columns']==columns
        assert audit['feature_names']==[NAMES[i] for i in columns]
        assert audit['actual_new_rise_fits']==1
        for key,value in parameters(seed).items():assert audit['parameters'][key]==value
        assert audit['fit_seed']==seed and audit['frozen_hashes']==A.frozen_hashes(source)
        assert audit['source_npz_sha256']==A.core.sha(source_path)
        for key,value in [('fit_X',xx),('fit_y',yy),('fit_weight',ww)]:
            assert audit[key+'_sha256']==A.core.array_sha(value)
        same(audit['fit_weight_sum'],ww.sum())
        assert type(model) is HistGradientBoostingRegressor
        old_parameters=source.rise.get_params(deep=False)
        actual_parameters=model.get_params(deep=False)
        assert set(actual_parameters)==set(old_parameters)
        for key in actual_parameters:
            if key not in ('loss','quantile'):assert actual_parameters[key]==old_parameters[key],key
        assert old_parameters['loss']=='quantile' and old_parameters['quantile']==.75
        assert model.n_features_in_==len(columns) and model.n_iter_==200
        assert len(model._predictors)==200 and model.n_trees_per_iteration_==1
        assert not model.warm_start and not model.do_early_stopping_
        for key,value in parameters(seed).items():assert model.get_params()[key]==value
        loss_checks={};centers=probability=None
        if mode=='mse38':
            assert audit['parameters']['loss']=='squared_error' and model.loss=='squared_error'
            baseline=float(np.average(yy,weights=ww))
        else:
            centers,probability=independently_aggregate_prior(yy,ww)
            prior=npz(folder/'balanced_prior.npz');assert set(prior)=={'centers','probabilities'}
            same(prior['centers'],centers);same(prior['probabilities'],probability)
            loss_checks=check_loss_methods(model.loss,centers,probability)
            assert model._loss is model.loss
            metadata=audit['parameters']['loss']
            assert metadata['centers_sha256']==A.core.array_sha(centers)
            assert metadata['probabilities_sha256']==A.core.array_sha(probability)
            assert metadata['n_prior_centers']==len(centers) and metadata['sigma']==metadata['bandwidth']==20.
            assert metadata['gaussian_variance_sum']==800. and metadata['hessian_lower_bound_before_sample_weight']==.5
            assert metadata['prior_has_negative_delta_support'] and metadata['output_is_location_not_quantile']
            assert metadata['no_hessian_clipping'] and metadata['risk_weights_applied_once']
            baseline=independently_intercept(yy,ww,centers,probability)
            same(model.loss.fit_intercept_only(yy,ww),baseline,1e-10)
            same(independently_loss_g_h([baseline],[np.average(yy,weights=ww)],centers,probability)[1],[0.],1e-10)
        leaf_counts=[];leaf_sizes=[]
        for stage in model._predictors:
            assert len(stage)==1
            nodes=stage[0].nodes;is_leaf=nodes['is_leaf'].astype(bool)
            sizes=nodes['count'][is_leaf]
            assert len(sizes)<=15
            assert (sizes>=20).all() and sizes.sum()==len(yy)
            leaf_counts.append(len(sizes));leaf_sizes.extend(sizes.tolist())
        baseline_error=same(model._baseline_prediction.ravel()[0],baseline,1e-10)
        bin_error=A.check_bins(model,xx)
        leaf_error,leaves=check_newton_leaves(model,xx,yy,ww,mode,centers,probability)
        FIT_CHECKS.append(dict(folder=str(folder),mode=mode,fit_seed=seed,dimension=len(columns),
            exact_source_rows_weights_delta_rise_mask_and_target=True,
            independent_baseline_abs_error=baseline_error,all_bin_threshold_max_abs_error=bin_error,
            first5_Newton_leaf_max_abs_error=leaf_error,first5_leaves=leaves,**loss_checks))
        FIT_CHECKS[-1].update(capacity=dict(min_samples_leaf=20,max_leaf_nodes=15),
            actual_maximum_leaves_per_tree=max(leaf_counts),
            trees_using_full_leaf_budget=int((np.asarray(leaf_counts)==15).sum()),
            actual_minimum_leaf_rows=min(leaf_sizes),
            leaves_using_minimum_row_budget=int((np.asarray(leaf_sizes)==20).sum()))
        models[mode]=model
    return models,arrays


def check_prediction(folder,mode,val,source_path,models,model_paths):
    blob=load(folder/'predictor.joblib');model=blob['model'];saved=csv(folder/'predictions.csv')
    target,columns=CELLS[mode]
    assert blob['feature_names']==NAMES and blob['mode']==mode and blob['task']=='same_day'
    assert not blob['formally_adopted'] and blob['source_referenced_not_standalone']
    assert model.feature_names==NAMES and model.base_names==BASE and model.columns==columns
    assert model.target==target and model.mode==mode
    assert Path(model.source_path).resolve()==source_path.resolve()
    assert model.source_sha256==A.core.sha(source_path)
    assert Path(model.rise_path).resolve()==Path(model_paths[mode]).resolve()
    assert model.rise_sha256==A.core.sha(model.rise_path)
    assert A.core.semantic_hash(model.rise)==A.core.semantic_hash(models[mode])
    x=val[NAMES].to_numpy(float);lag=x[:,LAG]
    same(saved.date,val.context_date);same(saved.observed_pm25,val.PM25);same(saved.observed_lag1,lag)
    source=load(source_path)['model'];ref=source.predict_details(x)
    learner=models[mode].predict(x[:,columns])
    raw_up=learner if target=='delta' else learner-lag
    up=np.maximum(0.,raw_up);p=ref['rise_probability']
    raw=lag+p*raw_up-(1-p)*ref['raw_nonrise_magnitude']
    before_floor=lag+p*up-(1-p)*ref['nonrise_magnitude'];tail=np.maximum(0.,before_floor)
    prediction=ref['base_prediction']+ref['mixing_fraction']*(tail-ref['base_prediction'])
    expected=dict(ref)
    expected.update(predicted_pm25=prediction,tail_prediction=tail,raw_tail_prediction=raw,
        raw_phase_tail_prediction=raw,phase_tail_prediction=tail,raw_rise_magnitude=raw_up,
        rise_magnitude=up,rise_floor_applied=raw_up<0,predicted_tail_increment=tail-lag,
        phase_predicted_increment=tail-lag,phase_q75_prediction=prediction,correction_weight=np.ones(len(x)),
        correction_before_shrink=prediction-ref['original_prediction'],
        correction_after_shrink=prediction-ref['original_prediction'],tail_floor_applied=np.zeros(len(x),bool),
        phase_tail_floor_applied=before_floor<0,phase_weight_used=p.copy(),
        source_density_raw_rise_magnitude=ref['raw_rise_magnitude'].copy(),
        rise_learner_prediction=learner,implied_rise_endpoint=lag+raw_up)
    actual=model.predict_details(x)
    assert actual.keys()==expected.keys()
    for key,value in expected.items():
        same(saved[key],value);same(actual[key],value)
    same(model.predict(x),prediction)
    for key,component in zip(('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'),model.predict_components(x)):
        same(component,expected[key])
    assert np.isfinite(prediction).all() and (prediction>=0).all()
    PRED_CHECKS.append(dict(folder=str(folder),mode=mode,n=len(val),
        all_reload_details_and_independent_delta_soft_formula_exact=True,
        rise_floor_count=int((raw_up<0).sum())))
    return prediction


def smoke():
    assert all(target=='delta' and columns==list(range(38)) for target,columns in CELLS.values())
    path=SOURCE/'fold_main/seed_42/real_only/fitted_rises/density_y_delta_q75_fit_arrays.npz'
    z=npz(path);mask=z['full_delta']>0
    same(mask,z['rise_mask']);x=z['full_x38'];lag=x[:,LAG]
    same(z['full_y']-lag,z['full_delta'])
    assert x[mask].shape==(int(mask.sum()),38)
    target=z['full_delta'][mask];weight=z['changed_full_weights'][mask]
    centers,probability=independently_aggregate_prior(target,weight)
    from balanced_kde_loss_20261016 import BalancedKDELoss
    tested=BalancedKDELoss.from_samples(target,weight)
    checks=check_loss_methods(tested,centers,probability)
    baseline=independently_intercept(target,weight,centers,probability)
    same(tested.fit_intercept_only(target,weight),baseline,1e-10)
    return dict(verified=True,new_fits=0,GAN_forward_calls=0,outer_numeric_inputs_read=False,
        same38_positive_delta_target_weight_source=True,independent_prior_and_intercept_verified=True,**checks)


def main():
    assert OUT.is_dir() and js(OUT/'experiment_complete.json')['completed']
    assert not (OUT/'integrity_audit.json').exists(),'Refusing audit overwrite'
    track(__file__);track(A.__file__);track(P.__file__)
    complete=js(OUT/'experiment_complete.json')
    assert complete['actual_new_rise_regressor_fits']==42 and complete['actual_fit_bundles']==21
    assert complete['prediction_collections']==81 and complete['baseline_collections_exactly_reproduced']==27
    assert complete['new_GAN_fits']==complete['new_generated_rows']==complete['new_classifier_base_gate_nonrise_fits']==0
    assert complete['no_selection'] and complete['no_incumbent_replacement'] and complete['no_test_read_or_scoring']
    protocol=js(OUT/'protocol_before_fitting.json')
    assert protocol['methods']==list(CELLS) and protocol['matched_loss_contrast']=='balanced_kde38 minus mse38'
    assert protocol['sigma']==protocol['prior_bandwidth']==20. and protocol['hessian_lower_bound']==.5
    assert protocol['fixed_capacity']==dict(min_samples_leaf=20,max_leaf_nodes=15)
    assert protocol['parameter_changes_from_q75_reference']==['loss','quantile']
    assert protocol['all_methods_same_X38_delta_positive_mask_density_weights']
    assert protocol['no_hessian_clipping'] and protocol['new_output_is_location_not_q75']
    assert protocol['prior_has_negative_delta_support'] and protocol['final_rise_floor_zero']
    assert protocol['no_method_selection'] and protocol['no_incumbent_replacement']
    for prior in (SOURCE,BASELINE):
        prior_audit=js(prior/'integrity_audit.json');assert prior_audit['verified'] and prior_audit['status']=='passed'
    integrity=js(OUT/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():assert A.core.sha(track(path))==digest
    for path,digest in js(OUT/'code_snapshot_hashes.json').items():
        assert A.core.sha(path)==digest and A.core.sha(OUT/'code_snapshot'/Path(path).name)==digest
    fits=csv(OUT/'fit_counts.csv');assert len(fits)==42 and fits.actual_new_rise_fits.eq(1).all()
    assert set(fits['mode'])==set(NEW) and fits.model_path.is_unique
    assert fits.source_npz_path.nunique()==21
    metrics=csv(OUT/'validation_metrics.csv');assert len(metrics)==81
    assert not metrics[['fold','seed','arm','mode']].duplicated().any()
    pairings=js(OUT/'pairing_audits.json');assert len(pairings)==27
    assert sum(p['actual_new_rise_fits'] for p in pairings)==42
    assert not (OUT/'inner_selection_frozen.json').exists() and not (OUT/'inner').exists()
    assert not list(OUT.glob('fold_*/seed_*/*/training_selected'))
    data=A.core.load_data('2023-08-31');physical=[];aliases=0;baseline_checks=0;metric_error=0.
    for fold,(cutoff,val_end,_) in FOLDS.items():
        inv=csv(ORIGINAL/f'fold_{fold}/eligible_training_clusters.csv');ids=inv.endpoint_id.to_numpy(int)
        real=A.process.frame38(data.iloc[ids],data,ids)
        v0=data.loc[data.date.gt(cutoff)&data.date.le(val_end)]
        val=A.process.frame38(v0,data,v0.index.to_numpy(int));assert val.context_date.max()<='2023-08-31'
        A.process.input_file(OUT/f'fold_{fold}/validation_inputs.csv',val,data)
        assert A.core.sha(OUT/f'fold_{fold}/validation_inputs.csv')==A.core.sha(track(SOURCE/f'fold_{fold}/validation_inputs.csv'))
        quota=js(ORIGINAL/f'fold_{fold}/quota_capped_inverse.json')
        prep=js(ORIGINAL/f'fold_{fold}/fold_preprocessing.json')
        centers=csv(ORIGINAL/f'fold_{fold}/cluster_centers.csv')
        real_models=None;real_arrays=None;real_predictions=None
        fast=float(np.quantile((real.PM25-real.PM25_lag1).loc[real.PM25.gt(real.PM25_lag1)],.9))
        for seed in (42,2026,3407):
            for arm in ARMS:
                parent=SOURCE/f'fold_{fold}/seed_{seed}/{arm}'
                actual_seed=42 if arm=='real_only' else seed
                actual_parent=SOURCE/f'fold_{fold}/seed_{actual_seed}/{arm}'
                source_path=parent/'density_y_delta_q75/predictor.joblib';source=load(source_path)['model']
                dest=OUT/f'fold_{fold}/seed_{seed}/{arm}'
                pairing=next(p for p in pairings if p['fold']==fold and p['seed']==seed and p['arm']==arm)
                assert pairing['fit_seed']==actual_seed and pairing['frozen_hashes']==A.frozen_hashes(source)
                assert Path(pairing['source_training_parent']).resolve()==actual_parent.resolve()
                assert Path(pairing['source_density_model']).resolve()==source_path.resolve()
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
                assert pairing['cache_reused']==reused and pairing['actual_new_rise_fits']==(0 if reused else 2)
                if reused:
                    aliases+=1;assert not (dest/'fitted_rises').exists()
                    models,arrays=real_models,real_arrays
                else:
                    models,arrays=check_training(dest/'fitted_rises',actual_parent,real,extra,cutoff,actual_seed,source)
                    baseline_path=BASELINE/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/rise_q75_38.joblib'
                    models['delta38']=load(baseline_path)
                    if arm=='real_only':real_models,real_arrays=models,arrays
                model_paths=pairing['rise_model_paths'];assert set(model_paths)==set(CELLS)
                assert Path(model_paths['delta38']).resolve()==(BASELINE/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/rise_q75_38.joblib').resolve()
                group=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)&metrics.arm.eq(arm)]
                assert len(group)==3 and set(group['mode'])==set(CELLS)
                predictions={}
                for mode in CELLS:
                    row=group[group['mode'].eq(mode)].iloc[0]
                    assert Path(row.predictions_path).resolve()==(dest/mode/'predictions.csv').resolve()
                    assert row.target==CELLS[mode][0] and row.rise_dimension==len(CELLS[mode][1])
                    assert row.n_real==len(real) and row.n_generated==(0 if extra is None else len(extra))
                    p=check_prediction(dest/mode,mode,val,source_path,models,model_paths)
                    predictions[mode]=p
                    mm=P.independent_metrics(val,p,fast)
                    metric_error=max(metric_error,A.core.check_numbers({k:v for k,v in mm.items() if k in row},row))
                    if mode=='delta38':
                        old=csv(BASELINE/f'fold_{fold}/seed_{seed}/{arm}/rise_q75_38_soft/predictions.csv')
                        same(old.date,val.context_date);same(old.observed_pm25,val.PM25);same(old.predicted_pm25,p)
                        baseline_checks+=1
                if arm=='real_only':
                    if real_predictions is None:real_predictions=predictions
                    else:
                        for mode in CELLS:same(predictions[mode],real_predictions[mode])
                print(f'Rise-KDE audit passed {fold}/{seed}/{arm}: independent loss math, histories and 3 predictions.',flush=True)
    assert len(FIT_CHECKS)==42 and len(PRED_CHECKS)==81 and len(physical)==9 and aliases==6 and baseline_checks==27
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_rises/*_fit_audit.json')))==42
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==81
    expected_models={str(Path(r['folder'])/(r['mode']+'.joblib')) for r in FIT_CHECKS}
    assert {str(Path(x)) for x in fits.model_path}==expected_models
    progress=[json.loads(s) for s in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[x for x in progress if x['event']=='rise_fitted']
    assert len(fitted)==42 and [x['cumulative_fits'] for x in fitted]==list(range(1,43))
    assert len([x for x in progress if x['event']=='arm_complete'])==27
    assert progress[-1]['event']=='experiment_complete'
    assert all(A.core.sha(p)==h for p,h in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,GAN_forward_calls_by_audit=0,
        actual_new_rise_fits=42,actual_training_bundles=21,predictions_verified=81,
        all_original_source_NPZ_bytecopies_and_training_rows_weights_masks_exact=True,
        all_fixed_delta_targets_38_inputs_and_loss_only_new_method_contrast_verified=True,
        all_weighted_unique_KDE_priors_scales_gradients_hessians_and_float32_buffers_verified=True,
        all_independent_intercepts_38_bins_and_first5_Newton_leaves_verified=True,
        all_200_tree_leaf_budgets_minimum_rows_and_leaf_count_sums_verified=True,
        all_frozen_nuisance_components_and_independent_soft_phase_formula_exact=True,
        old_delta38_predictions_exactly_reproduced=baseline_checks,real_only_shared_seed42_aliases=aliases,
        original_9_GAN_physics_AP_and_quotas_recomputed=True,metrics_max_abs_error=metric_error,
        no_method_selection_or_incumbent_replacement=True,no_numeric_parse_after_20230831=True,
        existing_validation_is_exploratory=True,source_snapshots_unchanged=True,
        fit_checks=FIT_CHECKS,prediction_checks=PRED_CHECKS,physical_checks=physical,
        source_sha256=SOURCES,auditor_script_sha256=A.core.sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','fit_checks','prediction_checks','physical_checks')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    with threadpool_limits(4):
        if args.smoke:print(json.dumps(smoke(),ensure_ascii=False,indent=2))
        else:main()
