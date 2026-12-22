"""Independent zero-fit audit of frozen affine-composition rise targets.

The experiment runner and its array constructors are never imported. Source
training arrays, nuisance estimators and the two affine loss identities are
checked independently. Full audit is enabled only after experiment completion.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import audit_context_expansion_predictions_20261016 as P

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/affine_composition_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
Q75=ROOT/'outputs/peak_rise_process_20261016'
MSE=ROOT/'outputs/rise_balanced_kde_20261016'
ORIGINAL=ROOT/'outputs/class_consistency_20261013'
A=P.A;NAMES=list(A.NAMES);BASE=list(A.BASE);LAG=BASE.index('PM25_lag1');FOLDS=A.FOLDS
CELLS=('delta_q75','delta_mse','affine_q75','affine_mse','tail_only_q75')
NEW=('affine_q75','affine_mse');ARMS=('real_only','bootstrap','parent_epoch100')
SOURCES={};P.SOURCES=SOURCES;A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;js=A.js;csv=A.csv;load=A.load;npz=A.npz;same=A.same
FIT_CHECKS=[];PRED_CHECKS=[];IDENTITY_CHECKS=[]


def forbidden_fit(*args,**kwargs):
    raise AssertionError('Independent audit must never fit an estimator')


def pinball(residual):
    residual=np.asarray(residual,float)
    return np.where(residual>=0.,.75*residual,-.25*residual)


def relative_same(left,right,tol=3e-12):
    left,right=np.asarray(left,float),np.asarray(right,float)
    assert left.shape==right.shape
    error=float(np.max(np.abs(left-right)/np.maximum(1.,np.maximum(np.abs(left),np.abs(right))))) if left.size else 0.
    assert np.isfinite(error) and error<=tol,(error,tol)
    return error


def independent_affine(x,y,source):
    # The saved source estimator supplies frozen nuisance outputs only; the
    # source's old rise predictions never enter a, k or the new pseudo target.
    x,y=np.asarray(x,float),np.asarray(y,float)
    ref=source.predict_details(x)
    lag=x[:,LAG];p=np.asarray(ref['rise_probability'],float)
    m=np.asarray(ref['mixing_fraction'],float)
    b=np.asarray(ref['base_prediction'],float)
    d=np.asarray(ref['nonrise_magnitude'],float)
    assert (lag>=0).all() and ((p>=0)&(p<=1)).all() and ((m>=0)&(m<=1)).all()
    assert (d>=0).all() and (d<=lag).all()
    intercept=(1.-m)*b+m*(lag-(1.-p)*d)
    coefficient=m*p
    assert np.isfinite(intercept).all() and np.isfinite(coefficient).all() and (coefficient>0.).all()
    pseudo=(y-intercept)/coefficient
    assert np.isfinite(pseudo).all()
    return dict(a=intercept,k=coefficient,z=pseudo,p=p,m=m,b=b,d=d,lag=lag),ref


def identity_check(y,w,affine,raw,label):
    a,k,z=(affine[key] for key in ('a','k','z'))
    y,w,raw=np.asarray(y,float),np.asarray(w,float),np.asarray(raw,float)
    residual=y-(a+k*raw)
    left_mse=w*residual**2
    right_mse=(w*k**2)*(z-raw)**2
    left_pin=w*pinball(residual)
    right_pin=(w*k)*pinball(z-raw)
    mse_error=relative_same(left_mse,right_mse)
    pin_error=relative_same(left_pin,right_pin)
    # This deployment equation is evaluated separately from the unbounded
    # affine surrogate; negative raw rise is not silently accepted as deployed.
    up=np.maximum(0.,raw)
    tail_pre=affine['lag']+affine['p']*up-(1.-affine['p'])*affine['d']
    lower=affine['p']*affine['lag']
    assert (tail_pre>=lower-1e-12).all() and (tail_pre>=-1e-12).all()
    deployed=(1.-affine['m'])*affine['b']+affine['m']*np.maximum(0.,tail_pre)
    up_floored_affine=a+k*up
    floor_formula_error=relative_same(deployed,up_floored_affine)
    answer=dict(label=label,n=len(y),negative_pseudo_target_count=int((z<0).sum()),
        negative_raw_rise_count=int((raw<0).sum()),tail_floor_count=int((tail_pre<0).sum()),
        mse_identity_max_relative_error=mse_error,pinball_identity_max_relative_error=pin_error,
        deployed_vs_up_floored_affine_max_relative_error=floor_formula_error,
        raw_weighted_squared_error_sum=float(left_mse.sum()),
        deployed_weighted_squared_error_sum=float(np.sum(w*(y-deployed)**2)),
        raw_weighted_pinball_sum=float(left_pin.sum()),
        deployed_weighted_pinball_sum=float(np.sum(w*pinball(y-deployed))),
        deployed_minus_raw_prediction_max=float(np.max(deployed-(a+k*raw))),
        minimum_coefficient=float(k.min()),maximum_coefficient=float(k.max()))
    IDENTITY_CHECKS.append(answer)
    return answer


def parameters(seed,mode):
    return dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,
        l2_regularization=1.,early_stopping=False,random_state=seed,
        loss='quantile' if mode=='affine_q75' else 'squared_error',
        quantile=.75 if mode=='affine_q75' else None)


def smoke():
    # Algebra deliberately includes negative z / negative raw rise and a
    # very small but positive coefficient. No new outputs or training occur.
    lag=np.array([10.,35.,100.,50.,80.]);p=np.array([.2,.8,.5,1e-9,.95]);m=np.array([.3,.9,.7,.2,.6])
    b=np.array([40.,30.,70.,80.,20.]);d=np.array([10.,10.,30.,50.,5.]);y=np.array([11.,45.,150.,51.,90.])
    a=(1-m)*b+m*(lag-(1-p)*d);k=m*p;z=(y-a)/k
    affine=dict(a=a,k=k,z=z,p=p,m=m,b=b,d=d,lag=lag)
    errors=[]
    for raw in (np.array([-10.,0.,50.,-2.,100.]),z,np.zeros(5)):
        errors.append(identity_check(y,np.array([.25,1.,4.,.7,8.]),affine,raw,'synthetic algebra smoke'))
    return dict(verified=True,new_fits=0,GAN_forward_calls=0,outer_numeric_inputs_read=False,
        strict_positive_coefficients_no_target_clip_no_weight_normalization=True,checks=errors)


def array_contract(arrays,affine):
    mask=arrays['rise_mask'];w=arrays['changed_full_weights'][mask]
    return dict(full_a=affine['a'],full_k=affine['k'],full_p=affine['p'],full_m=affine['m'],
        full_base=affine['b'],full_down=affine['d'],target_affine=affine['z'][mask],
        risk_weight_rise=w,effective_weight_q75=w*affine['k'][mask],
        effective_weight_mse=w*affine['k'][mask]**2)


def subset_affine(affine,mask,tail_only=False):
    out={k:np.asarray(v)[mask] for k,v in affine.items()}
    if tail_only:
        out['m']=np.ones(int(mask.sum()))
        out['a']=out['lag']-(1.-out['p'])*out['d']
        out['k']=out['p'].copy()
    return out


def check_training_risks(folder,arrays,models,affine):
    mask=arrays['rise_mask'];x=arrays['full_x38'][mask]
    y=arrays['full_y'][mask];w=arrays['changed_full_weights'][mask]
    summary=csv(folder/'training_risk_summary.csv')
    assert len(summary)==5 and set(summary['mode'])==set(CELLS)
    for mode in CELLS:
        head=models['delta_q75' if mode=='tail_only_q75' else mode]
        raw=head.predict(x);up=np.maximum(0.,raw)
        aa=subset_affine(affine,mask,mode=='tail_only_q75')
        aa['z']=(y-aa['a'])/aa['k']
        identity_check(y,w,aa,raw,str(folder)+'/'+mode)
        raw_final=aa['a']+aa['k']*raw
        tail=aa['lag']+aa['p']*up-(1-aa['p'])*aa['d']
        assert (tail>=-1e-12).all()
        final=aa['b']+aa['m']*(np.maximum(0.,tail)-aa['b'])
        trace=csv(folder/f'{mode}_training_predictions.csv')
        expected=dict(row_id=np.flatnonzero(mask),context_id=arrays['context_id'][mask],
            observed_y=y,observed_delta=arrays['full_delta'][mask],original_risk_weight=w,
            affine_a=aa['a'],affine_k=aa['k'],pseudo_z=aa['z'],raw_u=raw,clipped_u=up,
            raw_affine_final=raw_final,deployed_final=final)
        assert set(trace)==set(expected)
        for key,value in expected.items():same(trace[key],value)
        q_direct=w*pinball(y-raw_final);q_pseudo=w*aa['k']*pinball(aa['z']-raw)
        mse_direct=w*.5*(y-raw_final)**2
        mse_pseudo=w*aa['k']*aa['k']*.5*(aa['z']-raw)**2
        expected_row=dict(mode=mode,n_positive=len(y),negative_raw_u=int((raw<0).sum()),
            negative_pseudo_target=int((aa['z']<0).sum()),original_risk_weight_sum=float(w.sum()),
            mean_unweighted_up_delta_squared_error=float(np.mean((up-arrays['full_delta'][mask])**2)),
            raw_affine_weighted_q75=float(q_direct.sum()),deployed_weighted_q75=float(np.sum(w*pinball(y-final))),
            raw_affine_weighted_half_squared=float(mse_direct.sum()),deployed_weighted_half_squared=float(np.sum(w*.5*(y-final)**2)),
            q75_identity_max_abs_error=float(np.max(abs(q_direct-q_pseudo))),
            mse_identity_max_abs_error=float(np.max(abs(mse_direct-mse_pseudo))),
            clip_final_max_change=float(np.max(abs(final-raw_final))))
        A.core.check_numbers(expected_row,summary[summary['mode'].eq(mode)].iloc[0],1e-9)


def check_training(folder,parent,real,extra,cutoff,seed,source,control_paths):
    source_path=parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz'
    arrays=A.check_source_arrays(source_path,real,extra,cutoff)
    old=js(parent/'fitted_rises/training_audit.json')
    assert old['train_end']==cutoff and old['fit_seed']==seed
    old_fit=js(parent/'fitted_rises/density_y_delta_q75_fit_audit.json')
    assert old_fit['full_weights_sha256']==A.core.array_sha(arrays['changed_full_weights'])
    assert A.core.sha(track(folder/'source_fit_arrays.npz'))==A.core.sha(source_path)
    shared=js(folder/'training_audit.json')
    assert Path(shared['source_npz_path']).resolve()==source_path.resolve()
    assert shared['source_npz_sha256']==A.core.sha(source_path)
    assert shared['source_model_sha256']==A.core.sha(track(shared['source_model_path']))
    assert Path(shared['source_model_path']).resolve()==(parent/'density_y_delta_q75/predictor.joblib').resolve()
    assert shared['fit_seed']==seed and shared['train_end']==cutoff and shared['nuisance_in_sample_not_OOF']
    assert shared['n_real']==len(real) and shared['n_generated']==(0 if extra is None else len(extra))
    assert shared['frozen_hashes']==A.frozen_hashes(source)
    for key,value in arrays.items():assert shared['full_array_sha256'][key]==A.core.array_sha(value)
    affine,_=independent_affine(arrays['full_x38'],arrays['full_y'],source)
    contract=array_contract(arrays,affine);stored=npz(folder/'affine_arrays.npz')
    assert set(stored)==set(contract)
    for key,value in contract.items():
        same(stored[key],value)
        assert shared['affine_array_sha256'][key]==A.core.array_sha(value)
    mask=arrays['rise_mask'];x=arrays['full_x38'][mask];y=contract['target_affine']
    riskw=arrays['changed_full_weights'][mask]
    aa=subset_affine(affine,mask)
    assert len(y)==shared['n_rise']==int(mask.sum()) and (riskw>0.).all()
    checks=shared['identity_checks']
    assert checks['verified'] and checks['fixed_probes']==4 and checks['max_relative_error']<=1e-10
    assert checks['equality_applies_to_unclipped_affine_surrogate_only']
    numeric=dict(negative_target_count=int((y<0).sum()),n_rise=len(y),minimum_k=float(aa['k'].min()),
        target_min=float(y.min()),target_max=float(y.max()),
        negative_target_q75_effective_weight_share=float(contract['effective_weight_q75'][y<0].sum()/contract['effective_weight_q75'].sum()),
        negative_target_mse_effective_weight_share=float(contract['effective_weight_mse'][y<0].sum()/contract['effective_weight_mse'].sum()),
        effective_q75_weight_sum=float(contract['effective_weight_q75'].sum()),
        effective_mse_weight_sum=float(contract['effective_weight_mse'].sum()))
    A.core.check_numbers(numeric,checks)
    for raw in (np.full(len(y),-20.),np.zeros(len(y)),np.full(len(y),50.),arrays['full_delta'][mask]):
        identity_check(arrays['full_y'][mask],riskw,aa,raw,str(folder)+'/fixed probe')
    models={key:load(path) for key,path in control_paths.items()}
    for mode in NEW:
        ww=contract['effective_weight_q75' if mode=='affine_q75' else 'effective_weight_mse']
        assert (ww>0.).all() and np.isfinite(ww).all()
        model=load(folder/f'{mode}.joblib');audit=js(folder/f'{mode}_fit_audit.json')
        assert type(model) is HistGradientBoostingRegressor
        assert audit['mode']==mode and audit['feature_names']==NAMES and audit['actual_new_fits']==1
        assert audit['frozen_hashes']==A.frozen_hashes(source) and audit['fit_seed']==seed
        assert audit['parameters']==parameters(seed,mode)
        for key,value in [('fit_X',x),('fit_y',y),('fit_weight',ww)]:
            assert audit[key+'_sha256']==A.core.array_sha(value)
        same(audit['fit_weight_sum'],ww.sum())
        for key,value in parameters(seed,mode).items():assert model.get_params()[key]==value
        expected=source.rise.get_params(deep=False);expected.update(loss=model.loss,quantile=model.quantile)
        assert model.get_params(deep=False)==expected
        assert model.n_features_in_==38 and model.n_iter_==len(model._predictors)==200
        assert not model.warm_start and not model.do_early_stopping_ and model.n_trees_per_iteration_==1
        baseline=A.quantile(y,ww,.75) if mode=='affine_q75' else float(np.average(y,weights=ww))
        baseline_error=same(model._baseline_prediction.ravel()[0],baseline,1e-10)
        bin_error=A.check_bins(model,x)
        if mode=='affine_q75':leaf_error,leaves=A.check_pinball_leaves(model,x,y,ww)
        else:leaf_error,leaves=A.core.check_first_five_newton_steps(model,x,y,ww,'regressor')
        leaf_counts=[];leaf_sizes=[]
        for stage in model._predictors:
            assert len(stage)==1
            nodes=stage[0].nodes;sizes=nodes['count'][nodes['is_leaf'].astype(bool)]
            assert len(sizes)<=15 and (sizes>=20).all() and sizes.sum()==len(y)
            leaf_counts.append(len(sizes));leaf_sizes.extend(sizes.tolist())
        models[mode]=model
        FIT_CHECKS.append(dict(folder=str(folder),mode=mode,fit_seed=seed,
            source_npz_and_all_original_rows_X38_mask_and_risk_weights_exact=True,
            affine_target_and_absolute_effective_weights_exact=True,
            independent_baseline_abs_error=baseline_error,bin_max_abs_error=bin_error,
            first5_leaf_max_abs_error=leaf_error,first5_verified_leaves=leaves,
            actual_minimum_leaf_rows=min(leaf_sizes),actual_maximum_leaves_per_tree=max(leaf_counts),
            negative_z_count=int((y<0).sum()),risk_weight_sum=float(riskw.sum()),effective_weight_sum=float(ww.sum()),
            original_generated_risk_weight_unchanged=bool((arrays['changed_full_weights'][len(real):]==.25).all())))
    check_training_risks(folder,arrays,models,affine)
    return models,arrays


def check_prediction(folder,mode,val,source_path,models,model_paths):
    blob=load(folder/'predictor.joblib');model=blob['model'];saved=csv(folder/'predictions.csv')
    assert blob['feature_names']==NAMES and not blob['formally_adopted'] and blob['source_referenced_not_standalone']
    assert model.feature_names==NAMES and model.base_names==BASE and model.mode==mode
    assert model.tail_only==(mode=='tail_only_q75')
    assert Path(model.source_path).resolve()==source_path.resolve() and model.source_sha256==A.core.sha(source_path)
    head_key='delta_q75' if mode=='tail_only_q75' else mode
    assert Path(model.rise_path).resolve()==Path(model_paths[head_key]).resolve()
    assert model.rise_sha256==A.core.sha(track(model.rise_path))
    assert A.core.semantic_hash(model.rise)==A.core.semantic_hash(models[head_key])
    x=val[NAMES].to_numpy(float);lag=x[:,LAG]
    same(saved.date,val.context_date);same(saved.observed_pm25,val.PM25);same(saved.observed_lag1,lag)
    source=load(source_path)['model'];ref=source.predict_details(x)
    p=ref['rise_probability'];b=ref['base_prediction'];down=ref['nonrise_magnitude']
    raw_up=models[head_key].predict(x);up=np.maximum(0.,raw_up)
    m=np.ones(len(x)) if mode=='tail_only_q75' else ref['mixing_fraction']
    raw=lag+p*raw_up-(1-p)*ref['raw_nonrise_magnitude']
    before_floor=lag+p*up-(1-p)*down;tail=np.maximum(0.,before_floor)
    assert (down>=0).all() and (down<=lag).all() and (before_floor>=-1e-12).all()
    prediction=b+m*(tail-b);a=(1-m)*b+m*(lag-(1-p)*down);k=m*p
    expected=dict(ref)
    expected.update(predicted_pm25=prediction,tail_prediction=tail,raw_tail_prediction=raw,
        raw_phase_tail_prediction=raw,phase_tail_prediction=tail,raw_rise_magnitude=raw_up,
        rise_magnitude=up,rise_floor_applied=raw_up<0,mixing_fraction=m,
        source_mixing_fraction=ref['mixing_fraction'].copy(),phase_weight_used=p.copy(),
        source_density_raw_rise_magnitude=ref['raw_rise_magnitude'].copy(),
        rise_learner_prediction=raw_up,implied_rise_endpoint=lag+raw_up,
        affine_offset=a,affine_coefficient=k,affine_unclipped_prediction=a+k*raw_up,
        rise_clip_concentration_change=k*(up-raw_up),
        predicted_tail_increment=tail-lag,phase_predicted_increment=tail-lag,
        phase_q75_prediction=prediction,correction_weight=np.ones(len(x)),
        correction_before_shrink=prediction-ref['original_prediction'],
        correction_after_shrink=prediction-ref['original_prediction'],
        tail_floor_applied=np.zeros(len(x),bool),phase_tail_floor_applied=before_floor<0)
    actual=model.predict_details(x);assert actual.keys()==expected.keys()
    for key,value in expected.items():same(saved[key],value);same(actual[key],value)
    same(model.predict(x),prediction)
    for key,value in zip(('predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'),model.predict_components(x)):
        same(value,expected[key])
    relative_same(prediction,a+k*up)
    assert np.isfinite(prediction).all() and (prediction>=0).all()
    PRED_CHECKS.append(dict(folder=str(folder),mode=mode,n=len(val),independent_formula_and_all_reload_details_exact=True,
        rise_floor_count=int((raw_up<0).sum()),negative_unclipped_final_count=int(((a+k*raw_up)<0).sum()),
        tail_floor_count=int((before_floor<0).sum()),mix_only_switched_to_one=mode=='tail_only_q75'))
    return prediction,expected


def main():
    assert OUT.is_dir() and js(OUT/'experiment_complete.json')['completed']
    assert not (OUT/'integrity_audit.json').exists(),'Refusing audit overwrite'
    track(__file__);track(A.__file__);track(P.__file__)
    complete=js(OUT/'experiment_complete.json')
    assert complete['actual_new_fits']==42 and complete['actual_training_bundles']==21
    assert complete['prediction_collections']==135 and complete['old_control_exact_reproductions']==54
    assert complete['new_GAN_fits']==complete['new_generated_rows']==complete['new_phase_base_gate_nonrise_fits']==0
    assert complete['no_method_selection'] and complete['no_incumbent_replacement'] and complete['no_numeric_parse_after_20230831']
    assert complete['nuisance_in_sample_not_OOF'] and complete['unclipped_affine_surrogate_not_strict_clipped_risk']
    protocol=js(OUT/'protocol_before_fitting.json')
    assert protocol['cells']==list(CELLS) and protocol['new_heads']==list(NEW)
    assert protocol['new_fits']==42 and protocol['saved_predictions']==135 and protocol['old_controls_exact']==54
    assert protocol['primary_contrasts']==[['affine_q75','delta_q75'],['affine_mse','delta_mse']]
    assert protocol['structural_contrast']==['tail_only_q75','delta_q75']
    for key in ('no_weight_renormalization','absolute_weight_scale_changes_relative_regularization',
                'no_k_floor_or_target_clipping_or_row_deletion','strict_assert_positive_finite_k',
                'negative_z_retained_and_counted','deployed_clipping_can_break_training_surrogate_identity',
                'nuisance_optimism_and_shift_to_validation_not_resolved','no_method_selection','no_incumbent_replacement'):
        assert protocol[key]
    assert protocol['input_names']==NAMES and protocol['synthetic_original_risk_weight']==.25
    for prior in (SOURCE,Q75,MSE):
        receipt=js(prior/'integrity_audit.json');assert receipt['verified'] and receipt['status']=='passed'
    integrity=js(OUT/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():assert A.core.sha(track(path))==digest
    for path,digest in js(OUT/'code_snapshot_hashes.json').items():
        assert A.core.sha(track(path))==digest and A.core.sha(track(OUT/'code_snapshot'/Path(path).name))==digest
    fits=csv(OUT/'fit_counts.csv');metrics=csv(OUT/'validation_metrics.csv');pairings=js(OUT/'pairing_audits.json')
    assert len(fits)==42 and fits.actual_new_fits.eq(1).all() and fits.model_path.is_unique
    assert set(fits['mode'])==set(NEW) and fits.source_npz_path.nunique()==21
    assert len(metrics)==135 and not metrics[['fold','seed','arm','mode']].duplicated().any()
    assert len(pairings)==27 and sum(p['actual_new_fits'] for p in pairings)==42
    assert not (OUT/'inner_selection_frozen.json').exists() and not (OUT/'inner').exists()
    assert not list(OUT.glob('fold_*/seed_*/*/training_selected'))
    data=A.core.load_data('2023-08-31');physical=[];aliases=controls=0;metric_error=0.
    for fold,(cutoff,end,_) in FOLDS.items():
        inv=csv(ORIGINAL/f'fold_{fold}/eligible_training_clusters.csv');ids=inv.endpoint_id.to_numpy(int)
        real=A.process.frame38(data.iloc[ids],data,ids)
        v0=data.loc[data.date.gt(cutoff)&data.date.le(end)];val=A.process.frame38(v0,data,v0.index.to_numpy(int))
        A.process.input_file(OUT/f'fold_{fold}/validation_inputs.csv',val,data)
        assert A.core.sha(OUT/f'fold_{fold}/validation_inputs.csv')==A.core.sha(track(SOURCE/f'fold_{fold}/validation_inputs.csv'))
        quota=js(ORIGINAL/f'fold_{fold}/quota_capped_inverse.json');prep=js(ORIGINAL/f'fold_{fold}/fold_preprocessing.json')
        centers=csv(ORIGINAL/f'fold_{fold}/cluster_centers.csv')
        delta_real=real.PM25.to_numpy(float)-real.PM25_lag1.to_numpy(float)
        fast=float(np.quantile(delta_real[delta_real>0],.9));real_models=real_arrays=real_predictions=None
        for seed in (42,2026,3407):
            for arm in ARMS:
                actual_seed=42 if arm=='real_only' else seed
                parent=SOURCE/f'fold_{fold}/seed_{actual_seed}/{arm}'
                source_path=SOURCE/f'fold_{fold}/seed_{seed}/{arm}/density_y_delta_q75/predictor.joblib'
                source=load(source_path)['model'];dest=OUT/f'fold_{fold}/seed_{seed}/{arm}'
                pair=next(p for p in pairings if p['fold']==fold and p['seed']==seed and p['arm']==arm)
                assert pair['fit_seed']==actual_seed and pair['frozen_hashes']==A.frozen_hashes(source)
                assert Path(pair['source_density_model']).resolve()==source_path.resolve()
                controls_paths=dict(delta_q75=Q75/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/rise_q75_38.joblib',
                    delta_mse=MSE/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/mse38.joblib')
                paths=pair['rise_paths'];assert set(paths)=={'delta_q75','delta_mse',*NEW}
                for key,path in controls_paths.items():assert Path(paths[key]).resolve()==path.resolve()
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
                assert pair['cache_reused']==reused and pair['actual_new_fits']==(0 if reused else 2)
                if reused:
                    aliases+=1;assert not (dest/'fitted_rises').exists();models,arrays=real_models,real_arrays
                else:
                    models,arrays=check_training(dest/'fitted_rises',parent,real,extra,cutoff,actual_seed,source,controls_paths)
                    if arm=='real_only':real_models,real_arrays=models,arrays
                for mode in NEW:assert Path(paths[mode]).resolve()==(OUT/f'fold_{fold}/seed_{actual_seed}/{arm}/fitted_rises/{mode}.joblib').resolve()
                group=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)&metrics.arm.eq(arm)]
                assert len(group)==5 and set(group['mode'])==set(CELLS);predictions={};details={}
                for mode in CELLS:
                    row=group[group['mode'].eq(mode)].iloc[0]
                    assert row.n_real==len(real) and row.n_generated==(0 if extra is None else len(extra))
                    assert Path(row.predictions_path).resolve()==(dest/mode/'predictions.csv').resolve()
                    pred,d=check_prediction(dest/mode,mode,val,source_path,models,paths)
                    predictions[mode]=pred;details[mode]=d
                    measured=P.independent_metrics(val,pred,fast)
                    measured.update(n_rise_floor=int(d['rise_floor_applied'].sum()),
                        n_negative_unclipped_final=int((d['affine_unclipped_prediction']<0).sum()))
                    metric_error=max(metric_error,A.core.check_numbers({k:v for k,v in measured.items() if k in row},row))
                    if mode in ('delta_q75','delta_mse'):
                        oldpath=(Q75/f'fold_{fold}/seed_{seed}/{arm}/rise_q75_38_soft/predictions.csv') if mode=='delta_q75' else (MSE/f'fold_{fold}/seed_{seed}/{arm}/mse38/predictions.csv')
                        old=csv(oldpath);same(old.date,val.context_date);same(old.observed_pm25,val.PM25);same(old.predicted_pm25,pred);controls+=1
                for key in ('rise_probability','raw_rise_magnitude','nonrise_magnitude','base_prediction','gate_probability'):
                    same(details['tail_only_q75'][key],details['delta_q75'][key])
                # b + 1*(tail-b) can differ from tail by one rounding unit.
                same(predictions['tail_only_q75'],details['tail_only_q75']['tail_prediction'],1e-12)
                if arm=='real_only':
                    if real_predictions is None:real_predictions=predictions
                    else:
                        for mode in CELLS:same(predictions[mode],real_predictions[mode])
                print(f'Affine-composition audit passed {fold}/{seed}/{arm}: targets, absolute weights, losses and 5 predictions.',flush=True)
    assert len(FIT_CHECKS)==42 and len(PRED_CHECKS)==135 and len(physical)==9 and aliases==6 and controls==54
    assert len(IDENTITY_CHECKS)==21*9
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_rises/*_fit_audit.json')))==42
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==135
    expected_models={str(Path(r['folder'])/(r['mode']+'.joblib')) for r in FIT_CHECKS}
    assert {str(Path(x)) for x in fits.model_path}==expected_models
    progress=[json.loads(s) for s in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[r for r in progress if r['event']=='learner_fitted']
    assert len(fitted)==42 and [r['cumulative_fits'] for r in fitted]==list(range(1,43))
    assert len([r for r in progress if r['event']=='arm_complete'])==27 and progress[-1]['event']=='experiment_complete'
    assert all(A.core.sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,GAN_forward_calls_by_audit=0,
        actual_new_fits_verified=42,actual_training_bundles_verified=21,predictions_verified=135,
        all_original_source_NPZ_bytecopies_X38_rows_labels_positive_delta_mask_and_risk_weights_exact=True,
        independently_recomputed_frozen_nuisance_affine_a_k_z_and_absolute_effective_weights_exact=True,
        no_k_floor_no_z_clip_no_row_deletion_no_weight_renormalization_verified=True,
        all_unclipped_squared_and_pinball_loss_identities_verified=True,
        all_105_training_traces_and_raw_versus_deployed_risk_summaries_verified=True,
        all_q75_MSE_intercepts_bins_and_first5_pinball_or_Newton_leaves_verified=True,
        all_200_tree_leaf_budgets_and_minimum_rows_verified=True,
        all_frozen_components_and_independent_deployment_formulas_and_reload_details_exact=True,
        tail_only_changes_mixing_fraction_only=True,old_controls_exactly_reproduced=54,
        real_only_shared_seed42_aliases=6,original_9_GAN_physics_AP_and_quotas_recomputed=True,
        same_source_nuisance_not_OOF=True,unclipped_surrogate_not_strict_deployment_risk=True,
        negative_pseudo_targets_retained=True,metrics_max_abs_error=metric_error,
        no_method_selection_or_incumbent_replacement=True,no_numeric_parse_after_20230831=True,
        existing_validation_is_exploratory=True,source_snapshots_unchanged=True,
        fit_checks=FIT_CHECKS,prediction_checks=PRED_CHECKS,loss_identity_checks=IDENTITY_CHECKS,
        physical_checks=physical,source_sha256=SOURCES,auditor_script_sha256=A.core.sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','fit_checks','prediction_checks','physical_checks','loss_identity_checks')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    HistGradientBoostingRegressor.fit=forbidden_fit;HistGradientBoostingClassifier.fit=forbidden_fit
    with threadpool_limits(1):
        print(json.dumps(smoke(),ensure_ascii=False,indent=2)) if args.smoke else main()
