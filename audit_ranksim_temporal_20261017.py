"""Independent zero-training audit of the matched MSE plus RankSim experiment.

The runner is never imported. RankSim uses a blackbox surrogate, so its explicit
backward formula, rather than a finite-difference derivative of sorting, is the
quantity checked here. No optimizer update is permitted in this auditor.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import random
import shutil

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor  # sklearn before torch
from threadpoolctl import threadpool_limits
import torch
import audit_positive_temporal_20261017 as positive

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/ranksim_temporal_20261017'
SOURCE=ROOT/'outputs/positive_temporal_20261017'
BASE=positive.base
NAMES=list(positive.NAMES);FOLDS=dict(positive.FOLDS);SEEDS=positive.SEEDS
KIND='MSE_RankSim';EPS=1e-8;NORMALIZE_EPS=1e-12
SOURCES={}
positive.SOURCES=SOURCES;BASE.SOURCES=SOURCES;BASE.core.SOURCES=SOURCES
track=BASE.track;js=BASE.js;csv=BASE.csv;npz=BASE.npz;checkpoint=BASE.checkpoint
close=BASE.close;state_sha=BASE.state_sha
ENCODER=('layers.0.weight','layers.0.bias','layers.2.weight','layers.2.bias')


def normalized_rank(scores):
    """Descending ordinal rank; an exact tie gives the later column priority."""
    s=np.asarray(scores,dtype=np.float64)
    assert s.ndim==2 and s.shape[1]>0 and np.isfinite(s).all()
    order=np.argsort(s,axis=1,kind='stable')[:,::-1]
    positions=np.empty_like(order)
    rows=np.arange(len(order))[:,None]
    positions[rows,order]=np.arange(s.shape[1])[None,:]
    return (positions+1)/s.shape[1]


def unique_indices(y,rng):
    y=np.asarray(y,dtype=np.float64);labels=np.unique(y)
    if len(labels)==len(y):return np.arange(len(y),dtype=np.int64)
    return np.asarray([rng.choice(np.flatnonzero(y==v).tolist()) for v in labels],dtype=np.int64)


def rank_subsets(y,orders,seed):
    y=np.asarray(y,dtype=np.float64);orders=np.asarray(orders,dtype=np.int64)
    assert orders.shape==(200,len(y))
    n_batches=math.ceil(len(y)/256)
    training=np.full((200,n_batches,256),-1,dtype=np.int64)
    counts=np.zeros((200,n_batches),dtype=np.int64)
    rng=random.Random(int(seed)+270017)
    for epoch,order in enumerate(orders):
        for batch,start in enumerate(range(0,len(y),256)):
            ids=order[start:start+256];pos=unique_indices(y[ids],rng)
            training[epoch,batch,:len(pos)]=pos;counts[epoch,batch]=len(pos)
    calibration=np.full((n_batches,256),-1,dtype=np.int64)
    calcounts=np.zeros(n_batches,dtype=np.int64)
    rng=random.Random(int(seed)+870017)
    for batch,start in enumerate(range(0,len(y),256)):
        ids=orders[0,start:start+256];pos=unique_indices(y[ids],rng)
        calibration[batch,:len(pos)]=pos;calcounts[batch]=len(pos)
    return dict(training_positions=training,training_counts=counts,
        calibration_positions=calibration,calibration_counts=calcounts)


def encoder_forward(x,state):
    params=positive.parameter_state(state)
    x=np.asarray(x,dtype=np.float64)
    w1=params['layers.0.weight'].numpy();b1=params['layers.0.bias'].numpy()
    w2=params['layers.2.weight'].numpy();b2=params['layers.2.bias'].numpy()
    pre1=x@w1.T+b1;h1=np.maximum(pre1,0)
    pre2=h1@w2.T+b2;h2=np.maximum(pre2,0)
    return dict(x=x,pre1=pre1,h1=h1,pre2=pre2,h2=h2,w1=w1,w2=w2)


def torch_encoder_forward(x,state):
    """Independent native operators, matching saved floating-point tie inputs."""
    with torch.no_grad():
        h=torch.tensor(np.asarray(x),dtype=torch.float64)
        h=torch.relu(torch.nn.functional.linear(h,state['layers.0.weight'],state['layers.0.bias']))
        return torch.relu(torch.nn.functional.linear(h,state['layers.2.weight'],state['layers.2.bias'])).numpy()


def cosine_matrix_exact(hidden):
    """Native norm/matmul, with the regularizer's stated epsilon convention."""
    with torch.no_grad():
        h=torch.tensor(np.asarray(hidden),dtype=torch.float64)
        norm=h.norm(p=2,dim=1,keepdim=True).clamp_min(NORMALIZE_EPS)
        u=h/norm
        return (u@u.T).numpy(),u.numpy(),norm.numpy()


def independent_rank_backward(hidden,y,positions,weight,lambda_effective):
    """NumPy blackbox backward and cosine-normalization chain rule.

    Only native operators provide the exact cosine inputs, because an ~1e-16
    matrix product difference can legitimately change ordinal ties. The ranks,
    surrogate, cosine derivative, and encoder derivative are independent.
    """
    h=np.asarray(hidden,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    pos=np.asarray(positions,dtype=np.int64)
    assert h.ndim==2 and y.shape==(len(h),) and len(set(pos.tolist()))==len(pos)
    assert np.isfinite(weight) and weight>0 and np.isfinite(lambda_effective) and lambda_effective>0
    assert np.array_equal(np.unique(y[pos]),np.sort(y[pos]))
    derivative=np.zeros_like(h)
    if len(pos)<=1:return 0.,derivative,dict(unique_n=len(pos),rank_difference_nonzero=0)
    selected=h[pos];s,u,norm=cosine_matrix_exact(selected)
    ysim=-np.abs(y[pos,None]-y[pos][None,:])
    rz=normalized_rank(s);ry=normalized_rank(ysim)
    difference=rz-ry;value=float((difference**2).sum()/len(pos))
    # Author reduction: anchor sum, neighbor mean. Outer weight enters backward.
    upstream=float(weight)*2*difference/len(pos)
    perturbed=normalized_rank(s+float(lambda_effective)*upstream)
    ds=-(rz-perturbed)/(float(lambda_effective)+EPS)
    du=(ds+ds.T)@u
    dh=du/norm
    raw_norm=np.linalg.norm(selected,axis=1,keepdims=True)
    active=(raw_norm[:,0]>NORMALIZE_EPS)
    dh[active]-=selected[active]*np.sum(du[active]*selected[active],axis=1,keepdims=True)/(norm[active]**3)
    derivative[pos]=dh
    assert np.isfinite(derivative).all()
    return value,derivative,dict(unique_n=len(pos),rank_difference_nonzero=int(np.count_nonzero(difference)),
        similarity=s,feature_ranks=rz,target_ranks=ry,perturbed_ranks=perturbed)


def independent_encoder_gradient(x,state,hidden_gradient):
    cache=encoder_forward(x,state);dh=np.asarray(hidden_gradient,dtype=np.float64)
    assert dh.shape==cache['h2'].shape
    d2=dh*(cache['pre2']>0);d1=(d2@cache['w2'])*(cache['pre1']>0)
    return {'layers.0.weight':d1.T@cache['x'],'layers.0.bias':d1.sum(0),
        'layers.2.weight':d2.T@cache['h1'],'layers.2.bias':d2.sum(0)}


def independent_batch(x,y_norm,y_raw,state,positions,reference,weight,lambda_effective):
    link=positive.check_link_state(state,reference)
    mse,pred,gm=positive.independent_gradient(x,y_norm,state,'MSE',None,
        link['offset'],link['ratio'],span=link['span'],raw_min=link['minimum'])
    hidden=torch_encoder_forward(x,state)
    r,dh,detail=independent_rank_backward(hidden,y_raw,positions,weight,lambda_effective)
    gr=independent_encoder_gradient(x,state,dh)
    combined={name:g.copy() for name,g in gm.items()}
    for name in ENCODER:combined[name]+=gr[name]
    return dict(mse=mse,regularizer=r,weighted_regularizer=float(weight)*r,
        objective=mse+float(weight)*r,prediction=pred,hidden=hidden,
        mse_gradient=gm,rank_gradient=gr,gradient=combined,rank_detail=detail)


def encoder_norm(gradient):
    return float(np.sqrt(sum(np.sum(np.asarray(gradient[name])**2) for name in ENCODER)))


def independently_calibrate(x,y_norm,y_raw,state,orders,subsets,reference):
    records=[]
    for batch,start in enumerate(range(0,len(y_raw),256)):
        ids=orders[0,start:start+256]
        pos=subsets['calibration_positions'][batch,:subsets['calibration_counts'][batch]]
        result=independent_batch(x[ids],y_norm[ids],y_raw[ids],state,pos,reference,1.,2.)
        records.append(dict(batch=batch,n=len(ids),unique_n=len(pos),
            gm_norm=encoder_norm(result['mse_gradient']),gr_norm=encoder_norm(result['rank_gradient'])))
    gm=float(np.sqrt(np.mean([r['gm_norm']**2 for r in records])))
    gr=float(np.sqrt(np.mean([r['gr_norm']**2 for r in records])))
    assert np.isfinite(gm) and np.isfinite(gr) and gm>0 and gr>0
    weight=.1*gm/gr;lam=2./weight
    for batch,start in enumerate(range(0,len(y_raw),256)):
        ids=orders[0,start:start+256]
        pos=subsets['calibration_positions'][batch,:subsets['calibration_counts'][batch]]
        result=independent_batch(x[ids],y_norm[ids],y_raw[ids],state,pos,reference,weight,lam)
        records[batch]['gweighted_norm']=encoder_norm(result['rank_gradient'])
    gw=float(np.sqrt(np.mean([r['gweighted_norm']**2 for r in records])))
    return records,dict(rho=.1,lambda0=2.,weight=weight,lambda_effective=lam,Gm=gm,Gr=gr,
        Gweighted=gw,actual_ratio=gw/gm)


def check_first_update(witness,initial,batch,x,yn,yraw,positions,reference,calibration):
    BASE.tensor_state_same(witness['before'],initial)
    close(witness['batch_ids'].numpy(),batch,0,0)
    assert witness.get('method',witness.get('loss'))==KIND
    assert witness['optimizer_parameters']==dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
    result=independent_batch(x[batch],yn[batch],yraw[batch],initial,positions,reference,
        calibration['weight'],calibration['lambda_effective'])
    errors={name:close(witness[key].numpy(),result[name],1e-11,1e-11)
        for name,key in [('objective','objective'),('prediction','normalized_predictions')]}
    close(witness['hidden_features'].numpy(),result['hidden'],0,0)
    close(witness['rank_positions'].numpy(),positions,0,0)
    close(witness['unique_positions'].numpy(),positions,0,0)
    for key,detail in [('selected_cosine_similarities','similarity'),('feature_ranks','feature_ranks'),('target_ranks','target_ranks')]:
        close(witness[key].numpy(),result['rank_detail'][detail],0,0)
    assert witness['ranksim']=={k:calibration[k] for k in ('rho','lambda0','weight','lambda_effective')}
    close(witness['weight'],calibration['weight'],0,0);close(witness['lambda_effective'],calibration['lambda_effective'],0,0)
    for key,value in [('mse_value',result['mse']),('regularizer_unit_value',result['regularizer']),
        ('weighted_regularizer_value',result['weighted_regularizer'])]:
        if key in witness:close(float(witness[key]),value,1e-11,1e-11)
    params=positive.parameter_state(initial)
    after,moments=BASE.independent_first_adam(params,result['gradient'])
    ge=ue=me=0.
    for name in params:
        ge=max(ge,close(witness['gradients'][name].numpy(),result['gradient'][name],1e-10,1e-9))
        ue=max(ue,close(witness['after'][name].numpy(),after[name],1e-11,1e-10))
        item=witness['adam_state'][name];assert float(item['step'])==1.
        for key in moments[name]:me=max(me,close(item[key].numpy(),moments[name][key],1e-11,1e-9))
    for name in set(initial)-set(params):close(witness['after'][name].numpy(),initial[name].numpy(),0,0)
    return dict(objective_max_abs_error=errors['objective'],prediction_max_abs_error=errors['prediction'],
        independent_rank_cosine_encoder_chain_max_abs_error=ge,
        independent_first_Adam_update_max_abs_error=ue,Adam_moment_max_abs_error=me)


def forbidden_step(*args,**kwargs):
    raise AssertionError('Independent RankSim auditor must never perform an optimizer step')


def smoke():
    from ranksim_regularizer_20261017 import rank_normalized,rank_regularizer,choose_unique_indices
    scores=np.asarray([[1.,2.,2.,-1.],[0.,0.,0.,0.]])
    close(rank_normalized(torch.tensor(scores,dtype=torch.float64)).numpy(),normalized_rank(scores),0,0)
    target=np.array([1.,4.,4.,8.,9.,20.,22.])
    rng1=random.Random(55);rng2=random.Random(55)
    expected=unique_indices(target,rng1);actual=choose_unique_indices(target,rng2)
    close(actual,expected,0,0);assert rng1.getstate()==rng2.getstate()
    h=np.random.default_rng(58).normal(size=(len(target),5))
    error=0.
    for weight,lam in [(1.,2.),(.023,2./.023),(3.4,2./3.4)]:
        z=torch.tensor(h,dtype=torch.float64,requires_grad=True)
        value=rank_regularizer(z,target,lam,expected)
        actual_g=torch.autograd.grad(weight*value,z)[0].numpy()
        expected_value,expected_g,_=independent_rank_backward(h,target,expected,weight,lam)
        close(float(value.detach()),expected_value,1e-13,1e-13)
        error=max(error,close(actual_g,expected_g,1e-11,1e-11))
    # At an exactly zero vector the epsilon branch legitimately amplifies
    # gradients by 1e12. Check its relative error separately from normal inputs.
    zero=h.copy();zero[0]=0
    z=torch.tensor(zero,dtype=torch.float64,requires_grad=True)
    value=rank_regularizer(z,target,2.,expected)
    actual_g=torch.autograd.grad(value,z)[0].numpy()
    _,expected_g,_=independent_rank_backward(zero,target,expected,1.,2.)
    close(actual_g,expected_g,1e-11,1e-11)
    relative=float(np.max(abs(actual_g-expected_g))/max(1.,float(abs(expected_g).max())))
    return dict(verified=True,new_complete_training=0,optimizer_steps=0,
        normalized_rank_descending_late_column_tie_rule=True,
        independent_blackbox_backward_cosine_chain_max_abs_error=error,
        exact_zero_normalization_branch_max_scaled_error=relative,
        finite_difference_of_true_sorting_intentionally_not_used=True)


def main():
    assert not (OUT/'integrity_audit.json').exists(),'Never overwrite a completed independent audit'
    script=track(__file__)
    for module in (positive,BASE,BASE.core):track(module.__file__)
    completed=js(OUT/'run_complete.json')
    assert completed['completed'] and completed['source_files_unchanged']
    for key,value in dict(new_network_fits=18,inner_fits=9,outer_fits=9,new_GAN_fits=0,new_generated_rows=0,
        new_outer_checkpoint_evaluations=18,reused_old_reference_evaluations=18,evaluation_rows=36,
        failed_networks=0,calibration_optimizer_updates=0).items():assert completed[key]==value,(key,completed[key])
    assert completed['maximum_numeric_date']=='2023-08-31' and completed['no_adoption'] and completed['exploratory']
    protocol=js(OUT/'protocol_before_training.json');runtime=js(OUT/'runtime.json')
    assert protocol['methods']==['MSE',KIND] and protocol['policies']==['selected','fixed200']
    assert protocol['primary_policy']=='selected' and protocol['architecture']==[26,64,32,1]
    assert protocol['folds']=={f:list(v) for f,v in FOLDS.items()} and protocol['seeds']==list(SEEDS)
    assert protocol['feature_names']==NAMES and protocol['epochs']==200 and protocol['batch_size']==256
    assert protocol['optimizer']==dict(name='Adam',lr=.001,betas=[.9,.999],eps=1e-8,weight_decay=0.,foreach=False)
    assert protocol['new_network_fits']==18 and protocol['inner_fits']==protocol['outer_fits']==9
    assert protocol['expected_evaluation_rows']==36 and protocol['new_GAN_fits']==protocol['new_generated_rows']==protocol['new_features']==0
    assert protocol['calibration']['rho']==.1 and protocol['calibration']['lambda0']==2.
    assert protocol['calibration']['zero_optimizer_updates'] and not protocol['gradient_clipping']
    assert protocol['same_city_nested_folds'] and protocol['reused_validation_is_exploratory'] and not protocol['new_blind_test']
    assert protocol['no_automatic_adoption'] and protocol['no_new_chemical_or_transport_mechanism']
    assert runtime['torch_version']==str(torch.__version__) and runtime['numpy_version']==np.__version__
    assert runtime['dtype']=='float64' and runtime['device']=='cpu' and runtime['torch_threads']==1
    hashes=js(OUT/'source_hashes.json');snapshots=js(OUT/'code_snapshot_hashes.json')
    assert len(hashes)==completed['source_files_checked']
    for path,digest in hashes.items():assert BASE.core.sha(track(path))==digest,path
    for path,digest in snapshots.items():
        assert BASE.core.sha(track(path))==digest,path
        assert BASE.core.sha(track(OUT/'code_snapshot'/Path(path).name))==digest,path
    for name in ('run_ranksim_temporal_20261017.py','ranksim_regularizer_20261017.py','positive_endpoint_models_20261017.py'):
        assert str((ROOT/name).resolve()) in snapshots
    prior_audit=js(SOURCE/'integrity_audit.json');assert prior_audit['verified'] and prior_audit['status']=='passed'
    fits=csv(OUT/'model_fit_counts.csv');decisions=csv(OUT/'epoch_decisions.csv');scores=csv(OUT/'validation_metrics.csv')
    assert len(fits)==18 and not fits.duplicated(['fold','stage','seed','method']).any()
    assert len(decisions)==9 and not decisions.duplicated(['fold','seed','method']).any()
    assert len(scores)==36 and not scores.duplicated(['fold','seed','method','policy']).any()
    frozen_inner=js(OUT/'all_inner_decisions_frozen.json');frozen_outer=js(OUT/'all_outer_training_complete_before_validation.json')
    assert frozen_inner['inner_fits']==9 and frozen_inner['outer_fits_so_far']==frozen_inner['outer_predictions_so_far']==0
    assert len(frozen_inner['decisions'])==len(frozen_inner['fit_counts_at_freeze'])==9
    assert frozen_inner['decision_file_sha256']==BASE.core.sha(OUT/'epoch_decisions.csv')
    assert frozen_outer['network_fits']==18 and frozen_outer['inner_fits']==frozen_outer['outer_fits']==9
    assert frozen_outer['outer_predictions_so_far']==0 and len(frozen_outer['final_states'])==18
    assert frozen_outer['decisions_sha256']==BASE.core.sha(OUT/'epoch_decisions.csv')
    assert frozen_outer['fit_counts_sha256']==BASE.core.sha(OUT/'model_fit_counts.csv')
    for path,digest in frozen_outer['final_states'].items():assert BASE.core.sha(track(path))==digest,path
    events=[json.loads(row) for row in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    names=[r['event'] for r in events]
    assert names.count('calibration_started')==names.count('calibration_complete')==18
    assert names.count('training_started')==names.count('training_complete')==18
    assert names.count('training_progress')==72 and names.count('validation_fold_complete')==3
    assert names.count('all_inner_decisions_frozen')==names.count('all_outer_training_complete_before_validation')==1
    innerfreeze=names.index('all_inner_decisions_frozen');outerfreeze=names.index('all_outer_training_complete_before_validation')
    assert innerfreeze<outerfreeze<min(i for i,n in enumerate(names) if n=='validation_fold_complete')
    assert names[-1]=='experiment_complete' and names.count('experiment_complete')==1
    assert pd.to_datetime(pd.Series([r['time'] for r in events])).is_monotonic_increasing
    numeric=js(OUT/'training_numeric_read_receipt.json')
    assert numeric['new_source_csv_numeric_rows_read_before_fitting']==0 and numeric['current_fold_future_absent']
    assert numeric['training_maximum_date']=='2022-02-28' and numeric['later_fold_training_may_contain_earlier_validation_dates']
    assert BASE.core.sha(OUT/'fold_stage_summary.csv')==BASE.core.sha(track(SOURCE/'fold_stage_summary.csv'))
    data=BASE.core.load_data('2023-08-31');assert len(data)==3106
    assert BASE.core.sha(BASE.core.SOURCE)=='02996876b44b84ee42cb8a2d99e9ceeb30602fb1c278cd7d369ffcb4fd760426'
    fold_checks=[];fit_checks=[];selection_checks=[];prediction_checks=[];calibration_checks=[]
    choices={};outer_banks={};metric_error=0.;total_forward=total_grad=0
    expected_fits=[];expected_scores=[]
    old_decisions=csv(SOURCE/'epoch_decisions.csv')
    for fold,(train_end,val_end) in FOLDS.items():
        train=data.loc[data.date.le(train_end)].copy();ids=np.arange(7,len(train),dtype=np.int64)
        fit_end,valstart,vallast,gap=positive.inner_partition(train_end)
        inner_ids=ids[train.date.iloc[ids].le(fit_end).to_numpy()]
        innerval=train.loc[train.date.ge(valstart)&train.date.le(vallast)].copy()
        assert len(innerval)==365 and innerval.date.iloc[0]-train.date.iloc[inner_ids[-1]]==pd.Timedelta(days=8)
        for name in ('validation_arrays.npz','split.json'):
            assert BASE.core.sha(track(OUT/f'fold_{fold}/inner'/name))==BASE.core.sha(track(SOURCE/f'fold_{fold}/inner'/name))
        validation=npz(OUT/f'fold_{fold}/inner/validation_arrays.npz')
        close(validation['X_raw'],innerval[NAMES].to_numpy(float),0,0)
        close(validation['y_raw'],innerval.PM25.to_numpy(float),0,0)
        BASE.core.same(validation['dates'],innerval.date.dt.strftime('%Y-%m-%d'),0)
        for stage,stageids in [('inner',inner_ids),('outer',ids)]:
            folder=OUT/f'fold_{fold}'/stage;oldfolder=SOURCE/f'fold_{fold}'/stage
            for name in ('training_arrays.npz','training_reference.json'):
                assert BASE.core.sha(track(folder/name))==BASE.core.sha(track(oldfolder/name))
            arrays=npz(folder/'training_arrays.npz');metadata=js(folder/'training_reference.json');ref=metadata['reference']
            frame=train.iloc[stageids];rawx=frame[NAMES].to_numpy(float);rawy=frame.PM25.to_numpy(float)
            independent,x,y=BASE.independent_reference(rawx,rawy)
            expected=dict(X_raw=rawx,y_raw=rawy,X_normalized=x,y_normalized=y,endpoint_ids=stageids,
                X_mean=independent['X_mean'],X_std=independent['X_unadjusted_std'],X_scale=independent['X_std'],weights=np.ones(len(y)))
            assert set(arrays)==set(expected)
            for key,value in expected.items():close(arrays[key],value,0,0)
            BASE.check_reference(ref,independent,rawy);close(ref['y_mean'],float(rawy.mean()),0,0)
            assert metadata['train_end']==str(frame.date.iloc[-1].date()) and metadata['feature_names']==NAMES
            assert not metadata['outer_validation_seen_for_reference']
            fold_checks.append(dict(fold=fold,stage=stage,n_real=len(y),train_end=metadata['train_end'],
                exact_previous_data_and_training_only_reference=True,independent_raw26_history_and_scales=True))
            if stage=='outer':outer_banks[fold]=(arrays,ref)
            for seed in SEEDS:
                seedfolder=folder/f'seed_{seed}';oldseed=oldfolder/f'seed_{seed}'
                for name in ('shared_initial_state.pt','shared_orders.npz'):
                    assert BASE.core.sha(track(seedfolder/name))==BASE.core.sha(track(oldseed/name))
                initial=checkpoint(seedfolder/'shared_initial_state.pt');positive.check_link_state(initial,rawy)
                orders=npz(seedfolder/'shared_orders.npz')['epoch_permutations'];assert orders.shape==(200,len(y))
                expected_subsets=rank_subsets(rawy,orders,seed);subsets=npz(seedfolder/'rank_subsets.npz')
                assert set(expected_subsets)==set(subsets)
                for key,value in expected_subsets.items():close(subsets[key],value,0,0)
                plan=js(seedfolder/'shared_training_plan.json')
                assert (plan['fold'],plan['stage'],plan['seed'],plan['method'])==(fold,stage,seed,KIND)
                assert plan['initial_state_sha256']==state_sha(initial) and plan['orders_sha256']==BASE.bytes_sha(orders)
                assert plan['rank_subset_sha256']==BASE.core.sha(seedfolder/'rank_subsets.npz')
                assert plan['exact_old_positive_MSE_initial_state_and_orders']
                assert plan['training_subset_rng_seed']==seed+270017 and plan['calibration_subset_rng_seed']==seed+870017
                assert plan['n_training_labels']==len(rawy) and plan['n_unique_training_labels']==len(np.unique(rawy))
                close(plan['mean_unique_per_batch'],subsets['training_counts'].mean(),0,0)
                arm=seedfolder/KIND;cal=js(arm/'calibration.json');batches=csv(arm/'calibration_batches.csv')
                independent_rows,independent_cal=independently_calibrate(x,y,rawy,initial,orders,subsets,rawy)
                cerror=BASE.core.check_numbers(independent_cal,cal,tol=1e-9)
                assert len(batches)==len(independent_rows)==math.ceil(len(y)/256)
                for index,row in enumerate(independent_rows):BASE.core.check_numbers(row,batches.iloc[index],tol=1e-9)
                assert cal['optimizer_updates']==0 and cal['training_only'] and cal['state_unchanged']
                assert cal['initial_state_sha256']==state_sha(initial)
                assert cal['forward_calls']==2*len(batches) and cal['autograd_grad_calls']==3*len(batches)
                assert cal['n_batches']==len(batches) and abs(cal['actual_ratio']-.1)<1e-6
                assert cal['calibration_positions_sha256']==BASE.bytes_sha(subsets['calibration_positions'])
                assert cal['calibration_counts_sha256']==BASE.bytes_sha(subsets['calibration_counts'])
                assert cal['first_epoch_orders_sha256']==BASE.bytes_sha(orders[0])
                total_forward+=cal['forward_calls'];total_grad+=cal['autograd_grad_calls']
                calibration_checks.append(dict(fold=fold,stage=stage,seed=seed,weight=cal['weight'],
                    lambda_effective=cal['lambda_effective'],actual_ratio=cal['actual_ratio'],
                    independent_gradient_RMS_max_abs_error=cerror,no_optimizer_updates=True))
                rec=js(arm/'fit_audit.json');history=csv(arm/'training_history.csv');expected_fits.append((fold,stage,seed,KIND))
                assert (rec['fold'],rec['stage'],rec['seed'],rec['method'])==(fold,stage,seed,KIND)
                assert rec['status']=='completed' and rec['actual_new_fits']==1 and rec['epochs_completed']==200
                assert rec['optimizer_steps']==200*math.ceil(len(y)/256) and rec['calibration_optimizer_updates']==0
                assert rec['initial_state_sha256']==state_sha(initial) and rec['orders_sha256']==BASE.bytes_sha(orders)
                assert rec['calibration_forward_calls']==cal['forward_calls'] and rec['calibration_autograd_grad_calls']==cal['autograd_grad_calls']
                for a,b in [('calibration_weight','weight'),('lambda_effective','lambda_effective'),('initial_gradient_ratio','actual_ratio')]:close(rec[a],cal[b],0,0)
                fitrow=fits[fits.fold.eq(fold)&fits.stage.eq(stage)&fits.seed.eq(seed)&fits.method.eq(KIND)]
                assert len(fitrow)==1;BASE.core.check_numbers(rec,fitrow.iloc[0])
                finalpath=arm/('model.pt' if stage=='inner' else 'fixed200/model.pt')
                assert Path(rec['final_checkpoint_path']).resolve()==finalpath.resolve() and rec['final_checkpoint_sha256']==BASE.core.sha(track(finalpath))
                final=checkpoint(finalpath);state,link=positive.check_saved_model(final,ref,arrays,rawy,KIND,200,len(y))
                assert final['ranksim']=={k:cal[k] for k in ('rho','lambda0','weight','lambda_effective')}
                assert rec['final_state_sha256']==state_sha(state)
                positions=subsets['training_positions'][0,0,:subsets['training_counts'][0,0]]
                witness=checkpoint(arm/'first_update_witness.pt')
                errors=check_first_update(witness,initial,orders[0,:256],x,y,rawy,positions,rawy,cal)
                close(history.epoch,np.arange(1,201),0,0);assert np.isfinite(history.to_numpy(float)).all()
                close(history.n_updates,np.arange(1,201)*math.ceil(len(y)/256),0,0)
                close(history.online_total_objective,history.online_MSE+cal['weight']*history.online_RankSim,1e-11,1e-11)
                close(history.train_RMSE_raw,np.sqrt(history.train_normalized_MSE)*ref['y_span'],1e-11,1e-12)
                pfinal=positive.independent_torch_raw_forward(x,state,link['offset'],link['span'])
                normalized=(pfinal-ref['y_min'])/ref['y_span'];mse=float(np.mean((normalized-y)**2))
                close(history.train_normalized_MSE.iloc[-1],mse,1e-12,1e-12)
                if stage=='inner':
                    trajectory=npz(arm/'validation_trajectory.npz')['raw_predictions']
                    assert trajectory.shape==(200,365) and np.isfinite(trajectory).all() and (trajectory>=0).all()
                    reconstructed=positive.trajectory_rmse(innerval,trajectory)
                    mask=(innerval.PM25_lag1.to_numpy()>75)&(innerval.PM25.to_numpy()<=75)
                    reconstructed['transition_down']=np.asarray([np.sqrt(np.mean((p[mask]-innerval.PM25.to_numpy()[mask])**2)) for p in trajectory])
                    for name,values in reconstructed.items():close(history['inner_rmse_'+name],values,1e-11,1e-12)
                    epoch=positive.independently_selected_epoch(reconstructed['all']);choices[fold,seed]=epoch
                    assert rec['selected_epoch']==epoch
                    selectedrow=decisions[decisions.fold.eq(fold)&decisions.seed.eq(seed)&decisions.method.eq(KIND)]
                    assert len(selectedrow)==1
                    choice=dict(fold=fold,seed=seed,method=KIND,selected_epoch=epoch,
                        **{'inner_rmse_'+n:float(v[epoch-1]) for n,v in reconstructed.items()},
                        best_checkpoint_sha256=BASE.core.sha(track(arm/'best/model.pt')),
                        trajectory_sha256=BASE.core.sha(track(arm/'validation_trajectory.npz')))
                    BASE.core.check_numbers(choice,selectedrow.iloc[0],tol=1e-12)
                    frozen=[r for r in frozen_inner['decisions'] if (r['fold'],r['seed'],r['method'])==(fold,seed,KIND)]
                    assert len(frozen)==1;BASE.core.check_numbers(choice,frozen[0],tol=1e-12)
                    fitfrozen=[r for r in frozen_inner['fit_counts_at_freeze'] if (r['fold'],r['stage'],r['seed'],r['method'])==(fold,stage,seed,KIND)]
                    assert len(fitfrozen)==1 and fitfrozen[0]==rec
                    best=checkpoint(arm/'best/model.pt');beststate,bestlink=positive.check_saved_model(best,ref,arrays,rawy,KIND,epoch,len(y))
                    assert best['ranksim']==final['ranksim']
                    vx=(innerval[NAMES].to_numpy(float)-arrays['X_mean'])/arrays['X_scale']
                    best_forward_error=close(positive.independent_torch_raw_forward(vx,beststate,bestlink['offset'],bestlink['span']),trajectory[epoch-1],1e-10,1e-12)
                    final_forward_error=close(positive.independent_torch_raw_forward(vx,state,link['offset'],link['span']),trajectory[-1],1e-10,1e-12)
                    selection_checks.append(dict(fold=fold,seed=seed,selected_epoch=epoch,
                        first_exact_all_RMSE_argmin_from200x365_predictions=True,best_checkpoint_and_optimizer_epoch_verified=True,
                        independent_best_checkpoint_forward_max_abs_error=best_forward_error,
                        independent_final_checkpoint_forward_max_abs_error=final_forward_error))
                else:
                    epoch=choices[fold,seed];assert rec['selected_epoch']==epoch
                    chosen=checkpoint(arm/'selected/model.pt');chosenstate,_=positive.check_saved_model(chosen,ref,arrays,rawy,KIND,epoch,len(y))
                    assert chosen['ranksim']==final['ranksim'] and rec['selected_checkpoint_sha256']==BASE.core.sha(arm/'selected/model.pt')
                    if epoch==200:BASE.tensor_state_same(chosenstate,state)
                fit_checks.append(dict(fold=fold,stage=stage,seed=seed,n_real=len(y),selected_epoch=int(rec['selected_epoch']),
                    exact_copied_initial_and_orders=True,all200_dedup_subsets_reconstructed=True,
                    calibration_no_updates_and_training_only=True,optimizer_steps=rec['optimizer_steps'],**errors))
                key=(fold,stage,seed,KIND)
                starts=[i for i,e in enumerate(events) if e['event']=='training_started' and (e['fold'],e['stage'],e['seed'],e['method'])==key]
                ends=[i for i,e in enumerate(events) if e['event']=='training_complete' and (e['fold'],e['stage'],e['seed'],e['method'])==key]
                assert len(starts)==len(ends)==1 and starts[0]<ends[0]
                calstarts=[i for i,e in enumerate(events) if e['event']=='calibration_started' and Path(e['folder']).resolve()==arm.resolve()]
                calends=[i for i,e in enumerate(events) if e['event']=='calibration_complete' and Path(e['folder']).resolve()==arm.resolve()]
                assert len(calstarts)==len(calends)==1 and calstarts[0]<calends[0]<starts[0]
                if stage=='inner':assert ends[0]<innerfreeze
                else:assert innerfreeze<calstarts[0]<ends[0]<outerfreeze
                progress=[e['epoch'] for e in events if e['event']=='training_progress' and (e['fold'],e['stage'],e['seed'],e['method'])==key]
                assert progress==[50,100,150,200]
        val=data.loc[data.date.gt(train_end)&data.date.le(val_end)].copy();arrays,ref=outer_banks[fold]
        vx=(val[NAMES].to_numpy(float)-arrays['X_mean'])/arrays['X_scale']
        for seed in SEEDS:
            for method in ('MSE',KIND):
                for policy in ('selected','fixed200'):
                    expected_scores.append((fold,seed,method,policy))
                    folder=(SOURCE if method=='MSE' else OUT)/f'fold_{fold}/outer/seed_{seed}'/method/policy
                    saved=checkpoint(folder/'model.pt')
                    if policy=='fixed200':epoch=200
                    elif method==KIND:epoch=choices[fold,seed]
                    else:
                        oldrow=old_decisions[old_decisions.fold.eq(fold)&old_decisions.seed.eq(seed)&old_decisions.loss.eq('MSE')]
                        assert len(oldrow)==1;epoch=int(oldrow.selected_epoch.iloc[0])
                    state,link=positive.check_saved_model(saved,ref,arrays,arrays['y_raw'],method,epoch,len(arrays['y_raw']))
                    p=positive.independent_torch_raw_forward(vx,state,link['offset'],link['span'])
                    numpy_error=close(positive.independent_raw_forward(vx,state,link['offset'],link['span']),p,1e-10,1e-12)
                    assert np.isfinite(p).all() and (p>=0).all()
                    path=folder/'predictions.csv';stored=csv(path)
                    BASE.core.same(stored.date,val.date.dt.strftime('%Y-%m-%d'),0)
                    close(stored.observed_pm25,val.PM25,0,0);close(stored.observed_lag1,val.PM25_lag1,0,0)
                    perr=close(stored.predicted_pm25,p,1e-10,1e-12)
                    row=scores[scores.fold.eq(fold)&scores.seed.eq(seed)&scores.method.eq(method)&scores.policy.eq(policy)]
                    assert len(row)==1 and Path(row.prediction_path.iloc[0]).resolve()==path.resolve()
                    mask=(val.PM25_lag1.to_numpy()>75)&(val.PM25.to_numpy()<=75)
                    # Recompute reported metrics from the saved decimal-roundtrip
                    # predictions, after checking them against the independent
                    # functional model to floating-point precision.
                    measured=stored.predicted_pm25.to_numpy(float)
                    err=measured[mask]-val.PM25.to_numpy()[mask]
                    expected=dict(fold=fold,seed=seed,method=method,policy=policy,epochs=epoch,reused_old_reference=method=='MSE',
                        **BASE.independent_metrics(val,measured),n_transition_down=int(mask.sum()),
                        rmse_transition_down=float(np.sqrt(np.mean(err**2))),mae_transition_down=float(abs(err).mean()),
                        bias_transition_down=float(err.mean()))
                    metric_error=max(metric_error,BASE.core.check_numbers(expected,row.iloc[0],tol=1e-12))
                    prediction_checks.append(dict(fold=fold,seed=seed,method=method,policy=policy,epoch=epoch,
                        saved_functional_prediction_max_abs_error=perr,independent_NumPy_prediction_max_abs_error=numpy_error,
                        all_metrics_dates_targets_and_observed_history_verified=True))
    assert set(zip(fits.fold,fits.stage,fits.seed,fits.method))==set(expected_fits)
    assert set(zip(scores.fold,scores.seed,scores.method,scores.policy))==set(expected_scores)
    assert len(fit_checks)==len(calibration_checks)==18 and len(selection_checks)==9 and len(prediction_checks)==36
    assert len(list(OUT.glob('fold_*/outer/seed_*/*/*/model.pt')))==18
    assert len(list(OUT.glob('fold_*/outer/seed_*/*/*/predictions.csv')))==18
    assert len(list(OUT.glob('fold_*/inner/seed_*/*/model.pt')))==9 and len(list(OUT.glob('fold_*/inner/seed_*/*/best/model.pt')))==9
    assert {str(p.resolve()) for p in OUT.glob('fold_*/outer/seed_*/*/*/model.pt')}==set(frozen_outer['final_states'])
    assert completed['total_calibration_forward_calls']==total_forward and completed['total_calibration_autograd_grad_calls']==total_grad
    assert events[-1]['actual_new_fits']==18 and events[-1]['evaluation_rows']==36
    for path,digest in SOURCES.items():assert BASE.core.sha(path)==digest,path
    result=dict(verified=True,status='passed',audit_new_complete_training=0,audit_optimizer_steps=0,
        actual_new_network_fits=18,inner_fits=9,outer_fits=9,new_GAN_fits=0,new_generated_rows=0,
        evaluated_new_checkpoints=18,reused_previous_MSE_checkpoints=18,prediction_collections=36,
        calibration_forward_calls=total_forward,calibration_autograd_grad_calls=total_grad,calibration_optimizer_updates=0,
        independently_verified_blackbox_formula_not_finite_difference_sorting=True,
        independently_verified_rank_cosine_encoder_chain_first_Adam_and_moments=True,
        independently_reconstructed_all200_training_subsets_and_calibration_subsets=True,
        exact_previous_training_arrays_initialization_orders_and_nonnegative_link=True,
        all9_epoch_decisions_frozen_before_outer_training=True,all_outer_states_frozen_before_prediction=True,
        metrics_max_abs_error=metric_error,maximum_numeric_date='2023-08-31',checked_files=len(SOURCES),
        limits=['Exploratory nested same-city validation is repeatedly reused, not a new blind test',
          'RankSim float64, stable ties, vectorization and gradient calibration are disclosed adaptations',
          'RankSim is a statistical representation regularizer, not chemical or transport conservation',
          'Selected and fixed200 checkpoints share one trajectory; calibration adds computation but no fit updates',
          'Inputs describe same-day estimation with observed PM history through t-1'],
        fold_checks=fold_checks,calibration_checks=calibration_checks,fit_checks=fit_checks,
        selection_checks=selection_checks,prediction_checks=prediction_checks,
        independent_audit_script_sha256=BASE.core.sha(script),source_sha256=SOURCES)
    destination=OUT/'integrity_audit.json';destination.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    snapshots=OUT/'independent_auditor_snapshot';snapshots.mkdir(exist_ok=False);shutil.copy2(script,snapshots/script.name)
    receipt=dict(verified=True,status='passed',script_sha256=BASE.core.sha(script),integrity_audit_sha256=BASE.core.sha(destination),
        audit_new_complete_training=0,audit_optimizer_steps=0)
    (OUT/'independent_audit_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('verified','status','actual_new_network_fits','prediction_collections',
        'metrics_max_abs_error','checked_files')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);torch.optim.Adam.step=forbidden_step
    with threadpool_limits(1):
        print(json.dumps(smoke(),ensure_ascii=False,indent=2)) if args.smoke else main()
