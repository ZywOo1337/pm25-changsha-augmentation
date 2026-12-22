"""Independent zero-training audit of a positive-output MLP and epoch selection.

The fitting runner is never imported. Synthetic probes, independent NumPy
gradients, frozen stage decisions, and saved checkpoints supply the evidence.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import shutil
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor  # sklearn before torch
from threadpoolctl import threadpool_limits
import torch
import audit_epl_mlp_20261017 as base

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/positive_temporal_20261017'
SOURCE=ROOT/'outputs/epl_mlp_20261017'
NAMES=list(base.NAMES);FOLDS=dict(base.FOLDS);SEEDS=base.SEEDS;LOSSES=base.LOSSES
SOURCES={};base.SOURCES=SOURCES;base.core.SOURCES=SOURCES
track=base.track;js=base.js;csv=base.csv;npz=base.npz;checkpoint=base.checkpoint
close=base.close;state_sha=base.state_sha
FIT_CHECKS=[];FOLD_CHECKS=[];SELECTION_CHECKS=[];PREDICTION_CHECKS=[]


def positive_offset(y_raw):
    y=np.asarray(y_raw,dtype=np.float64);span=float(y.max()-y.min());assert span>0
    value=float(y.mean()/span);assert value>0
    # log(expm1(value)) in a form finite for large positive value.
    offset=float(value+np.log(-np.expm1(-value)))
    return offset,float(y.min()/span),span


def independent_link(latent,offset,y_min_ratio,span=1.,raw_min=None):
    value=np.asarray(latent,dtype=np.float64)+float(offset)
    linked=np.logaddexp(0.,value);derivative=np.empty_like(value)
    nonnegative=value>=0;negative=value<0
    derivative[nonnegative]=1./(1.+np.exp(-value[nonnegative]))
    ev=np.exp(value[negative]);derivative[negative]=ev/(1.+ev)
    minimum=float(y_min_ratio)*float(span) if raw_min is None else float(raw_min)
    return (linked*float(span)-minimum)/float(span),derivative


def independent_gradient(x,y,state,objective,gamma,offset,y_min_ratio,span=1.,raw_min=None):
    names=[k[:-7] for k in state if k.endswith('.weight')]
    assert names==['layers.0','layers.2','layers.4']
    weight=[state[n+'.weight'].numpy() for n in names];bias=[state[n+'.bias'].numpy() for n in names]
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    z1=x@weight[0].T+bias[0];h1=np.maximum(z1,0)
    z2=h1@weight[1].T+bias[1];h2=np.maximum(z2,0)
    latent=(h2@weight[2].T+bias[2])[:,0]
    prediction,link_gradient=independent_link(latent,offset,y_min_ratio,span=span,raw_min=raw_min)
    if objective=='MSE':element=(prediction-y)**2;derivative=2*(prediction-y)
    else:
        assert objective=='EPL'
        element,derivative,_=base.epl_elements_and_derivative(prediction,y,gamma)
    d3=(derivative*link_gradient)[:,None]/len(y)
    d2=(d3@weight[2])*(z2>0);d1=(d2@weight[1])*(z1>0)
    dw=[d1.T@x,d2.T@h1,d3.T@h2];db=[d1.sum(0),d2.sum(0),d3.sum(0)]
    gradient={key:value for name,w,b in zip(names,dw,db)
        for key,value in ((name+'.weight',w),(name+'.bias',b))}
    return float(element.mean()),prediction,gradient


def independently_selected_epoch(raw_rmse):
    values=np.asarray(raw_rmse,dtype=float)
    assert values.shape==(200,) and np.isfinite(values).all()
    return int(np.argmin(values))+1


def parameter_state(state):
    parameters={k:v for k,v in state.items() if k.endswith('.weight') or k.endswith('.bias')}
    assert list(parameters)==['layers.0.weight','layers.0.bias','layers.2.weight','layers.2.bias',
        'layers.4.weight','layers.4.bias']
    assert all(v.dtype==torch.float64 and v.device.type=='cpu' for v in parameters.values())
    assert sum(v.numel() for v in parameters.values())==3841
    return parameters


def independent_raw_forward(x,state,offset,span):
    """NumPy direct raw link; no subtract/add cancellation at the zero bound."""
    latent=base.independent_forward(x,parameter_state(state))+offset
    return np.logaddexp(0.,latent)*span


def independent_torch_raw_forward(x,state,offset,span):
    latent=base.independent_torch_forward(x,parameter_state(state))
    with torch.no_grad():
        shifted=torch.tensor(latent,dtype=torch.float64)+float(offset)
        raw=torch.logaddexp(shifted,torch.zeros_like(shifted))*float(span)
    return raw.numpy()


def inner_partition(train_end):
    last=pd.Timestamp(train_end);first=last-pd.Timedelta(days=364)
    prefix_end=first-pd.Timedelta(days=8)
    gap=pd.date_range(prefix_end+pd.Timedelta(days=1),first-pd.Timedelta(days=1),freq='D')
    assert len(gap)==7 and (last-first).days+1==365
    return prefix_end,first,last,gap


def independent_epoch_metrics(observed,all_predictions):
    y=np.asarray(observed,dtype=np.float64);p=np.asarray(all_predictions,dtype=np.float64)
    assert y.ndim==1 and p.shape==(200,len(y)) and len(y)==365
    assert np.isfinite(y).all() and np.isfinite(p).all() and (p>=0).all()
    result={}
    for name,mask in [('all',np.ones(len(y),bool)),('clean',y<=75),('high',y>75)]:
        assert mask.any()
        error=p[:,mask]-y[mask]
        result['rmse_'+name]=np.sqrt(np.mean(error**2,axis=1))
        result['bias_'+name]=error.mean(axis=1)
    result['selected_epoch']=independently_selected_epoch(result['rmse_all'])
    return result


def check_saved_model(saved,reference,scalers,raw_y,kind,epoch,n_real):
    assert saved['architecture']==[26,64,32,1] and saved['feature_names']==NAMES
    assert saved['dtype']=='float64' and saved['status']=='completed' and saved['loss']==kind
    assert saved['epochs_completed']==epoch and saved['reference']==reference
    close(saved['X_mean'].numpy(),scalers['X_mean'],0,0)
    close(saved['X_scale'].numpy(),scalers['X_scale'],0,0)
    state=saved['model_state'];link=check_link_state(state,raw_y)
    base.check_final_optimizer(saved['optimizer_state'],epoch*math.ceil(n_real/256))
    metadata=saved['link_metadata']
    assert metadata['implementation']=='softplus(z) = torch.logaddexp(z, 0)'
    assert metadata['architecture']==[26,64,32,1] and metadata['dtype']=='torch.float64'
    assert metadata['output_lower_bound']==0 and metadata['output_upper_bound'] is None
    assert not metadata['output_clipping'] and not metadata['new_chemical_mechanism']
    assert not metadata['exact_mean_initialization']
    for name,expected in dict(y_min=link['minimum'],y_span=link['span'],y_mean=link['mean'],offset=link['offset']).items():
        close(metadata[name],expected,1e-13,1e-13)
    close(metadata['raw_at_zero_latent'],link['mean'],1e-12,1e-13)
    return state,link


def trajectory_rmse(frame,predictions):
    """Use a per-epoch reduction, preserving the source's exact tie semantics."""
    y=frame.PM25.to_numpy(float);delta=y-frame.PM25_lag1.to_numpy(float)
    masks=dict(all=np.ones(len(y),bool),high=y>75,clean=y<=75,
        high_rise=(y>75)&(delta>0),high_fall=(y>75)&(delta<0))
    result={name:np.asarray([float(np.sqrt(np.mean((p[mask]-y[mask])**2))) for p in predictions])
        for name,mask in masks.items()}
    return result


def check_link_state(state,y_raw):
    offset,ratio,span=positive_offset(y_raw);minimum=float(np.min(y_raw));mean=float(np.mean(y_raw))
    assert set(state)-set(parameter_state(state))=={'y_min','y_span','y_mean','offset'}
    for name,value in dict(y_min=minimum,y_span=span,y_mean=mean,offset=offset).items():
        assert state[name].dtype==torch.float64 and state[name].ndim==0
        close(float(state[name]),value,1e-14,1e-14)
    assert all(torch.isfinite(t).all() for t in state.values())
    return dict(offset=float(state['offset']),ratio=ratio,span=span,minimum=minimum,mean=mean)


def check_first_update(witness,initial,batch,x,y,kind,gamma,raw_y):
    reference=check_link_state(initial,raw_y)
    base.tensor_state_same(witness['before'],initial)
    close(witness['batch_ids'].numpy(),batch,0,0)
    assert witness['loss']==kind
    assert witness['optimizer_parameters']==dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
    value,pred,gradient=independent_gradient(x[batch],y[batch],initial,kind,gamma,
        reference['offset'],reference['ratio'],span=reference['span'],raw_min=reference['minimum'])
    objective_error=close(witness['objective'].numpy(),value,1e-12,1e-12)
    prediction_error=close(witness['normalized_predictions'].numpy(),pred,1e-12,1e-12)
    parameters=parameter_state(initial)
    assert list(witness['gradients'])==list(parameters)
    after,moments=base.independent_first_adam(parameters,gradient)
    gradient_error=update_error=moment_error=0.
    for name in parameters:
        gradient_error=max(gradient_error,close(witness['gradients'][name].numpy(),gradient[name]))
        update_error=max(update_error,close(witness['after'][name].numpy(),after[name]))
        item=witness['adam_state'][name]
        assert set(item)=={'step','exp_avg','exp_avg_sq'} and float(item['step'])==1.
        for key in moments[name]:moment_error=max(moment_error,close(item[key].numpy(),moments[name][key]))
    for name in set(initial)-set(parameters):close(witness['after'][name].numpy(),initial[name].numpy(),0,0)
    return dict(objective_max_abs_error=objective_error,prediction_max_abs_error=prediction_error,
        independent_positive_chain_gradient_max_abs_error=gradient_error,
        independent_first_Adam_update_max_abs_error=update_error,Adam_moment_max_abs_error=moment_error,
        output_link_buffers_unchanged_by_optimizer=True)


def forbidden_step(*args,**kwargs):
    raise AssertionError('The independent auditor never executes a training optimizer step')


def smoke():
    values=np.array([2.,5.,10.,40.,60.]);offset,ratio,span=positive_offset(values)
    normalized,_=independent_link(np.array([0.]),offset,ratio)
    close(normalized*span+values.min(),np.array([values.mean()]),1e-13,1e-13)
    extreme=np.array([-1000.,-20.,0.,20.,21.,1000.])-offset
    prediction,gradient=independent_link(extreme,offset,ratio)
    target=torch.tensor(extreme,dtype=torch.float64,requires_grad=True)
    actual=torch.logaddexp(target+offset,torch.zeros_like(target))-ratio
    actual_gradient=torch.autograd.grad(actual.sum(),target)[0].numpy()
    close(prediction,actual.detach().numpy(),1e-13,1e-13);close(gradient,actual_gradient,1e-13,1e-13)
    assert ((prediction+ratio)*span>=0).all()
    epochs=np.ones(200);epochs[5]=epochs[7]=.5;assert independently_selected_epoch(epochs)==6
    end,first,last,gap=inner_partition('2022-02-28')
    assert str(first.date())=='2021-03-01' and str(end.date())=='2021-02-21'
    assert str(gap[0].date())=='2021-02-22' and str(gap[-1].date())=='2021-02-28'
    torch.manual_seed(42)
    layers=torch.nn.Sequential(torch.nn.Linear(26,64),torch.nn.ReLU(),torch.nn.Linear(64,32),
        torch.nn.ReLU(),torch.nn.Linear(32,1)).double()
    state={'layers.'+n:v.detach().clone() for n,v in layers.state_dict().items()}
    x=np.random.default_rng(42).normal(size=(9,26));y=np.linspace(0,1,9)
    maximum=0.
    for kind in LOSSES:
        expected,predicted,g=independent_gradient(x,y,state,kind,.5,offset,ratio)
        shifted=layers(torch.tensor(x,dtype=torch.float64))[:,0]+offset
        p=torch.logaddexp(shifted,torch.zeros_like(shifted))-ratio
        e=p-torch.tensor(y,dtype=torch.float64)
        loss=e.square().mean() if kind=='MSE' else torch.where(torch.tensor(y)<.5,e.square(),
            torch.where(e<0,torch.expm1(-e),torch.expm1(e/2))).mean()
        close(float(loss.detach()),expected,1e-13,1e-12)
        gradients=torch.autograd.grad(loss,tuple(layers.parameters()))
        for (name,_),actual_g in zip(layers.named_parameters(),gradients):
            maximum=max(maximum,close(actual_g.numpy(),g['layers.'+name],1e-12,1e-12))
    return dict(verified=True,new_complete_training=0,GAN_forward_calls=0,new_outer_values_read=False,
        positive_link_at_zero_maps_to_training_mean=True,actual_random_initial_mean_not_assumed_equal=True,
        stable_logaddexp_softplus_and_nonnegative_unbounded_raw_output_verified=True,
        earliest_exact_tie_epoch_selection_verified=True,positive_link_backprop_max_abs_error=maximum)


def main():
    assert not (OUT/'integrity_audit.json').exists(),'Never overwrite a completed independent audit'
    complete=js(OUT/'run_complete.json');assert complete['completed']
    for key,value in dict(new_network_fits=36,inner_fits=18,outer_fits=18,new_GAN_fits=0,new_generated_rows=0,
        new_outer_checkpoint_evaluations=36,reused_old_reference_evaluations=18,evaluation_rows=54,failed_networks=0).items():
        assert complete[key]==value,(key,complete[key],value)
    assert complete['inner_selection_complete_before_outer_training'] and complete['outer_training_complete_before_outer_prediction']
    assert complete['maximum_numeric_date']=='2023-08-31' and complete['no_adoption'] and complete['exploratory']
    script=track(__file__);track(base.__file__);track(base.core.__file__)
    protocol=js(OUT/'protocol_before_training.json');runtime=js(OUT/'runtime.json')
    assert protocol['folds']=={k:list(v) for k,v in FOLDS.items()}
    assert protocol['seeds']==list(SEEDS) and protocol['losses']==list(LOSSES) and protocol['feature_names']==NAMES
    assert protocol['strategies']==['linear_fixed200','positive_fixed200','positive_selected']
    assert protocol['architecture']==[26,64,32,1] and protocol['hidden_activation']=='ReLU'
    assert protocol['dtype']=='float64' and protocol['device']=='cpu' and protocol['torch_threads']==1
    assert protocol['epochs']==200 and protocol['batch_size']==256
    assert protocol['optimizer']==dict(lr=.001,betas=[.9,.999],eps=1e-8,weight_decay=0.,foreach=False,name='Adam')
    assert not protocol['output_clipping'] and protocol['output_upper_bound'] is None and not protocol['gradient_clipping']
    assert not protocol['inner_high_or_stage_metrics_select'] and not protocol['outer_validation_selects']
    assert protocol['all_inner_choices_frozen_before_outer_training'] and protocol['expected_new_network_fits']==36
    assert protocol['reused_old_networks']==18 and protocol['expected_evaluation_rows']==54
    assert protocol['no_new_GAN_fits'] and protocol['no_new_generated_rows'] and protocol['no_new_features']
    assert protocol['reused_validation_is_exploratory'] and not protocol['new_blind_test']
    assert protocol['same_city_nested_folds'] and protocol['seeds_are_not_independent_datasets'] and protocol['no_automatic_adoption']
    assert runtime['device']=='cpu' and runtime['dtype']=='float64' and runtime['torch_threads']==1
    assert runtime['torch_version']==str(torch.__version__) and runtime['numpy_version']==np.__version__
    source_hashes=js(OUT/'source_hashes.json');snapshots=js(OUT/'code_snapshot_hashes.json')
    assert complete['source_files_unchanged'] and len(source_hashes)==complete['source_files_checked']
    for path,digest in source_hashes.items():assert base.core.sha(track(path))==digest,path
    for path,digest in snapshots.items():
        assert base.core.sha(track(path))==digest,path
        assert base.core.sha(track(OUT/'code_snapshot'/Path(path).name))==digest,path
    for name in ('run_positive_temporal_20261017.py','positive_endpoint_models_20261017.py',
        'epl_loss_20261017.py','run_epl_mlp_20261017.py'):
        assert str((ROOT/name).resolve()) in snapshots
    previous_audit=js(SOURCE/'integrity_audit.json');assert previous_audit['verified'] and previous_audit['status']=='passed'
    fit_table=csv(OUT/'model_fit_counts.csv');metrics=csv(OUT/'validation_metrics.csv')
    decisions=csv(OUT/'epoch_decisions.csv');split_table=csv(OUT/'fold_stage_summary.csv')
    assert len(fit_table)==36 and not fit_table.duplicated(['fold','stage','seed','loss']).any()
    assert len(metrics)==54 and not metrics.duplicated(['fold','seed','loss','strategy']).any()
    assert len(decisions)==18 and not decisions.duplicated(['fold','seed','loss']).any() and len(split_table)==3
    frozen_inner=js(OUT/'all_inner_decisions_frozen.json');frozen_outer=js(OUT/'all_outer_training_complete_before_validation.json')
    assert frozen_inner['inner_fits']==18 and frozen_inner['outer_fits_so_far']==frozen_inner['outer_predictions_so_far']==0
    assert frozen_inner['decision_file_sha256']==base.core.sha(OUT/'epoch_decisions.csv')
    assert len(frozen_inner['decisions'])==len(frozen_inner['fit_counts_at_freeze'])==18
    assert frozen_outer['network_fits']==36 and frozen_outer['inner_fits']==frozen_outer['outer_fits']==18
    assert frozen_outer['outer_predictions_so_far']==0 and frozen_outer['selected_checkpoints_are_not_extra_fits']
    assert frozen_outer['decisions_sha256']==base.core.sha(OUT/'epoch_decisions.csv')
    assert frozen_outer['fit_counts_sha256']==base.core.sha(OUT/'model_fit_counts.csv')
    assert len(frozen_outer['final_states'])==36
    for path,digest in frozen_outer['final_states'].items():assert base.core.sha(track(path))==digest,path
    events=[json.loads(s) for s in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    names=[e['event'] for e in events]
    assert names.count('fold_prepared')==3 and names.count('training_started')==names.count('training_complete')==36
    assert names.count('training_progress')==144 and names.count('validation_fold_complete')==3
    assert names.count('all_inner_decisions_frozen')==names.count('all_outer_training_complete_before_validation')==1
    inner_freeze=names.index('all_inner_decisions_frozen');outer_freeze=names.index('all_outer_training_complete_before_validation')
    assert inner_freeze<outer_freeze<min(i for i,n in enumerate(names) if n=='validation_fold_complete')
    assert max(i for i,e in enumerate(events) if e['event']=='training_complete' and e['stage']=='inner')<inner_freeze
    assert inner_freeze<min(i for i,e in enumerate(events) if e['event']=='training_started' and e['stage']=='outer')
    assert max(i for i,e in enumerate(events) if e['event']=='training_complete' and e['stage']=='outer')<outer_freeze
    assert names.count('experiment_complete')==1 and names[-1]=='experiment_complete'
    assert pd.to_datetime(pd.Series([e['time'] for e in events])).is_monotonic_increasing
    numeric=js(OUT/'training_numeric_read_receipt.json')
    assert numeric['each_fold_future_absent_from_own_training'] and numeric['inner_validation_is_within_outer_training_only']
    assert numeric['later_training_folds_may_contain_earlier_validation_dates'] and len(numeric['reads'])==3
    data=base.core.load_data('2023-08-31');assert len(data)==3106
    assert base.core.sha(base.core.SOURCE)=='02996876b44b84ee42cb8a2d99e9ceeb30602fb1c278cd7d369ffcb4fd760426'
    choices={};outer_banks={};expected_fits=[];expected_evaluations=[];old_checks=[];metric_error=0.
    for fold,(train_end,val_end) in FOLDS.items():
        fulltrain=base.core.load_data(train_end)
        prep=js(base.OLD/f'fold_{fold}/fold_preprocessing.json')
        labels=csv(base.OLD/f'fold_{fold}/eligible_training_clusters.csv')
        ids=labels.endpoint_id.to_numpy(np.int64);close(ids,np.arange(7,len(fulltrain)),0,0)
        assert len(fulltrain)==prep['n_train'] and len(ids)==prep['n_eligible']
        base.core.same(labels.date,fulltrain.date.iloc[ids].dt.strftime('%Y-%m-%d'),0)
        prefix_end,val_start,val_last,gap=inner_partition(train_end)
        inner_ids=ids[fulltrain.date.iloc[ids].le(prefix_end).to_numpy()]
        inner_val=fulltrain.loc[fulltrain.date.ge(val_start)&fulltrain.date.le(val_last)].copy()
        assert len(inner_val)==365 and inner_val.date.iloc[0]-fulltrain.date.iloc[inner_ids[-1]]==pd.Timedelta(days=8)
        split=js(OUT/f'fold_{fold}/inner/split.json')
        split_expected=dict(fold=fold,inner_fit_end=str(prefix_end.date()),inner_validation_start=str(val_start.date()),
            inner_validation_end=str(val_last.date()),gap_start=str(gap[0].date()),gap_end=str(gap[-1].date()),gap_days=7,
            n_inner_fit=len(inner_ids),n_inner_validation=365,n_outer_fit=len(ids),
            # The source split hashes its platform-int temporary (int32 on
            # this host), while the saved training NPZ explicitly uses int64.
            fit_endpoint_ids_sha256=base.bytes_sha(inner_ids.astype(int)),validation_endpoint_ids_sha256=base.bytes_sha(inner_val.index.to_numpy(np.int64)),
            gap_observations_may_enter_validation_history=True,no_current_PM_feature=True)
        base.core.check_numbers(split_expected,split)
        splitrow=split_table[split_table.fold.eq(fold)];assert len(splitrow)==1;base.core.check_numbers(split_expected,splitrow.iloc[0])
        read=[r for r in numeric['reads'] if r['fold']==fold];assert len(read)==1
        assert read[0]['nrows']==len(fulltrain) and read[0]['last_date']==train_end
        validation_arrays=npz(OUT/f'fold_{fold}/inner/validation_arrays.npz')
        expected_val=dict(X_raw=inner_val[NAMES].to_numpy(float),y_raw=inner_val.PM25.to_numpy(float),
            observed_lag1=inner_val.PM25_lag1.to_numpy(float),dates=inner_val.date.dt.strftime('%Y-%m-%d').to_numpy(dtype='U10'),
            endpoint_ids=inner_val.index.to_numpy(np.int64))
        assert set(validation_arrays)==set(expected_val)
        for name,value in expected_val.items():base.core.same(validation_arrays[name],value,0)
        for stage,stageids in [('inner',inner_ids),('outer',ids)]:
            stagefolder=OUT/f'fold_{fold}'/stage;frame=fulltrain.iloc[stageids]
            raw_x=frame[NAMES].to_numpy(float);raw_y=frame.PM25.to_numpy(float)
            independent,x,y=base.independent_reference(raw_x,raw_y);assert independent['gamma'] is not None
            expected_arrays=dict(X_raw=raw_x,y_raw=raw_y,X_normalized=x,y_normalized=y,endpoint_ids=stageids,
                X_mean=independent['X_mean'],X_std=independent['X_unadjusted_std'],X_scale=independent['X_std'],weights=np.ones(len(y)))
            arrays=npz(stagefolder/'training_arrays.npz');assert set(arrays)==set(expected_arrays)
            for name,value in expected_arrays.items():close(arrays[name],value,0,0)
            audit=js(stagefolder/'training_reference.json');reference=audit['reference']
            base.check_reference(reference,independent,raw_y);close(reference['y_mean'],float(raw_y.mean()),0,0)
            assert audit['fold']==fold and audit['stage']==stage and audit['n_real']==len(raw_y)
            assert audit['n_train_prefix']==int(stageids[-1])+1 and audit['train_end']==str(frame.date.iloc[-1].date())
            assert audit['feature_names']==NAMES and not audit['outer_validation_seen_for_reference']
            assert audit['maximum_history_date']==str((frame.date-pd.Timedelta(days=1)).max().date())
            for name in ('X_raw','y_raw','X_normalized','y_normalized'):assert audit[name+'_sha256']==base.bytes_sha(expected_arrays[name])
            for name in ('X_mean','X_std','X_scale'):close(audit[name],expected_arrays[name],0,0)
            if stage=='outer':
                old_arrays=npz(SOURCE/f'fold_{fold}/training_arrays.npz')
                for name in arrays:close(arrays[name],old_arrays[name],0,0)
                assert {k:v for k,v in reference.items() if k!='y_mean'}==js(SOURCE/f'fold_{fold}/training_reference.json')['reference']
                outer_banks[fold]=(arrays,reference)
            FOLD_CHECKS.append(dict(fold=fold,stage=stage,n_real=len(y),train_end=audit['train_end'],
                gamma_raw=reference['gamma_raw'],target_mean=reference['y_mean'],
                exact_real26_inputs_scales_gamma_mean_and_unit_weights=True,gap7_verified=stage=='inner',
                outer_old_training_arrays_exact=stage=='outer'))
            for seed in SEEDS:
                seedfolder=stagefolder/f'seed_{seed}'
                initial=checkpoint(seedfolder/'shared_initial_state.pt');check_link_state(initial,raw_y)
                if stage=='outer':
                    old_initial=checkpoint(SOURCE/f'fold_{fold}/seed_{seed}/shared_initial_state.pt')
                    base.tensor_state_same(parameter_state(initial),old_initial)
                    expected_orders=npz(SOURCE/f'fold_{fold}/seed_{seed}/shared_orders.npz')['epoch_permutations']
                else:
                    torch.manual_seed(seed)
                    module=torch.nn.Sequential(torch.nn.Linear(26,64),torch.nn.ReLU(),torch.nn.Linear(64,32),
                        torch.nn.ReLU(),torch.nn.Linear(32,1)).double()
                    independently_initial={'layers.'+n:v.detach().clone() for n,v in module.state_dict().items()}
                    base.tensor_state_same(parameter_state(initial),independently_initial)
                    rng=np.random.default_rng(seed+9617)
                    expected_orders=np.stack([rng.permutation(len(y)).astype(np.int64) for _ in range(200)])
                orders=npz(seedfolder/'shared_orders.npz');assert set(orders)=={'epoch_permutations'}
                close(orders['epoch_permutations'],expected_orders,0,0)
                plan=js(seedfolder/'shared_training_plan.json')
                assert plan['fold']==fold and plan['stage']==stage and plan['seed']==seed and plan['losses']==list(LOSSES)
                assert plan['initial_state_sha256']==state_sha(initial) and plan['orders_sha256']==base.bytes_sha(expected_orders)
                assert plan['epoch_permutation_shape']==list(expected_orders.shape)
                close(plan['first_batch_ids'],expected_orders[0,:256],0,0)
                assert plan['old_linear_learnable_state_and_orders_reused']==(stage=='outer')
                for kind in LOSSES:
                    arm=seedfolder/kind;key=(fold,stage,seed,kind);expected_fits.append(key)
                    rec=js(arm/'fit_audit.json');history=csv(arm/'training_history.csv')
                    assert rec['fold']==fold and rec['stage']==stage and rec['seed']==seed and rec['loss']==kind
                    assert rec['status']=='completed' and rec['actual_new_fits']==1 and rec['epochs_completed']==200
                    assert rec['optimizer_steps']==200*math.ceil(len(y)/256)
                    assert rec['initial_state_sha256']==state_sha(initial) and rec['orders_sha256']==base.bytes_sha(expected_orders)
                    assert Path(rec['folder']).resolve()==arm.resolve()
                    fitrow=fit_table[fit_table.fold.eq(fold)&fit_table.stage.eq(stage)&fit_table.seed.eq(seed)&fit_table.loss.eq(kind)]
                    assert len(fitrow)==1;base.core.check_numbers(rec,fitrow.iloc[0])
                    final_path=arm/('model.pt' if stage=='inner' else 'fixed200/model.pt')
                    assert Path(rec['final_checkpoint_path']).resolve()==final_path.resolve()
                    assert rec['final_checkpoint_sha256']==base.core.sha(track(final_path))
                    final=checkpoint(final_path);state,link=check_saved_model(final,reference,arrays,raw_y,kind,200,len(y))
                    assert rec['final_state_sha256']==state_sha(state)
                    witness=checkpoint(arm/'first_update_witness.pt')
                    errors=check_first_update(witness,initial,expected_orders[0,:256],x,y,kind,reference['gamma_normalized'],raw_y)
                    close(history.epoch,np.arange(1,201),0,0);assert len(history)==200 and np.isfinite(history.to_numpy(float)).all()
                    close(history.n_updates,np.arange(1,201)*math.ceil(len(y)/256),0,0)
                    close(history.train_RMSE_raw,np.sqrt(history.train_normalized_MSE)*reference['y_span'],1e-11,1e-12)
                    raw_fitted=independent_torch_raw_forward(x,state,link['offset'],link['span'])
                    fitted=(raw_fitted-link['minimum'])/link['span'];mse=float(np.mean((fitted-y)**2))
                    objective=mse if kind=='MSE' else float(base.epl_elements_and_derivative(fitted,y,reference['gamma_normalized'])[0].mean())
                    trace_error=base.core.check_numbers(dict(endpoint_objective=objective,train_normalized_MSE=mse,
                        train_RMSE_raw=np.sqrt(mse)*reference['y_span']),history.iloc[-1],tol=1e-12)
                    if stage=='inner':
                        trajectory=npz(arm/'validation_trajectory.npz');assert set(trajectory)=={'raw_predictions'}
                        prediction_matrix=trajectory['raw_predictions']
                        assert prediction_matrix.shape==(200,365) and np.isfinite(prediction_matrix).all() and (prediction_matrix>=0).all()
                        reconstructed=trajectory_rmse(inner_val,prediction_matrix)
                        for name,values in reconstructed.items():close(history['inner_rmse_'+name],values,1e-11,1e-12)
                        epoch=independently_selected_epoch(reconstructed['all'])
                        choices[(fold,seed,kind)]=epoch
                        assert rec['selected_epoch']==epoch
                        row=decisions[decisions.fold.eq(fold)&decisions.seed.eq(seed)&decisions.loss.eq(kind)];assert len(row)==1
                        choice=dict(fold=fold,seed=seed,loss=kind,selected_epoch=epoch,
                            **{'inner_rmse_'+n:float(v[epoch-1]) for n,v in reconstructed.items()},
                            best_checkpoint_sha256=base.core.sha(track(arm/'best/model.pt')),
                            trajectory_sha256=base.core.sha(track(arm/'validation_trajectory.npz')))
                        base.core.check_numbers(choice,row.iloc[0],tol=1e-12)
                        frozenrow=[r for r in frozen_inner['decisions'] if (r['fold'],r['seed'],r['loss'])==(fold,seed,kind)]
                        assert len(frozenrow)==1;base.core.check_numbers(choice,frozenrow[0],tol=1e-12)
                        frozenfit=[r for r in frozen_inner['fit_counts_at_freeze'] if (r['fold'],r['stage'],r['seed'],r['loss'])==key]
                        assert len(frozenfit)==1 and frozenfit[0]==rec
                        best=checkpoint(arm/'best/model.pt');best_state,best_link=check_saved_model(best,reference,arrays,raw_y,kind,epoch,len(y))
                        vx=(inner_val[NAMES].to_numpy(float)-arrays['X_mean'])/arrays['X_scale']
                        best_pred=independent_torch_raw_forward(vx,best_state,best_link['offset'],best_link['span'])
                        close(best_pred,prediction_matrix[epoch-1],0,0)
                        close(independent_torch_raw_forward(vx,state,link['offset'],link['span']),prediction_matrix[-1],0,0)
                        SELECTION_CHECKS.append(dict(fold=fold,seed=seed,loss=kind,selected_epoch=epoch,
                            all200_inner_validation_RMSE_independently_recomputed=True,first_exact_ALL_RMSE_argmin_verified=True,
                            actual_selected_and_epoch200_checkpoints_match_recorded_predictions=True,
                            selected_optimizer_step_epoch_verified=True,n_inner_validation=365))
                    else:
                        epoch=choices[(fold,seed,kind)];assert rec['selected_epoch']==epoch
                        assert rec['selected_checkpoint_sha256']==base.core.sha(track(arm/'selected/model.pt'))
                        selected=checkpoint(arm/'selected/model.pt')
                        selected_state,_=check_saved_model(selected,reference,arrays,raw_y,kind,epoch,len(y))
                        if epoch==200:base.tensor_state_same(selected_state,state)
                    FIT_CHECKS.append(dict(fold=fold,stage=stage,seed=seed,loss=kind,n_real=len(y),
                        exact_shared_initialization_and_all200_orders=True,fixed200_training_cap_verified=True,
                        link_buffers_and_positive_gradient_geometry_verified=True,
                        selected_epoch=int(rec['selected_epoch']),optimizer_steps=rec['optimizer_steps'],
                        final_training_trace_max_abs_error=trace_error,**errors))
        val=data.loc[data.date.gt(train_end)&data.date.le(val_end)].copy()
        outer_arrays,outer_ref=outer_banks[fold]
        vx=(val[NAMES].to_numpy(float)-outer_arrays['X_mean'])/outer_arrays['X_scale']
        for seed in SEEDS:
            for kind in LOSSES:
                for strategy in ('linear_fixed200','positive_fixed200','positive_selected'):
                    expected_evaluations.append((fold,seed,kind,strategy))
                    if strategy=='linear_fixed200':
                        folder=SOURCE/f'fold_{fold}/seed_{seed}'/kind
                        old=checkpoint(folder/'model.pt')
                        assert old['epochs_completed']==200 and old['loss']==kind and old['feature_names']==NAMES
                        assert old['reference']=={k:v for k,v in outer_ref.items() if k!='y_mean'}
                        close(old['X_mean'].numpy(),outer_arrays['X_mean'],0,0)
                        close(old['X_scale'].numpy(),outer_arrays['X_scale'],0,0)
                        p=base.independent_torch_forward(vx,old['model_state'])*old['reference']['y_span']+old['reference']['y_min']
                        path=folder/'predictions.csv';epoch=200
                        old_checks.append(dict(fold=fold,seed=seed,loss=kind,exact_old_linear_state_prediction_reproduction=True))
                    else:
                        policy=strategy.removeprefix('positive_');folder=OUT/f'fold_{fold}/outer/seed_{seed}'/kind/policy
                        model=checkpoint(folder/'model.pt');epoch=200 if policy=='fixed200' else choices[(fold,seed,kind)]
                        state,link=check_saved_model(model,outer_ref,outer_arrays,outer_arrays['y_raw'],kind,epoch,len(outer_arrays['y_raw']))
                        p=independent_torch_raw_forward(vx,state,link['offset'],link['span'])
                        np_error=close(independent_raw_forward(vx,state,link['offset'],link['span']),p,1e-10,1e-12)
                        assert np.isfinite(p).all() and (p>=0).all()
                        path=folder/'predictions.csv'
                    saved=csv(path);base.core.same(saved.date,val.date.dt.strftime('%Y-%m-%d'),0)
                    close(saved.observed_pm25,val.PM25,0,0);close(saved.observed_lag1,val.PM25_lag1,0,0)
                    pred_error=close(saved.predicted_pm25,p,0,0)
                    row=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)&metrics.loss.eq(kind)&metrics.strategy.eq(strategy)]
                    assert len(row)==1
                    assert Path(row.prediction_path.iloc[0]).resolve()==path.resolve()
                    expected=dict(fold=fold,seed=seed,loss=kind,strategy=strategy,epochs=epoch,
                        reused_old_reference=strategy=='linear_fixed200',**base.independent_metrics(val,p))
                    metric_error=max(metric_error,base.core.check_numbers(expected,row.iloc[0],tol=1e-12))
                    PREDICTION_CHECKS.append(dict(fold=fold,seed=seed,loss=kind,strategy=strategy,epoch=epoch,n=len(val),
                        saved_functional_prediction_max_abs_error=pred_error,
                        independent_NumPy_raw_prediction_max_abs_error=0. if strategy=='linear_fixed200' else np_error,
                        dates_targets_observed_history_exact=True,metrics_independently_recomputed=True))
    assert len(FIT_CHECKS)==36 and len(SELECTION_CHECKS)==18 and len(PREDICTION_CHECKS)==54 and len(old_checks)==18
    assert set(zip(fit_table.fold,fit_table.stage,fit_table.seed,fit_table.loss))==set(expected_fits)
    assert set(zip(metrics.fold,metrics.seed,metrics.loss,metrics.strategy))==set(expected_evaluations)
    assert len(list(OUT.glob('fold_*/outer/seed_*/*/*/model.pt')))==36
    assert len(list(OUT.glob('fold_*/outer/seed_*/*/*/predictions.csv')))==36
    assert len(list(OUT.glob('fold_*/inner/seed_*/*/model.pt')))==18
    assert len(list(OUT.glob('fold_*/inner/seed_*/*/best/model.pt')))==18
    expected_outer_paths={str(p.resolve()) for p in OUT.glob('fold_*/outer/seed_*/*/*/model.pt')}
    assert {str(Path(p).resolve()) for p in frozen_outer['final_states']}==expected_outer_paths
    for eventname in ('training_started','training_complete'):
        assert set((e['fold'],e['stage'],e['seed'],e['loss']) for e in events if e['event']==eventname)==set(expected_fits)
    for key in expected_fits:
        start=[i for i,e in enumerate(events) if e['event']=='training_started' and (e['fold'],e['stage'],e['seed'],e['loss'])==key]
        end=[i for i,e in enumerate(events) if e['event']=='training_complete' and (e['fold'],e['stage'],e['seed'],e['loss'])==key]
        assert len(start)==len(end)==1 and start[0]<end[0]
        if key[1]=='inner':assert end[0]<inner_freeze
        else:assert inner_freeze<start[0]<end[0]<outer_freeze
        progress=[e['epoch'] for e in events if e['event']=='training_progress' and (e['fold'],e['stage'],e['seed'],e['loss'])==key]
        assert progress==[50,100,150,200]
    assert events[-1]['actual_new_fits']==36 and events[-1]['evaluation_rows']==54
    for path,digest in SOURCES.items():assert base.core.sha(path)==digest,path
    result=dict(verified=True,status='passed',audit_new_complete_training=0,audit_optimizer_steps=0,audit_GAN_forward_calls=0,
        actual_new_network_fits=36,inner_fits=18,outer_fits=18,new_GAN_fits=0,new_generated_rows=0,
        evaluated_outer_positive_checkpoints=36,reused_old_linear_references=18,prediction_collections=54,
        independent_inner365_gap7_past_only_inputs_and_training_only_scales_gamma_mean_verified=True,
        exact_old_outer_parameters_arrays_and_all200_permutations_reused=True,
        all36_first_update_positive_chain_gradients_Adam_updates_and_moments_verified=True,
        all18_epoch_selections_recomputed_from_all200x365_raw_predictions=True,
        real_selected_epoch_states_and_optimizer_steps_verified=True,
        all_decisions_frozen_before_outer_training_and_all_outer_states_before_prediction=True,
        all_raw_positive_predictions_nonnegative_and_no_upper_cap=True,
        metrics_max_abs_error=metric_error,maximum_numeric_date='2023-08-31',checked_files=len(SOURCES),
        limits=['Positive vs old linear changes link, mean offset and gradient geometry as a package',
          'Epoch selection adds inner training cost although two outer policies share one trajectory',
          'All-day inner RMSE, not high-only scoring, determines the first exact best epoch',
          'Nested folds and repeated exploratory validation do not yield independent new test evidence',
          'Rolling observed history supports same-day estimation, not free-running multiday forecasting',
          'Basic nonnegative concentration is not a new chemical or transport conservation mechanism'],
        fold_checks=FOLD_CHECKS,fit_checks=FIT_CHECKS,selection_checks=SELECTION_CHECKS,
        prediction_checks=PREDICTION_CHECKS,old_linear_controls=old_checks,
        independent_audit_script_sha256=base.core.sha(script),source_sha256=SOURCES)
    destination=OUT/'integrity_audit.json'
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    snapshot=OUT/'independent_auditor_snapshot';snapshot.mkdir(exist_ok=False);shutil.copy2(script,snapshot/script.name)
    receipt=dict(verified=True,status='passed',script_sha256=base.core.sha(script),integrity_audit_sha256=base.core.sha(destination),
        audit_new_complete_training=0,audit_optimizer_steps=0,audit_GAN_forward_calls=0)
    (OUT/'independent_audit_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('verified','status','actual_new_network_fits','inner_fits','outer_fits',
        'prediction_collections','metrics_max_abs_error','checked_files')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1)
    torch.optim.Adam.step=forbidden_step
    with threadpool_limits(1):
        print(json.dumps(smoke(),ensure_ascii=False,indent=2)) if args.smoke else main()
