"""Independent, zero-training audit of the fixed real-only MSE/EPL MLP.

The experiment runner is never imported. Loss equations and any recorded
optimizer witness are checked independently; complete training is never rerun.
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
import audit_rise_amplitude_20261015 as core

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/epl_mlp_20261017'
NAMES=list(core.FULL[1:])+list(core.HISTORY)
assert len(NAMES)==26 and 'PM25' not in NAMES
SOURCES={};core.SOURCES=SOURCES
FOLDS={'main':('2022-02-28','2023-08-31'),
       'historical_2020':('2020-02-29','2021-02-28'),
       'historical_2021':('2021-02-28','2022-02-28')}
SEEDS=(42,2026,3407);LOSSES=('MSE','EPL')
OLD=ROOT/'outputs/class_consistency_20261013'
FOLD_CHECKS=[];FIT_CHECKS=[];WITNESS_CHECKS=[];PREDICTION_CHECKS=[]


def track(path):
    path=Path(path).resolve();digest=core.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==digest,path
    SOURCES[str(path)]=digest
    return path


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def csv(path):
    return pd.read_csv(track(path),float_precision='round_trip')


def npz(path):
    with np.load(track(path),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


def checkpoint(path):
    return torch.load(track(path),map_location='cpu',weights_only=True)


def bytes_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def state_sha(state):
    digest=hashlib.sha256()
    for name,value in state.items():
        digest.update(name.encode('utf-8'));digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def close(actual,expected,atol=1e-12,rtol=1e-12):
    a=np.asarray(actual);b=np.asarray(expected)
    np.testing.assert_allclose(a,b,atol=atol,rtol=rtol)
    return float(np.max(abs(a-b))) if a.size else 0.


def tensor_state_same(actual,expected):
    assert list(actual)==list(expected)
    maximum=0.
    for name in actual:
        assert actual[name].dtype==expected[name].dtype==torch.float64
        maximum=max(maximum,close(actual[name].numpy(),expected[name].numpy(),0,0))
    return maximum


def epl_elements_and_derivative(predicted,target,gamma,lam=2.):
    """Eq.4 on the already frozen target scale; explicit cusp convention.

    Zero extreme error belongs to the overprediction branch, with right
    derivative 1/lambda. Central finite differences are invalid at this cusp.
    """
    p,y=np.broadcast_arrays(np.asarray(predicted,dtype=np.float64),np.asarray(target,dtype=np.float64))
    assert np.isfinite(p).all() and np.isfinite(y).all() and np.isfinite(gamma) and lam>0
    e=p-y;normal=y<float(gamma);under=(~normal)&(e<0);over=(~normal)&~under
    value=np.empty_like(e);gradient=np.empty_like(e)
    value[normal]=e[normal]**2;gradient[normal]=2*e[normal]
    value[under]=np.expm1(-e[under]);gradient[under]=-np.exp(-e[under])
    value[over]=np.expm1(e[over]/lam);gradient[over]=np.exp(e[over]/lam)/lam
    assert np.isfinite(value).all() and np.isfinite(gradient).all()
    return value,gradient,dict(normal=int(normal.sum()),extreme_under=int(under.sum()),extreme_over=int(over.sum()))


def independent_reference(x,y):
    """Frozen engineering adaptation: real-only scalers and zero-anchored bins."""
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    assert x.shape==(len(y),26) and np.isfinite(x).all() and np.isfinite(y).all() and (y>=0).all()
    mean=x.mean(axis=0);std=x.std(axis=0,ddof=0);constant=std==0
    safe_std=np.where(constant,1.,std)
    minimum=float(y.min());span=float(y.max()-minimum);assert span>0
    edges=10.*np.arange(int(np.ceil(float(y.max())/10.))+1,dtype=np.float64)
    counts=np.histogram(y,bins=edges)[0];assert counts.sum()==len(y)
    ratios=counts/len(y);mode=int(np.argmax(counts));average=1./len(counts)
    crossings=[i for i in range(mode+1,len(counts)) if ratios[i]<average and ratios[i-1]>=average]
    gamma=float(edges[crossings[0]]) if crossings else None
    return dict(X_mean=mean,X_std=safe_std,X_unadjusted_std=std,X_constant=constant,
        y_min=minimum,y_span=span,histogram_edges=edges,histogram_counts=counts,
        histogram_mode=mode,histogram_average_ratio=average,gamma=gamma,
        gamma_scaled=None if gamma is None else (gamma-minimum)/span), (x-mean)/safe_std,(y-minimum)/span


def independent_gradient(x,y,state,objective,gamma):
    """NumPy backpropagation only; no training or optimizer is invoked."""
    names=[name[:-7] for name in state if name.endswith('.weight')];assert len(names)==3
    w=[state[n+'.weight'].detach().cpu().numpy() for n in names]
    b=[state[n+'.bias'].detach().cpu().numpy() for n in names]
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    z1=x@w[0].T+b[0];h1=np.maximum(z1,0)
    z2=h1@w[1].T+b[1];h2=np.maximum(z2,0)
    prediction=(h2@w[2].T+b[2])[:,0]
    if objective=='MSE':
        element=(prediction-y)**2;derivative=2*(prediction-y)
    else:
        assert objective=='EPL'
        element,derivative,_=epl_elements_and_derivative(prediction,y,gamma)
    d3=derivative[:,None]/len(y)
    d2=(d3@w[2])*(z2>0);d1=(d2@w[1])*(z1>0)
    dw=[d1.T@x,d2.T@h1,d3.T@h2];db=[d1.sum(0),d2.sum(0),d3.sum(0)]
    gradient={key:value for name,weight,bias in zip(names,dw,db)
        for key,value in ((name+'.weight',weight),(name+'.bias',bias))}
    return float(element.mean()),prediction,gradient


def independent_first_adam(state,gradient,lr=.001,beta1=.9,beta2=.999,eps=1e-8):
    """First zero-weight-decay Adam update, derived without an optimizer."""
    updated={};moments={}
    for name,tensor in state.items():
        before=tensor.detach().cpu().numpy();g=gradient[name]
        first=(1-beta1)*g;second=(1-beta2)*g*g
        correction=lr*(first/(1-beta1))/(np.sqrt(second/(1-beta2))+eps)
        updated[name]=before-correction
        moments[name]=dict(exp_avg=first,exp_avg_sq=second)
    return updated,moments


def independent_forward(x,state):
    """Infer the three affine layer names, then apply NumPy 64/32 ReLU."""
    names=[name[:-7] for name in state if name.endswith('.weight')]
    assert len(names)==3
    weights=[state[name+'.weight'].detach().cpu().numpy() for name in names]
    biases=[state[name+'.bias'].detach().cpu().numpy() for name in names]
    assert [w.shape for w in weights]==[(64,26),(32,64),(1,32)]
    value=np.asarray(x)
    for i,(weight,bias) in enumerate(zip(weights,biases)):
        value=value@weight.T+bias
        if i<2:value=np.maximum(value,0)
    assert value.shape==(len(x),1)
    return value[:,0]


def independent_torch_forward(x,state):
    """Separate functional forward, with no experiment class or prediction helper."""
    names=[name[:-7] for name in state if name.endswith('.weight')]
    assert names==['layers.0','layers.2','layers.4']
    value=torch.as_tensor(x,dtype=torch.float64)
    with torch.no_grad():
        for i,name in enumerate(names):
            value=torch.nn.functional.linear(value,state[name+'.weight'],state[name+'.bias'])
            if i<2:value=torch.relu(value)
    return value[:,0].numpy()


def check_reference(reference,independent,y):
    expected=dict(gamma_raw=independent['gamma'],gamma_normalized=independent['gamma_scaled'],
        y_min=independent['y_min'],y_max=float(y.max()),y_span=independent['y_span'],
        mode_bin=independent['histogram_mode'],selected_bin=int(independent['gamma']/10),
        bin_width=10.,n=len(y),n_bins=len(independent['histogram_counts']),
        average_bin_mass=independent['histogram_average_ratio'],
        n_extreme=int((y>=independent['gamma']).sum()),n_normal=int((y<independent['gamma']).sum()),
        lam=2.,raw_target_unit='ug/m3',normalization='(target-y_min)/y_span')
    error=core.check_numbers(expected,reference,tol=1e-13)
    close(reference['histogram_edges'],independent['histogram_edges'],0,0)
    close(reference['histogram_counts'],independent['histogram_counts'],0,0)
    close(reference['histogram_mass'],independent['histogram_counts']/len(y),0,0)
    assert reference['source_paper']=='https://www.ijcai.org/proceedings/2024/0568.pdf'
    assert reference['source_code']=='https://raw.githubusercontent.com/Ldiper/EPL/main/EPL.ipynb'
    return error


def independent_metrics(frame,pred):
    y=frame.PM25.to_numpy(float);error=pred-y;high=y>75;clean=~high
    delta=y-frame.PM25_lag1.to_numpy(float)
    result=dict(n=len(y),rmse_all=float(np.sqrt(np.mean(error**2))),mae=float(abs(error).mean()),
        r2=float(1-np.sum(error**2)/np.sum((y-y.mean())**2)),
        false_alarm_count=int(((pred>75)&clean).sum()),missed_high_count=int(((pred<=75)&high).sum()),
        n_negative_prediction=int((pred<0).sum()))
    for name,mask in [('high',high),('clean',clean),('gt115',y>115),('gt150',y>150),
                      ('high_rise',high&(delta>0)),('high_fall',high&(delta<0))]:
        e=error[mask];result['n_'+name]=int(mask.sum())
        for key,value in [('rmse',np.sqrt(np.mean(e**2)) if len(e) else None),
                          ('mae',abs(e).mean() if len(e) else None),('bias',e.mean() if len(e) else None)]:
            result[key+'_'+name]=float(value) if value is not None else None
    peak,maximum=int(y.argmax()),int(pred.argmax())
    result.update(below_fraction_high=float((error[high]<0).mean()),
        peak_date=str(frame.date.iloc[peak].date()),peak_observed=float(y[peak]),peak_prediction=float(pred[peak]),
        maximum_prediction=float(pred[maximum]),maximum_prediction_date=str(frame.date.iloc[maximum].date()),
        global_peak_date_offset_days=int((frame.date.iloc[maximum]-frame.date.iloc[peak]).days))
    return result


def check_first_update(witness,initial,batch,x,y,kind,gamma):
    assert witness['loss']==kind and witness['optimizer_parameters']==dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
    tensor_state_same(witness['before'],initial)
    close(witness['batch_ids'].numpy(),batch,0,0)
    objective,pred,gradient=independent_gradient(x[batch],y[batch],initial,kind,gamma)
    objective_error=close(witness['objective'].numpy(),objective,1e-13,1e-12)
    prediction_error=close(witness['normalized_predictions'].numpy(),pred,1e-13,1e-12)
    assert list(witness['gradients'])==list(initial)
    after,moments=independent_first_adam(initial,gradient)
    gradient_error=update_error=moment_error=0.
    for name in initial:
        gradient_error=max(gradient_error,close(witness['gradients'][name].numpy(),gradient[name]))
        update_error=max(update_error,close(witness['after'][name].numpy(),after[name]))
        current=witness['adam_state'][name]
        assert set(current)=={'step','exp_avg','exp_avg_sq'} and float(current['step'])==1.
        for key in moments[name]:moment_error=max(moment_error,close(current[key].numpy(),moments[name][key]))
    return dict(objective_max_abs_error=objective_error,prediction_max_abs_error=prediction_error,
        independent_backprop_gradient_max_abs_error=gradient_error,
        independent_first_Adam_update_max_abs_error=update_error,Adam_moment_max_abs_error=moment_error)


def check_final_optimizer(optimizer,steps):
    assert len(optimizer['param_groups'])==1 and len(optimizer['state'])==6
    group=optimizer['param_groups'][0]
    for key,value in dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False,
                          amsgrad=False,maximize=False,capturable=False,differentiable=False).items():
        assert group[key]==value,(key,group[key],value)
    assert group.get('fused') in (None,False) and group['params']==list(range(6))
    for item in optimizer['state'].values():
        assert set(item)=={'step','exp_avg','exp_avg_sq'} and float(item['step'])==steps
        assert item['exp_avg'].dtype==item['exp_avg_sq'].dtype==torch.float64
        assert torch.isfinite(item['exp_avg']).all() and torch.isfinite(item['exp_avg_sq']).all()
        assert (item['exp_avg_sq']>=0).all()


def smoke():
    p=np.array([.1,.5,.7,.8]);y=np.array([.2,.6,.7,.7]);g=.6
    value,gradient,count=epl_elements_and_derivative(p,y,g)
    np.testing.assert_allclose(value,[.01,np.expm1(.1),0,np.expm1(.05)],rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(gradient,[-.2,-np.exp(.1),.5,np.exp(.05)/2],rtol=1e-12,atol=1e-14)
    assert count==dict(normal=1,extreme_under=1,extreme_over=2)
    epsilon=1e-6
    for index in (0,1,3):
        left=p.copy();right=p.copy();left[index]-=epsilon;right[index]+=epsilon
        numerical=(epl_elements_and_derivative(right,y,g)[0][index]-epl_elements_and_derivative(left,y,g)[0][index])/(2*epsilon)
        assert abs(numerical-gradient[index])<1e-8
    torch.manual_seed(42)
    model=torch.nn.Sequential(torch.nn.Linear(26,64,dtype=torch.float64),torch.nn.ReLU(),
        torch.nn.Linear(64,32,dtype=torch.float64),torch.nn.ReLU(),torch.nn.Linear(32,1,dtype=torch.float64))
    state={name:value.detach().clone() for name,value in model.state_dict().items()}
    x=np.random.default_rng(42).normal(size=(9,26));target=np.linspace(0,1,9)
    tensor_x=torch.as_tensor(x,dtype=torch.float64);tensor_y=torch.as_tensor(target,dtype=torch.float64)
    maximum=0.
    for objective in ('MSE','EPL'):
        expected,predicted,grad=independent_gradient(x,target,state,objective,.5)
        actual=model(tensor_x)[:,0];error=actual-tensor_y
        loss=error.square().mean() if objective=='MSE' else torch.where(tensor_y<.5,error.square(),
            torch.where(error<0,torch.expm1(-error),torch.expm1(error/2))).mean()
        assert abs(float(loss.detach())-expected)<1e-13
        np.testing.assert_allclose(actual.detach().numpy(),predicted,rtol=1e-12,atol=1e-13)
        actual_grad=torch.autograd.grad(loss,tuple(model.parameters()))
        for (name,_),actual_value in zip(model.named_parameters(),actual_grad):
            difference=float(np.max(abs(actual_value.detach().numpy()-grad[name])))
            maximum=max(maximum,difference);assert difference<1e-12
        after,moments=independent_first_adam(state,grad)
        for name in state:
            before=state[name].numpy();expected_after=before-.001*grad[name]/(abs(grad[name])+1e-8)
            np.testing.assert_allclose(after[name],expected_after,rtol=1e-13,atol=1e-14)
    synthetic_y=np.r_[np.full(4,5.),np.full(20,15.),np.full(3,25.),np.full(2,35.)]
    synthetic_x=np.arange(len(synthetic_y)*26,dtype=float).reshape(-1,26);synthetic_x[:,0]=1
    reference,scaled,target=independent_reference(synthetic_x,synthetic_y)
    assert reference['gamma']==20. and reference['histogram_mode']==1 and reference['X_std'][0]==1.
    assert np.isfinite(scaled).all() and target.min()==0 and target.max()==1
    return dict(verified=True,new_training=0,new_GAN_forward=0,new_outer_values_read=False,
        EPL_three_branches_and_smooth_point_derivatives=True,zero_error_right_branch_verified=True,
        NumPy_backprop_vs_autograd_max_abs_error=maximum,first_Adam_update_algebra_verified=True,
        zero_anchored_histogram_mode_right_crossing_verified=True,
        feature_names=NAMES)


def main():
    assert not (OUT/'integrity_audit.json').exists(),'Never overwrite an already completed independent audit'
    complete=js(OUT/'run_complete.json');assert complete['completed']
    assert complete['new_network_fits']==18 and complete['new_GAN_fits']==0
    assert complete['successful_networks']==complete['prediction_rows']==18 and complete['failed_networks']==0
    assert complete['epochs']==200 and complete['all_training_before_validation']
    assert complete['maximum_numeric_date']=='2023-08-31' and complete['no_adoption'] and complete['exploratory']
    script=track(__file__);track(core.__file__)
    protocol=js(OUT/'protocol_before_training.json');runtime=js(OUT/'runtime.json')
    assert protocol['folds']=={k:list(v) for k,v in FOLDS.items()}
    assert protocol['seeds']==list(SEEDS) and protocol['losses']==list(LOSSES) and protocol['feature_names']==NAMES
    assert protocol['epochs']==200 and protocol['batch_size']==256 and protocol['dtype']=='float64'
    assert protocol['device']=='cpu' and protocol['torch_threads']==1
    assert protocol['optimizer']==dict(lr=.001,betas=[.9,.999],eps=1e-8,weight_decay=0.,foreach=False,name='Adam')
    assert not protocol['gradient_clipping'] and not protocol['output_clipping']
    assert protocol['new_GAN_fits']==protocol['new_generated_rows']==0 and protocol['expected_network_fits']==18
    assert protocol['no_wavelet_or_future_decomposition'] and protocol['no_new_physical_constraint']
    assert not protocol['phase_classifier_or_mixing'] and not protocol['regularization']
    assert protocol['reused_validation_is_exploratory'] and not protocol['new_blind_test'] and protocol['no_model_adoption']
    assert protocol['EPL']['lambda_value']==2 and protocol['EPL']['gamma_is_engineering_adaptation']
    assert protocol['EPL']['gamma_not_the_evaluation_threshold_75']
    assert runtime['device']=='cpu' and runtime['dtype']=='float64' and runtime['torch_threads']==1
    assert runtime['torch_version']==str(torch.__version__) and runtime['numpy_version']==np.__version__
    sources=js(OUT/'source_hashes.json');snapshots=js(OUT/'code_snapshot_hashes.json')
    assert complete['source_files_unchanged'] and len(sources)==complete['source_files_checked']
    for path,digest in sources.items():assert core.sha(track(path))==digest,path
    for path,digest in snapshots.items():
        assert core.sha(track(path))==digest,path
        assert core.sha(track(OUT/'code_snapshot'/Path(path).name))==digest,path
    for name in ('run_epl_mlp_20261017.py','epl_mlp_models_20261017.py','epl_loss_20261017.py'):
        assert str((ROOT/name).resolve()) in snapshots
    fit_table=csv(OUT/'model_fit_counts.csv');metrics=csv(OUT/'validation_metrics.csv')
    assert len(fit_table)==len(metrics)==18 and not fit_table.duplicated(['fold','seed','loss']).any()
    assert not metrics.duplicated(['fold','seed','loss']).any()
    frozen=js(OUT/'all_training_complete_before_validation.json')
    assert frozen['network_fits']==frozen['completed']==18 and frozen['validation_predictions_so_far']==0
    assert frozen['each_fold_own_prefix_only'] and frozen['training_maximum_numeric_date']=='2022-02-28'
    assert frozen['fit_counts_sha256']==core.sha(OUT/'model_fit_counts.csv') and len(frozen['final_states'])==18
    for path,digest in frozen['final_states'].items():assert core.sha(track(path))==digest,path
    events=[json.loads(s) for s in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    names=[e['event'] for e in events]
    assert names.count('training_started')==names.count('training_finished')==names.count('validation_complete')==18
    assert names.count('all_training_complete_before_validation')==names.count('experiment_complete')==1
    assert names[-1]=='experiment_complete' and names.count('training_progress')==72
    freeze_index=names.index('all_training_complete_before_validation')
    assert max(i for i,n in enumerate(names) if n=='training_finished')<freeze_index
    assert freeze_index<min(i for i,n in enumerate(names) if n=='validation_complete')
    assert pd.to_datetime(pd.Series([e['time'] for e in events])).is_monotonic_increasing
    numeric_receipt=js(OUT/'training_numeric_read_receipt.json')
    assert numeric_receipt['later_training_folds_may_contain_earlier_validation_dates']
    assert numeric_receipt['current_fold_future_rows_never_used_for_training'] and len(numeric_receipt['reads'])==3
    data=core.load_data('2023-08-31');assert len(data)==3106
    assert core.sha(core.SOURCE)=='02996876b44b84ee42cb8a2d99e9ceeb30602fb1c278cd7d369ffcb4fd760426'
    maximum_metric_error=0.;expected_keys=[]
    for fold,(train_end,val_end) in FOLDS.items():
        train=core.load_data(train_end);prep=js(OLD/f'fold_{fold}/fold_preprocessing.json')
        labels=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv')
        ids=labels.endpoint_id.to_numpy(np.int64)
        core.same(ids,np.arange(7,len(train)),0);core.same(labels.date,train.date.iloc[ids].dt.strftime('%Y-%m-%d'),0)
        assert len(train)==prep['n_train'] and len(ids)==prep['n_eligible']
        read=[r for r in numeric_receipt['reads'] if r['fold']==fold];assert len(read)==1
        assert read[0]['nrows']==len(train) and read[0]['last_date']==train_end
        assert not read[0]['own_fold_validation_rows_in_training_input']
        raw_x=train.iloc[ids][NAMES].to_numpy(float);raw_y=train.PM25.iloc[ids].to_numpy(float)
        independently,normalized_x,normalized_y=independent_reference(raw_x,raw_y)
        assert independently['gamma'] is not None
        foldfolder=OUT/f'fold_{fold}';arrays=npz(foldfolder/'training_arrays.npz')
        expected_arrays=dict(X_raw=raw_x,y_raw=raw_y,X_normalized=normalized_x,y_normalized=normalized_y,
            endpoint_ids=ids,X_mean=independently['X_mean'],X_std=independently['X_unadjusted_std'],
            X_scale=independently['X_std'],weights=np.ones(len(ids)))
        assert set(arrays)==set(expected_arrays)
        for key,value in expected_arrays.items():close(arrays[key],value,0,0)
        ref=js(foldfolder/'training_reference.json');reference=ref['reference']
        check_reference(reference,independently,raw_y)
        assert ref['feature_names']==NAMES and ref['fold']==fold and ref['n_real']==len(ids)
        assert ref['n_train_prefix']==len(train) and ref['train_end']==train_end
        assert ref['gamma_applies_to_training_target_only'] and not ref['validation_seen_for_reference']
        assert ref['maximum_history_date']==str((train.date.iloc[ids]-pd.Timedelta(days=1)).max().date())
        assert ref['constant_feature_names']==[NAMES[i] for i in np.flatnonzero(independently['X_constant'])]
        for name,key in [('X_raw','X_raw'),('y_raw','y_raw'),('X_normalized','X_normalized'),('y_normalized','y_normalized')]:
            assert ref[name+'_sha256']==bytes_sha(expected_arrays[key])
        for name,key in [('X_mean','X_mean'),('X_std','X_std'),('X_scale','X_scale')]:close(ref[name],expected_arrays[key],0,0)
        FOLD_CHECKS.append(dict(fold=fold,n_train_prefix=len(train),n_real=len(ids),n_features=26,
            gamma_raw=reference['gamma_raw'],gamma_normalized=reference['gamma_normalized'],
            n_extreme=reference['n_extreme'],training_only_input_target_scale_histogram_exact=True,
            current_PM25_or_candidate_metadata_absent=True,history_strictly_through_t_minus_1=True))
        val=data.loc[data.date.gt(train_end)&data.date.le(val_end)].copy()
        raw_validation=val[NAMES].to_numpy(float)
        validation_x=(raw_validation-independently['X_mean'])/independently['X_std']
        for seed in SEEDS:
            seedfolder=foldfolder/f'seed_{seed}'
            initial=checkpoint(seedfolder/'shared_initial_state.pt')
            torch.manual_seed(seed)
            temporary=torch.nn.Sequential(torch.nn.Linear(26,64),torch.nn.ReLU(),
                torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,1)).double()
            independently_initial={'layers.'+k:v.detach().clone() for k,v in temporary.state_dict().items()}
            tensor_state_same(initial,independently_initial)
            assert sum(p.numel() for p in initial.values())==3841
            rng=np.random.default_rng(seed+9617)
            expected_orders=np.stack([rng.permutation(len(raw_y)).astype(np.int64) for _ in range(200)])
            orders=npz(seedfolder/'shared_orders.npz');assert set(orders)=={'epoch_permutations'}
            close(orders['epoch_permutations'],expected_orders,0,0)
            plan=js(seedfolder/'shared_training_plan.json')
            assert plan['fold']==fold and plan['seed']==seed and plan['losses']==list(LOSSES)
            assert plan['initial_state_sha256']==state_sha(initial) and plan['orders_sha256']==bytes_sha(expected_orders)
            assert plan['epoch_permutation_shape']==list(expected_orders.shape)
            close(plan['first_batch_ids'],expected_orders[0,:256],0,0)
            for kind in LOSSES:
                arm=seedfolder/kind;key=(fold,seed,kind);expected_keys.append(key)
                rec=js(arm/'fit_audit.json');stored=checkpoint(arm/'model.pt')
                assert rec['fold']==fold and rec['seed']==seed and rec['loss']==kind
                assert rec['status']=='completed' and rec['failure'] is None and rec['actual_new_fits']==1
                assert rec['epochs_completed']==rec['selected_epoch']==200 and rec['n_real']==len(raw_y) and rec['n_generated']==0
                steps=200*math.ceil(len(raw_y)/256)
                assert rec['optimizer_steps']==steps and rec['initial_state_sha256']==state_sha(initial)
                assert rec['orders_sha256']==bytes_sha(expected_orders) and Path(rec['folder']).resolve()==arm.resolve()
                table=fit_table[fit_table.fold.eq(fold)&fit_table.seed.eq(seed)&fit_table.loss.eq(kind)]
                assert len(table)==1
                for name,value in rec.items():core.check_numbers({name:value},table.iloc[0])
                assert stored['architecture']==[26,64,32,1] and stored['feature_names']==NAMES
                assert stored['loss']==kind and stored['epochs_completed']==200 and stored['dtype']=='float64' and stored['status']=='completed'
                assert stored['reference']==reference
                close(stored['X_mean'].numpy(),independently['X_mean'],0,0)
                close(stored['X_scale'].numpy(),independently['X_std'],0,0)
                state=stored['model_state'];assert list(state)==list(initial)
                assert state_sha(state)==rec['final_state_sha256'] and state_sha(state)!=state_sha(initial)
                assert all(p.dtype==torch.float64 and p.device.type=='cpu' and torch.isfinite(p).all() for p in state.values())
                check_final_optimizer(stored['optimizer_state'],steps)
                witness=checkpoint(arm/'first_update_witness.pt')
                witness_errors=check_first_update(witness,initial,expected_orders[0,:256],normalized_x,normalized_y,
                    kind,reference['gamma_normalized'])
                WITNESS_CHECKS.append(dict(fold=fold,seed=seed,loss=kind,**witness_errors))
                fitted=independent_torch_forward(normalized_x,state)
                numpy_error=close(independent_forward(normalized_x,state),fitted,1e-12,1e-12)
                mse=float(np.mean((fitted-normalized_y)**2))
                empirical=mse if kind=='MSE' else float(epl_elements_and_derivative(fitted,normalized_y,reference['gamma_normalized'])[0].mean())
                history=csv(arm/'training_history.csv');assert len(history)==200
                close(history.epoch,np.arange(1,201),0,0)
                close(history.n_updates,np.arange(1,201)*math.ceil(len(raw_y)/256),0,0)
                assert np.isfinite(history.to_numpy(float)).all()
                close(history.train_RMSE_raw,np.sqrt(history.train_normalized_MSE)*reference['y_span'],1e-11,1e-12)
                final_error=core.check_numbers(dict(endpoint_objective=empirical,train_normalized_MSE=mse,
                    train_RMSE_raw=np.sqrt(mse)*reference['y_span']),history.iloc[-1],tol=1e-12)
                FIT_CHECKS.append(dict(fold=fold,seed=seed,loss=kind,n_real=len(raw_y),n_generated=0,
                    exact_shared_default_initialization_and_all200_orders=True,architecture_and_float64_Adam_verified=True,
                    fixed200_epochs_no_checkpoint_selection=True,optimizer_steps=steps,
                    final_training_trace_max_abs_error=final_error,independent_NumPy_forward_max_abs_error=numpy_error))
                normalized_pred=independent_torch_forward(validation_x,state)
                pred=normalized_pred*reference['y_span']+reference['y_min']
                independent_numpy=independent_forward(validation_x,state)*reference['y_span']+reference['y_min']
                numpy_raw_error=close(independent_numpy,pred,1e-10,1e-12)
                saved=csv(arm/'predictions.csv')
                core.same(saved.date,val.date.dt.strftime('%Y-%m-%d'),0)
                close(saved.observed_pm25,val.PM25,0,0);close(saved.observed_lag1,val.PM25_lag1,0,0)
                prediction_error=close(saved.predicted_pm25,pred,0,0)
                metricrow=metrics[metrics.fold.eq(fold)&metrics.seed.eq(seed)&metrics.loss.eq(kind)];assert len(metricrow)==1
                recomputed=dict(fold=fold,seed=seed,loss=kind,epochs=200,gamma_raw=reference['gamma_raw'],
                    gamma_normalized=reference['gamma_normalized'],**independent_metrics(val,pred))
                maximum_metric_error=max(maximum_metric_error,core.check_numbers(recomputed,metricrow.iloc[0],tol=1e-12))
                PREDICTION_CHECKS.append(dict(fold=fold,seed=seed,loss=kind,n=len(val),
                    functional_torch_saved_prediction_max_abs_error=prediction_error,
                    independent_NumPy_raw_prediction_max_abs_error=numpy_raw_error,
                    dates_targets_observed_history_exact=True,no_output_clipping=True,metrics_independently_recomputed=True))
    expected=set(expected_keys);assert len(expected)==18
    for table in (fit_table,metrics):assert set(zip(table.fold,table.seed,table.loss))==expected
    assert len(list(OUT.glob('fold_*/seed_*/*/model.pt')))==18
    assert len(list(OUT.glob('fold_*/seed_*/*/predictions.csv')))==18
    for eventname in ('training_started','training_finished','validation_complete'):
        assert set((e['fold'],e['seed'],e['loss']) for e in events if e['event']==eventname)==expected
    for key in expected:
        located={n:[i for i,e in enumerate(events) if e['event']==n and
            (e.get('fold'),e.get('seed'),e.get('loss'))==key] for n in ('training_started','training_finished','validation_complete')}
        assert all(len(v)==1 for v in located.values())
        assert located['training_started'][0]<located['training_finished'][0]<freeze_index<located['validation_complete'][0]
        finished=events[located['training_finished'][0]];assert finished['status']=='completed' and finished['epochs_completed']==200
        progress=[e['epoch'] for e in events if e['event']=='training_progress' and (e['fold'],e['seed'],e['loss'])==key]
        assert progress==[50,100,150,200]
    assert events[-1]['actual_fits']==events[-1]['prediction_rows']==18
    for path,digest in SOURCES.items():assert core.sha(path)==digest,path
    result=dict(verified=True,status='passed',audit_new_training=0,audit_GAN_forward_calls=0,
        actual_network_fits=18,actual_GAN_fits=0,generated_training_rows=0,
        successful_networks=18,prediction_collections=18,folds=3,seeds_per_fold=3,
        all26_features_real_training_arrays_scales_gamma_and_weights_independently_reconstructed=True,
        shared_initialization_and_all200_epoch_orders_exact=True,
        all18_first_update_NumPy_gradients_Adam_updates_and_moments_verified=True,
        all18_final_states_optimizer_steps_training_traces_and_predictions_verified=True,
        all_training_completion_frozen_before_validation_prediction=True,
        per_fold_numeric_training_prefix_only=True,nested_earlier_validation_in_later_training_acknowledged=True,
        maximum_numeric_date='2023-08-31',no_training_reexecution=True,
        metrics_max_abs_error=maximum_metric_error,checked_files=len(SOURCES),
        limitations=['EPL loss-only MLP adaptation, not complete EWT/LSTM paper reproduction',
          'Explicit engineering histogram and scalar lambda2 conventions differ from author notebook',
          'Fixed200-epoch common budget does not establish optimal convergence or architecture',
          'Same-day environment and rolling observed PM history; not free-running multiday forecasting',
          'Repeated validation is exploratory; seeds do not create independent datasets',
          'No new physical constraints or GAN training; upstream final imputation is accepted as supplied'],
        fold_checks=FOLD_CHECKS,fit_checks=FIT_CHECKS,first_update_checks=WITNESS_CHECKS,
        prediction_checks=PREDICTION_CHECKS,independent_audit_script_sha256=core.sha(script),source_sha256=SOURCES)
    destination=OUT/'integrity_audit.json'
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    folder=OUT/'independent_auditor_snapshot';folder.mkdir(exist_ok=False);shutil.copy2(script,folder/script.name)
    receipt=dict(verified=True,status='passed',script_sha256=core.sha(script),integrity_audit_sha256=core.sha(destination),
        audit_new_training=0,audit_GAN_forward_calls=0)
    (OUT/'independent_audit_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('verified','status','actual_network_fits','prediction_collections',
        'metrics_max_abs_error','checked_files')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        print(json.dumps(smoke(),ensure_ascii=False,indent=2)) if args.smoke else main()
