"""Exploratory positive link and strictly internal temporal epoch selection.

Eighteen inner and eighteen outer trajectories. Two checkpoints of each outer
trajectory are evaluated, alongside eighteen immutable old linear references.
No current-fold outer validation values select any model or stopping epoch.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import ast
import copy
import hashlib
import json
import shutil
import time

import run_experiment as ex  # sklearn before torch
import run_epl_mlp_20261017 as prior
import epl_loss_20261017 as loss_module
from positive_endpoint_models_20261017 import PositiveEndpointMLP, predict_raw
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/positive_temporal_20261017'
OLD=ROOT/'outputs/epl_mlp_20261017'
SOURCE=ROOT/'data/supplied_data.csv'
FOLDS=prior.FOLDS;SEEDS=prior.SEEDS;LOSSES=prior.LOSSES;NAMES=prior.NAMES
EPOCHS=200;BATCH_SIZE=256;ADAM=prior.ADAM
SOURCES={};FITS=[];DECISIONS=[];METRICS=[]
sha=prior.sha;a_sha=prior.a_sha;state_sha=prior.state_sha;state_copy=prior.state_copy
dump=prior.dump


def track(path):
    path=Path(path).resolve();value=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==value,path
    SOURCES[str(path)]=value
    return path


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def event(name,**fields):
    row=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),event=name,**fields)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)


def protocol():
    return dict(date='2026-10-17',experiment='positive link with internal forward temporal epoch selection',
        folds=FOLDS,seeds=SEEDS,losses=LOSSES,feature_names=NAMES,
        strategies=['linear_fixed200','positive_fixed200','positive_selected'],
        architecture=[26,64,32,1],hidden_activation='ReLU',dtype='float64',device='cpu',torch_threads=1,
        optimizer=dict(ADAM,name='Adam'),epochs=200,batch_size=256,
        positive_link='raw=y_span*logaddexp(latent+offset,0); normalized=(raw-y_min)/y_span',
        offset='inverse_softplus(training_y_raw_mean/training_y_span)',
        offset_scope='each actual training prefix only; latent0 anchors training mean, not actual initial mean',
        output_clipping=False,output_upper_bound=None,gradient_clipping=False,
        comparison='positive vs linear changes link, offset and gradient geometry together; not pure chemistry',
        physical_scope='basic nonnegative concentration domain only; no new chemical/transport conservation',
        inner_validation='last365 calendar days of each outer training prefix',
        inner_gap='7 days before inner validation, absent from fit endpoints; observed values may enter rolling history',
        inner_training_end='inner_validation_start minus8 days',
        inner_selection='first exact argmin inner all-day raw RMSE over epochs1..200, separately per fold seed loss',
        inner_high_or_stage_metrics_select=False,outer_validation_selects=False,
        all_inner_choices_frozen_before_outer_training=True,
        outer_refit='fresh initialization, full outer training prefix, newly fitted full-prefix scaling/reference',
        outer_initialization='reuse exact old linear learnable parameters; new buffers from current training prefix',
        outer_orders='reuse exact old linear 200 saved epoch permutations',
        outer_selected='save model AND optimizer state at frozen selected epoch during same fixed200 trajectory',
        cost='18 inner200 +18 outer200 new trajectories; selected checkpoints not extra fits; old18 fits reused',
        expected_new_network_fits=36,reused_old_networks=18,expected_evaluation_rows=54,
        EPL='same immutable normalized EPL and bin10 training-only gamma as prior loss-only adaptation',
        no_new_GAN_fits=True,no_new_generated_rows=True,no_new_features=True,
        no_hyperparameter_search_beyond_prespecified_inner_epoch_selection=True,
        stage_order='prepare own-prefix data -> inner18 -> freeze18 epochs -> outer18 -> freeze states -> predict outer36 + read old18 references',
        numeric_data_cap='2023-08-31',initial_training_numeric_cap='2022-02-28',
        task='same-day estimation with current environment and observed PM history through t-1',
        rolling_observed_validation_history=True,new_blind_test=False,reused_validation_is_exploratory=True,
        same_city_nested_folds=True,seeds_are_not_independent_datasets=True,no_automatic_adoption=True,
        imputation='user-specified final data; no independent certification of upstream CTGAN',
        fixed_figure_seed=42,fixed_peak_window=['2023-01-05','2023-01-15'])


def snapshot():
    folder=OUT/'code_snapshot';folder.mkdir()
    pending=[Path(__file__).resolve()];seen=set()
    while pending:
        path=pending.pop().resolve()
        if path in seen:continue
        seen.add(path);track(path);shutil.copy2(path,folder/path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            imports=[v.name for v in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in imports:
                local=ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:pending.append(local)
    dump(OUT/'code_snapshot_hashes.json',{str(p):sha(p) for p in sorted(seen)})


def load_prefix(nrows,last_date):
    track(SOURCE)
    return prior.load_prefix(nrows,last_date)


def prepare(fold,stage,frame,ids,n_prefix):
    folder=OUT/f'fold_{fold}'/stage;folder.mkdir(parents=True)
    x=frame[NAMES].to_numpy(float);y=frame.PM25.to_numpy(float)
    assert len(y)==len(ids) and x.shape==(len(y),26) and np.isfinite(x).all() and np.isfinite(y).all()
    ref=loss_module.fit_training_reference(y,bin_width=10.)
    ref['y_mean']=float(y.mean())
    mean=x.mean(0);std=x.std(0,ddof=0);scale=np.where(std==0,1.,std)
    xn=(x-mean)/scale;yn=(y-ref['y_min'])/ref['y_span']
    arrays=dict(X_raw=x,y_raw=y,X_normalized=xn,y_normalized=yn,endpoint_ids=np.asarray(ids,dtype=np.int64),
        X_mean=mean,X_std=std,X_scale=scale,weights=np.ones(len(y)))
    np.savez_compressed(folder/'training_arrays.npz',**arrays)
    audit=dict(fold=fold,stage=stage,n_real=len(y),n_train_prefix=n_prefix,
        train_end=str(frame.date.iloc[-1].date()),feature_names=NAMES,reference=ref,
        X_mean=mean.tolist(),X_std=std.tolist(),X_scale=scale.tolist(),
        X_raw_sha256=a_sha(x),y_raw_sha256=a_sha(y),X_normalized_sha256=a_sha(xn),y_normalized_sha256=a_sha(yn),
        maximum_history_date=str((frame.date-pd.Timedelta(days=1)).max().date()),
        outer_validation_seen_for_reference=False)
    dump(folder/'training_reference.json',audit)
    if stage=='outer':
        old=OLD/f'fold_{fold}'
        with np.load(track(old/'training_arrays.npz')) as previous:
            assert set(previous.files)==set(arrays)
            for key,value in arrays.items():np.testing.assert_array_equal(previous[key],value,err_msg=key)
        oldref=js(old/'training_reference.json')['reference']
        assert {k:v for k,v in ref.items() if k!='y_mean'}==oldref
    return dict(folder=folder,arrays=arrays,X=xn,y=yn,yraw=y,reference=ref,audit=audit)


def prepare_fold(fold,prep):
    data=load_prefix(prep['n_train'],FOLDS[fold][0])
    labels=pd.read_csv(track(prior.OLD/f'fold_{fold}/eligible_training_clusters.csv'))
    ids=labels.endpoint_id.to_numpy(int)
    np.testing.assert_array_equal(ids,np.arange(7,len(data)))
    np.testing.assert_array_equal(data.date.iloc[ids].to_numpy(),pd.to_datetime(labels.date).to_numpy())
    outer=prepare(fold,'outer',data.iloc[ids],ids,len(data))
    val_end=pd.Timestamp(FOLDS[fold][0]);val_start=val_end-pd.Timedelta(days=364)
    fit_end=val_start-pd.Timedelta(days=8)
    fitids=ids[data.date.iloc[ids].le(fit_end).to_numpy()]
    inner=prepare(fold,'inner',data.iloc[fitids],fitids,int(fitids[-1])+1)
    val=data.loc[data.date.ge(val_start)&data.date.le(val_end)].copy()
    assert len(val)==365 and val.date.iloc[0]-data.date.iloc[fitids[-1]]==pd.Timedelta(days=8)
    inner['validation']=val
    np.savez_compressed(inner['folder']/'validation_arrays.npz',X_raw=val[NAMES].to_numpy(float),
        y_raw=val.PM25.to_numpy(float),observed_lag1=val.PM25_lag1.to_numpy(float),
        dates=val.date.dt.strftime('%Y-%m-%d').to_numpy(dtype='U10'),endpoint_ids=val.index.to_numpy(np.int64))
    split=dict(fold=fold,inner_fit_end=str(fit_end.date()),inner_validation_start=str(val_start.date()),
        inner_validation_end=str(val_end.date()),gap_start=str((fit_end+pd.Timedelta(days=1)).date()),
        gap_end=str((val_start-pd.Timedelta(days=1)).date()),gap_days=7,
        n_inner_fit=len(fitids),n_inner_validation=365,n_outer_fit=len(ids),
        fit_endpoint_ids_sha256=a_sha(fitids),validation_endpoint_ids_sha256=a_sha(val.index.to_numpy(np.int64)),
        gap_observations_may_enter_validation_history=True,no_current_PM_feature=True)
    dump(inner['folder']/'split.json',split)
    event('fold_prepared',**split)
    return inner,outer,split


def new_model(bundle):
    ref=bundle['reference']
    return PositiveEndpointMLP(ref['y_min'],ref['y_span'],ref['y_mean'])


def checkpoint(model,optimizer,bundle,kind,epoch,status='completed'):
    return dict(model_state=state_copy(model),optimizer_state=copy.deepcopy(optimizer.state_dict()),
        architecture=[26,64,32,1],loss=kind,reference=bundle['reference'],
        X_mean=torch.tensor(bundle['audit']['X_mean'],dtype=torch.float64),
        X_scale=torch.tensor(bundle['audit']['X_scale'],dtype=torch.float64),
        epochs_completed=int(epoch),feature_names=NAMES,dtype='float64',status=status,
        link_metadata=model.link_metadata())


def train_pair(fold,stage,seed,bundle,choices=None):
    folder=bundle['folder']/f'seed_{seed}';folder.mkdir()
    torch.manual_seed(seed);model=new_model(bundle)
    if stage=='outer':
        old=OLD/f'fold_{fold}'/f'seed_{seed}'
        oldstate=torch.load(track(old/'shared_initial_state.pt'),map_location='cpu',weights_only=True)
        result=model.load_state_dict(oldstate,strict=False)
        assert set(result.missing_keys)=={'y_min','y_span','y_mean','offset'} and not result.unexpected_keys
        for name,p in model.named_parameters():assert torch.equal(p,oldstate[name])
        with np.load(track(old/'shared_orders.npz')) as saved:orders=saved['epoch_permutations'].copy()
    else:
        rng=np.random.default_rng(seed+9617)
        orders=np.stack([rng.permutation(len(bundle['y'])).astype(np.int64) for _ in range(EPOCHS)])
    initial=state_copy(model);torch.save(initial,folder/'shared_initial_state.pt')
    assert orders.shape==(200,len(bundle['y']))
    np.savez_compressed(folder/'shared_orders.npz',epoch_permutations=orders)
    plan=dict(fold=fold,stage=stage,seed=seed,initial_state_sha256=state_sha(initial),orders_sha256=a_sha(orders),
        epoch_permutation_shape=list(orders.shape),first_batch_ids=orders[0,:256].tolist(),losses=list(LOSSES),
        old_linear_learnable_state_and_orders_reused=stage=='outer')
    dump(folder/'shared_training_plan.json',plan)
    x=torch.as_tensor(bundle['X'],dtype=torch.float64);y=torch.as_tensor(bundle['y'],dtype=torch.float64)
    if stage=='inner':
        validation=bundle['validation']
        vx=torch.as_tensor((validation[NAMES].to_numpy(float)-bundle['arrays']['X_mean'])/bundle['arrays']['X_scale'],dtype=torch.float64)
    for kind in LOSSES:
        arm=folder/kind;arm.mkdir();model=new_model(bundle);model.load_state_dict(initial)
        assert state_sha(state_copy(model))==plan['initial_state_sha256']
        optimizer=torch.optim.Adam(model.parameters(),**ADAM)
        history=[];trajectories=[];best_rmse=np.inf;best_epoch=None;steps=0;start=time.perf_counter()
        selected_epoch=choices[(fold,seed,kind)] if stage=='outer' else None
        if stage=='outer':(arm/'selected').mkdir();(arm/'fixed200').mkdir()
        else:(arm/'best').mkdir()
        event('training_started',fold=fold,stage=stage,seed=seed,loss=kind,n_real=len(y),selected_epoch=selected_epoch)
        for epoch,order in enumerate(orders,1):
            online=0.
            for pos in range(0,len(order),BATCH_SIZE):
                ix=order[pos:pos+BATCH_SIZE];prediction=model(x[ix])
                loss=prior.objective(prediction,y[ix],kind,bundle['reference'])
                if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite objective; no repair')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if any(not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite gradient')
                witness=None
                if steps==0:
                    witness=dict(before=state_copy(model),batch_ids=torch.tensor(ix.copy()),
                        normalized_predictions=prediction.detach().clone(),objective=loss.detach().clone(),
                        gradients={n:p.grad.detach().clone() for n,p in model.named_parameters()},
                        optimizer_parameters=ADAM,loss=kind)
                optimizer.step();steps+=1
                if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite parameter')
                if witness is not None:
                    witness['after']=state_copy(model)
                    witness['adam_state']={n:{k:v.detach().clone() if isinstance(v,torch.Tensor) else v for k,v in optimizer.state[p].items()} for n,p in model.named_parameters()}
                    torch.save(witness,arm/'first_update_witness.pt')
                online+=float(loss.detach())*len(ix)
            with torch.no_grad():
                fitted=model(x);mse=float((fitted-y).square().mean())
                row=dict(epoch=epoch,online_batch_objective=online/len(y),
                    endpoint_objective=float(prior.objective(fitted,y,kind,bundle['reference'])),
                    train_normalized_MSE=mse,train_RMSE_raw=float(np.sqrt(mse)*bundle['reference']['y_span']),n_updates=steps)
                if stage=='inner':
                    vp=model.raw_output(vx).numpy().copy();assert np.isfinite(vp).all() and (vp>=0).all()
                    trajectories.append(vp)
                    vm=prior.metrics(validation,vp)
                    for name in ('rmse_all','rmse_high','rmse_clean','rmse_high_rise','rmse_high_fall'):row['inner_'+name]=vm[name]
                    if vm['rmse_all']<best_rmse:
                        best_rmse=vm['rmse_all'];best_epoch=epoch
                        torch.save(checkpoint(model,optimizer,bundle,kind,epoch),arm/'best/model.pt')
                elif epoch==selected_epoch:
                    torch.save(checkpoint(model,optimizer,bundle,kind,epoch),arm/'selected/model.pt')
            history.append(row)
            if epoch%50==0:event('training_progress',fold=fold,stage=stage,seed=seed,loss=kind,**row)
        pd.DataFrame(history).to_csv(arm/'training_history.csv',index=False)
        final_path=arm/('model.pt' if stage=='inner' else 'fixed200/model.pt')
        torch.save(checkpoint(model,optimizer,bundle,kind,200),final_path)
        if stage=='inner':
            np.savez_compressed(arm/'validation_trajectory.npz',raw_predictions=np.stack(trajectories))
            independent=int(np.argmin([r['inner_rmse_all'] for r in history]))+1
            assert independent==best_epoch
            selected=history[best_epoch-1]
            DECISIONS.append(dict(fold=fold,seed=seed,loss=kind,selected_epoch=best_epoch,
                **{k:selected[k] for k in selected if k.startswith('inner_')},
                best_checkpoint_sha256=sha(arm/'best/model.pt'),trajectory_sha256=sha(arm/'validation_trajectory.npz')))
            pd.DataFrame(DECISIONS).to_csv(OUT/'epoch_decisions.csv',index=False)
        record=dict(fold=fold,stage=stage,seed=seed,loss=kind,status='completed',actual_new_fits=1,
            epochs_completed=200,optimizer_steps=steps,selected_epoch=best_epoch if stage=='inner' else selected_epoch,
            initial_state_sha256=plan['initial_state_sha256'],orders_sha256=plan['orders_sha256'],
            final_state_sha256=state_sha(state_copy(model)),final_checkpoint_sha256=sha(final_path),
            final_checkpoint_path=str(final_path),folder=str(arm),seconds=time.perf_counter()-start)
        if stage=='outer':record['selected_checkpoint_sha256']=sha(arm/'selected/model.pt')
        dump(arm/'fit_audit.json',record);FITS.append(record)
        pd.DataFrame(FITS).to_csv(OUT/'model_fit_counts.csv',index=False)
        event('training_complete',**record)


def evaluate(data):
    assert len(FITS)==36 and not METRICS and (OUT/'all_outer_training_complete_before_validation.json').is_file()
    for fold in FOLDS:
        frame=data.loc[data.date.gt(FOLDS[fold][0])&data.date.le(FOLDS[fold][1])].copy()
        for seed in SEEDS:
            for kind in LOSSES:
                for strategy in ('linear_fixed200','positive_fixed200','positive_selected'):
                    if strategy=='linear_fixed200':
                        path=track(OLD/f'fold_{fold}'/f'seed_{seed}'/kind/'predictions.csv')
                        old=pd.read_csv(path,float_precision='round_trip')
                        np.testing.assert_array_equal(pd.to_datetime(old.date).to_numpy(),frame.date.to_numpy())
                        np.testing.assert_array_equal(old.observed_pm25.to_numpy(),frame.PM25.to_numpy())
                        np.testing.assert_allclose(old.observed_lag1.to_numpy(),frame.PM25_lag1.to_numpy(),rtol=0,atol=1e-13)
                        pred=old.predicted_pm25.to_numpy(float);epoch=200
                    else:
                        policy=strategy.removeprefix('positive_')
                        arm=OUT/f'fold_{fold}/outer'/f'seed_{seed}'/kind/policy
                        saved=torch.load(arm/'model.pt',map_location='cpu',weights_only=True)
                        model=PositiveEndpointMLP.from_state_dict(saved['model_state'])
                        pred=predict_raw(model,frame[NAMES].to_numpy(float),saved['X_mean'].numpy(),saved['X_scale'].numpy())
                        path=arm/'predictions.csv';epoch=saved['epochs_completed']
                        pd.DataFrame(dict(date=frame.date.to_numpy(),observed_pm25=frame.PM25.to_numpy(float),
                            observed_lag1=frame.PM25_lag1.to_numpy(float),predicted_pm25=pred)).to_csv(path,index=False)
                    METRICS.append(dict(fold=fold,seed=seed,loss=kind,strategy=strategy,epochs=epoch,
                        reused_old_reference=strategy=='linear_fixed200',prediction_path=str(path.resolve()),**prior.metrics(frame,pred)))
        pd.DataFrame(METRICS).to_csv(OUT/'validation_metrics.csv',index=False)
        event('validation_fold_complete',fold=fold,total_evaluation_rows=len(METRICS))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--print-protocol',action='store_true')
    args=parser.parse_args()
    if args.print_protocol:print(json.dumps(protocol(),ensure_ascii=False,indent=2));return
    if not args.run:parser.error('Explicit --run required')
    if OUT.exists():raise FileExistsError('Fresh output required; no overwrite or hidden restart')
    OUT.mkdir(parents=True);dump(OUT/'protocol_before_training.json',protocol());snapshot()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    dump(OUT/'runtime.json',dict(torch_version=str(torch.__version__),numpy_version=np.__version__,
        pandas_version=pd.__version__,device='cpu',dtype='float64',torch_threads=1))
    preps={f:js(prior.OLD/f'fold_{f}/fold_preprocessing.json') for f in FOLDS}
    with threadpool_limits(limits=1):
        bundles={};splits=[]
        for fold in FOLDS:
            inner,outer,split=prepare_fold(fold,preps[fold]);bundles[fold]=(inner,outer);splits.append(split)
        pd.DataFrame(splits).to_csv(OUT/'fold_stage_summary.csv',index=False)
        dump(OUT/'training_numeric_read_receipt.json',dict(reads=[dict(fold=f,nrows=preps[f]['n_train'],last_date=FOLDS[f][0]) for f in FOLDS],
            each_fold_future_absent_from_own_training=True,later_training_folds_may_contain_earlier_validation_dates=True,
            inner_validation_is_within_outer_training_only=True))
        for fold in FOLDS:
            for seed in SEEDS:train_pair(fold,'inner',seed,bundles[fold][0])
        assert len(FITS)==18 and len(DECISIONS)==18 and not METRICS
        dump(OUT/'all_inner_decisions_frozen.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            inner_fits=18,outer_fits_so_far=0,outer_predictions_so_far=0,
            decision_file_sha256=sha(OUT/'epoch_decisions.csv'),decisions=DECISIONS,
            fit_counts_at_freeze=copy.deepcopy(FITS),criterion='first exact minimum inner all-day RMSE over200epochs'))
        event('all_inner_decisions_frozen',inner_fits=18,outer_fits_so_far=0)
        choices={(r['fold'],r['seed'],r['loss']):r['selected_epoch'] for r in DECISIONS}
        for fold in FOLDS:
            for seed in SEEDS:train_pair(fold,'outer',seed,bundles[fold][1],choices)
        assert len(FITS)==36 and not METRICS
        final_states={}
        for r in FITS:
            if r['stage']=='outer':
                for policy in ('selected','fixed200'):
                    p=Path(r['folder'])/policy/'model.pt';final_states[str(p)]=sha(p)
        dump(OUT/'all_outer_training_complete_before_validation.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            network_fits=36,inner_fits=18,outer_fits=18,outer_predictions_so_far=0,
            selected_checkpoints_are_not_extra_fits=True,final_states=final_states,
            decisions_sha256=sha(OUT/'epoch_decisions.csv'),fit_counts_sha256=sha(OUT/'model_fit_counts.csv')))
        event('all_outer_training_complete_before_validation',actual_fits=36)
        data=load_prefix(max(p['n_train']+p['n_validation'] for p in preps.values()),'2023-08-31')
        evaluate(data)
    for path,digest in SOURCES.items():assert sha(path)==digest,path
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'run_complete.json',dict(completed=True,new_network_fits=36,inner_fits=18,outer_fits=18,
        new_GAN_fits=0,new_generated_rows=0,new_outer_checkpoint_evaluations=36,reused_old_reference_evaluations=18,
        evaluation_rows=len(METRICS),failed_networks=0,inner_selection_complete_before_outer_training=True,
        outer_training_complete_before_outer_prediction=True,maximum_numeric_date='2023-08-31',
        no_adoption=True,exploratory=True,source_files_checked=len(SOURCES),source_files_unchanged=True))
    event('experiment_complete',actual_new_fits=36,evaluation_rows=len(METRICS))


if __name__=='__main__':main()
