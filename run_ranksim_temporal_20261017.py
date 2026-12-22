"""One bounded MSE+RankSim adaptation against frozen positive MSE controls.

9 inner200 +9 outer200 actual trajectories; selected/fixed200 are checkpoints.
All rank-weight calibration uses training initial states without updates.
All inner choices precede outer fitting; all outer fits precede prediction.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import ast
import copy
import json
import math
import random
import shutil
import time

import run_experiment as ex  # sklearn before torch on this host
import run_positive_temporal_20261017 as prior
from positive_endpoint_models_20261017 import PositiveEndpointMLP, predict_raw
from ranksim_regularizer_20261017 import hidden_and_prediction, choose_unique_indices, rank_regularizer, rank_normalized
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/ranksim_temporal_20261017'
OLD=ROOT/'outputs/positive_temporal_20261017'
SOURCE=ROOT/'data/supplied_data.csv'
FOLDS=prior.FOLDS;SEEDS=prior.SEEDS;NAMES=prior.NAMES
METHOD='MSE_RankSim';EPOCHS=200;BATCH_SIZE=256;RHO=.1;LAMBDA0=2.
ADAM=prior.ADAM
SOURCES={};FITS=[];DECISIONS=[];METRICS=[]
sha=prior.sha;a_sha=prior.a_sha;state_sha=prior.state_sha;state_copy=prior.state_copy;dump=prior.dump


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
    return dict(date='2026-10-17',experiment='MSE plus RankSim on common positive-output MLP',
        methods=['MSE','MSE_RankSim'],policies=['selected','fixed200'],primary_policy='selected',
        fixed200_policy='predeclared secondary same-epoch comparison; never select policy by outer score',
        folds=FOLDS,seeds=SEEDS,feature_names=NAMES,architecture=[26,64,32,1],
        output='unchanged common training-mean-offset logaddexp softplus; no upper bound or clipping',
        hidden_representation='32-dimensional last ReLU; raw hidden passes to regression head; only regularizer uses normalized cosine',
        training_MSE='all real eligible rows, normalized targets, weights1, unmodified MSE',
        RankSim=dict(paper='https://proceedings.mlr.press/v162/gong22a.html',
            code='https://github.com/BorealisAI/ranksim-imbalanced-regression',
            label_similarity='negative absolute raw-label distance',feature_similarity='cosine',
            rank='stable ascending argsort then flip, inverse argsort; (rank+1)/m, dtypefloat64',
            reduction='sum over anchors of mean squared normalized-rank difference over neighbors',
            dedup='each exact raw label contributes one randomly selected row to regularizer only; MSE keeps all rows',
            ties='explicit stable ascending then flip: later column wins exact ties; deterministic adaptation; no binning',
            backward='blackbox surrogate, not true sorting derivative; (rank(s+lambda*g)-rank(s))/(lambda+1e-8)',
            vectorization='all anchor rows at once, same anchor-sum/neighbor-mean upstream gradient',
            source_license='CC BY-NC-SA4.0; attribution and adaptations recorded in module',
            adaptations=['float64','vectorization','explicit stable tie policy','training-only gradient calibration with reciprocal interpolation parameter','tabular nonnegative endpoint MLP'],
            not_full_paper_benchmark_reproduction=True),
        calibration=dict(rho=RHO,lambda0=LAMBDA0,
            reference='shared initialization, each own training prefix, all fixed first-epoch batches; no parameter updates',
            parameters='four encoder weight/bias tensors in layers.0 and layers.2 (3808 learnable values)',
            norm='per-batch gradient Euclidean norm, then RMS over batches, equal batch weights',
            weight='rho*Gm/Gr',lambda_effective='lambda0/weight',
            verification='recompute actual weighted regularizer gradient RMS; actual_ratio close to0.1 atol1e-6',
            failure='nonfinite/zero Gr or failed actual ratio -> fail branch, no replacement weight or validation tuning',
            zero_optimizer_updates=True,independent_calibration_dedup_rng='random.Random(seed+870017)'),
        training_dedup_rng='independent random.Random(seed+270017); all200 batch subsets saved before calibration',
        optimizer=dict(ADAM,name='Adam'),dtype='float64',device='cpu',torch_threads=1,
        epochs=200,batch_size=256,gradient_clipping=False,new_features=0,new_GAN_fits=0,new_generated_rows=0,
        new_network_fits=18,inner_fits=9,outer_fits=9,reused_MSE_trajectories=18,
        expected_new_outer_predictions=18,expected_reused_control_predictions=18,expected_evaluation_rows=36,
        checkpoint_selection='first exact minimum inner all-day raw RMSE across epochs1..200',
        split='unchanged inner365-day validation with7-day gap; own training scales/reference only',
        initialization_and_orders='exact frozen positive_temporal files reused for both stages and all seeds',
        stage_order='inner9 (calibration+train) -> freeze9 epochs -> outer9 (calibration+train) -> freeze18 states -> predict18 + read18 old controls',
        outcome='report high/all/clean, high-rise/fall, transition-down, false alarms and peak timing; never claim success from high alone',
        joint_criterion='high RMSE lower and all/clean not higher in every fold mean; disclose all seed pairs and transitions',
        no_automatic_adoption=True,no_new_chemical_or_transport_mechanism=True,
        numeric_data_cap='2023-08-31',training_numeric_cap='2022-02-28',
        same_city_nested_folds=True,reused_validation_is_exploratory=True,new_blind_test=False,
        task='same-day estimation from current environment and observed PM history through t-1',
        observed_rolling_validation_history=True,fixed_figure_seed=42,fixed_process_window=['2023-01-05','2023-01-15'])


def snapshot():
    folder=OUT/'code_snapshot';folder.mkdir()
    pending=[Path(__file__).resolve()];seen=set()
    while pending:
        path=pending.pop().resolve()
        if path in seen:continue
        seen.add(path);track(path);shutil.copy2(path,folder/path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names=[v.name for v in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                local=ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:pending.append(local)
    dump(OUT/'code_snapshot_hashes.json',{str(p):sha(p) for p in sorted(seen)})


def load_bundle(fold,stage):
    old=OLD/f'fold_{fold}'/stage;folder=OUT/f'fold_{fold}'/stage;folder.mkdir(parents=True)
    for name in ('training_arrays.npz','training_reference.json'):
        shutil.copy2(track(old/name),folder/name)
    with np.load(old/'training_arrays.npz') as bank:arrays={k:bank[k].copy() for k in bank.files}
    audit=js(old/'training_reference.json');ref=audit['reference']
    np.testing.assert_array_equal(arrays['weights'],np.ones(len(arrays['y_raw'])))
    assert audit['train_end']<=FOLDS[fold][0] and arrays['X_normalized'].shape==(len(arrays['y_raw']),26)
    np.testing.assert_allclose(arrays['X_normalized'],(arrays['X_raw']-arrays['X_mean'])/arrays['X_scale'],rtol=0,atol=0)
    np.testing.assert_allclose(arrays['y_normalized'],(arrays['y_raw']-ref['y_min'])/ref['y_span'],rtol=0,atol=0)
    assert ref['y_mean']==float(arrays['y_raw'].mean())
    bundle=dict(folder=folder,old=old,arrays=arrays,X=arrays['X_normalized'],y=arrays['y_normalized'],
        yraw=arrays['y_raw'],reference=ref,audit=audit)
    if stage=='inner':
        for name in ('validation_arrays.npz','split.json'):shutil.copy2(track(old/name),folder/name)
        with np.load(old/'validation_arrays.npz') as saved:val={k:saved[k].copy() for k in saved.files}
        frame=pd.DataFrame(val['X_raw'],columns=NAMES)
        frame['PM25']=val['y_raw'];frame['date']=pd.to_datetime(val['dates'])
        np.testing.assert_array_equal(frame.PM25_lag1.to_numpy(float),val['observed_lag1'])
        assert len(frame)==365 and frame.date.max()<=pd.Timestamp(FOLDS[fold][0])
        split=js(old/'split.json');assert split['gap_days']==7
        bundle['validation']=frame
    return bundle


def make_subsets(orders,yraw,seed):
    batches=int(math.ceil(len(yraw)/BATCH_SIZE))
    train=np.full((200,batches,256),-1,dtype=np.int64);counts=np.zeros((200,batches),dtype=np.int64)
    calibration=np.full((batches,256),-1,dtype=np.int64);cc=np.zeros(batches,dtype=np.int64)
    rng=random.Random(seed+270017);crng=random.Random(seed+870017)
    for epoch,order in enumerate(orders):
        for batch,pos in enumerate(range(0,len(order),256)):
            ix=order[pos:pos+256];unique=choose_unique_indices(yraw[ix],rng)
            train[epoch,batch,:len(unique)]=unique;counts[epoch,batch]=len(unique)
            if epoch==0:
                subset=choose_unique_indices(yraw[ix],crng)
                calibration[batch,:len(subset)]=subset;cc[batch]=len(subset)
    return dict(training_positions=train,training_counts=counts,calibration_positions=calibration,calibration_counts=cc)


def encoder(model):
    named=[(n,p) for n,p in model.named_parameters() if n.startswith(('layers.0.','layers.2.'))]
    assert len(named)==4 and sum(p.numel() for _,p in named)==3808
    return [p for _,p in named]


def gradient_norm(grads):
    assert all(torch.isfinite(g).all() for g in grads)
    return math.sqrt(sum(float(g.square().sum()) for g in grads))


def calibrate(model,bundle,orders,subsets,arm,initial):
    started=time.perf_counter()
    x=torch.as_tensor(bundle['X'],dtype=torch.float64);y=torch.as_tensor(bundle['y'],dtype=torch.float64)
    raw=torch.as_tensor(bundle['yraw'],dtype=torch.float64);params=encoder(model);rows=[]
    event('calibration_started',folder=str(arm),optimizer_updates=0)
    for batch,pos in enumerate(range(0,len(y),256)):
        ix=orders[0,pos:pos+256]
        unique=subsets['calibration_positions'][batch,:subsets['calibration_counts'][batch]]
        h,p=hidden_and_prediction(model,x[ix]);mse=(p-y[ix]).square().mean()
        regularizer=rank_regularizer(h,raw[ix],LAMBDA0,unique)
        gm=torch.autograd.grad(mse,params,retain_graph=True)
        gr=torch.autograd.grad(regularizer,params)
        rows.append(dict(batch=batch,n=len(ix),unique_n=len(unique),gm_norm=gradient_norm(gm),gr_norm=gradient_norm(gr)))
    Gm=math.sqrt(np.mean([r['gm_norm']**2 for r in rows]));Gr=math.sqrt(np.mean([r['gr_norm']**2 for r in rows]))
    if not math.isfinite(Gm+Gr) or Gm<=0 or Gr<=0:raise FloatingPointError('Inapplicable zero/nonfinite calibration gradient')
    weight=RHO*Gm/Gr;effective=LAMBDA0/weight
    if not math.isfinite(weight+effective) or min(weight,effective)<=0:raise FloatingPointError('Invalid calibration scale')
    for batch,pos in enumerate(range(0,len(y),256)):
        ix=orders[0,pos:pos+256]
        unique=subsets['calibration_positions'][batch,:subsets['calibration_counts'][batch]]
        h,_=hidden_and_prediction(model,x[ix])
        weighted=weight*rank_regularizer(h,raw[ix],effective,unique)
        gw=torch.autograd.grad(weighted,params)
        rows[batch]['gweighted_norm']=gradient_norm(gw)
    Gw=math.sqrt(np.mean([r['gweighted_norm']**2 for r in rows]));ratio=Gw/Gm
    if not math.isclose(ratio,RHO,rel_tol=0,abs_tol=1e-6):raise FloatingPointError(f'Calibration actual ratio failed: {ratio}')
    assert state_sha(state_copy(model))==state_sha(initial) and all(p.grad is None for p in model.parameters())
    pd.DataFrame(rows).to_csv(arm/'calibration_batches.csv',index=False)
    record=dict(rho=RHO,lambda0=LAMBDA0,weight=weight,lambda_effective=effective,Gm=Gm,Gr=Gr,Gweighted=Gw,
        actual_ratio=ratio,initial_state_sha256=state_sha(initial),optimizer_updates=0,
        forward_calls=2*len(rows),autograd_grad_calls=3*len(rows),n_batches=len(rows),
        calibration_positions_sha256=a_sha(subsets['calibration_positions']),
        calibration_counts_sha256=a_sha(subsets['calibration_counts']),
        first_epoch_orders_sha256=a_sha(orders[0]),training_only=True,state_unchanged=True)
    record['seconds']=time.perf_counter()-started
    dump(arm/'calibration.json',record)
    event('calibration_complete',folder=str(arm),weight=weight,lambda_effective=effective,actual_ratio=ratio,optimizer_updates=0)
    return record


def checkpoint(model,opt,bundle,epoch,calibration):
    saved=prior.checkpoint(model,opt,bundle,METHOD,epoch)
    saved['ranksim']={key:calibration[key] for key in ('rho','lambda0','weight','lambda_effective')}
    return saved


def metrics(frame,pred):
    result=prior.prior.metrics(frame,pred)
    mask=(frame.PM25_lag1.to_numpy(float)>75)&(frame.PM25.to_numpy(float)<=75)
    error=pred[mask]-frame.PM25.to_numpy(float)[mask]
    result.update(n_transition_down=int(mask.sum()),rmse_transition_down=float(np.sqrt(np.mean(error**2))),
        mae_transition_down=float(abs(error).mean()),bias_transition_down=float(error.mean()))
    return result


def train_one(fold,stage,seed,bundle,choice=None):
    folder=bundle['folder']/f'seed_{seed}';folder.mkdir();old=bundle['old']/f'seed_{seed}'
    for name in ('shared_initial_state.pt','shared_orders.npz'):shutil.copy2(track(old/name),folder/name)
    initial=torch.load(folder/'shared_initial_state.pt',map_location='cpu',weights_only=True)
    with np.load(folder/'shared_orders.npz') as saved:orders=saved['epoch_permutations'].copy()
    assert orders.shape==(200,len(bundle['y']))
    subsets=make_subsets(orders,bundle['yraw'],seed);np.savez_compressed(folder/'rank_subsets.npz',**subsets)
    plan=dict(fold=fold,stage=stage,seed=seed,initial_state_sha256=state_sha(initial),orders_sha256=a_sha(orders),
        epoch_permutation_shape=list(orders.shape),rank_subset_sha256=sha(folder/'rank_subsets.npz'),
        training_subset_rng_seed=seed+270017,calibration_subset_rng_seed=seed+870017,
        exact_old_positive_MSE_initial_state_and_orders=True,method=METHOD,
        n_training_labels=len(bundle['yraw']),n_unique_training_labels=int(len(np.unique(bundle['yraw']))),
        mean_unique_per_batch=float(subsets['training_counts'].mean()))
    dump(folder/'shared_training_plan.json',plan)
    arm=folder/METHOD;arm.mkdir()
    if stage=='inner':(arm/'best').mkdir()
    else:(arm/'selected').mkdir();(arm/'fixed200').mkdir()
    model=PositiveEndpointMLP.from_state_dict(initial);model.train()
    calibration=calibrate(model,bundle,orders,subsets,arm,initial)
    optimizer=torch.optim.Adam(model.parameters(),**ADAM)
    x=torch.as_tensor(bundle['X'],dtype=torch.float64);y=torch.as_tensor(bundle['y'],dtype=torch.float64)
    raw=torch.as_tensor(bundle['yraw'],dtype=torch.float64)
    if stage=='inner':
        frame=bundle['validation']
        vx=torch.as_tensor((frame[NAMES].to_numpy(float)-bundle['arrays']['X_mean'])/bundle['arrays']['X_scale'],dtype=torch.float64)
    history=[];trajectories=[];best=np.inf;best_epoch=None;steps=0;start=time.perf_counter()
    event('training_started',fold=fold,stage=stage,seed=seed,method=METHOD,n_real=len(y),selected_epoch=choice)
    weight=calibration['weight'];effective=calibration['lambda_effective']
    for epoch,order in enumerate(orders,1):
        sum_mse=sum_rank=sum_total=0.
        for batch,pos in enumerate(range(0,len(order),256)):
            ix=order[pos:pos+256]
            unique=subsets['training_positions'][epoch-1,batch,:subsets['training_counts'][epoch-1,batch]]
            h,p=hidden_and_prediction(model,x[ix]);mse=(p-y[ix]).square().mean()
            r=rank_regularizer(h,raw[ix],effective,unique);loss=mse+weight*r
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite selected objective; no repair')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite training gradient')
            witness=None
            if steps==0:
                selected_h=h.detach()[torch.as_tensor(unique,dtype=torch.int64)]
                unit=torch.nn.functional.normalize(selected_h,p=2,dim=1,eps=1e-12)
                similarities=unit@unit.T
                label_values=raw[ix][torch.as_tensor(unique,dtype=torch.int64)]
                label_similarities=-torch.abs(label_values[:,None]-label_values[None,:])
                witness=dict(before=state_copy(model),batch_ids=torch.tensor(ix.copy()),unique_positions=torch.tensor(unique.copy()),
                    rank_positions=torch.tensor(unique.copy()),selected_cosine_similarities=similarities.clone(),
                    feature_ranks=rank_normalized(similarities).clone(),target_ranks=rank_normalized(label_similarities).clone(),
                    hidden_features=h.detach().clone(),normalized_predictions=p.detach().clone(),
                    mse=mse.detach().clone(),rank_regularizer=r.detach().clone(),objective=loss.detach().clone(),
                    mse_value=mse.detach().clone(),regularizer_unit_value=r.detach().clone(),
                    weighted_regularizer_value=(weight*r.detach()).clone(),
                    ranksim=dict(rho=RHO,weight=weight,lambda0=LAMBDA0,lambda_effective=effective),
                    gradients={n:p.grad.detach().clone() for n,p in model.named_parameters()},
                    optimizer_parameters=ADAM,method=METHOD,weight=weight,lambda_effective=effective)
            optimizer.step();steps+=1
            if any(not torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Nonfinite parameters')
            if witness is not None:
                witness['after']=state_copy(model)
                witness['adam_state']={n:{k:v.detach().clone() if isinstance(v,torch.Tensor) else v for k,v in optimizer.state[p].items()} for n,p in model.named_parameters()}
                torch.save(witness,arm/'first_update_witness.pt')
            sum_mse+=float(mse.detach())*len(ix);sum_rank+=float(r.detach())*len(ix);sum_total+=float(loss.detach())*len(ix)
        with torch.no_grad():
            fitted=model(x);fullmse=float((fitted-y).square().mean())
            row=dict(epoch=epoch,online_MSE=sum_mse/len(y),online_RankSim=sum_rank/len(y),
                online_total_objective=sum_total/len(y),train_normalized_MSE=fullmse,
                train_RMSE_raw=float(np.sqrt(fullmse)*bundle['reference']['y_span']),n_updates=steps)
            if stage=='inner':
                vp=model.raw_output(vx).numpy().copy();assert np.isfinite(vp).all() and (vp>=0).all()
                trajectories.append(vp);vm=metrics(frame,vp)
                for key in ('rmse_all','rmse_high','rmse_clean','rmse_high_rise','rmse_high_fall','rmse_transition_down'):
                    row['inner_'+key]=vm[key]
                if vm['rmse_all']<best:
                    best=vm['rmse_all'];best_epoch=epoch
                    torch.save(checkpoint(model,optimizer,bundle,epoch,calibration),arm/'best/model.pt')
            elif epoch==choice:
                torch.save(checkpoint(model,optimizer,bundle,epoch,calibration),arm/'selected/model.pt')
        history.append(row)
        if epoch%50==0:event('training_progress',fold=fold,stage=stage,seed=seed,method=METHOD,**row)
    pd.DataFrame(history).to_csv(arm/'training_history.csv',index=False)
    path=arm/('model.pt' if stage=='inner' else 'fixed200/model.pt')
    torch.save(checkpoint(model,optimizer,bundle,200,calibration),path)
    if stage=='inner':
        np.savez_compressed(arm/'validation_trajectory.npz',raw_predictions=np.stack(trajectories))
        assert best_epoch==int(np.argmin([r['inner_rmse_all'] for r in history]))+1
        row=history[best_epoch-1]
        DECISIONS.append(dict(fold=fold,seed=seed,method=METHOD,selected_epoch=best_epoch,
            **{k:v for k,v in row.items() if k.startswith('inner_')},
            best_checkpoint_sha256=sha(arm/'best/model.pt'),trajectory_sha256=sha(arm/'validation_trajectory.npz')))
        pd.DataFrame(DECISIONS).to_csv(OUT/'epoch_decisions.csv',index=False)
    record=dict(fold=fold,stage=stage,seed=seed,method=METHOD,status='completed',actual_new_fits=1,
        epochs_completed=200,optimizer_steps=steps,selected_epoch=best_epoch if stage=='inner' else choice,
        initial_state_sha256=state_sha(initial),orders_sha256=a_sha(orders),
        final_state_sha256=state_sha(state_copy(model)),final_checkpoint_sha256=sha(path),
        final_checkpoint_path=str(path),folder=str(arm),seconds=time.perf_counter()-start,
        calibration_weight=weight,lambda_effective=effective,initial_gradient_ratio=calibration['actual_ratio'],
        calibration_forward_calls=calibration['forward_calls'],calibration_autograd_grad_calls=calibration['autograd_grad_calls'],
        calibration_seconds=calibration['seconds'],
        calibration_optimizer_updates=0)
    if stage=='outer':record['selected_checkpoint_sha256']=sha(arm/'selected/model.pt')
    dump(arm/'fit_audit.json',record);FITS.append(record)
    pd.DataFrame(FITS).to_csv(OUT/'model_fit_counts.csv',index=False)
    event('training_complete',**record)


def evaluate(data):
    assert len(FITS)==18 and not METRICS and (OUT/'all_outer_training_complete_before_validation.json').is_file()
    for fold in FOLDS:
        frame=data.loc[data.date.gt(FOLDS[fold][0])&data.date.le(FOLDS[fold][1])].copy()
        for seed in SEEDS:
            for policy in ('selected','fixed200'):
                for method in ('MSE',METHOD):
                    if method=='MSE':
                        arm=OLD/f'fold_{fold}/outer/seed_{seed}/MSE'/policy
                        path=track(arm/'predictions.csv');old=pd.read_csv(path,float_precision='round_trip')
                        np.testing.assert_array_equal(pd.to_datetime(old.date).to_numpy(),frame.date.to_numpy())
                        np.testing.assert_array_equal(old.observed_pm25.to_numpy(),frame.PM25.to_numpy())
                        np.testing.assert_array_equal(old.observed_lag1.to_numpy(),frame.PM25_lag1.to_numpy())
                        pred=old.predicted_pm25.to_numpy(float)
                        epoch=int(torch.load(track(arm/'model.pt'),map_location='cpu',weights_only=True)['epochs_completed'])
                    else:
                        arm=OUT/f'fold_{fold}/outer/seed_{seed}'/method/policy
                        saved=torch.load(arm/'model.pt',map_location='cpu',weights_only=True)
                        model=PositiveEndpointMLP.from_state_dict(saved['model_state']);epoch=saved['epochs_completed']
                        pred=predict_raw(model,frame[NAMES].to_numpy(float),saved['X_mean'].numpy(),saved['X_scale'].numpy())
                        path=arm/'predictions.csv'
                        pd.DataFrame(dict(date=frame.date.to_numpy(),observed_pm25=frame.PM25.to_numpy(float),
                            observed_lag1=frame.PM25_lag1.to_numpy(float),predicted_pm25=pred)).to_csv(path,index=False)
                    METRICS.append(dict(fold=fold,seed=seed,method=method,policy=policy,epochs=epoch,
                        reused_old_reference=method=='MSE',prediction_path=str(path.resolve()),**metrics(frame,pred)))
        pd.DataFrame(METRICS).to_csv(OUT/'validation_metrics.csv',index=False)
        event('validation_fold_complete',fold=fold,evaluation_rows=len(METRICS))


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
    with threadpool_limits(limits=1):
        bundles={(fold,stage):load_bundle(fold,stage) for fold in FOLDS for stage in ('inner','outer')}
        shutil.copy2(track(OLD/'fold_stage_summary.csv'),OUT/'fold_stage_summary.csv')
        dump(OUT/'training_numeric_read_receipt.json',dict(training_inputs='exact copied prior own-prefix arrays only',
            new_source_csv_numeric_rows_read_before_fitting=0,current_fold_future_absent=True,
            training_maximum_date='2022-02-28',later_fold_training_may_contain_earlier_validation_dates=True))
        for fold in FOLDS:
            for seed in SEEDS:train_one(fold,'inner',seed,bundles[fold,'inner'])
        assert len(FITS)==9 and len(DECISIONS)==9 and not METRICS
        dump(OUT/'all_inner_decisions_frozen.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            inner_fits=9,outer_fits_so_far=0,outer_predictions_so_far=0,decisions=DECISIONS,
            decision_file_sha256=sha(OUT/'epoch_decisions.csv'),fit_counts_at_freeze=copy.deepcopy(FITS)))
        event('all_inner_decisions_frozen',inner_fits=9,outer_fits_so_far=0)
        choices={(r['fold'],r['seed']):r['selected_epoch'] for r in DECISIONS}
        for fold in FOLDS:
            for seed in SEEDS:train_one(fold,'outer',seed,bundles[fold,'outer'],choices[fold,seed])
        assert len(FITS)==18 and not METRICS
        states={str(p.resolve()):sha(p) for p in OUT.glob('fold_*/outer/seed_*/*/*/model.pt')};assert len(states)==18
        dump(OUT/'all_outer_training_complete_before_validation.json',dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            network_fits=18,inner_fits=9,outer_fits=9,outer_predictions_so_far=0,final_states=states,
            decisions_sha256=sha(OUT/'epoch_decisions.csv'),fit_counts_sha256=sha(OUT/'model_fit_counts.csv')))
        event('all_outer_training_complete_before_validation',actual_new_fits=18)
        track(SOURCE)
        data=prior.load_prefix(3106,'2023-08-31');evaluate(data)
    for path,digest in SOURCES.items():assert sha(path)==digest,path
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'run_complete.json',dict(completed=True,new_network_fits=18,inner_fits=9,outer_fits=9,
        new_GAN_fits=0,new_generated_rows=0,new_outer_checkpoint_evaluations=18,reused_old_reference_evaluations=18,
        evaluation_rows=len(METRICS),failed_networks=0,maximum_numeric_date='2023-08-31',
        source_files_checked=len(SOURCES),source_files_unchanged=True,no_adoption=True,exploratory=True,
        calibration_optimizer_updates=0,total_calibration_forward_calls=sum(r['calibration_forward_calls'] for r in FITS),
        total_calibration_autograd_grad_calls=sum(r['calibration_autograd_grad_calls'] for r in FITS)))
    event('experiment_complete',actual_new_fits=18,evaluation_rows=len(METRICS))


if __name__=='__main__':main()
