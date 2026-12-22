"""Fixed-budget MSE versus normalized EPL, without generation or EWT.

All eighteen networks finish training before validation predictions are made.
Each fold's training uses only its own prefix. No loss, epoch, scale or threshold is
chosen by validation performance. Previously reviewed periods are exploratory.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import ast
import hashlib
import json
import shutil
import time

import run_experiment as ex  # sklearn precedes torch on this workstation
import full_environment_gan as joint
import epl_loss_20261017 as loss_module
from epl_mlp_models_20261017 import EndpointMLP,predict_raw
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/epl_mlp_20261017'
SOURCE=ROOT/'data/supplied_data.csv'
OLD=ROOT/'outputs/class_consistency_20261013'
FOLDS={'main':('2022-02-28','2023-08-31'),
       'historical_2020':('2020-02-29','2021-02-28'),
       'historical_2021':('2021-02-28','2022-02-28')}
SEEDS=(42,2026,3407)
LOSSES=('MSE','EPL')
HISTORY=['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3',
         'PM25_past_mean7','PM25_past_std7']
NAMES=joint.PREDICTORS+HISTORY
EPOCHS=200
BATCH_SIZE=256
ADAM=dict(lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False)
SOURCES,FITS,METRICS={},[],[]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path=Path(path).resolve()
    digest=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==digest,path
    SOURCES[str(path)]=digest
    return path


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def a_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def state_copy(model):
    return {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}


def state_sha(state):
    digest=hashlib.sha256()
    for name,value in state.items():
        digest.update(name.encode('utf-8'))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def event(name,**fields):
    row=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),event=name,**fields)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)


def protocol():
    return dict(date='2026-10-17',experiment='fixed small-network loss-only ablation',
        folds=FOLDS,seeds=SEEDS,losses=LOSSES,feature_names=NAMES,
        model='26->64 ReLU->32 ReLU->1 unconstrained normalized scalar',
        dtype='float64',device='cpu',torch_threads=1,epochs=EPOCHS,batch_size=BATCH_SIZE,
        optimizer=dict(ADAM,name='Adam'),gradient_clipping=False,output_clipping=False,
        shared_initialization='PyTorch default Linear initialization, seed per fold; exact common initial state',
        shared_order='same saved numpy default_rng(seed+9617) epoch permutations in both losses',
        checkpoint_selection='fixed final epoch200; no early stopping, no best checkpoint',
        training_rows='all eligible real endpoints from frozen old cohort, weights one',
        X_scale='training eligible mean/std ddof0; zero std replaced by1, no clipping',
        y_scale='training eligible min/max to normalized target; no clipping of any target/output',
        EPL=dict(source='IJCAI2024 Eq4, loss-only adaptation, not full EWT/LSTM reproduction',
            source_url='https://www.ijcai.org/proceedings/2024/0568.pdf',
            code_url='https://raw.githubusercontent.com/Ldiper/EPL/main/EPL.ipynb',
            residual='e=normalized prediction-normalized target',
            normal='target_raw<gamma_raw: e^2',
            extreme_under='target_raw>=gamma_raw and e<0: expm1(-e)',
            extreme_over='target_raw>=gamma_raw and e>=0: expm1(e/2)',
            lambda_value=2.,lambda_note='fixed scalar-output adaptation, not a forecast-horizon claim',
            zero_residual_gradient='extreme right branch +0.5; ordinary zero',
            raw_gamma_rule='0-anchored exact10 bins through ceil(max/10)*10; first right-of-mode bin below mean count with previous bin at/above mean',
            gamma_is_engineering_adaptation=True,gamma_not_the_evaluation_threshold_75=True,
            gamma_no_crossing='record EPL not applicable; do not change to75 or a quantile',
            overflow='inactive exponential arguments zeroed; selected exponential nonfinite fails arm, no exponent clamp'),
        new_GAN_fits=0,new_generated_rows=0,expected_network_fits=18,
        no_wavelet_or_future_decomposition=True,no_new_physical_constraint=True,
        phase_classifier_or_mixing=False,regularization=False,
        stage_order='read each own-fold training prefix -> train all18 -> freeze completion manifest -> read known validation prefix for prediction -> predict all18',
        nested_folds='earlier-fold validation values legitimately occur in later-fold training; never used in their own fold training',
        numeric_data_cap='2023-08-31; initial training-only cap2022-02-28',
        task='same-day estimation with current environment and observed PM history through t-1',
        validation_history='rolling observed prior-day values, not free-running multi-day forecasts',
        reused_validation_is_exploratory=True,new_blind_test=False,
        imputation='user-specified final data; no independent certification of upstream CTGAN',
        no_model_adoption=True,
        decision='report all/clean/high, bias, errors and peaks; no high-only or best-seed selection',
        fixed_figure_seed=42,fixed_peak_window=['2023-01-05','2023-01-15'],
        limitations='same architecture/compute budget isolates this training intervention; optimization convergence and other architectures not exhaustively established')


def snapshot():
    folder=OUT/'code_snapshot';folder.mkdir()
    pending,seen=[Path(__file__).resolve()],set()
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


def load_prefix(nrows,last_date):
    data=pd.read_csv(track(SOURCE),nrows=nrows,float_precision='round_trip')
    data['date']=pd.to_datetime(data.Date.astype(str),format='%Y%m%d')
    assert len(data)==nrows and str(data.date.iloc[-1].date())==last_date
    assert data.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    data=ex.engineer(data)
    previous=data.PM25.shift(1)
    data['PM25_lag1']=previous;data['PM25_lag2']=data.PM25.shift(2);data['PM25_lag3']=data.PM25.shift(3)
    data['PM25_past_mean3']=previous.rolling(3,min_periods=3).mean()
    data['PM25_past_mean7']=previous.rolling(7,min_periods=7).mean()
    data['PM25_past_std7']=previous.rolling(7,min_periods=7).std(ddof=0)
    return data


def prepare_fold(data,fold,prep):
    folder=OUT/f'fold_{fold}';folder.mkdir()
    labels=pd.read_csv(track(OLD/f'fold_{fold}/eligible_training_clusters.csv'))
    ids=labels.endpoint_id.to_numpy(int)
    frame=data.iloc[ids].copy()
    assert len(frame)==prep['n_eligible'] and frame.date.le(FOLDS[fold][0]).all()
    np.testing.assert_array_equal(frame.date.to_numpy(),pd.to_datetime(labels.date).to_numpy())
    x,y=frame[NAMES].to_numpy(float),frame.PM25.to_numpy(float)
    assert x.shape==(len(y),26) and np.isfinite(x).all() and np.isfinite(y).all()
    reference=loss_module.fit_training_reference(y,bin_width=10.)
    xmean,xstd=x.mean(0),x.std(0,ddof=0)
    xscale=np.where(xstd==0,1.,xstd)
    xn=(x-xmean)/xscale
    yn=(y-reference['y_min'])/reference['y_span']
    np.savez_compressed(folder/'training_arrays.npz',X_raw=x,y_raw=y,X_normalized=xn,y_normalized=yn,
        endpoint_ids=ids,X_mean=xmean,X_std=xstd,X_scale=xscale,weights=np.ones(len(y)))
    audit=dict(fold=fold,n_real=len(y),n_train_prefix=prep['n_train'],train_end=FOLDS[fold][0],
        feature_names=NAMES,reference=reference,X_mean=xmean.tolist(),X_std=xstd.tolist(),X_scale=xscale.tolist(),
        X_raw_sha256=a_sha(x),y_raw_sha256=a_sha(y),X_normalized_sha256=a_sha(xn),y_normalized_sha256=a_sha(yn),
        constant_feature_names=[NAMES[i] for i in np.flatnonzero(xstd==0)],
        maximum_history_date=str((frame.date-pd.Timedelta(days=1)).max().date()),
        gamma_applies_to_training_target_only=True,validation_seen_for_reference=False)
    dump(folder/'training_reference.json',audit)
    return dict(folder=folder,X=xn,y=yn,xraw=x,yraw=y,reference=reference,audit=audit)


def objective(pred,target,kind,reference):
    if kind=='MSE':return (pred-target).square().mean()
    return loss_module.epl_mean(pred,target,reference['gamma_normalized'],lam=2.)


def train_pair(fold,seed,bundle):
    folder=bundle['folder']/f'seed_{seed}';folder.mkdir()
    torch.manual_seed(seed)
    model=EndpointMLP().double()
    initial=state_copy(model)
    torch.save(initial,folder/'shared_initial_state.pt')
    rng=np.random.default_rng(seed+9617)
    orders=np.stack([rng.permutation(len(bundle['y'])).astype(np.int64) for _ in range(EPOCHS)])
    np.savez_compressed(folder/'shared_orders.npz',epoch_permutations=orders)
    pair_receipt=dict(fold=fold,seed=seed,initial_state_sha256=state_sha(initial),
        orders_sha256=a_sha(orders),epoch_permutation_shape=list(orders.shape),
        first_batch_ids=orders[0,:BATCH_SIZE].tolist(),losses=list(LOSSES),
        initialization='PyTorch default Linear layers; exact copied initial state')
    dump(folder/'shared_training_plan.json',pair_receipt)
    x=torch.as_tensor(bundle['X'],dtype=torch.float64)
    y=torch.as_tensor(bundle['y'],dtype=torch.float64)
    for kind in LOSSES:
        arm=folder/kind;arm.mkdir()
        model=EndpointMLP().double();model.load_state_dict(initial)
        assert state_sha(state_copy(model))==pair_receipt['initial_state_sha256']
        optimizer=torch.optim.Adam(model.parameters(),**ADAM)
        history=[];start=time.perf_counter();status='completed';failure=None;steps=0
        event('training_started',fold=fold,seed=seed,loss=kind,n_real=len(y))
        try:
            for epoch,order in enumerate(orders,1):
                batch_loss_sum=0.
                for pos in range(0,len(order),BATCH_SIZE):
                    ids=order[pos:pos+BATCH_SIZE]
                    prediction=model(x[ids])
                    loss=objective(prediction,y[ids],kind,bundle['reference'])
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite selected training objective')
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    if any(not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                        raise FloatingPointError('Nonfinite gradient; no clipping/repair')
                    witness=None
                    if steps==0:
                        witness=dict(before=state_copy(model),batch_ids=torch.tensor(ids.copy()),
                            normalized_predictions=prediction.detach().clone(),objective=loss.detach().clone(),
                            gradients={name:p.grad.detach().clone() for name,p in model.named_parameters()},
                            optimizer_parameters=ADAM,loss=kind)
                    optimizer.step();steps+=1
                    if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
                        raise FloatingPointError('Nonfinite model parameter; no repair')
                    if witness is not None:
                        witness['after']=state_copy(model)
                        witness['adam_state']={name:{k:v.detach().clone() if isinstance(v,torch.Tensor) else v
                            for k,v in optimizer.state[p].items()} for name,p in model.named_parameters()}
                        torch.save(witness,arm/'first_update_witness.pt')
                    batch_loss_sum+=float(loss.detach())*len(ids)
                with torch.no_grad():
                    fitted=model(x)
                    empirical=objective(fitted,y,kind,bundle['reference'])
                    mse=float((fitted-y).square().mean())
                    raw_rmse=float(np.sqrt(mse)*bundle['reference']['y_span'])
                history.append(dict(epoch=epoch,online_batch_objective=batch_loss_sum/len(y),
                    endpoint_objective=float(empirical),train_normalized_MSE=mse,train_RMSE_raw=raw_rmse,
                    n_updates=steps))
                if epoch%50==0:
                    event('training_progress',fold=fold,seed=seed,loss=kind,epoch=epoch,train_RMSE_raw=raw_rmse)
        except FloatingPointError as error:
            status='numerical_failure';failure=str(error)
        pd.DataFrame(history).to_csv(arm/'training_history.csv',index=False)
        state=state_copy(model)
        torch.save(dict(model_state=state,optimizer_state=optimizer.state_dict(),
            architecture=[26,64,32,1],loss=kind,reference=bundle['reference'],
            X_mean=torch.tensor(bundle['audit']['X_mean'],dtype=torch.float64),
            X_scale=torch.tensor(bundle['audit']['X_scale'],dtype=torch.float64),
            epochs_completed=len(history),feature_names=NAMES,dtype='float64',status=status),arm/'model.pt')
        record=dict(fold=fold,seed=seed,loss=kind,status=status,failure=failure,
            actual_new_fits=1,epochs_completed=len(history),optimizer_steps=steps,
            final_state_sha256=state_sha(state),initial_state_sha256=pair_receipt['initial_state_sha256'],
            orders_sha256=pair_receipt['orders_sha256'],folder=str(arm),seconds=time.perf_counter()-start,
            n_real=len(y),n_generated=0,selected_epoch=EPOCHS if status=='completed' else None)
        FITS.append(record);dump(arm/'fit_audit.json',record)
        pd.DataFrame(FITS).to_csv(OUT/'model_fit_counts.csv',index=False)
        event('training_finished',fold=fold,seed=seed,loss=kind,status=status,epochs_completed=len(history))


def metrics(frame,pred):
    y=frame.PM25.to_numpy(float);error=pred-y
    high,clean=y>75,y<=75
    delta=y-frame.PM25_lag1.to_numpy(float)
    result=dict(n=len(y),rmse_all=float(np.sqrt(np.mean(error**2))),mae=float(abs(error).mean()),
        r2=float(r2_score(y,pred)),false_alarm_count=int(((pred>75)&clean).sum()),
        missed_high_count=int(((pred<=75)&high).sum()),n_negative_prediction=int((pred<0).sum()))
    for name,mask in [('high',high),('clean',clean),('gt115',y>115),('gt150',y>150),
                       ('high_rise',high&(delta>0)),('high_fall',high&(delta<0))]:
        e=error[mask];result['n_'+name]=int(mask.sum())
        for key,value in [('rmse',np.sqrt(np.mean(e**2)) if len(e) else None),
                           ('mae',abs(e).mean() if len(e) else None),('bias',e.mean() if len(e) else None)]:
            result[key+'_'+name]=float(value) if value is not None else None
    result['below_fraction_high']=float((error[high]<0).mean())
    peak,maximum=int(y.argmax()),int(pred.argmax())
    result.update(peak_date=str(frame.date.iloc[peak].date()),peak_observed=float(y[peak]),
        peak_prediction=float(pred[peak]),maximum_prediction=float(pred[maximum]),
        maximum_prediction_date=str(frame.date.iloc[maximum].date()),
        global_peak_date_offset_days=int((frame.date.iloc[maximum]-frame.date.iloc[peak]).days))
    return result


def evaluate(data):
    frozen=json.loads((OUT/'all_training_complete_before_validation.json').read_text(encoding='utf-8'))
    assert frozen['network_fits']==18 and not METRICS
    for rec in FITS:
        if rec['status']!='completed':continue
        fold,seed,kind=rec['fold'],rec['seed'],rec['loss']
        frame=data.loc[data.date.gt(FOLDS[fold][0])&data.date.le(FOLDS[fold][1])].copy()
        folder=Path(rec['folder']);saved=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
        model=EndpointMLP().double();model.load_state_dict(saved['model_state']);model.eval()
        assert state_sha(state_copy(model))==rec['final_state_sha256']
        reference=saved['reference']
        pred=predict_raw(model,frame[NAMES].to_numpy(float),saved['X_mean'].numpy(),saved['X_scale'].numpy(),
            reference['y_min'],reference['y_span'])
        pd.DataFrame(dict(date=frame.date.to_numpy(),observed_pm25=frame.PM25.to_numpy(float),
            observed_lag1=frame.PM25_lag1.to_numpy(float),predicted_pm25=pred)).to_csv(folder/'predictions.csv',index=False)
        METRICS.append(dict(fold=fold,seed=seed,loss=kind,epochs=rec['epochs_completed'],
            gamma_raw=reference['gamma_raw'],gamma_normalized=reference['gamma_normalized'],**metrics(frame,pred)))
        pd.DataFrame(METRICS).to_csv(OUT/'validation_metrics.csv',index=False)
        event('validation_complete',fold=fold,seed=seed,loss=kind,
            rmse_all=METRICS[-1]['rmse_all'],rmse_high=METRICS[-1]['rmse_high'])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--print-protocol',action='store_true')
    args=parser.parse_args()
    if args.print_protocol:print(json.dumps(protocol(),ensure_ascii=False,indent=2));return
    if not args.run:parser.error('Explicit --run required.')
    if OUT.exists():raise FileExistsError('Fresh output required; no overwriting or hidden restart.')
    OUT.mkdir(parents=True);dump(OUT/'protocol_before_training.json',protocol());snapshot()
    preps={f:js(OLD/f'fold_{f}/fold_preprocessing.json') for f in FOLDS}
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    dump(OUT/'runtime.json',dict(torch_version=str(torch.__version__),numpy_version=np.__version__,
        pandas_version=pd.__version__,device='cpu',dtype='float64',torch_threads=1))
    with threadpool_limits(limits=1):
        bundles={}
        reads=[]
        for fold in FOLDS:
            training_data=load_prefix(preps[fold]['n_train'],FOLDS[fold][0])
            bundles[fold]=prepare_fold(training_data,fold,preps[fold])
            reads.append(dict(fold=fold,nrows=len(training_data),last_date=FOLDS[fold][0],
                own_fold_validation_rows_in_training_input=False))
        dump(OUT/'training_numeric_read_receipt.json',dict(reads=reads,
            later_training_folds_may_contain_earlier_validation_dates=True,
            current_fold_future_rows_never_used_for_training=True))
        for fold in FOLDS:
            for seed in SEEDS:train_pair(fold,seed,bundles[fold])
        assert len(FITS)==18 and not METRICS
        dump(OUT/'all_training_complete_before_validation.json',dict(network_fits=len(FITS),
            completed=sum(r['status']=='completed' for r in FITS),validation_predictions_so_far=0,
            each_fold_own_prefix_only=True,training_maximum_numeric_date='2022-02-28',
            fit_counts_sha256=sha(OUT/'model_fit_counts.csv'),final_states={str(Path(r['folder'])/'model.pt'):sha(Path(r['folder'])/'model.pt') for r in FITS}))
        event('all_training_complete_before_validation',actual_fits=18)
        validation_data=load_prefix(max(p['n_train']+p['n_validation'] for p in preps.values()),'2023-08-31')
        evaluate(validation_data)
    for path,digest in SOURCES.items():assert sha(path)==digest,path
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'run_complete.json',dict(completed=True,new_network_fits=len(FITS),new_GAN_fits=0,
        successful_networks=len(METRICS),failed_networks=sum(r['status']!='completed' for r in FITS),
        prediction_rows=len(METRICS),epochs=EPOCHS,all_training_before_validation=True,
        maximum_numeric_date='2023-08-31',no_adoption=True,exploratory=True,
        source_files_checked=len(SOURCES),source_files_unchanged=True))
    event('experiment_complete',actual_fits=len(FITS),prediction_rows=len(METRICS))


if __name__=='__main__':main()
