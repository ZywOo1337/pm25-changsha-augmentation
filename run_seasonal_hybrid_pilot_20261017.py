"""Frozen six-arm INNER-only feasibility pilot. No outer-period evaluation."""
from __future__ import annotations
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import run_experiment as ex  # compatible sklearn/OpenMP runtime before torch
import full_environment_gan as joint
from optimization_utils import allocate_with_caps
from positive_endpoint_models_20261017 import PositiveEndpointMLP
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/seasonal_hybrid_pilot_20261017'
OLD = ROOT/'outputs/positive_temporal_20261017/fold_main/inner'
SEEDS = [42, 2026, 3407]
ARMS = ['A','B','C','D','E','F']
GAN_ARMS = ['C','D','E','F']
PRIMITIVES = joint.PRIMITIVES
FULL = joint.FULL_NAMES
ENV = joint.PREDICTORS
HISTORY = ['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
NAMES = ENV+HISTORY
EPOCHS = 200
BATCH = 256
WEIGHT = .25
ADAM = dict(lr=.001, betas=(.9,.999), eps=1e-8, weight_decay=0., foreach=False)
AP_CFG = dict(correlation_threshold=.3, vif_threshold=10., ap_preference_quantile=.1,
              ap_damping=.9, ap_max_iter=500, ap_convergence_iter=30, imbalance_threshold=.6)
GAN_CFG = dict(warmup_epochs=20, adversarial_epochs=80, batch_size=256, critic_steps=3,
               hidden_size=64, class_embedding_dim=8, critic_hidden=[64,64,32], noise_dim=8, dropout=.1,
               learning_rate=.0002, adam_betas=[.5,.9], gradient_penalty=10., reconstruction_weight=2.,
               moment_weight=5., physics_weight=.2, peak_weight=.2,
               covariance_tolerance=.01, torch_threads=1, positive_beta=20., gradient_clip_norm=10.)
SOURCES = {}


def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def track(path):
    p=Path(path).resolve(); digest=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==digest
    SOURCES[str(p)]=digest
    return p
def event(name, **kw):
    row=dict(time=now(), event=name)
    row.update(kw)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (OUT/'progress.jsonl').open('a', encoding='utf-8') as f:f.write(json.dumps(row, ensure_ascii=False)+'\n')
def state(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def state_sha(values):
    h=hashlib.sha256()
    for k,v in sorted(values.items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def protocol():
    return dict(version='seasonal_hybrid_inner_pilot_v1', client_date='2026-10-17',
        fit_start='2015-03-01', fit_end='2021-02-21', inner_validation=['2021-03-01','2022-02-28'],
        gap_days=7, seeds=SEEDS, arms=ARMS, GAN_arms=GAN_ARMS,
        first_stage='fixed main inner prefix ONLY; no outer training/evaluation in this script',
        planned_GAN_fits=12, planned_MLP_fits=18, GAN_workers=2, GAN=GAN_CFG,
        input_names=NAMES, predictor='shared real-only-scaler positive64/32MLP MSE200epochs',
        predictor_optimizer={**ADAM,'betas':list(ADAM['betas'])}, real_orders='byte-copied old MSE inner200permutations',
        predictor_batch='same real256 batches; each109synthetic permutation divided across9real batches',
        objective='(sum(real normalized errors^2)+.25*sum(aux errors^2))/(n_real_batch+.25*n_aux_batch)',
        real_only_objective='mean(real normalized errors^2)',
        synthetic_ratio=.05, synthetic_total='ceil(.05*n_eligible_real)', synthetic_weight=WEIGHT,
        quotas='capped inverse count, cap3*N_i, exact integer total; same B-F',
        AP=AP_CFG, bridge_AP_features=ENV, original_selected_AP_recorded_separately=True,
        source_plan='same requestedAP and native real context per slot B-F; no context switching',
        season='two target-date one-hot Oct-Mar/Apr-Sep; G+critic only E/F; C/D zeros same dimensions',
        candidate_trials_per_slot=64, candidate_noise='same saved seed-specific noise bank C-F',
        generation='eval/dropoutoff, all64evaluated, first accepted index; no DI/RI sign gate',
        acceptance=['finite','domains','WS/DI/RI identities','PM<=own real train maximum',
                    'requested AP match','global training endpoint-minus-context envelope'],
        envelope='log1pPM difference; raw other20; own training min/max +/-1e-6*max(abs bounds,range,1)',
        qualification='all109slots required; no fallback/no partial pool training/no favorable survivor averaging',
        peak='soft penalty during all C-F GAN training; hard acceptance only, predictor has no upper cap',
        physics='D/F only global natural-batch train-std normalized DI-positive/RI-negative covariance hinges',
        physics_not='not a per-row chemical law; RI is NO2+MDA8 proxy; no new causal process certified',
        selected='first exact argmin inner whole365RMSE over epochs1..200', fixed200='secondary only',
        event='consecutive observed>75 runs including singletons; observed-peak amplitude evaluated all runs; predicted>75 runs matched one-to-one with +/-1day overlap, missing separate',
        screening_gate='F qualified3/3; all3seeds highRMSE lower AND all/clean/transition RMSE no greater than A; event-peak amplitude RMSE lower and no increase unmatched-true events or matched peak-time absolute error sum in each seed; all based selected only',
        gate_is_not='not significance, not independent validation, no automatic adoption or outer launch',
        no_RankSim=True, no_predictor_season_feature=True, no_new_outer_numeric_rows=True,
        upstream_imputation_independence_unverified=True, exploratory=True)


def prepare():
    if (OUT/'training_started.json').exists():raise RuntimeError('Training sources frozen; cannot prepare again')
    OUT.mkdir(parents=True, exist_ok=True)
    ref=read(track(OLD/'training_reference.json'))
    split=read(track(OLD/'split.json'))
    assert ref['train_end']=='2021-02-21' and ref['feature_names']==NAMES
    with np.load(track(OLD/'training_arrays.npz'), allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    n=len(a['y_raw']);n_prefix=int(a['endpoint_ids'][-1])+1
    assert n==2178 and n_prefix==2185 and np.array_equal(a['endpoint_ids'],np.arange(7,n_prefix))
    src=track(ROOT/'data/supplied_data.csv')
    data=pd.read_csv(src, nrows=n_prefix, float_precision='round_trip')
    data['date']=pd.to_datetime(data.Date.astype(str), format='%Y%m%d')
    assert len(data)==n_prefix and str(data.date.iloc[-1].date())=='2021-02-21'
    assert data.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    data=ex.engineer(data)
    previous=data.PM25.shift(1)
    for lag in [1,2,3]:data[f'PM25_lag{lag}']=data.PM25.shift(lag)
    data['PM25_past_mean3']=previous.rolling(3,min_periods=3).mean()
    data['PM25_past_mean7']=previous.rolling(7,min_periods=7).mean()
    data['PM25_past_std7']=previous.rolling(7,min_periods=7).std(ddof=0)
    eligible=data.iloc[7:].copy().reset_index(drop=True)
    np.testing.assert_array_equal(eligible[NAMES].to_numpy(float),a['X_raw'])
    np.testing.assert_array_equal(eligible.PM25.to_numpy(float),a['y_raw'])
    np.savez_compressed(OUT/'training_arrays.npz',**a,dates=eligible.date.dt.strftime('%Y-%m-%d').to_numpy(dtype='U10'))
    dump(OUT/'training_reference.json',ref);dump(OUT/'split.json',split)
    shutil.copyfile(track(OLD/'validation_arrays.npz'),OUT/'validation_arrays.npz')
    labels,counts,centers,info=ex.cluster_training(eligible,ENV,AP_CFG)
    selected,selection=ex.fit_feature_selection(data[FULL+['date']],AP_CFG)
    original_labels,original_counts,original_centers,original_info=ex.cluster_training(data,selected,AP_CFG)
    dump(OUT/'AP_bridge.json',dict(**info,features=ENV,eligible_only=True))
    dump(OUT/'AP_patent_reference.json',dict(selection=selection,clustering=original_info,
        fit_scope='same own inner raw prefix; original selected-feature AP and B threshold only; no GAN architecture reproduction',
        original_rule_output='augment' if original_info['expansion_triggered'] else 'no_augmentation'))
    centers.to_csv(OUT/'cluster_centers.csv',index=False)
    pd.DataFrame(dict(endpoint_id=a['endpoint_ids'],date=eligible.date,cluster=labels)).to_csv(OUT/'eligible_training_clusters.csv',index=False)
    minimum=eligible[FULL].min().to_numpy(float);span=np.maximum(np.ptp(eligible[FULL].to_numpy(float),axis=0),1e-8)
    train_full=eligible[FULL].to_numpy(float)
    raw_full=data[FULL].to_numpy(float)
    context_raw=np.stack([data.iloc[i-7:i][PRIMITIVES].to_numpy(float) for i in a['endpoint_ids']])
    context=((context_raw-minimum[:18])/span[:18]).astype(np.float32)
    real=((train_full-minimum)/span).astype(np.float32)
    seasons=np.column_stack([eligible.date.dt.month.isin([10,11,12,1,2,3]),eligible.date.dt.month.isin([4,5,6,7,8,9])]).astype(np.float32)
    means=np.stack([real[labels==i,:18].mean(0) for i in range(len(counts))])
    prev=raw_full[a['endpoint_ids']-1]
    change=train_full-prev;change[:,0]=np.log1p(train_full[:,0])-np.log1p(prev[:,0])
    bounds_lo=change.min(0);bounds_hi=change.max(0)
    tolerance=1e-6*np.maximum.reduce([abs(bounds_lo),abs(bounds_hi),bounds_hi-bounds_lo,np.ones(21)])
    total=int(np.ceil(.05*n));quotas=allocate_with_caps(counts,total,exponent=1.,cap_multiplier=3.)
    metadata=dict(train_start='2015-03-01',train_end='2021-02-21',maximum_context_date='2021-02-20',
        n_real=n,n_train_prefix=n_prefix,maximum=float(eligible.PM25.max()),primitive_names=PRIMITIVES,full_names=FULL,
        quotas=quotas.tolist(),n_requested=total,season_counts=seasons.sum(0).tolist(),
        no_validation_numeric_rows_read_during_prepare=True)
    dump(OUT/'gan_metadata.json',metadata)
    np.savez_compressed(OUT/'gan_training_bundle.npz',context=context,real=real,labels=labels,seasons=seasons,
        minimum=minimum,span=span,class_means=means,context_raw=context_raw,previous_full=prev,
        train_full=train_full,bounds_lo=bounds_lo,bounds_hi=bounds_hi,tolerance=tolerance,quotas=quotas)
    high=data.PM25.gt(75);run_id=(high&~high.shift(1,fill_value=False)).cumsum().where(high,-1).to_numpy()
    for seed in SEEDS:
        folder=OUT/f'shared/seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
        initial=track(OLD/f'seed_{seed}/shared_initial_state.pt')
        shutil.copyfile(initial,folder/'predictor_initial.pt')
        with np.load(track(OLD/f'seed_{seed}/shared_orders.npz')) as z:orders=z['epoch_permutations'].copy()
        assert orders.shape==(200,n)
        rng=np.random.default_rng(seed+811)
        chosen=np.concatenate([rng.choice(np.flatnonzero(labels==c),int(q),replace=True) for c,q in enumerate(quotas) if q])
        noise=np.random.default_rng(seed+190017).standard_normal((total,64,8)).astype(np.float32)
        auxrng=np.random.default_rng(seed+170017)
        auxorders=np.stack([auxrng.permutation(total) for _ in range(200)])
        np.savez_compressed(folder/'training_plan.npz',real_orders=orders,aux_orders=auxorders)
        np.savez_compressed(folder/'candidate_plan.npz',source_positions=chosen,context_ids=a['endpoint_ids'][chosen],
            requested_AP=labels[chosen],seasons=seasons[chosen],noise=noise,source_high_run=run_id[a['endpoint_ids'][chosen]])
    track(Path(__file__).resolve())
    for name in ['run_experiment.py','physics.py','optimization_utils.py','full_environment_gan.py','positive_endpoint_models_20261017.py']:
        track(ROOT/name)
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    event('prepared',n_real=n,n_requested=total,AP_clusters=len(counts),bridge_B=info['B'],
          original_selected_B=original_info['B'],original_rule_trigger=original_info['expansion_triggered'])


def load_gan_bundle():
    with np.load(OUT/'gan_training_bundle.npz',allow_pickle=False) as z:bundle={k:z[k].copy() for k in z.files}
    meta=read(OUT/'gan_metadata.json')
    bundle.update(maximum=meta['maximum'],primitive_names=PRIMITIVES,full_names=FULL,metadata=meta)
    return bundle


def gan_worker(arm,seed):
    import seasonal_conditional_gan_20261017 as module
    bundle=load_gan_bundle()
    folder=OUT/f'gan/seed_{seed}/arm_{arm}'
    folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    try:
        result=module.train_generator(bundle,season_on=arm in ['E','F'],physics_on=arm in ['D','F'],
            seed=seed,out=folder,config=GAN_CFG)
        record=dict(result)
        record.update(fit_type='GAN',seed=seed,arm=arm,status='completed',actual_new_fits=1,
                      folder=str(folder),seconds=time.perf_counter()-start)
        return record
    except Exception as exc:
        record=dict(fit_type='GAN',seed=seed,arm=arm,status='failed',actual_new_fits=1,
                    folder=str(folder),seconds=time.perf_counter()-start,error=repr(exc))
        dump(folder/'failure.json',record)
        return record


def identity_domain(raw):
    finite=np.isfinite(raw).all(1)
    pos={n:i for i,n in enumerate(FULL)}
    ok=finite.copy()
    for name in ['PM25','MDA8','NO2','BLH','SLP','SSR','T2m','TP']:ok&=raw[:,pos[name]]>=0
    ok&=(raw[:,pos['RH']]>=0)&(raw[:,pos['RH']]<=100)&(raw[:,pos['TCC']]>=0)&(raw[:,pos['TCC']]<=1)
    ws=np.hypot(raw[:,pos['U10']],raw[:,pos['V10']])
    di=raw[:,pos['BLH']]*ws;ri=raw[:,pos['NO2']]+raw[:,pos['MDA8']]
    identities=np.isclose(raw[:,pos['WS']],ws,rtol=2e-6,atol=1e-5)&np.isclose(raw[:,pos['DI']],di,rtol=2e-6,atol=.02)&np.isclose(raw[:,pos['RI_proxy']],ri,rtol=2e-6,atol=.001)
    return finite,ok,identities


def generate_all(fits):
    import seasonal_conditional_gan_20261017 as module
    bundle=load_gan_bundle();info=read(OUT/'AP_bridge.json');centers=pd.read_csv(OUT/'cluster_centers.csv',float_precision='round_trip')
    n=read(OUT/'gan_metadata.json')['n_requested'];maximum=bundle['maximum'];rows=[]
    lookup={(x['seed'],x['arm']):x for x in fits if x['fit_type']=='GAN'}
    for seed in SEEDS:
        with np.load(OUT/f'shared/seed_{seed}/candidate_plan.npz') as z:plan={k:z[k].copy() for k in z.files}
        for arm in ['B']+GAN_ARMS:
            folder=OUT/f'generation/seed_{seed}/arm_{arm}';folder.mkdir(parents=True,exist_ok=True)
            if arm!='B' and lookup[(seed,arm)]['status']!='completed':
                row=dict(seed=seed,arm=arm,n_requested=n,n_accepted=0,quota_complete=False,qualified=False,reason='GAN_training_failed')
                dump(folder/'quality.json',row);rows.append(row);continue
            positions=plan['source_positions'];trials=1 if arm=='B' else 64
            repeated=np.repeat(positions,trials)
            if arm=='B':raw=bundle['train_full'][positions].copy()
            else:
                g,mapping=module.restore_generator(lookup[(seed,arm)]['model_path']);g.eval();mapping.eval()
                values=[]
                for lo in range(0,len(repeated),256):
                    sel=repeated[lo:lo+256]
                    with torch.no_grad():
                        latent=g(torch.tensor(bundle['context'][sel],dtype=torch.float32),
                            torch.tensor(plan['noise'].reshape(-1,8)[lo:lo+256],dtype=torch.float32),
                            torch.tensor(bundle['labels'][sel],dtype=torch.long),
                            torch.tensor(bundle['seasons'][sel],dtype=torch.float32))
                        _,part=mapping(latent)
                    values.append(part.numpy().astype(np.float64))
                raw=np.concatenate(values)
            finite,domain,identities=identity_domain(raw)
            peak=raw[:,0]<=maximum
            inferred=np.full(len(raw),-1,dtype=np.int64)
            if finite.any():inferred[finite]=ex.classify_generated(pd.DataFrame(raw[finite],columns=FULL),ENV,centers,info)
            requested=np.repeat(plan['requested_AP'],trials);ap=inferred==requested
            prev=bundle['previous_full'][repeated]
            change=raw-prev
            change[:,0]=np.log1p(np.maximum(raw[:,0],0))-np.log1p(prev[:,0])
            history=((change>=bundle['bounds_lo']-bundle['tolerance'])&(change<=bundle['bounds_hi']+bundle['tolerance'])).all(1)
            accepted=finite&domain&identities&peak&ap&history
            matrix=accepted.reshape(n,trials);chosen=np.where(matrix.any(1),matrix.argmax(1),-1)
            valid=chosen>=0;indices=np.flatnonzero(valid)*trials+chosen[valid]
            result=raw[indices];source=positions[valid]
            with np.load(OUT/'training_arrays.npz') as z:history_x=z['X_raw'][source,-6:].copy()
            x=np.concatenate([result[:,1:],history_x],axis=1)
            np.savez_compressed(folder/'candidate_audit.npz',raw=raw,source_positions=repeated,inferred_AP=inferred,
                finite=finite,domain=domain,identities=identities,peak=peak,AP=ap,history=history,accepted=accepted,chosen_trial=chosen)
            np.savez_compressed(folder/'accepted.npz',full_raw=result,X_raw=x,y_raw=result[:,0],
                source_positions=source,context_ids=plan['context_ids'][valid],requested_AP=plan['requested_AP'][valid],
                chosen_trial=chosen[valid],source_high_run=plan['source_high_run'][valid])
            table=pd.DataFrame(result,columns=FULL)
            table['context_id']=plan['context_ids'][valid];table['requested_AP']=plan['requested_AP'][valid]
            table['chosen_trial']=chosen[valid];table['source_high_run']=plan['source_high_run'][valid]
            table.to_csv(folder/'generated.csv',index=False)
            def cor(j):return float(np.corrcoef(result[:,0],result[:,j])[0,1]) if len(result)>2 and np.std(result[:,0])>0 and np.std(result[:,j])>0 else None
            row=dict(seed=seed,arm=arm,n_requested=n,n_accepted=int(valid.sum()),quota_complete=bool(valid.all()),
                qualified=bool(valid.all()),reason='complete' if valid.all() else 'fixed_slot_candidate_budget_exhausted',
                candidates=len(raw),peak_rejections=int((~peak).sum()),AP_rejections=int((~ap).sum()),history_rejections=int((~history).sum()),
                corr_pm_DI=cor(19),corr_pm_RI=cor(20),generated_peak=float(result[:,0].max()) if len(result) else None,
                n_high=int((result[:,0]>75).sum()),n_gt150=int((result[:,0]>150).sum()),
                unique_source_contexts=int(len(np.unique(source))),effective_aux_weight=float(WEIGHT*len(source)),
                no_DI_RI_sign_filter=True,maximum_source_context_date='2021-02-20')
            dump(folder/'quality.json',row);rows.append(row)
            event('generation_completed',**row)
    pd.DataFrame(rows).to_csv(OUT/'generation_summary.csv',index=False)
    dump(OUT/'all_generation_frozen.json',dict(time=now(),rows=len(rows),all_candidates_before_predictor_validation=True,
        files={str(p):sha(p) for p in (OUT/'generation').rglob('*') if p.is_file()}))
    return rows


def runs(mask):
    flag=np.asarray(mask,bool);starts=np.flatnonzero(flag&~np.r_[False,flag[:-1]])
    ends=np.flatnonzero(flag&~np.r_[flag[1:],False])
    return list(zip(starts.tolist(),ends.tolist()))


def event_metrics(dates,y,pred,seed,arm,policy):
    observed=runs(y>75);forecast=runs(pred>75)
    truth_peaks=[lo+int(np.argmax(y[lo:hi+1])) for lo,hi in observed]
    pred_peaks=[lo+int(np.argmax(pred[lo:hi+1])) for lo,hi in forecast]
    n,m=len(observed),len(forecast)
    cost=np.full((n,m+n),1e9)
    for i,(lo,hi) in enumerate(observed):
        for j,(pl,ph) in enumerate(forecast):
            if ph>=max(0,lo-1) and pl<=min(len(y)-1,hi+1):
                cost[i,j]=abs(pred_peaks[j]-truth_peaks[i])+j*1e-7
        cost[i,m+i]=10000.
    matches={i:j for i,j in zip(*linear_sum_assignment(cost)) if j<m and cost[i,j]<10000}
    rows=[];offsets=[]
    for i,((lo,hi),peak) in enumerate(zip(observed,truth_peaks)):
        match=matches.get(i);ppeak=pred_peaks[match] if match is not None else None
        offset=int(ppeak-peak) if ppeak is not None else None
        if offset is not None:offsets.append(abs(offset))
        rows.append(dict(seed=seed,arm=arm,policy=policy,event_id=i,
            observed_start=str(dates[lo]),observed_end=str(dates[hi]),observed_peak_date=str(dates[peak]),
            observed_peak=float(y[peak]),prediction_at_observed_peak=float(pred[peak]),
            amplitude_error_at_observed_peak=float(pred[peak]-y[peak]),matched=match is not None,
            predicted_event_id=match,predicted_peak_date=str(dates[ppeak]) if ppeak is not None else None,
            predicted_peak=float(pred[ppeak]) if ppeak is not None else None,peak_offset_days=offset))
    amp=np.array([r['amplitude_error_at_observed_peak'] for r in rows])
    return rows,dict(n_observed_events=n,n_predicted_events=m,n_matched_events=len(matches),
        n_missed_events=n-len(matches),n_false_predicted_events=m-len(matches),
        event_peak_amplitude_rmse=float(np.sqrt(np.mean(amp**2))) if n else None,
        matched_peak_time_absolute_error_sum=int(sum(offsets)),
        matched_peak_time_mae=float(np.mean(offsets)) if offsets else None)


def metrics(dates,y,lag,pred):
    error=pred-y;high=y>75;clean=~high;delta=y-lag
    result=dict(n=len(y),rmse_all=float(np.sqrt(np.mean(error**2))),r2=float(r2_score(y,pred)),
        mae=float(np.abs(error).mean()),false_alarm_count=int((clean&(pred>75)).sum()),
        missed_high_count=int((high&(pred<=75)).sum()))
    for name,mask in [('high',high),('clean',clean),('gt115',y>115),('gt150',y>150),
                      ('high_rise',high&(delta>0)),('high_fall',high&(delta<0)),
                      ('transition_down',(lag>75)&clean)]:
        e=error[mask];result['n_'+name]=int(mask.sum())
        for key,value in [('rmse',np.sqrt(np.mean(e**2)) if len(e) else None),
                          ('mae',abs(e).mean() if len(e) else None),('bias',e.mean() if len(e) else None)]:
            result[key+'_'+name]=float(value) if value is not None else None
    i=int(y.argmax());j=int(pred.argmax())
    result.update(peak_observed=float(y[i]),peak_date=str(dates[i]),peak_prediction=float(pred[i]),
        maximum_prediction=float(pred[j]),maximum_prediction_date=str(dates[j]),
        global_peak_date_offset_days=int((np.datetime64(dates[j])-np.datetime64(dates[i]))/np.timedelta64(1,'D')))
    return result


def checkpoint(model,optimizer,ref,a,epoch,seed,arm):
    return dict(model_state=state(model),optimizer_state=optimizer.state_dict(),epoch=epoch,seed=seed,arm=arm,
        reference=ref['reference'],X_mean=torch.tensor(a['X_mean']),X_scale=torch.tensor(a['X_scale']),
        feature_names=NAMES,training_end='2021-02-21',validation_end='2022-02-28')


def train_predictors(generation,fits):
    assert (OUT/'all_generation_frozen.json').exists()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    ref=read(OUT/'training_reference.json');r=ref['reference']
    with np.load(OUT/'training_arrays.npz') as z:a={k:z[k].copy() for k in z.files}
    with np.load(OUT/'validation_arrays.npz') as z:val={k:z[k].copy() for k in z.files}
    dates=val['dates'].astype(str);yval=val['y_raw'];lag=val['observed_lag1']
    assert len(dates)==365 and dates[0]=='2021-03-01' and dates[-1]=='2022-02-28'
    x=torch.tensor(a['X_normalized'],dtype=torch.float64);y=torch.tensor(a['y_normalized'],dtype=torch.float64)
    vx=torch.tensor((val['X_raw']-a['X_mean'])/a['X_scale'],dtype=torch.float64)
    summaries=[];events=[];gen={(int(row['seed']),row['arm']):row for row in generation}
    for seed in SEEDS:
        common=OUT/f'shared/seed_{seed}'
        initial=torch.load(common/'predictor_initial.pt',map_location='cpu',weights_only=True)
        with np.load(common/'training_plan.npz') as z:orders=z['real_orders'].copy();auxorders=z['aux_orders'].copy()
        for arm in ARMS:
            folder=OUT/f'predictor/seed_{seed}/arm_{arm}';folder.mkdir(parents=True,exist_ok=True)
            if arm!='A' and not gen[(seed,arm)]['qualified']:
                skipped=dict(seed=seed,arm=arm,fit_type='MLP',status='not_fitted_unqualified_pool',actual_new_fits=0,folder=str(folder))
                fits.append(skipped);dump(folder/'fit_audit.json',skipped)
                pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
                continue
            if arm=='A':ax=ay=None
            else:
                with np.load(OUT/f'generation/seed_{seed}/arm_{arm}/accepted.npz') as z:
                    ax=torch.tensor((z['X_raw']-a['X_mean'])/a['X_scale'],dtype=torch.float64)
                    ay=torch.tensor((z['y_raw']-r['y_min'])/r['y_span'],dtype=torch.float64)
                assert len(ax)==len(auxorders[0])
            model=PositiveEndpointMLP(r['y_min'],r['y_span'],r['y_mean']);model.load_state_dict(initial)
            assert state_sha(state(model))==state_sha(initial)
            opt=torch.optim.Adam(model.parameters(),**ADAM)
            history=[];trajectory=[];best=float('inf');best_epoch=None;steps=0;start=time.perf_counter()
            (folder/'selected').mkdir(exist_ok=True);(folder/'fixed200').mkdir(exist_ok=True)
            event('predictor_started',seed=seed,arm=arm)
            for epoch,order in enumerate(orders,1):
                real_batches=[order[k:k+BATCH] for k in range(0,len(order),BATCH)]
                aux_batches=np.array_split(auxorders[epoch-1],len(real_batches))
                for ids,auxids in zip(real_batches,aux_batches):
                    rp=model(x[ids]);rloss=(rp-y[ids]).square()
                    if arm=='A':loss=rloss.mean()
                    else:
                        ap=model(ax[auxids]);loss=(rloss.sum()+WEIGHT*(ap-ay[auxids]).square().sum())/(len(ids)+WEIGHT*len(auxids))
                    if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite predictor loss')
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if any(not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite predictor gradients')
                    witness=None
                    if steps==0:
                        witness=dict(before=state(model),real_ids=torch.tensor(ids),aux_ids=torch.tensor(auxids if arm!='A' else [],dtype=torch.int64),
                            real_X=x[ids],real_y=y[ids],aux_X=ax[auxids] if arm!='A' else torch.empty((0,26),dtype=torch.float64),
                            aux_y=ay[auxids] if arm!='A' else torch.empty(0,dtype=torch.float64),
                            synthetic_weight=WEIGHT,objective=loss.detach().clone(),
                            gradients={name:p.grad.detach().clone() for name,p in model.named_parameters()},optimizer_parameters=ADAM)
                    opt.step();steps+=1
                    if witness is not None:
                        witness['after']=state(model)
                        witness['adam_state']={name:{key:value.detach().clone() if isinstance(value,torch.Tensor) else value for key,value in opt.state[p].items()} for name,p in model.named_parameters()}
                        torch.save(witness,folder/'first_update_witness.pt')
                with torch.no_grad():pred=model.raw_output(vx).numpy().copy()
                assert np.isfinite(pred).all() and (pred>=0).all()
                trajectory.append(pred)
                m=metrics(dates,yval,lag,pred);history.append(dict(epoch=epoch,optimizer_steps=steps,**m))
                if m['rmse_all']<best:
                    best=m['rmse_all'];best_epoch=epoch
                    torch.save(checkpoint(model,opt,ref,a,epoch,seed,arm),folder/'selected/model.pt')
            torch.save(checkpoint(model,opt,ref,a,200,seed,arm),folder/'fixed200/model.pt')
            pd.DataFrame(history).to_csv(folder/'training_history.csv',index=False)
            trajectory=np.stack(trajectory)
            np.savez_compressed(folder/'validation_trajectory.npz',raw_predictions=trajectory)
            assert best_epoch==int(np.argmin([z['rmse_all'] for z in history]))+1
            previous_error=None
            if arm=='A':
                with np.load(track(OLD/f'seed_{seed}/MSE/validation_trajectory.npz')) as z:old=z['raw_predictions'].copy()
                previous_error=float(np.max(abs(old-trajectory)))
                np.testing.assert_allclose(old,trajectory,rtol=1e-12,atol=1e-10)
            for policy,epoch in [('selected',best_epoch),('fixed200',200)]:
                pred=trajectory[epoch-1]
                path=folder/policy/'predictions.csv'
                pd.DataFrame(dict(date=dates,observed_pm25=yval,observed_lag1=lag,predicted_pm25=pred)).to_csv(path,index=False)
                er,em=event_metrics(dates,yval,pred,seed,arm,policy);events.extend(er)
                summaries.append(dict(seed=seed,arm=arm,policy=policy,epoch=epoch,prediction_path=str(path.resolve()),
                                      **metrics(dates,yval,lag,pred),**em))
            record=dict(fit_type='MLP',seed=seed,arm=arm,status='completed',actual_new_fits=1,
                folder=str(folder),epochs=200,optimizer_steps=steps,selected_epoch=best_epoch,
                initial_state_sha256=state_sha(initial),old_A_trajectory_max_abs_error=previous_error,
                seconds=time.perf_counter()-start)
            fits.append(record);dump(folder/'fit_audit.json',record)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
            pd.DataFrame(summaries).to_csv(OUT/'validation_metrics.csv',index=False)
            pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False)
            event('predictor_completed',**record)
    return summaries


def screening(summaries):
    table=pd.DataFrame(summaries);table=table[table.policy=='selected']
    results=[]
    for seed in SEEDS:
        a=table[(table.seed==seed)&(table.arm=='A')].iloc[0]
        candidates=table[(table.seed==seed)&(table.arm=='F')]
        if candidates.empty:
            results.append(dict(seed=seed,qualified=False,passed=False,reason='F_pool_unqualified'));continue
        f=candidates.iloc[0]
        requirements={
            'high_lower':bool(f.rmse_high<a.rmse_high),
            'all_not_worse':bool(f.rmse_all<=a.rmse_all),
            'clean_not_worse':bool(f.rmse_clean<=a.rmse_clean),
            'transition_not_worse':bool(f.rmse_transition_down<=a.rmse_transition_down),
            'event_amplitude_lower':bool(f.event_peak_amplitude_rmse<a.event_peak_amplitude_rmse),
            'missed_events_not_more':bool(f.n_missed_events<=a.n_missed_events),
            'event_time_total_error_not_more':bool(f.matched_peak_time_absolute_error_sum<=a.matched_peak_time_absolute_error_sum)}
        results.append(dict(seed=seed,qualified=True,passed=all(requirements.values()),requirements=requirements))
    result=dict(time=now(),primary_candidate='F',primary_policy='selected',results=results,
        all_three_passed=all(r['passed'] for r in results),no_automatic_adoption=True,
        no_automatic_outer_launch=True,exploratory_same_inner_dates_select_epoch_and_screen_arm=True)
    dump(OUT/'screening_decision.json',result)
    return result


def freeze_sources():
    global SOURCES
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,d in SOURCES.items():assert sha(p)==d,(p,'changed since prepare')
    names=['seasonal_conditional_gan_20261017.py','check_seasonal_conditional_gan_20261017.py']
    snapshot=OUT/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for name in names:track(ROOT/name)
    for p,d in list(SOURCES.items()):
        if Path(p).suffix=='.py':shutil.copyfile(p,snapshot/Path(p).name)
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),protocol_sha256=sha(OUT/'protocol_before_training.json'),
        prepared_before_any_fit=True,planned_GAN_fits=12,planned_MLP_fits=18))


def run():
    if (OUT/'training_started.json').exists():raise RuntimeError('Already started; use a new explicit recovery script, never silently refit')
    assert read(OUT/'protocol_before_training.json')['protocol']==protocol()
    freeze_sources()
    fits=[]
    event('GAN_training_started',planned=12,workers=2)
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(gan_worker,arm,seed):(seed,arm) for seed in SEEDS for arm in GAN_ARMS}
        for future in as_completed(pending):
            record=future.result();fits.append(record)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
            event('GAN_training_completed',**{k:v for k,v in record.items() if k in ['seed','arm','status','seconds','error']})
    dump(OUT/'all_GAN_training_frozen.json',dict(time=now(),actual_fits=len(fits),
        completed=sum(x['status']=='completed' for x in fits),no_new_validation_predictions_yet=True))
    generation=generate_all(fits)
    summaries=train_predictors(generation,fits)
    decision=screening(summaries)
    for p,d in SOURCES.items():assert sha(p)==d,(p,'frozen source changed')
    dump(OUT/'additional_evaluation_source_hashes.json',SOURCES)
    complete=dict(completed=True,time=now(),actual_new_GAN_fits=sum(r.get('actual_new_fits',0) for r in fits if r['fit_type']=='GAN'),
        actual_new_MLP_fits=sum(r.get('actual_new_fits',0) for r in fits if r['fit_type']=='MLP'),
        planned_GAN_fits=12,planned_MLP_fits=18,evaluation_rows=len(summaries),
        maximum_numeric_date='2022-02-28',GAN_maximum_numeric_date='2021-02-21',outer_numeric_rows_read=0,
        sources_unchanged=True,screening_passed=decision['all_three_passed'],no_adoption=True,
        inner_screening_only=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('pilot_complete',**complete)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    if args.run:run()
    if not args.prepare and not args.run:parser.error('Choose --prepare or --run')


if __name__=='__main__':main()
