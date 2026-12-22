"""Matched-capacity pooled versus ordered seven-day context, nine new fits.

All original46 inputs, initialization, point loss and physics-GAN pool are
retained. A secondary ordered-context arm supervises true threshold boundaries.
"""
from pathlib import Path
import argparse
import copy
import shutil
import time
import run_peak_timing_priority_20261018 as parent
import sequence_context_model_20261018 as scm
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/sequence_context_20261018'
OLD=ROOT/'outputs/peak_environment_delta_20261018'
SEEDS=[42,2026,3407]
ARMS={'P_pool':dict(context='pooled',boundary=0.),'O_order':dict(context='ordered',boundary=0.),
      'B_boundary':dict(context='ordered',boundary=.002)}
PRIMARY='O_order';K=7;THRESHOLD=75.;TEMPERATURE=10.
sha,read,dump,now=parent.sha,parent.read,parent.dump,parent.now
SOURCES={}

def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def event(name,**kw):
    row=dict(time=now(),event=name);row.update(kw)
    print(parent.base.json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(parent.base.json.dumps(row,ensure_ascii=False)+'\n')

def protocol():
    return dict(version='pooled_ordered_causal7context_v1',client_date='2026-10-18',
        primary=PRIMARY,matched_control='P_pool',practical_reference='cached D_mse/D_p01',arms=ARMS,seeds=SEEDS,
        new_predictor_fits=9,new_GAN_fits=0,training_end='2021-02-21',gap_days=7,
        validation=['2021-03-01','2022-02-28'],numeric_cap='2022-02-28',no_outer_evaluation=True,
        original_inputs='byte-identical original46current/history/environment-difference arrays and scalers',
        context='ENV20 at t-6..t plus PM25 at t-7..t-1;21channels x7;PM always lagged1 relative to environmental column date',
        context_normalization='old own-training ENV20 mean/scale;PM uses old own-training y_min/y_span; no new validation scaler',
        context_ordered='21normalized raw channels plus21channelwise7daystd repeated at every timestep;42x7',
        context_pooled='21channelwise7daymean plus21channelwise7daystd, both repeated7;42x7; destroys temporal order',
        model='same in all3arms: original46positiveMLP plus Conv42->16 k3d1 leftpad2/ReLU, Conv16->16 k3d2 leftpad4/ReLU;last16->64biaslesszero head added beforefirstReLU',
        model_adaptation='small causal two-layer branch, receptivefield7;not full original residual/weightnorm/dropoutTCN replication',
        causal_scope='endpoint inputs all observed by t; repeated full-window std encodes later relative positions at early hiddensteps, so no claim of causal intermediate raw-time representations',
        initialization='torchseed=seed+181020;copyall oldDparameters and buffers;extra headzero;identical fullinitialstate across3arms;allparameters trainable',
        optimizer='same CPUfloat64 Adam lr.001 betas(.9,.999) eps1e-8 weightdecay0 foreachFalse;200epochs1800updates, real256',
        point='unchanged(real normalized squared errors+.1aux errors)/(nreal+.1naux);same saved real/aux orderseveryarm',
        augmentation='same previously accepted109R1physics/season/historyGANrows perseed;no newGAN',
        synthetic_context='copy native real source21x7 context,replace ONLY final20environment channels with generatedcurrentenvironment;pastPM untouched;poolafterreplacement',
        synthetic_caveat='pointwisegenerated endpoint attached to native past,not a generatedtimepath or newly validated chemistrydynamics',
        boundary='secondaryB only;real adjacent training endpoints whose(y>75)changes;BCEwithlogits((predictedraw-75)/10),both endpoint labels;mean over boundarypositions',
        boundary_coefficient=.002,boundary_temperature=TEMPERATURE,
        boundary_orders='seed+181021;everyreal thresholdcrossing pair onceperepoch divided across9real batches',
        boundary_not='no separatephaseclassifier/no trueorproxyclass gating at inference/no DILATE/slope/peakhinge',
        inference='same-day concentrationestimate withcurrentenv andpastPM;no futureinput, no predictiontimeshift',
        selection='same oldA error/missed/falseguards then peak-time rank;also RMSEselected/fixed200;noeligible meansmissing',
        gate='primaryO vsP samepolicy:weightedtiminglower,no moremiss/false,matchedlagsum<=control,highRMSE/eventamplitude<=1.10control;also disclose vsoldD',
        solved='primarytiminggateall3 plus highesttrueeventoffset0 and annualpredictedmaxdate=observedmaxdateall3',
        diagnostics='dailythresholdconfusion andstrictpredictedrunmerges;do notchangeeventdefinition orqualification',
        exploratory='same internalyearreused;hypothesis/parametersfixedbeforethis9fitrun;not blindpreregistration',
        reference_paper='https://arxiv.org/abs/1803.01271',reference_code='https://github.com/locuslab/TCN/blob/master/TCN/tcn.py',
        no_automatic_adoption=True)

def assemble_context(normalized21):
    assert normalized21.ndim==3 and normalized21.shape[1:]==(21,7)
    std=np.repeat(normalized21.std(axis=2,ddof=0)[:,:,None],7,axis=2)
    mean=np.repeat(normalized21.mean(axis=2)[:,:,None],7,axis=2)
    return dict(ordered=np.concatenate([normalized21,std],axis=1),pooled=np.concatenate([mean,std],axis=1))

def prepare():
    if OUT.exists():raise FileExistsError('New unique study folder required')
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv']:
        shutil.copyfile(track(OLD/name),OUT/name)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');ref=read(OUT/'training_reference.json');r=ref['reference']
    raw=pd.read_csv(track(ROOT/'data/supplied_data.csv'),nrows=2557,float_precision='round_trip')
    dates=pd.to_datetime(raw.Date.astype(str),format='%Y%m%d')
    assert len(raw)==2557 and dates.iloc[-1].strftime('%Y-%m-%d')=='2022-02-28'
    raw=parent.base.ex.engineer(raw)
    env=raw[parent.base.ENV].to_numpy(float);pm=raw.PM25.to_numpy(float)
    ti=a['endpoint_ids'];vi=np.flatnonzero(dates.between('2021-03-01','2022-02-28'))
    np.testing.assert_array_equal(env[ti],a['X_raw'][:,:20]);np.testing.assert_array_equal(env[vi],v['X_raw'][:,:20])
    np.testing.assert_array_equal(pm[ti],a['y_raw']);np.testing.assert_array_equal(pm[vi],v['y_raw'])
    def build(ids):
        eids=ids[:,None]+np.arange(-6,1)[None,:];pids=ids[:,None]+np.arange(-7,0)[None,:]
        assert eids.min()>=0 and pids.min()>=0
        e=(env[eids]-a['X_mean'][:20])/a['X_scale'][:20]
        p=(pm[pids]-r['y_min'])/r['y_span']
        return np.concatenate([e.transpose(0,2,1),p[:,None,:]],axis=1),eids,pids
    tc,te,tp=build(ti);vc,ve,vp=build(vi)
    for name,array in [('train',tc),('validation',vc)]:
        modes=assemble_context(array)
        np.savez_compressed(OUT/f'{name}_context.npz',normalized21=array,**modes)
    np.savez_compressed(OUT/'context_build_witness.npz',prefix_dates=dates.dt.strftime('%Y-%m-%d').to_numpy(str),
        prefix_env=env,prefix_pm=pm,training_env_ids=te,training_pm_ids=tp,validation_env_ids=ve,validation_pm_ids=vp,
        validation_ids=vi,env_mean=a['X_mean'][:20],env_scale=a['X_scale'][:20],y_min=r['y_min'],y_span=r['y_span'])
    high=a['y_raw']>75
    right=np.flatnonzero(high[1:]!=high[:-1])+1
    pairs=np.column_stack([right-1,right]);labels=high[pairs].astype(float)
    np.savez_compressed(OUT/'real_boundary_pairs.npz',indices=pairs,high_labels=labels,dates=a['dates'][pairs])
    assert np.all(labels[:,0]!=labels[:,1])
    dump(OUT/'context_support.json',dict(real_training_rows=len(ti),validation_rows=len(vi),context_shape=[42,7],
        boundary_pairs=len(pairs),boundary_positions=int(pairs.size),threshold=75.,
        source_numeric_rows_parsed=2557,source_end='2022-02-28',no_future_numeric_read=True,
        latest_training_env_date=max(a['dates'].tolist()),latest_training_pm_date=str(dates.iloc[int(tp.max())].date()),
        earliest_context_env_date=str(dates.iloc[int(te.min())].date()),earliest_context_pm_date=str(dates.iloc[int(tp.min())].date()),
        no_synthetic_boundary_pairs=True))
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    initial_checks=[]
    for seed in SEEDS:
        shared=OUT/f'shared/seed_{seed}';shared.mkdir(parents=True)
        torch.manual_seed(seed+181020)
        model=scm.SequenceContextMLP(r['y_min'],r['y_span'],r['y_mean'])
        oldstate=torch.load(track(OLD/f'shared/seed_{seed}/predictor_initial.pt'),weights_only=True)
        state=parent.base.state(model)
        for name,value in oldstate.items():state[name]=value.clone()
        model.load_state_dict(state)
        torch.save(state,shared/'predictor_initial.pt')
        shutil.copyfile(track(OLD/f'shared/seed_{seed}/training_plan.npz'),shared/'training_plan.npz')
        rng=np.random.default_rng(seed+181021)
        np.savez_compressed(shared/'boundary_orders.npz',orders=np.stack([rng.permutation(len(pairs)) for _ in range(200)]))
        aux=bank(OLD/f'generation/seed_{seed}/accepted.npz');context=tc[aux['source_positions']].copy()
        context[:,:20,-1]=(aux['X_raw'][:,:20]-a['X_mean'][:20])/a['X_scale'][:20]
        gen=OUT/f'generation/seed_{seed}';gen.mkdir(parents=True)
        shutil.copyfile(track(OLD/f'generation/seed_{seed}/accepted.npz'),gen/'accepted.npz')
        np.savez_compressed(gen/'context.npz',normalized21=context,**assemble_context(context))
        with torch.no_grad():
            tx=torch.tensor(a['X_normalized'][:256],dtype=torch.float64)
            context=torch.tensor(assemble_context(tc[:256])['ordered'],dtype=torch.float64)
            # The legacy46 model is restored explicitly, with its fixed weather-change branch.
            from physics_delta_predictor_20261018 import EnvironmentDeltaMLP
            old=EnvironmentDeltaMLP(r['y_min'],r['y_span'],r['y_mean']);old.load_state_dict(oldstate)
            np.testing.assert_array_equal(model.raw_output(tx,context).numpy(),old.raw_output(tx).numpy())
            pooled=torch.tensor(assemble_context(tc[:256])['pooled'],dtype=torch.float64)
            np.testing.assert_array_equal(model.raw_output(tx,context).numpy(),model.raw_output(tx,pooled).numpy())
        initial_checks.append(dict(seed=seed,initial_function_exact_previous_D=True,all_arms_same_state=True,
            trainable_parameters=sum(p.numel() for p in model.parameters())))
    controls=pd.read_csv(track(OLD/'validation_metrics.csv'),float_precision='round_trip')
    controls=controls[controls.arm.isin(['D_mse','D_p01'])].copy();controls['reused']=True
    controls.to_csv(OUT/'cached_controls.csv',index=False)
    for path in controls.prediction_path:track(path)
    for name in ['run_sequence_context_20261018.py','sequence_context_model_20261018.py',
                 'sequence_context_math_20261018.py','check_sequence_context_20261018.py',
                 'physics_delta_predictor_20261018.py','positive_endpoint_models_20261017.py',
                 'run_peak_timing_priority_20261018.py','run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:
        track(ROOT/name)
    dump(OUT/'initialization_check.json',dict(passed=True,checks=initial_checks,model_fits=0,optimizer_steps=0))
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    event('prepared',planned_new_predictor_fits=9,new_GAN_fits=0,real_boundary_pairs=len(pairs),context_shape=[42,7])

def checkpoint(model,opt,ref,a,epoch,seed,arm):
    cp=parent.base.checkpoint(model,opt,ref,a,epoch,seed,arm)
    cp.update(context_length=7,context_channels=42,context_mode=ARMS[arm]['context'],
        context_env_mean=torch.tensor(a['X_mean'][:20]),context_env_scale=torch.tensor(a['X_scale'][:20]),
        context_PM_rule='(past_PM-y_min)/y_span',architecture='twoleftpaddedcausalconv16channels+zerohead64')
    return cp

def train_all():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');bd=bank(OUT/'real_boundary_pairs.npz')
    traincontext=bank(OUT/'train_context.npz');valcontext=bank(OUT/'validation_context.npz')
    ref=read(OUT/'training_reference.json');r=ref['reference'];parent.base.NAMES=ref['feature_names']
    guards=pd.read_csv(OUT/'guard_reference_A.csv',float_precision='round_trip').set_index('seed')
    x=torch.tensor(a['X_normalized'],dtype=torch.float64);y=torch.tensor(a['y_normalized'],dtype=torch.float64)
    vx=torch.tensor((v['X_raw']-a['X_mean'])/a['X_scale'],dtype=torch.float64)
    fits=[];summaries=[];events=[]
    for seed in SEEDS:
        initial=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz');bo=bank(OUT/f'shared/seed_{seed}/boundary_orders.npz')['orders']
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');auxcontext=bank(OUT/f'generation/seed_{seed}/context.npz')
        ax=torch.tensor((aux['X_raw']-a['X_mean'])/a['X_scale'],dtype=torch.float64)
        ay=torch.tensor((aux['y_raw']-r['y_min'])/r['y_span'],dtype=torch.float64)
        for arm,cfg in ARMS.items():
            start=time.perf_counter();folder=OUT/f'predictor/seed_{seed}/arm_{arm}';folder.mkdir(parents=True)
            for policy in ['rmse_selected','timing_selected','fixed200']:(folder/policy).mkdir()
            cx,vc,ac=[torch.tensor(c[cfg['context']],dtype=torch.float64) for c in [traincontext,valcontext,auxcontext]]
            model=scm.SequenceContextMLP(r['y_min'],r['y_span'],r['y_mean']);model.load_state_dict(initial)
            opt=torch.optim.Adam(model.parameters(),**parent.base.ADAM)
            trajectory=[];history=[];steps=0;best_time=best_rmse=None
            event('predictor_started',seed=seed,arm=arm,**cfg)
            for ei,order in enumerate(plan['real_orders']):
                rb=[order[k:k+256] for k in range(0,len(order),256)]
                ab=np.array_split(plan['aux_orders'][ei],len(rb));bb=np.array_split(bo[ei],len(rb));losses=[]
                for ids,auxids,bids in zip(rb,ab,bb):
                    rp=model(x[ids],cx[ids]);ap=model(ax[auxids],ac[auxids])
                    point=((rp-y[ids]).square().sum()+.1*(ap-ay[auxids]).square().sum())/(len(ids)+.1*len(auxids))
                    boundary=point.new_zeros(())
                    bi=bd['indices'][bids].reshape(-1)
                    if cfg['boundary']:
                        raw_pred=model.raw_output(x[bi],cx[bi]);target=torch.tensor(bd['high_labels'][bids].reshape(-1),dtype=torch.float64)
                        boundary=F.binary_cross_entropy_with_logits((raw_pred-THRESHOLD)/TEMPERATURE,target,reduction='mean')
                    loss=point+cfg['boundary']*boundary
                    assert torch.isfinite(loss),'Nonfinite objective; no silent repair'
                    opt.zero_grad(set_to_none=True);loss.backward()
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                    witness=None
                    if steps<2:
                        witness=dict(before=parent.base.state(model),optimizer_before=copy.deepcopy(opt.state_dict()),
                            objective=float(loss.detach()),point_loss=float(point.detach()),boundary_loss=float(boundary.detach()),
                            real_ids=ids,aux_ids=auxids,boundary_ids=bids,boundary_indices=bi,
                            coefficients=cfg,threshold=THRESHOLD,temperature=TEMPERATURE,
                            real_X=x[ids],real_context=cx[ids],real_y=y[ids],
                            aux_X=ax[auxids],aux_context=ac[auxids],aux_y=ay[auxids],
                            boundary_X=x[bi],boundary_context=cx[bi],
                            boundary_y=torch.tensor(bd['high_labels'][bids].reshape(-1),dtype=torch.float64),
                            gradients={n:p.grad.detach().clone() for n,p in model.named_parameters()})
                    opt.step();steps+=1
                    if witness is not None:
                        witness.update(after=parent.base.state(model),optimizer_after=opt.state_dict(),step=steps)
                        torch.save(witness,folder/f'update_{steps}_witness.pt')
                    losses.append([float(q.detach()) for q in [point,boundary,loss]])
                with torch.no_grad():pred=model.raw_output(vx,vc).numpy().copy()
                assert np.isfinite(pred).all() and (pred>=0).all()
                trajectory.append(pred)
                m,_=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,'epoch')
                m.update(epoch=ei+1,optimizer_steps=steps,timing_eligible=parent.eligible(m,guards.loc[seed]))
                for name,value in zip(['point','boundary','total'],np.mean(losses,axis=0)):m['train_'+name]=float(value)
                history.append(m)
                if best_rmse is None or m['rmse_all']<best_rmse['rmse_all']:
                    best_rmse=m.copy();torch.save(checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'rmse_selected/model.pt')
                if m['timing_eligible'] and (best_time is None or parent.rank(m)<parent.rank(best_time)):
                    best_time=m.copy();torch.save(checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'timing_selected/model.pt')
            torch.save(checkpoint(model,opt,ref,a,200,seed,arm),folder/'fixed200/model.pt')
            trajectory=np.stack(trajectory);pd.DataFrame(history).to_csv(folder/'training_history.csv',index=False)
            np.savez_compressed(folder/'validation_trajectory.npz',raw_predictions=trajectory)
            with torch.no_grad():
                single=model.raw_output(vx[:1],vc[:1]);mixed=model.raw_output(torch.cat([vx[:1],vx[1:2]*100+100]),torch.cat([vc[:1],vc[1:2]*100+100]))[:1]
                torch.testing.assert_close(single,mixed,rtol=1e-12,atol=1e-10)
                encoded=model.context_features(vc)
                branch_diagnostics=dict(context_head_norm=float(model.context_head.weight.norm()),
                    conv_a_displacement=float((model.conv_a.weight-initial['conv_a.weight']).norm()),
                    conv_b_displacement=float((model.conv_b.weight-initial['conv_b.weight']).norm()),
                    validation_last_encoding_std=float(encoded[:,:,-1].std()),
                    validation_last_encoding_positive_fraction=float((encoded[:,:,-1]>0).double().mean()))
            epochs={'rmse_selected':best_rmse['epoch'],'fixed200':200,'timing_selected':best_time['epoch'] if best_time else None}
            for policy,epoch in epochs.items():
                if epoch is None:dump(folder/policy/'not_eligible.json',dict(reason='no epoch met frozen guards'));continue
                pred=trajectory[epoch-1];path=folder/policy/'predictions.csv'
                pd.DataFrame(dict(date=v['dates'],observed_pm25=v['y_raw'],observed_lag1=v['observed_lag1'],predicted_pm25=pred)).to_csv(path,index=False)
                m,er=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,policy)
                summaries.append(dict(seed=seed,arm=arm,policy=policy,epoch=epoch,prediction_path=str(path.resolve()),reused=False,**m));events.extend(er)
            fit=dict(seed=seed,arm=arm,**cfg,status='completed',actual_new_fits=1,epochs=200,optimizer_steps=steps,
                rmse_epoch=epochs['rmse_selected'],timing_epoch=epochs['timing_selected'],
                pointwise_batch_invariance_checked=True,trainable_parameters=sum(p.numel() for p in model.parameters()),seconds=time.perf_counter()-start)
            fit.update(branch_diagnostics)
            fits.append(fit);dump(folder/'fit_audit.json',fit)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
            pd.DataFrame(summaries).to_csv(OUT/'validation_metrics.csv',index=False)
            pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False)
            event('predictor_completed',**fit)
    return fits,summaries

def compare_rows(t,control,primary):
    rows=[]
    for seed in SEEDS:
        c=t[t.seed.eq(seed)&t.arm.eq(control)];q=t[t.seed.eq(seed)&t.arm.eq(primary)]
        if c.empty or q.empty:rows.append(dict(seed=seed,qualified=False,timing_improved=False,solved=False));continue
        c=c.iloc[0];q=q.iloc[0]
        req=dict(weighted_lag_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_events_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            high_guard=q.rmse_high<=1.1*c.rmse_high,event_amplitude_guard=q.event_peak_amplitude_rmse<=1.1*c.event_peak_amplitude_rmse)
        ok=all(req.values());solved=bool(ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        rows.append(dict(seed=seed,qualified=True,requirements={k:bool(v) for k,v in req.items()},timing_improved=bool(ok),solved=solved,
            highest_event_offset_days=int(q.highest_event_offset_days) if pd.notna(q.highest_event_offset_days) else None))
    return dict(primary=primary,matched_control=control,policy='timing_selected',results=rows,
        timing_improved_all_three=all(q['timing_improved'] for q in rows),lag_solved_all_three=all(q['solved'] for q in rows))

def run():
    global SOURCES
    if (OUT/'training_started.json').exists():raise FileExistsError('No refit or silent resume')
    assert read(OUT/'protocol_before_training.json')['protocol']==protocol()
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,h in SOURCES.items():assert sha(p)==h,p
    assert read(OUT/'pretraining_check.json')['passed']
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    snapshot=OUT/'code_snapshot';snapshot.mkdir()
    for p in list(SOURCES):
        if Path(p).suffix=='.py':shutil.copyfile(p,snapshot/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),planned_new_predictor_fits=9,new_GAN_fits=0,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    fits,summaries=train_all()
    old=pd.read_csv(OUT/'cached_controls.csv',float_precision='round_trip');t=pd.concat([old,pd.DataFrame(summaries)],ignore_index=True);t=t[t.policy.eq('timing_selected')]
    d=compare_rows(t,'P_pool',PRIMARY);d.update(practical_reference=compare_rows(t,'D_mse',PRIMARY),
        boundary_secondary=compare_rows(t,'O_order','B_boundary'),no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'screening_decision.json',d)
    for p,h in SOURCES.items():assert sha(p)==h,p
    complete=dict(completed=True,time=now(),actual_new_predictor_fits=len(fits),new_GAN_fits=0,evaluation_rows=len(summaries),
        all_sources_unchanged=True,timing_improved_all_three=d['timing_improved_all_three'],lag_solved_all_three=d['lag_solved_all_three'],
        practical_reference_solved=d['practical_reference']['lag_solved_all_three'],maximum_training_numeric_date='2021-02-21',
        maximum_evaluation_numeric_date='2022-02-28',no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('experiment_completed',**complete)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');args=p.parse_args()
    if args.prepare:prepare()
    if args.run:run()
    if not(args.prepare or args.run):p.error('choose --prepare or --run')

if __name__=='__main__':main()
