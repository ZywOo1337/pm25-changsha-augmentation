"""Nine matched fits testing gradient-separated PM change memory.

Frozen point-GAN samples remain pointwise supervision. Only real training
endpoints supervise memory. No date shifts, new GAN fits, or outer evaluation.
"""
from pathlib import Path
import argparse
import copy
import shutil
import time
import run_peak_timing_priority_20261018 as parent
import innovation_memory_model_20261018 as imm
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/innovation_memory_20261018'
OLD=ROOT/'outputs/sequence_context_20261018'
DELTA=ROOT/'outputs/peak_environment_delta_20261018'
DIAGNOSTIC=ROOT/'diagnostics/lag_root_cause_20261018'
SEEDS=[42,2026,3407]
ARMS={'L_level':dict(target='level',detach_memory=True),
      'R_delta':dict(target='delta',detach_memory=True),
      'J_joint':dict(target='delta',detach_memory=False)}
PRIMARY='R_delta';MEMORY_COEFFICIENT=1.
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
    return dict(version='gradient_separated_change_memory_v1',primary=PRIMARY,matched_control='L_level',
        practical_reference='cached P_pool and D_mse',secondary='J_joint tests removal of the stop-gradient operation',
        arms=ARMS,seeds=SEEDS,new_predictor_fits=9,new_GAN_fits=0,
        training_end='2021-02-21',gap_days=7,validation=['2021-03-01','2022-02-28'],
        numeric_cap='2022-02-28',no_outer_evaluation=True,
        inputs='original46 arrays/scalers unchanged; policy sets normalized PM columns20:26 to0, preserving currentENV20 and changeENV20',
        context='byte-identical previous ordered42x7 context: ENVt-6..t, PMt-7..t-1 plus repeated7daystd',
        architecture='same8978parameters everyarm: originalpositiveMLP+delta, two causal Conv42->16k3d1/16->16k3d2, last16->64zero-fusionhead, newlinear16->1memoryhead',
        no_direct_PM_bypass=True,history_retained='PM history remains through the learned16dimensional memory; not entire PM removal',
        level_memory_target='(real_PM_today-y_min)/y_span',delta_memory_target='(real_PM_today-real_PM_yesterday)/y_span',
        memory_loss='coefficient1 MSE on real batch only, same own training y_span; no generated temporal delta supervision',
        memory_coefficient=MEMORY_COEFFICIENT,memory_target_variance_caveat='level/delta target variances differ; no result-dependent loss rescaling',
        final_head='absolute nonnegative concentration using currentENV+changeENV+memory, never yesterdayPM plus predictedDelta',
        gradient='L/R final absolute point loss cannot update memory encoder; J can; memory loss updates encoder and memoryhead in everyarm',
        init='copy full oldsequence initial state, including oldzero fusion head; newmemoryheadseed=seed+181031; allarms same full state',
        init_caveat='initial function equals old46 model on PM-MASKED inputs, not old complete46-input predictions',
        optimizer='same CPUfloat64 Adam lr.001 betas(.9,.999) eps1e-8 weightdecay0 foreachFalse;200epochs1800updates, real256',
        point='unchanged(real normalized squared errors+.1aux errors)/(nreal+.1naux);same saved real/aux orders',
        augmentation='same109 previously accepted R1physics/season/historyGANpoints perseed and nativepast/generatedcurrent contexts;0newGAN',
        augmentation_limit='nativepast with generated endpoint is not a real observed continuous process; no GAN memoryloss',
        RI_limit='NO2+MDA8 is an RI proxy, not chemical conservation; no new mechanistic validation claimed',
        selection='same oldA guards and weighted timing rank; also overallRMSE-selected and fixed200; no eligible epoch remains missing',
        improvement='R vsL at timing_selected, eachseed weightedtiminglower,misses/false no more,matchedlagsum no more,high/eventampRMSE<=1.10control',
        solved='all3 improvement plus highesttrueeventoffset0 and annualpredictedmaxdate=observedmaxdate all3',
        diagnostics='dailythresholdconfusion, original strict predicted-run merges, all12events and allseed highestpeakday/globalmaxdate',
        inference='same-day estimate with currentenvironment, observed earlier PM; no futureinputs or posthoc time shift',
        causal_scope='all endpoint inputs at or before t; repeated fullwindowstd is not intermediate-time causal raw representation',
        hypothesis='numerically observed postpeak PMhistory contribution can be reduced by separate innovation representation supervision',
        not_proved='stopgradient does not guarantee removal of PMlevel information; attribution is model dependence, not atmospheric causal proof',
        original_paper='https://arxiv.org/abs/2207.09705',
        original_code='https://github.com/linYDTHU/Resolving_copycat_problems_via_residual_prediction',
        adaptation='regression experiment inspired by gradient-separated memory, not full visual imitation method replication or a novelty claim',
        exploratory='same internal year repeatedly reused; protocol fixed before these9fits, not blind preregistration',no_automatic_adoption=True)

def prepare():
    if OUT.exists():raise FileExistsError('New unique study directory required')
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv',
                 'train_context.npz','validation_context.npz','context_build_witness.npz','context_support.json']:
        shutil.copyfile(track(OLD/name),OUT/name)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz')
    ref=read(OUT/'training_reference.json');r=ref['reference']
    level=a['y_normalized'].copy();delta=(a['y_raw']-a['X_raw'][:,20])/r['y_span']
    assert len(level)==2178 and len(v['y_raw'])==365
    np.savez_compressed(OUT/'real_memory_targets.npz',level=level,delta=delta,
        observed_lag1=a['X_raw'][:,20],dates=a['dates'],y_span=r['y_span'])
    support={}
    for key,value in [('level',level),('delta',delta)]:
        support[key]=dict(n=len(value),mean=float(value.mean()),std=float(value.std()),minimum=float(value.min()),maximum=float(value.max()))
    dump(OUT/'memory_support.json',dict(real_memory_rows=2178,synthetic_memory_rows=0,targets=support,
        masked_policy_feature_indices=list(range(20,26)),memory_context_source='previous frozen ordered42x7'))
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    checks=[]
    for seed in SEEDS:
        shared=OUT/f'shared/seed_{seed}';shared.mkdir(parents=True)
        torch.manual_seed(seed+181031)
        model=imm.InnovationMemoryMLP(r['y_min'],r['y_span'],r['y_mean'])
        initial=parent.base.state(model)
        old=torch.load(track(OLD/f'shared/seed_{seed}/predictor_initial.pt'),weights_only=True)
        for key,value in old.items():initial[key]=value.clone()
        model.load_state_dict(initial);torch.save(initial,shared/'predictor_initial.pt')
        shutil.copyfile(track(OLD/f'shared/seed_{seed}/training_plan.npz'),shared/'training_plan.npz')
        gen=OUT/f'generation/seed_{seed}';gen.mkdir(parents=True)
        for name in ['accepted.npz','context.npz']:shutil.copyfile(track(OLD/f'generation/seed_{seed}'/name),gen/name)
        cx=bank(OUT/'train_context.npz')['ordered']
        with torch.no_grad():
            x=torch.tensor(a['X_normalized'][:256],dtype=torch.float64)
            c=torch.tensor(cx[:256],dtype=torch.float64)
            p=model.raw_output(x,c,detach_memory=True)
            np.testing.assert_array_equal(p.numpy(),model.raw_output(x,c,detach_memory=False).numpy())
            from sequence_context_model_20261018 import SequenceContextMLP
            original=SequenceContextMLP(r['y_min'],r['y_span'],r['y_mean']);original.load_state_dict(old)
            masked=x.clone();masked[:,20:26]=0.
            np.testing.assert_array_equal(p.numpy(),original.raw_output(masked,c).numpy())
        checks.append(dict(seed=seed,all_arms_identical_initial_state=True,initial_masked_function_exact=True,
            trainable_parameters=sum(q.numel() for q in model.parameters())))
    d=pd.read_csv(track(DELTA/'validation_metrics.csv'),float_precision='round_trip')
    d=d[d.arm.isin(['D_mse','D_p01'])]
    c=pd.read_csv(track(OLD/'validation_metrics.csv'),float_precision='round_trip')
    c=c[c.arm.isin(['P_pool','O_order'])]
    cached=pd.concat([d,c],ignore_index=True);cached['reused']=True
    cached.to_csv(OUT/'cached_controls.csv',index=False)
    for path in cached.prediction_path:track(path)
    for name in ['run_innovation_memory_20261018.py','innovation_memory_model_20261018.py',
                 'innovation_memory_math_20261018.py','check_innovation_memory_20261018.py',
                 'sequence_context_model_20261018.py','sequence_context_math_20261018.py',
                 'physics_delta_predictor_20261018.py','positive_endpoint_models_20261017.py',
                 'run_peak_timing_priority_20261018.py','run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:
        track(ROOT/name)
    for name in ['date_alignment_audit.json','date_alignment_audit.md','date_alignment_audit.py',
                 'history_dependence.py','history_dependence_receipt.json','history_dependence_诊断说明.md',
                 'history_dependence_highest_peak_transitions.csv','文献对照.md','author_sources.json','原因总结与修复方案.md']:
        track(DIAGNOSTIC/name)
    dump(OUT/'initialization_check.json',dict(passed=True,checks=checks,model_fits=0,optimizer_steps=0))
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    event('prepared',planned_new_predictor_fits=9,new_GAN_fits=0,memory_real_rows=2178,memory_GAN_rows=0)

def checkpoint(model,opt,ref,a,epoch,seed,arm):
    cp=parent.base.checkpoint(model,opt,ref,a,epoch,seed,arm)
    cp.update(context_length=7,context_channels=42,context_mode='ordered',memory_target=ARMS[arm]['target'],
        detach_memory=ARMS[arm]['detach_memory'],policy_PM_mask=[20,26],memory_supervision='real_only',
        context_env_mean=torch.tensor(a['X_mean'][:20]),context_env_scale=torch.tensor(a['X_scale'][:20]))
    return cp

def train_all():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');mt=bank(OUT/'real_memory_targets.npz')
    tc=bank(OUT/'train_context.npz')['ordered'];vc=bank(OUT/'validation_context.npz')['ordered']
    ref=read(OUT/'training_reference.json');r=ref['reference'];parent.base.NAMES=ref['feature_names']
    guards=pd.read_csv(OUT/'guard_reference_A.csv',float_precision='round_trip').set_index('seed')
    x=torch.tensor(a['X_normalized'],dtype=torch.float64);y=torch.tensor(a['y_normalized'],dtype=torch.float64)
    vx=torch.tensor((v['X_raw']-a['X_mean'])/a['X_scale'],dtype=torch.float64)
    cx=torch.tensor(tc,dtype=torch.float64);cc=torch.tensor(vc,dtype=torch.float64)
    fits=[];summaries=[];events=[]
    for seed in SEEDS:
        initial=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')['ordered']
        ax=torch.tensor((aux['X_raw']-a['X_mean'])/a['X_scale'],dtype=torch.float64)
        ay=torch.tensor((aux['y_raw']-r['y_min'])/r['y_span'],dtype=torch.float64);ac=torch.tensor(ac,dtype=torch.float64)
        for arm,cfg in ARMS.items():
            start=time.perf_counter();folder=OUT/f'predictor/seed_{seed}/arm_{arm}';folder.mkdir(parents=True)
            for policy in ['rmse_selected','timing_selected','fixed200']:(folder/policy).mkdir()
            my=torch.tensor(mt[cfg['target']],dtype=torch.float64)
            model=imm.InnovationMemoryMLP(r['y_min'],r['y_span'],r['y_mean']);model.load_state_dict(initial)
            opt=torch.optim.Adam(model.parameters(),**parent.base.ADAM)
            trajectory=[];history=[];steps=0;best_time=best_rmse=None
            event('predictor_started',seed=seed,arm=arm,**cfg)
            for ei,order in enumerate(plan['real_orders']):
                rb=[order[k:k+256] for k in range(0,len(order),256)]
                ab=np.array_split(plan['aux_orders'][ei],len(rb));losses=[]
                for ids,auxids in zip(rb,ab):
                    rp=model(x[ids],cx[ids],detach_memory=cfg['detach_memory'])
                    ap=model(ax[auxids],ac[auxids],detach_memory=cfg['detach_memory'])
                    point=((rp-y[ids]).square().sum()+.1*(ap-ay[auxids]).square().sum())/(len(ids)+.1*len(auxids))
                    memory=F.mse_loss(model.memory_output(cx[ids]),my[ids],reduction='mean')
                    loss=point+MEMORY_COEFFICIENT*memory
                    assert torch.isfinite(loss),'Nonfinite objective; no silent repair'
                    opt.zero_grad(set_to_none=True);loss.backward()
                    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
                    witness=None
                    if steps<2:
                        witness=dict(before=parent.base.state(model),optimizer_before=copy.deepcopy(opt.state_dict()),
                            objective=float(loss.detach()),point_loss=float(point.detach()),memory_loss=float(memory.detach()),
                            real_ids=ids,aux_ids=auxids,coefficients=cfg,memory_coefficient=MEMORY_COEFFICIENT,
                            real_X=x[ids],real_context=cx[ids],real_y=y[ids],memory_y=my[ids],
                            aux_X=ax[auxids],aux_context=ac[auxids],aux_y=ay[auxids],
                            gradients={n:q.grad.detach().clone() for n,q in model.named_parameters()})
                    opt.step();steps+=1
                    if witness is not None:
                        witness.update(after=parent.base.state(model),optimizer_after=opt.state_dict(),step=steps)
                        torch.save(witness,folder/f'update_{steps}_witness.pt')
                    losses.append([float(q.detach()) for q in [point,memory,loss]])
                with torch.no_grad():pred=model.raw_output(vx,cc,detach_memory=cfg['detach_memory']).numpy().copy()
                assert np.isfinite(pred).all() and (pred>=0).all();trajectory.append(pred)
                m,_=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,'epoch')
                m.update(epoch=ei+1,optimizer_steps=steps,timing_eligible=parent.eligible(m,guards.loc[seed]))
                for name,value in zip(['point','memory','total'],np.mean(losses,axis=0)):m['train_'+name]=float(value)
                history.append(m)
                if best_rmse is None or m['rmse_all']<best_rmse['rmse_all']:
                    best_rmse=m.copy();torch.save(checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'rmse_selected/model.pt')
                if m['timing_eligible'] and (best_time is None or parent.rank(m)<parent.rank(best_time)):
                    best_time=m.copy();torch.save(checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'timing_selected/model.pt')
            torch.save(checkpoint(model,opt,ref,a,200,seed,arm),folder/'fixed200/model.pt')
            trajectory=np.stack(trajectory);pd.DataFrame(history).to_csv(folder/'training_history.csv',index=False)
            np.savez_compressed(folder/'validation_trajectory.npz',raw_predictions=trajectory)
            with torch.no_grad():
                single=model.raw_output(vx[:1],cc[:1],detach_memory=cfg['detach_memory'])
                mixed=model.raw_output(torch.cat([vx[:1],vx[1:2]*100+100]),torch.cat([cc[:1],cc[1:2]*100+100]),detach_memory=cfg['detach_memory'])[:1]
                torch.testing.assert_close(single,mixed,rtol=1e-12,atol=1e-10)
                encoded=model.context_features(cc)
                diagnostics=dict(context_head_norm=float(model.context_head.weight.norm()),memory_head_norm=float(model.memory_head.weight.norm()),
                    conv_a_displacement=float((model.conv_a.weight-initial['conv_a.weight']).norm()),
                    conv_b_displacement=float((model.conv_b.weight-initial['conv_b.weight']).norm()),
                    validation_last_encoding_std=float(encoded[:,:,-1].std()),
                    policy_PM_weights_unchanged=bool(torch.equal(model.layers[0].weight[:,20:26],initial['layers.0.weight'][:,20:26])))
            epochs={'rmse_selected':best_rmse['epoch'],'fixed200':200,'timing_selected':best_time['epoch'] if best_time else None}
            for policy,epoch in epochs.items():
                if epoch is None:dump(folder/policy/'not_eligible.json',dict(reason='no epoch met frozen guards'));continue
                pred=trajectory[epoch-1];path=folder/policy/'predictions.csv'
                pd.DataFrame(dict(date=v['dates'],observed_pm25=v['y_raw'],observed_lag1=v['observed_lag1'],predicted_pm25=pred)).to_csv(path,index=False)
                m,er=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,policy)
                summaries.append(dict(seed=seed,arm=arm,policy=policy,epoch=epoch,prediction_path=str(path.resolve()),reused=False,**m));events.extend(er)
            fit=dict(seed=seed,arm=arm,**cfg,status='completed',actual_new_fits=1,epochs=200,optimizer_steps=steps,
                rmse_epoch=epochs['rmse_selected'],timing_epoch=epochs['timing_selected'],memory_real_rows=2178,memory_GAN_rows=0,
                pointwise_batch_invariance_checked=True,trainable_parameters=sum(q.numel() for q in model.parameters()),seconds=time.perf_counter()-start,**diagnostics)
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
        rows.append(dict(seed=seed,qualified=True,requirements={k:bool(value) for k,value in req.items()},timing_improved=bool(ok),solved=solved,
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
    cached=pd.read_csv(OUT/'cached_controls.csv',float_precision='round_trip');t=pd.concat([cached,pd.DataFrame(summaries)],ignore_index=True);t=t[t.policy.eq('timing_selected')]
    d=compare_rows(t,'L_level',PRIMARY);d.update(practical_reference=compare_rows(t,'P_pool',PRIMARY),
        previous_MSE_reference=compare_rows(t,'D_mse',PRIMARY),joint_secondary=compare_rows(t,'R_delta','J_joint'),
        no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'screening_decision.json',d)
    for p,h in SOURCES.items():assert sha(p)==h,p
    complete=dict(completed=True,time=now(),actual_new_predictor_fits=len(fits),new_GAN_fits=0,evaluation_rows=len(summaries),
        all_sources_unchanged=True,timing_improved_all_three=d['timing_improved_all_three'],lag_solved_all_three=d['lag_solved_all_three'],
        practical_reference_solved=d['practical_reference']['lag_solved_all_three'],maximum_training_numeric_date='2021-02-21',
        maximum_evaluation_numeric_date='2022-02-28',no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('experiment_completed',**complete)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.prepare:prepare()
    if args.run:run()
    if not(args.prepare or args.run):parser.error('choose --prepare or --run')

if __name__=='__main__':main()
