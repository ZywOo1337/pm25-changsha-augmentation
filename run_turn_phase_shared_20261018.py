"""Fixed paired six-fit shared turning-phase supervision experiment."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone, timedelta
import run_peak_timing_priority_20261018 as parent
from turn_phase_model_20261018 import TurnPhaseMLP
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'outputs/sequence_context_20261018'
PREVIOUS=ROOT/'outputs/tabular_signal_20261018'
OUT=ROOT/'outputs/turn_phase_shared_20261018'
SEEDS=[42,2026,3407]
ARMS={'T0_point':0.,'T_phase':1.}
PRIMARY='T_phase'
EPS=5.
GRADIENT_BUDGET=.20
SOURCES={}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def event(name,**kw):
    row={'time':now(),'event':name,**kw}
    print(json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def phase_labels(y):
    """Interior labels only; t+1 is a supervised training target, not input."""
    y=np.asarray(y);labels=np.full(len(y),4,np.int64);valid=np.zeros(len(y),bool)
    back=y[1:-1]-y[:-2];ahead=y[2:]-y[1:-1]
    part=np.full(len(back),4,np.int64)
    for code,mask in [(0,(back>EPS)&(ahead>EPS)),(1,(back>EPS)&(ahead < -EPS)),
                      (2,(back < -EPS)&(ahead < -EPS)),(3,(back < -EPS)&(ahead>EPS))]:part[mask]=code
    labels[1:-1]=part;valid[1:-1]=True
    return labels,valid

def phase_loss(logits,labels,valid,weights):
    if not bool(valid.any()):return logits.sum()*0
    return F.cross_entropy(logits[valid],labels[valid],weight=weights,reduction='mean')

def protocol():
    return dict(version='shared_turning_phase_v1',primary=PRIMARY,matched_control='T0_point',practical_reference='P_pool',
      seeds=SEEDS,arms=ARMS,planned_new_predictor_fits=6,new_GAN_fits=0,
      training_end='2021-02-21',gap_days=7,validation=['2021-03-01','2022-02-28'],numeric_cap='2022-02-28',no_outer_evaluation=True,
      hypothesis='An explicit retrospective turning-phase supervised task may make the shared complete concentration representation more sensitive to a peak/decline transition without removing physical PM state.',
      difference='Absolute concentration head unchanged, original46 inputs including six PM state columns and all gradients retained; five-class auxiliary head shares second ReLU32. Unlike prior HGB phase gating, no inferred or true phase selects concentration branches. Unlike threshold BCE, labels distinguish both incoming and outgoing daily signs.',
      phase_classes=['rise','peak_turn','fall','trough_turn','other'],phase_epsilon=EPS,
      phase_formula='For interior real training endpoints, classify sign(y_t-y_tminus1) and sign(y_tplus1-y_t) with strict +/-5 threshold; either near-flat => other. No concentration threshold in phase label.',
      label_boundary='Exclude first and last training rows; t+1 label only within training cutoff. No synthetic temporal labels; no validation labels in optimizer.',
      phase_weights='1/sqrt(full-training class counts), passed to weighted-mean CE; constant per class for all six fits',
      concentration='Exact original P_pool absolute positive head, original46 scalers and same pooled42x7 current/past context; no history mask, detach, delta concentration target or timeshift',
      phase_head='Linear32->5 after shared second ReLU; added165 parameters; total9126; same full initial state in both arms',
      auxiliary_strength='Per seed fixed before fitting: lambda=.20*||d real-only normalized MSE/dh32||F / ||d weighted phase CE/dh32||F at saved initialization on entire training rows; no aux or validation in calibration; no later adaptation',
      auxiliary_strength_limit='20% is initial hidden-gradient norm budget, not a guarantee about later optimizer updates or a novel weighting method',
      initialization='Copy full original P_pool initial state; independent seed+181090 initializes phase head; no validation-selected warm start',
      optimizer='Unchanged CPUfloat64 deterministic1thread Adam lr.001 betas(.9,.999) eps1e-8 wd0 foreachFalse,200epochs1800updates,real256; identical old real/aux plans',
      point='sum(real normalized squared errors)+.1*sum(aux errors), divided by nreal+.1*naux; coefficient unchanged',
      augmentation='Same109 previously physics/season/history qualified R1 GAN endpoints per seed weight.10, exact original P_pool generated endpoint/native-history attachment,0newGANfits; generated endpoints are not new observed processes',
      physics='Inherited GAN DI/RI soft constraints and derived identities retained. RI=NO2+MDA8 proxy, not chemical conservation. No new downstream physical dynamics penalty.',
      inference='Same-day estimation given current environment and PM through t-1; phase probabilities use identical inputs; no future PM/environment as inference input, no curve shift, no phase gate',
      preliminary='Training-only fixed three-year OOF classifier feasibility in diagnostics/turn_phase_training_20261018; no parameter search; phase plausibility rather than guarantee of timing benefit',
      selection='Unchanged original A error/miss/false guards and timing rank; also wholeRMSEselected and fixed200. No eligible timing epoch stays missing.',
      main_comparison='Same-policy paired six-fit T_phase versus T0_point; main reported practical policy is rmse_selected. Also disclose timing_selected/fixed200 and cached P_pool.',
      timing_gate='For each of3seeds, weighted timing strictly lower, no more missed/false events or matched absolute-lag sum, overall/high/ordinary/event-amplitude RMSE not higher than matched control.',
      solved='All3 main gates plus highest observed event offset0 and annual predicted maximum date=observed maximum date for all3seeds.',
      reporting='All3seeds/allarms/allpolicies/12events, phase confusion and probabilities on held-validation interior rows for retrospective diagnosis only, missed/false, dates/amplitude and overall/high/ordinary RMSE',
      exploration='Internal validation year heavily reused; fixed current design is not blind preregistration or independent generalization evidence; no posthoc successful seed/date/epoch claim',
      novelty='Standard multitask auxiliary supervised representation, an engineering hypothesis; not claimed as a new principle or full patent reproduction',no_automatic_adoption=True)

def prepare():
    assert not OUT.exists(),'Use new directory; never overwrite or refit'
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv','train_context.npz','validation_context.npz']:
        shutil.copyfile(track(OLD/name),OUT/name)
    a=bank(OUT/'training_arrays.npz');ref=read(OUT/'training_reference.json');r=ref['reference']
    assert a['dates'][0]=='2015-03-08' and a['dates'][-1]=='2021-02-21'
    labels,valid=phase_labels(a['y_raw']);counts=np.bincount(labels[valid],minlength=5);weights=1/np.sqrt(counts)
    np.savez_compressed(OUT/'training_phase_labels.npz',labels=labels,valid=valid,class_counts=counts,class_weights=weights,
        label_dates=a['dates'],incoming_delta=np.r_[np.nan,np.diff(a['y_raw'])],outgoing_delta=np.r_[np.diff(a['y_raw']),np.nan])
    dump(OUT/'label_support.json',dict(valid=int(valid.sum()),counts=counts.tolist(),class_weights=weights.tolist(),
        first_label_date=a['dates'][valid][0],last_label_date=a['dates'][valid][-1],last_supervision_value_date=a['dates'][-1],
        synthetic_phase_labels=0,validation_phase_labels_in_training=0))
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    x=torch.from_numpy(a['X_normalized']);cx=torch.from_numpy(bank(OUT/'train_context.npz')['pooled'])
    y=torch.from_numpy(a['y_normalized']);lab=torch.from_numpy(labels);mask=torch.from_numpy(valid);w=torch.from_numpy(weights)
    checks=[]
    for seed in SEEDS:
        shared=OUT/f'shared/seed_{seed}';shared.mkdir(parents=True)
        torch.manual_seed(seed+181090)
        model=TurnPhaseMLP(r['y_min'],r['y_span'],r['y_mean'])
        oldstate=torch.load(track(OLD/f'shared/seed_{seed}/predictor_initial.pt'),weights_only=True)
        state=parent.base.state(model)
        for key,value in oldstate.items():state[key]=value.clone()
        model.load_state_dict(state);torch.save(state,shared/'predictor_initial.pt')
        shutil.copyfile(track(OLD/f'shared/seed_{seed}/training_plan.npz'),shared/'training_plan.npz')
        pred,raw,logits,h=model.outputs(x,cx)
        point=(pred-y).square().mean();ce=phase_loss(logits,lab,mask,w)
        gp=torch.autograd.grad(point,h,retain_graph=True)[0];gc=torch.autograd.grad(ce,h)[0]
        coefficient=GRADIENT_BUDGET*float(gp.norm())/float(gc.norm())
        assert np.isfinite(coefficient) and coefficient>0
        dump(shared/'phase_coefficient.json',dict(seed=seed,lambda_value=coefficient,point_loss=float(point.detach()),phase_CE=float(ce.detach()),
          point_hidden_gradient_norm=float(gp.norm()),phase_hidden_gradient_norm=float(gc.norm()),initial_gradient_budget=GRADIENT_BUDGET,
          calibrated_using='real training rows only, no synthetic or validation',phase_rows=int(valid.sum())))
        from sequence_context_model_20261018 import SequenceContextMLP
        base=SequenceContextMLP(r['y_min'],r['y_span'],r['y_mean']);base.load_state_dict(oldstate)
        with torch.no_grad():np.testing.assert_array_equal(raw.numpy(),base.raw_output(x,cx).numpy())
        gen=OUT/f'generation/seed_{seed}';gen.mkdir(parents=True)
        for name in ['accepted.npz','context.npz']:shutil.copyfile(track(OLD/f'generation/seed_{seed}'/name),gen/name)
        checks.append(dict(seed=seed,initial_point_function_exact=True,lambda_value=coefficient,parameters=sum(q.numel() for q in model.parameters())))
    cached=pd.read_csv(track(OLD/'validation_metrics.csv'),float_precision='round_trip');cached=cached[cached.arm.eq('P_pool')].copy();cached['reused']=True
    cached.to_csv(OUT/'cached_controls.csv',index=False)
    for path in cached.prediction_path:track(path)
    for seed in SEEDS:track(OLD/f'predictor/seed_{seed}/arm_P_pool/validation_trajectory.npz')
    protected=read(PREVIOUS/'legacy_protection_hashes.json')
    for p,h in protected.items():assert sha(p)==h,p
    for folder in [PREVIOUS,ROOT/'diagnostics/tabular_signal_review_20261018']:
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p.resolve())]=sha(p)
    dump(OUT/'legacy_protection_hashes.json',protected)
    for name in ['run_turn_phase_shared_20261018.py','turn_phase_model_20261018.py','sequence_context_model_20261018.py',
      'sequence_context_math_20261018.py','physics_delta_predictor_20261018.py','positive_endpoint_models_20261017.py',
      'run_peak_timing_priority_20261018.py','run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:
        track(ROOT/name)
    dump(OUT/'initialization_check.json',dict(passed=True,checks=checks,new_fits=0))
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    event('prepared',planned_fits=6,counts=counts.tolist(),phase_valid=int(valid.sum()))

def checkpoint(model,opt,ref,a,epoch,seed,arm,coefficient):
    cp=parent.base.checkpoint(model,opt,ref,a,epoch,seed,arm)
    cp.update(architecture='TurnPhaseMLP shared32+Linear32to5',context_mode='pooled',phase_coefficient=coefficient,
      phase_classes=['rise','peak_turn','fall','trough_turn','other'],phase_future_input=False)
    return cp

def train_all():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');lab=bank(OUT/'training_phase_labels.npz')
    tc=bank(OUT/'train_context.npz');vc=bank(OUT/'validation_context.npz');ref=read(OUT/'training_reference.json');r=ref['reference'];parent.base.NAMES=ref['feature_names']
    guards=pd.read_csv(OUT/'guard_reference_A.csv',float_precision='round_trip').set_index('seed')
    x=torch.from_numpy(a['X_normalized']);y=torch.from_numpy(a['y_normalized']);cx=torch.from_numpy(tc['pooled'])
    vx=torch.from_numpy((v['X_raw']-a['X_mean'])/a['X_scale']);cc=torch.from_numpy(vc['pooled'])
    labels=torch.from_numpy(lab['labels']);valid=torch.from_numpy(lab['valid']);weights=torch.from_numpy(lab['class_weights'])
    summaries=[];events=[];fits=[]
    for seed in SEEDS:
        initial=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz');cal=read(OUT/f'shared/seed_{seed}/phase_coefficient.json')
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')
        ax=torch.from_numpy((aux['X_raw']-a['X_mean'])/a['X_scale']);ay=torch.from_numpy((aux['y_raw']-r['y_min'])/r['y_span']);ca=torch.from_numpy(ac['pooled'])
        for arm,multiplier in ARMS.items():
            start=time.perf_counter();folder=OUT/f'predictor/seed_{seed}/arm_{arm}';folder.mkdir(parents=True)
            for policy in ['rmse_selected','timing_selected','fixed200']:(folder/policy).mkdir()
            coefficient=multiplier*cal['lambda_value']
            model=TurnPhaseMLP(r['y_min'],r['y_span'],r['y_mean']);model.load_state_dict(initial)
            opt=torch.optim.Adam(model.parameters(),**parent.base.ADAM)
            trajectory=[];phase_trajectory=[];history=[];steps=0;best_rmse=best_time=None
            event('predictor_started',seed=seed,arm=arm,coefficient=coefficient)
            for ei,order in enumerate(plan['real_orders']):
                rb=[order[k:k+256] for k in range(0,len(order),256)];ab=np.array_split(plan['aux_orders'][ei],len(rb));losses=[]
                for ids,auxids in zip(rb,ab):
                    rp,_,logits,_=model.outputs(x[ids],cx[ids]);ap=model(ax[auxids],ca[auxids])
                    point=((rp-y[ids]).square().sum()+.1*(ap-ay[auxids]).square().sum())/(len(ids)+.1*len(auxids))
                    ce=phase_loss(logits,labels[ids],valid[ids],weights);loss=point+coefficient*ce
                    assert torch.isfinite(loss)
                    opt.zero_grad(set_to_none=True);loss.backward()
                    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
                    witness=None
                    if steps<2:
                        witness=dict(before=parent.base.state(model),optimizer_before=copy.deepcopy(opt.state_dict()),
                          objective=float(loss.detach()),point_loss=float(point.detach()),phase_loss=float(ce.detach()),coefficient=coefficient,
                          real_ids=ids,aux_ids=auxids,real_X=x[ids],real_context=cx[ids],real_y=y[ids],
                          aux_X=ax[auxids],aux_context=ca[auxids],aux_y=ay[auxids],phase_labels=labels[ids],phase_valid=valid[ids],class_weights=weights,
                          gradients={n:q.grad.detach().clone() for n,q in model.named_parameters()})
                    opt.step();steps+=1
                    if witness is not None:
                        witness.update(after=parent.base.state(model),optimizer_after=copy.deepcopy(opt.state_dict()),step=steps)
                        torch.save(witness,folder/f'update_{steps}_witness.pt')
                    losses.append([float(q.detach()) for q in [point,ce,loss]])
                with torch.no_grad():_,raw,logits,_=model.outputs(vx,cc);pred=raw.numpy().copy();plog=logits.numpy().copy()
                assert np.isfinite(pred).all() and (pred>=0).all() and np.isfinite(plog).all()
                trajectory.append(pred);phase_trajectory.append(plog)
                m,_=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,'epoch')
                m.update(epoch=ei+1,optimizer_steps=steps,timing_eligible=parent.eligible(m,guards.loc[seed]))
                for name,value in zip(['point','phase','total'],np.mean(losses,axis=0)):m['train_'+name]=float(value)
                history.append(m)
                if best_rmse is None or m['rmse_all']<best_rmse['rmse_all']:
                    best_rmse=m.copy();torch.save(checkpoint(model,opt,ref,a,ei+1,seed,arm,coefficient),folder/'rmse_selected/model.pt')
                if m['timing_eligible'] and (best_time is None or parent.rank(m)<parent.rank(best_time)):
                    best_time=m.copy();torch.save(checkpoint(model,opt,ref,a,ei+1,seed,arm,coefficient),folder/'timing_selected/model.pt')
            torch.save(checkpoint(model,opt,ref,a,200,seed,arm,coefficient),folder/'fixed200/model.pt')
            trajectory=np.stack(trajectory);phase_trajectory=np.stack(phase_trajectory)
            pd.DataFrame(history).to_csv(folder/'training_history.csv',index=False)
            np.savez_compressed(folder/'validation_trajectory.npz',raw_predictions=trajectory,phase_logits=phase_trajectory)
            if arm=='T0_point':
                old=bank(OLD/f'predictor/seed_{seed}/arm_P_pool/validation_trajectory.npz')['raw_predictions']
                np.testing.assert_allclose(trajectory,old,rtol=1e-12,atol=1e-10)
                dump(folder/'exact_point_control_check.json',dict(passed=True,max_error=float(abs(trajectory-old).max()),epochs=200))
            epochs={'rmse_selected':best_rmse['epoch'],'timing_selected':best_time['epoch'] if best_time else None,'fixed200':200}
            for policy,epoch in epochs.items():
                if epoch is None:dump(folder/policy/'not_eligible.json',dict(reason='no epoch met unchanged original guards'));continue
                pred=trajectory[epoch-1];path=folder/policy/'predictions.csv'
                table=pd.DataFrame(dict(date=v['dates'],observed_pm25=v['y_raw'],observed_lag1=v['observed_lag1'],predicted_pm25=pred))
                logits=phase_trajectory[epoch-1];probs=np.exp(logits-logits.max(axis=1,keepdims=True));probs/=probs.sum(axis=1,keepdims=True)
                for k in range(5):table[f'phase_probability_{k}']=probs[:,k]
                table.to_csv(path,index=False)
                m,er=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,policy)
                summaries.append(dict(seed=seed,arm=arm,policy=policy,epoch=epoch,prediction_path=str(path.resolve()),reused=False,**m));events.extend(er)
            fit=dict(seed=seed,arm=arm,status='completed',actual_new_fits=1,epochs=200,optimizer_steps=steps,
              rmse_epoch=epochs['rmse_selected'],timing_epoch=epochs['timing_selected'],real_rows=2178,aux_rows=109,phase_rows=int(lab['valid'].sum()),
              phase_coefficient=coefficient,parameters=sum(q.numel() for q in model.parameters()),seconds=time.perf_counter()-start)
            fits.append(fit);dump(folder/'fit_audit.json',fit)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False);pd.DataFrame(summaries).to_csv(OUT/'validation_metrics.csv',index=False)
            pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False);event('predictor_completed',**fit)
    return fits,summaries

def compare(t,policy):
    rows=[]
    for seed in SEEDS:
        c=t[t.seed.eq(seed)&t.arm.eq('T0_point')&t.policy.eq(policy)];q=t[t.seed.eq(seed)&t.arm.eq(PRIMARY)&t.policy.eq(policy)]
        if c.empty or q.empty:rows.append(dict(seed=seed,qualified=False,improved=False,solved=False));continue
        c,q=c.iloc[0],q.iloc[0]
        req=dict(weighted_timing_lower=q.weighted_timing_cost<c.weighted_timing_cost,
          misses_not_more=q.n_missed_events<=c.n_missed_events,false_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
          matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
          overall_not_more=q.rmse_all<=c.rmse_all,high_not_more=q.rmse_high<=c.rmse_high,ordinary_not_more=q.rmse_clean<=c.rmse_clean,
          event_amplitude_not_more=q.event_peak_amplitude_rmse<=c.event_peak_amplitude_rmse)
        improved=all(req.values());solved=bool(improved and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        rows.append(dict(seed=seed,qualified=True,requirements={k:bool(v) for k,v in req.items()},improved=bool(improved),solved=solved))
    return dict(policy=policy,results=rows,improved_all_three=all(q['improved'] for q in rows),solved_all_three=all(q['solved'] for q in rows))

def run():
    global SOURCES
    assert not (OUT/'training_started.json').exists(),'No silent refit'
    assert read(OUT/'protocol_before_training.json')['protocol']==protocol()
    assert read(OUT/'pretraining_check.json')['passed']
    assert read(ROOT/'diagnostics/turn_phase_training_20261018/completion_receipt.json')['completed']
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,h in SOURCES.items():assert sha(p)==h,p
    for p in [ROOT/'turn_phase_math_20261018.py',ROOT/'check_turn_phase_shared_20261018.py',ROOT/'diagnostics/turn_phase_training_20261018/completion_receipt.json']:track(p)
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    snap=OUT/'code_snapshot';snap.mkdir()
    for p in list(SOURCES):
        if Path(p).suffix=='.py':shutil.copyfile(p,snap/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),planned_fits=6,new_GAN_fits=0,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    fits,summaries=train_all();t=pd.DataFrame(summaries)
    decisions=[compare(t,policy) for policy in ['rmse_selected','timing_selected','fixed200']]
    dump(OUT/'screening_decision.json',dict(main=decisions[0],all_policies=decisions,no_automatic_adoption=True,solved=decisions[0]['solved_all_three']))
    for p,h in SOURCES.items():assert sha(p)==h,p
    complete=dict(completed=True,finished_at=now(),actual_new_predictor_fits=len(fits),new_GAN_fits=0,optimizer_steps=sum(f['optimizer_steps'] for f in fits),
       all_sources_unchanged=True,maximum_training_date='2021-02-21',maximum_evaluation_date='2022-02-28',no_outer_evaluation=True,
       solved=decisions[0]['solved_all_three'],exploratory=True)
    dump(OUT/'run_complete.json',complete);event('experiment_completed',**complete)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');args=p.parse_args()
    if args.prepare:prepare()
    if args.run:run()
    if not(args.prepare or args.run):p.error('choose --prepare or --run')
if __name__=='__main__':main()
