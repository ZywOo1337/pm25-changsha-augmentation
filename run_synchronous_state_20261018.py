"""Fixed six-fit test of calendar-synchronous historical pollution states.

The complete endpoint inputs, PM gradients, model, objective, initial states,
training orders and physics-qualified GAN endpoints are unchanged. Only the
context construction is changed: environmental and PM history share calendar
dates t-7..t-1. The current generated endpoint never rewrites observed history.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import copy
import hashlib
import json
import shutil
import time
import run_peak_timing_priority_20261018 as parent
from sequence_context_model_20261018 import SequenceContextMLP
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OLD = ROOT / 'outputs/sequence_context_20261018'
PREVIOUS = ROOT / 'outputs/innovation_memory_20261018'
OUT = ROOT / 'outputs/synchronous_state_20261018'
SEEDS = [42, 2026, 3407]
ARMS = {'S_pool': 'pooled', 'S_order': 'ordered'}
PRIMARY = 'S_order'
SOURCES = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def dump(p, v):
    Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2), encoding='utf-8')


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def track(p):
    p = Path(p).resolve()
    h = sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)] == h, p
    SOURCES[str(p)] = h
    return p


def bank(p):
    with np.load(track(p), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def event(name, **values):
    row = dict(time=now(), event=name, **values)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (OUT / 'progress.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def protocol():
    return dict(version='calendar_synchronous_history_v1', primary=PRIMARY,
        matched_control='S_pool', practical_reference='cached P_pool; O_order also disclosed',
        seeds=SEEDS, arms=ARMS, planned_new_predictor_fits=6, new_GAN_fits=0,
        training_end='2021-02-21', gap_days=7, validation=['2021-03-01','2022-02-28'],
        numeric_cap='2022-02-28', no_outer_evaluation=True,
        hypothesis='Preserving full pollution state while pairing past environmental and PM observations on the same dates may improve transition representation. Ordering is tested against the same-value pooled control.',
        endpoint='All original46 full features, including six PM state columns, and gradients retained; no masking or stop-gradient',
        history='ENV20 and PM25 at exactly the same t-7..t-1 dates, seven states; current ENV and current-minus-previous ENV remain in the original46 endpoint head',
        context='normalized21 + repeated seven-state channel std =>42x7; ordered or repeated mean+std pooled; own original training scalers only',
        scope='Comparison of S_order and S_pool isolates order for this state bank. Comparison against old P/O also changes environmental coverage by one day and synthetic-context handling, and cannot isolate alignment alone.',
        difference_from_old='Old ENV[t-6..t] paired with PM[t-7..t-1] was a valid lag representation, not a label-date bug. New context uses one additional past environmental day, and omits current ENV from the context branch only.',
        architecture='Identical unmodified SequenceContextMLP, 8961 parameters, original46 positive64/32 head + two causal Conv42->16->16 + zero16->64 fusion',
        initialization='byte-copy prior complete initial state; all six models begin with identical endpoint function for the same seed; no warm start from validation-selected checkpoints',
        optimizer='CPU float64 deterministic one thread Adam lr.001 betas(.9,.999) eps1e-8 wd0 foreachFalse;200 epochs,1800 updates; old real256 and aux orders unchanged',
        objective='unchanged sum(real normalized squared errors)+.1*sum(aux squared errors), divided by nreal+.1*naux; no phase/slope/peak/EPL/delta auxiliary loss',
        augmentation='Reuse exact109 physics/season/history-qualified R1 GAN endpoints per seed, weight .10;0 new GAN fits or samples; all current synthetic endpoint X46/y values unchanged',
        synthetic_history='Copy native source-position seven observed calendar-synchronous states unchanged; generated current ENV goes only into endpoint X46; no synthetic chronological labels or trajectories',
        physical_limit='Inherited GAN DI/RI soft constraints and derived identities; RI=NO2+MDA8 proxy, not chemical conservation. No newly certified atmospheric dynamics.',
        inference='same-day estimate given current environment and observed history through t-1; no future true values/environment, no shifted prediction dates',
        epoch_selection='Unchanged oldA whole/ordinary RMSE and event miss/false guards, then old weighted timing rank. Also minimum whole RMSE and fixed200. Missing qualification remains missing.',
        timing_gate='Primary vs same-seed same-policy S_pool: lower weighted timing cost, no increase misses/false or matched lag sum, high/event-amplitude RMSE<=1.10 control. Complete3 seeds required.',
        practical_gate='Separately compare complete RMSE-selected S_order against P_pool: no increase overall/high/ordinary RMSE, weighted timing, miss/false; at least one strict timing improvement per seed. No automatic replacement.',
        solved='All3 timing and practical gates, highest observed process offset0 and annual predicted maximum date equals observed maximum date in every seed.',
        reporting='All six fits, all200 epochs, all three selection policies including absent qualification,12 true processes, event/global peak dates and amplitudes, daily detection, phase errors, missed/false and all/high/ordinary RMSE',
        exploratory='Same internal validation year has been repeatedly used. Protocol fixed before these fits is not blind preregistration or independent generalization evidence.',
        novelty='Input-assembly engineering hypothesis; no claim of a new forecasting principle or paper replication',
        no_automatic_adoption=True)


def assemble(n21):
    std = np.repeat(n21.std(axis=2, ddof=0)[:, :, None], 7, axis=2)
    mean = np.repeat(n21.mean(axis=2)[:, :, None], 7, axis=2)
    return dict(normalized21=n21, ordered=np.concatenate([n21,std],axis=1),
                pooled=np.concatenate([mean,std],axis=1))


def prepare():
    assert not OUT.exists(), 'Use a new unique study directory; no overwrite/refit.'
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json', dict(time=now(), protocol=protocol()))
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv']:
        shutil.copyfile(track(OLD/name),OUT/name)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz')
    w=bank(OLD/'context_build_witness.npz')
    ref=read(OUT/'training_reference.json');r=ref['reference']
    assert w['prefix_dates'][-1]=='2022-02-28' and len(w['prefix_dates'])==2557
    assert max(a['dates'])=='2021-02-21' and min(v['dates'])=='2021-03-01' and max(v['dates'])=='2022-02-28'
    ti=a['endpoint_ids'];vi=w['validation_ids']
    built={}
    witness={k:w[k] for k in ['prefix_dates','prefix_env','prefix_pm','validation_ids','env_mean','env_scale','y_min','y_span']}
    for label,ids in [('train',ti),('validation',vi)]:
        history_ids=ids[:,None]+np.arange(-7,0)[None,:]
        assert history_ids.min()>=0
        env=(w['prefix_env'][history_ids]-a['X_mean'][:20])/a['X_scale'][:20]
        pm=(w['prefix_pm'][history_ids]-r['y_min'])/r['y_span']
        n21=np.concatenate([env.transpose(0,2,1),pm[:,None,:]],axis=1)
        built[label]=n21
        np.savez_compressed(OUT/f'{label}_context.npz',**assemble(n21))
        witness[label+'_env_ids']=history_ids;witness[label+'_pm_ids']=history_ids.copy()
    np.savez_compressed(OUT/'context_build_witness.npz',**witness)
    support=dict(real_training_rows=len(ti),validation_rows=len(vi),latest_training_history=str(w['prefix_dates'][ti.max()-1]),
        latest_validation_history=str(w['prefix_dates'][vi.max()-1]),context_shape=[42,7],
        all_history_same_calendar_dates=True,history_ends_at_yesterday=True,
        raw_numeric_files_parsed=0,cached_prefix_numeric_end='2022-02-28',synthetic_history_rewrites=0)
    dump(OUT/'context_support.json',support)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    checks=[]
    for seed in SEEDS:
        shared=OUT/f'shared/seed_{seed}';shared.mkdir(parents=True)
        for name in ['predictor_initial.pt','training_plan.npz']:
            shutil.copyfile(track(OLD/f'shared/seed_{seed}'/name),shared/name)
        gen=OUT/f'generation/seed_{seed}';gen.mkdir(parents=True)
        shutil.copyfile(track(OLD/f'generation/seed_{seed}/accepted.npz'),gen/'accepted.npz')
        aux=bank(gen/'accepted.npz')
        native=built['train'][aux['source_positions']].copy()
        np.savez_compressed(gen/'context.npz',**assemble(native))
        model=SequenceContextMLP(r['y_min'],r['y_span'],r['y_mean'])
        model.load_state_dict(torch.load(shared/'predictor_initial.pt',weights_only=True))
        with torch.no_grad():
            x=torch.from_numpy(a['X_normalized'][:256]);c=assemble(built['train'][:256])
            p=model.raw_output(x,torch.from_numpy(c['ordered'])).numpy()
            np.testing.assert_array_equal(p,model.raw_output(x,torch.from_numpy(c['pooled'])).numpy())
            np.testing.assert_array_equal(p,model.raw_output(x).numpy())
        checks.append(dict(seed=seed,initial_function_exact_old_endpoint=True,parameters=sum(q.numel() for q in model.parameters())))
    cached=pd.read_csv(track(OLD/'validation_metrics.csv'),float_precision='round_trip')
    cached=cached[cached.arm.isin(['P_pool','O_order'])].copy();cached['reused']=True
    cached.to_csv(OUT/'cached_controls.csv',index=False)
    for path in cached.prediction_path:track(path)
    for seed in SEEDS:
        for arm in ['P_pool','O_order']:
            track(OLD/f'predictor/seed_{seed}/arm_{arm}/training_history.csv')
            track(OLD/f'predictor/seed_{seed}/arm_{arm}/validation_trajectory.npz')
    for name in ['run_synchronous_state_20261018.py','check_synchronous_state_20261018.py',
        'sequence_context_model_20261018.py','sequence_context_math_20261018.py','physics_delta_predictor_20261018.py',
        'positive_endpoint_models_20261017.py','run_peak_timing_priority_20261018.py',
        'run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:
        track(ROOT/name)
    # Preserve every previously protected result plus the latest repair and diagnosis.
    protected=read(PREVIOUS/'legacy_protection_hashes.json')
    for path,h in protected.items():assert sha(path)==h,path
    for folder in [OLD,PREVIOUS,ROOT/'diagnostics/lag_root_cause_20261018',ROOT/'diagnostics/innovation_memory_review_20261018']:
        for path in folder.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                protected[str(path.resolve())]=sha(path)
    dump(OUT/'legacy_protection_hashes.json',protected)
    dump(OUT/'initialization_check.json',dict(passed=True,checks=checks,new_model_fits=0,optimizer_steps=0))
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    event('prepared',planned_new_predictor_fits=6,new_GAN_fits=0,**support)


def checkpoint(model,opt,ref,a,epoch,seed,arm):
    cp=parent.base.checkpoint(model,opt,ref,a,epoch,seed,arm)
    cp.update(context_length=7,context_channels=42,context_mode=ARMS[arm],
        history_calendar_rule='ENV and PM both t-7..t-1; no synthetic history rewrite',
        context_env_mean=torch.tensor(a['X_mean'][:20]),context_env_scale=torch.tensor(a['X_scale'][:20]))
    return cp


def train_all():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz')
    tc=bank(OUT/'train_context.npz');vc=bank(OUT/'validation_context.npz')
    ref=read(OUT/'training_reference.json');r=ref['reference'];parent.base.NAMES=ref['feature_names']
    guards=pd.read_csv(OUT/'guard_reference_A.csv',float_precision='round_trip').set_index('seed')
    x=torch.from_numpy(a['X_normalized']);y=torch.from_numpy(a['y_normalized'])
    vx=torch.from_numpy((v['X_raw']-a['X_mean'])/a['X_scale'])
    fits=[];summaries=[];events=[]
    for seed in SEEDS:
        initial=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz')
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');ac=bank(OUT/f'generation/seed_{seed}/context.npz')
        ax=torch.from_numpy((aux['X_raw']-a['X_mean'])/a['X_scale'])
        ay=torch.from_numpy((aux['y_raw']-r['y_min'])/r['y_span'])
        for arm,mode in ARMS.items():
            start=time.perf_counter();folder=OUT/f'predictor/seed_{seed}/arm_{arm}';folder.mkdir(parents=True)
            for policy in ['rmse_selected','timing_selected','fixed200']:(folder/policy).mkdir()
            cx,cc,ca=[torch.from_numpy(t[mode]) for t in [tc,vc,ac]]
            model=SequenceContextMLP(r['y_min'],r['y_span'],r['y_mean']);model.load_state_dict(initial)
            opt=torch.optim.Adam(model.parameters(),**parent.base.ADAM)
            trajectory=[];history=[];steps=0;best_time=best_rmse=None
            event('predictor_started',seed=seed,arm=arm,context_mode=mode)
            for ei,order in enumerate(plan['real_orders']):
                rb=[order[k:k+256] for k in range(0,len(order),256)]
                ab=np.array_split(plan['aux_orders'][ei],len(rb));losses=[]
                for ids,auxids in zip(rb,ab):
                    rp=model(x[ids],cx[ids]);ap=model(ax[auxids],ca[auxids])
                    point=((rp-y[ids]).square().sum()+.1*(ap-ay[auxids]).square().sum())/(len(ids)+.1*len(auxids))
                    assert torch.isfinite(point)
                    opt.zero_grad(set_to_none=True);point.backward()
                    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
                    witness=None
                    if steps<2:
                        witness=dict(before=parent.base.state(model),optimizer_before=copy.deepcopy(opt.state_dict()),
                            objective=float(point.detach()),real_ids=ids,aux_ids=auxids,
                            real_X=x[ids],real_context=cx[ids],real_y=y[ids],
                            aux_X=ax[auxids],aux_context=ca[auxids],aux_y=ay[auxids],
                            gradients={n:q.grad.detach().clone() for n,q in model.named_parameters()})
                    opt.step();steps+=1
                    if witness is not None:
                        witness.update(after=parent.base.state(model),optimizer_after=opt.state_dict(),step=steps)
                        torch.save(witness,folder/f'update_{steps}_witness.pt')
                    losses.append(float(point.detach()))
                with torch.no_grad():pred=model.raw_output(vx,cc).numpy().copy()
                assert np.isfinite(pred).all() and (pred>=0).all();trajectory.append(pred)
                m,_=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,'epoch')
                m.update(epoch=ei+1,optimizer_steps=steps,timing_eligible=parent.eligible(m,guards.loc[seed]),train_point=float(np.mean(losses)))
                history.append(m)
                if best_rmse is None or m['rmse_all']<best_rmse['rmse_all']:
                    best_rmse=m.copy();torch.save(checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'rmse_selected/model.pt')
                if m['timing_eligible'] and (best_time is None or parent.rank(m)<parent.rank(best_time)):
                    best_time=m.copy();torch.save(checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'timing_selected/model.pt')
            torch.save(checkpoint(model,opt,ref,a,200,seed,arm),folder/'fixed200/model.pt')
            trajectory=np.stack(trajectory);pd.DataFrame(history).to_csv(folder/'training_history.csv',index=False)
            np.savez_compressed(folder/'validation_trajectory.npz',raw_predictions=trajectory)
            with torch.no_grad():
                single=model.raw_output(vx[:1],cc[:1]);mixed=model.raw_output(torch.cat([vx[:1],vx[1:2]*100+100]),torch.cat([cc[:1],cc[1:2]*100+100]))[:1]
                torch.testing.assert_close(single,mixed,rtol=1e-12,atol=1e-10)
            epochs={'rmse_selected':best_rmse['epoch'],'fixed200':200,'timing_selected':best_time['epoch'] if best_time else None}
            for policy,epoch in epochs.items():
                if epoch is None:
                    dump(folder/policy/'not_eligible.json',dict(reason='no epoch met unchanged guards'));continue
                pred=trajectory[epoch-1];path=folder/policy/'predictions.csv'
                pd.DataFrame(dict(date=v['dates'],observed_pm25=v['y_raw'],observed_lag1=v['observed_lag1'],predicted_pm25=pred)).to_csv(path,index=False)
                m,er=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,policy)
                summaries.append(dict(seed=seed,arm=arm,policy=policy,epoch=epoch,prediction_path=str(path.resolve()),reused=False,**m));events.extend(er)
            fit=dict(seed=seed,arm=arm,context_mode=mode,status='completed',actual_new_fits=1,epochs=200,optimizer_steps=steps,
                rmse_epoch=epochs['rmse_selected'],timing_epoch=epochs['timing_selected'],real_training_rows=2178,synthetic_rows=109,
                pointwise_batch_invariance_checked=True,trainable_parameters=sum(q.numel() for q in model.parameters()),seconds=time.perf_counter()-start)
            fits.append(fit);dump(folder/'fit_audit.json',fit)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
            pd.DataFrame(summaries).to_csv(OUT/'validation_metrics.csv',index=False)
            pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False)
            event('predictor_completed',**fit)
    return fits,summaries


def compare(t, control, primary, policy):
    rows=[]
    for seed in SEEDS:
        c=t[t.seed.eq(seed)&t.arm.eq(control)&t.policy.eq(policy)]
        q=t[t.seed.eq(seed)&t.arm.eq(primary)&t.policy.eq(policy)]
        if c.empty or q.empty:
            rows.append(dict(seed=seed,qualified=False,improved=False,solved=False));continue
        c,q=c.iloc[0],q.iloc[0]
        req=dict(weighted_lag_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            high_guard=q.rmse_high<=1.1*c.rmse_high,amplitude_guard=q.event_peak_amplitude_rmse<=1.1*c.event_peak_amplitude_rmse)
        if control=='P_pool':
            req.update(all_RMSE_not_more=q.rmse_all<=c.rmse_all,high_RMSE_not_more=q.rmse_high<=c.rmse_high,
                       ordinary_RMSE_not_more=q.rmse_clean<=c.rmse_clean)
        ok=all(req.values());solved=bool(ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        rows.append(dict(seed=seed,qualified=True,requirements={k:bool(v) for k,v in req.items()},improved=bool(ok),solved=solved))
    return dict(control=control,primary=primary,policy=policy,results=rows,improved_all_three=all(x['improved'] for x in rows),solved_all_three=all(x['solved'] for x in rows))


def run():
    global SOURCES
    assert not (OUT/'training_started.json').exists(), 'No silent refit or resume.'
    assert read(OUT/'protocol_before_training.json')['protocol']==protocol()
    SOURCES=read(OUT/'prepared_source_hashes.json')
    assert read(OUT/'pretraining_check.json')['passed']
    for p,h in SOURCES.items():assert sha(p)==h,p
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    snapshot=OUT/'code_snapshot';snapshot.mkdir()
    for p in list(SOURCES):
        if Path(p).suffix=='.py':shutil.copyfile(p,snapshot/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),planned_new_predictor_fits=6,new_GAN_fits=0,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    fits,summaries=train_all()
    cached=pd.read_csv(OUT/'cached_controls.csv',float_precision='round_trip')
    t=pd.concat([cached,pd.DataFrame(summaries)],ignore_index=True)
    primary=compare(t,'S_pool',PRIMARY,'timing_selected')
    practical=compare(t,'P_pool',PRIMARY,'rmse_selected')
    decision=dict(primary=primary,practical=practical,no_adoption=True,
                  solved=bool(primary['solved_all_three'] and practical['solved_all_three']))
    dump(OUT/'screening_decision.json',decision)
    for p,h in SOURCES.items():assert sha(p)==h,p
    complete=dict(completed=True,time=now(),actual_new_predictor_fits=len(fits),new_GAN_fits=0,evaluation_rows=len(summaries),
        all_sources_unchanged=True,primary_improved_all_three=primary['improved_all_three'],lag_solved_all_three=decision['solved'],
        maximum_training_numeric_date='2021-02-21',maximum_evaluation_numeric_date='2022-02-28',no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('experiment_completed',**complete)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');args=p.parse_args()
    if args.prepare:prepare()
    if args.run:run()
    if not(args.prepare or args.run):p.error('choose --prepare or --run')


if __name__=='__main__':main()
