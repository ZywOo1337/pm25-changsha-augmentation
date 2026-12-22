"""Peak-time-first inner pilot: real peak-order loss and PM-history ablation.

18 fresh matched trajectories, no new GAN fits. Current-day inference remains
unchanged; time pairs exist only in supervised real training chronology.
"""
from pathlib import Path
import argparse
import shutil
import time
import run_seasonal_hybrid_pilot_20261017 as base
import peak_order_loss_20261018 as pl
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_timing_priority_20261018'
OLD=ROOT/'outputs/projected_history_hybrid_20261017'
SEEDS=[42,2026,3407]
ARMS={f'{mask}_{name}':dict(history_on=mask=='F',lam=lam) for mask in ['F','E']
      for name,lam in [('mse',0.),('p01',.1),('p05',.5)]}
PRIMARY='F_p05'
SOURCES={}
sha,read,dump,now=base.sha,base.read,base.dump,base.now


def track(p):
    p=Path(p).resolve();d=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==d,p
    SOURCES[str(p)]=d;return p
def event(name,**kw):
    row=dict(time=now(),event=name);row.update(kw)
    print(base.json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(base.json.dumps(row,ensure_ascii=False)+'\n')


def protocol():
    return dict(version='peak_order_timing_priority_inner_v1',client_date='2026-10-18',
        fit_end='2021-02-21',validation=['2021-03-01','2022-02-28'],gap_days=7,
        seeds=SEEDS,arms=ARMS,primary=PRIMARY,new_GAN_fits=0,reused_GANs=3,
        augmentation='byte-identical previous repaired R1 pool109, auxiliary weight.10; GAN season/physics retained',
        predictor='same positive26/64/32MLP float64Adam lr.001, real256 batches,200epochs,1800updates',
        feature_ablation='F has all26; E sets last6 normalized PM-history columns tozero in real/aux/validation; other20same, same parameter initialization/count',
        peak_supervision='real training consecutive observed>75 runs, first maximum per run, neighbours offsets[-2,-1,1,2] inside training prefix with lower observed concentration; never synthetic adjacency',
        pair_margin='0.5*(true_peak_y-true_neighbour_y)/own_train_y_span',
        pair_weights='max(true_peak_y-75,1); positive weighted mean within each pair minibatch',
        objective='unchanged weighted pointMSE + lambda * weighted mean relu(margin-(f_peak-f_neighbour))^2',
        lambdas=[0.,.1,.5],pair_orders='seed+181018 permutations,200xNpairs, each epoch partitioned across9unchanged real batches',
        validation_not_in_training_pairs=True,future_features_at_inference=False,posthoc_prediction_time_shift=False,
        timing_epoch_guard='allRMSE <= 1.10*old real-only A selected; cleanRMSE <=1.05*A; missed true events <=A; false predicted events <=A+1',
        timing_epoch_rank=['excess-weighted absolute peak lag with3day missed-event penalty',
            'negative excess-weighted exactly-on-time fraction','false events','event peak amplitude RMSE','allRMSE','first epoch'],
        event_excess_weight='max(observed event peak-75,1), normalized over all observed events incl misses',
        no_eligible_epoch='timing-selected prediction absent; no fallback; retain RMSE-selected and fixed200',
        policies=['timing_selected','rmse_selected','fixed200'],
        selection_applied_to_all_arms=True,control='F_mse trajectories must reproduce previousR1_w010 exactly; timing-selected F_mse is matched loss control',
        timing_gate='primary vs same-seed timing-selected F_mse: weighted timing cost lower, no more missed/false events, matched lag sum not greater; guards hold; highRMSE/event amplitudeRMSE <=1.10*control',
        solved_gate='timing gate all3seeds AND highest observed event matched offset0 AND global predicted maximum date equals observed maximum date in all3; no automatic adoption',
        design_is_exploratory='same internal year already examined; preliminary old-trajectory timing scan disclosed; predeclared before NEW fits, not blinded preregistration',
        no_outer_evaluation=True,numeric_cap='2022-02-28',GAN_training_cap='2021-02-21',
        existing_work='prior delta/phase experts and EPL weighting are distinct; this changes real chronological peak-neighbour ordering objective',
        reference='DILATE separates shape/time criteria; not implementing softDTW or claiming DILATE reproduction',
        reference_url='https://proceedings.neurips.cc/paper_files/paper/2019/hash/466accbac9a66b805ba50e42ad715740-Abstract.html')


def prepare():
    if OUT.exists():raise FileExistsError('Unique study folder required')
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    for name in ['training_arrays.npz','training_reference.json','validation_arrays.npz','split.json']:
        shutil.copyfile(track(OLD/name),OUT/name)
    a=np.load(OUT/'training_arrays.npz');ref=read(OUT/'training_reference.json')['reference']
    assert max(a['dates'].tolist())=='2021-02-21' and len(a['y_raw'])==2178
    pairs=pl.build_pairs(a['y_raw'],a['dates'],ref['y_span'])
    np.savez_compressed(OUT/'real_peak_pairs.npz',**pairs)
    counts=dict(high_runs=len(pairs['high_run_peaks']),positive_pairs=len(pairs['margin']),
        max_pair_date=max(a['dates'][np.r_[pairs['peak_indices'],pairs['neighbour_indices']]].tolist()),
        no_synthetic_pairs=True,no_validation_pairs=True)
    assert counts['high_runs']==129 and counts['positive_pairs']==504
    dump(OUT/'training_pair_support.json',counts)
    for seed in SEEDS:
        shared=OUT/f'shared/seed_{seed}';shared.mkdir(parents=True)
        for name in ['predictor_initial.pt','training_plan.npz']:
            shutil.copyfile(track(OLD/f'shared/seed_{seed}'/name),shared/name)
        pairs_rng=np.random.default_rng(seed+181018)
        np.savez_compressed(shared/'pair_orders.npz',orders=np.stack([pairs_rng.permutation(len(pairs['margin'])) for _ in range(200)]))
        gen=OUT/f'generation/seed_{seed}';gen.mkdir(parents=True)
        shutil.copyfile(track(OLD/f'generation/seed_{seed}/arm_R1/accepted.npz'),gen/'accepted.npz')
        track(OLD/f'predictor/seed_{seed}/arm_R1_w010/validation_trajectory.npz')
    oldmetrics=pd.read_csv(track(OLD/'validation_metrics.csv'),float_precision='round_trip')
    baseline=oldmetrics[oldmetrics.arm.eq('A')&oldmetrics.policy.eq('selected')].copy()
    assert len(baseline)==3
    baseline.to_csv(OUT/'guard_reference_A.csv',index=False)
    for name in ['run_peak_timing_priority_20261018.py','peak_order_loss_20261018.py',
                 'run_seasonal_hybrid_pilot_20261017.py','positive_endpoint_models_20261017.py']:
        track(ROOT/name)
    dump(OUT/'synthetic_loss_check.json',pl.synthetic_check())
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    event('prepared',**counts,planned_new_MLP_fits=18,new_GAN_fits=0)


def scores(dates,y,lag,pred,seed,arm,policy):
    rows,em=base.event_metrics(dates,y,pred,seed,arm,policy)
    weight=np.array([max(r['observed_peak']-75.,1.) for r in rows])
    cost=np.array([abs(r['peak_offset_days']) if r['matched'] else 3. for r in rows])
    ontime=np.array([r['matched'] and r['peak_offset_days']==0 for r in rows])
    result=dict(**base.metrics(dates,y,lag,pred),**em,
        weighted_timing_cost=float(np.dot(weight,cost)/weight.sum()),
        weighted_on_time_fraction=float(np.dot(weight,ontime)/weight.sum()),
        on_time_events=int(ontime.sum()),on_time_fraction=float(ontime.mean()))
    highest=max(rows,key=lambda r:r['observed_peak'])
    result.update(highest_event_matched=highest['matched'],highest_event_offset_days=highest['peak_offset_days'])
    return result,rows


def eligible(m,a):
    return bool(m['rmse_all']<=1.1*a['rmse_all'] and m['rmse_clean']<=1.05*a['rmse_clean'] and
                m['n_missed_events']<=a['n_missed_events'] and m['n_false_predicted_events']<=a['n_false_predicted_events']+1)


def rank(m):
    return (m['weighted_timing_cost'],-m['weighted_on_time_fraction'],m['n_false_predicted_events'],
            m['event_peak_amplitude_rmse'],m['rmse_all'],m['epoch'])


def train_all():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with np.load(OUT/'training_arrays.npz') as z:a={k:z[k].copy() for k in z.files}
    with np.load(OUT/'validation_arrays.npz') as z:v={k:z[k].copy() for k in z.files}
    with np.load(OUT/'real_peak_pairs.npz') as z:pairs={k:z[k].copy() for k in z.files}
    ref=read(OUT/'training_reference.json');r=ref['reference']
    guards=pd.read_csv(OUT/'guard_reference_A.csv',float_precision='round_trip').set_index('seed')
    fits=[];summaries=[];events=[]
    for seed in SEEDS:
        initial=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        with np.load(OUT/f'shared/seed_{seed}/training_plan.npz') as z:orders=z['real_orders'].copy();auxorders=z['aux_orders'].copy()
        with np.load(OUT/f'shared/seed_{seed}/pair_orders.npz') as z:pairorders=z['orders'].copy()
        with np.load(OUT/f'generation/seed_{seed}/accepted.npz') as z:aux={k:z[k].copy() for k in z.files}
        for arm,cfg in ARMS.items():
            folder=OUT/f'predictor/seed_{seed}/arm_{arm}';folder.mkdir(parents=True)
            x=a['X_normalized'].copy();vx=(v['X_raw']-a['X_mean'])/a['X_scale'];ax=(aux['X_raw']-a['X_mean'])/a['X_scale']
            if not cfg['history_on']:x[:,-6:]=0;vx[:,-6:]=0;ax[:,-6:]=0
            x,vx,ax=[torch.tensor(t,dtype=torch.float64) for t in [x,vx,ax]]
            y=torch.tensor(a['y_normalized'],dtype=torch.float64)
            ay=torch.tensor((aux['y_raw']-r['y_min'])/r['y_span'],dtype=torch.float64)
            margin=torch.tensor(pairs['margin'],dtype=torch.float64);pw=torch.tensor(pairs['weight'],dtype=torch.float64)
            model=base.PositiveEndpointMLP(r['y_min'],r['y_span'],r['y_mean']);model.load_state_dict(initial)
            opt=torch.optim.Adam(model.parameters(),**base.ADAM)
            trajectory=[];history=[];steps=0;best_time=None;best_rmse=None;start=time.perf_counter()
            for policy in ['timing_selected','rmse_selected','fixed200']:(folder/policy).mkdir()
            event('predictor_started',seed=seed,arm=arm,**cfg)
            for ei,order in enumerate(orders):
                rb=[order[k:k+256] for k in range(0,len(order),256)]
                ab=np.array_split(auxorders[ei],len(rb));pb=np.array_split(pairorders[ei],len(rb))
                for ids,auxids,pairids in zip(rb,ab,pb):
                    rp=model(x[ids]);ap=model(ax[auxids])
                    point=((rp-y[ids]).square().sum()+.1*(ap-ay[auxids]).square().sum())/(len(ids)+.1*len(auxids))
                    pairloss=point.new_zeros(())
                    if cfg['lam']:
                        pi=pairs['peak_indices'][pairids];ni=pairs['neighbour_indices'][pairids]
                        pairloss=pl.peak_order_loss(model(x[pi]),model(x[ni]),margin[pairids],pw[pairids])
                    loss=point+cfg['lam']*pairloss
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective, no checkpoint repair')
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if any(not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite gradients')
                    witness=None
                    if steps==0:
                        witness=dict(before=base.state(model),objective=float(loss.detach()),point_loss=float(point.detach()),
                            pair_loss=float(pairloss.detach()),real_ids=ids,aux_ids=auxids,pair_ids=pairids,
                            real_X=x[ids],real_y=y[ids],aux_X=ax[auxids],aux_y=ay[auxids],
                            pair_peak_X=x[pairs['peak_indices'][pairids]],pair_neighbour_X=x[pairs['neighbour_indices'][pairids]],
                            pair_margin=margin[pairids],pair_weight=pw[pairids],lam=cfg['lam'],
                            gradients={n:p.grad.detach().clone() for n,p in model.named_parameters()})
                    opt.step();steps+=1
                    if witness is not None:
                        witness.update(after=base.state(model),optimizer_after=opt.state_dict())
                        torch.save(witness,folder/'first_update_witness.pt')
                with torch.no_grad():pred=model.raw_output(vx).numpy().copy()
                trajectory.append(pred)
                m,_=scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,'epoch')
                m.update(epoch=ei+1,optimizer_steps=steps,timing_eligible=eligible(m,guards.loc[seed]))
                history.append(m)
                if best_rmse is None or m['rmse_all']<best_rmse['rmse_all']:
                    best_rmse=m.copy();torch.save(base.checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'rmse_selected/model.pt')
                if m['timing_eligible'] and (best_time is None or rank(m)<rank(best_time)):
                    best_time=m.copy();torch.save(base.checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'timing_selected/model.pt')
            torch.save(base.checkpoint(model,opt,ref,a,200,seed,arm),folder/'fixed200/model.pt')
            trajectory=np.stack(trajectory);pd.DataFrame(history).to_csv(folder/'training_history.csv',index=False)
            np.savez_compressed(folder/'validation_trajectory.npz',raw_predictions=trajectory)
            replication=None
            if arm=='F_mse':
                with np.load(OLD/f'predictor/seed_{seed}/arm_R1_w010/validation_trajectory.npz') as z:previous=z['raw_predictions']
                replication=float(np.max(abs(previous-trajectory)))
                np.testing.assert_allclose(previous,trajectory,rtol=1e-12,atol=1e-10)
            epochs={'rmse_selected':best_rmse['epoch'],'fixed200':200,'timing_selected':best_time['epoch'] if best_time else None}
            for policy,epoch in epochs.items():
                if epoch is None:
                    dump(folder/policy/'not_eligible.json',dict(reason='no epoch met frozen guards'));continue
                pred=trajectory[epoch-1];path=folder/policy/'predictions.csv'
                pd.DataFrame(dict(date=v['dates'],observed_pm25=v['y_raw'],observed_lag1=v['observed_lag1'],predicted_pm25=pred)).to_csv(path,index=False)
                m,er=scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,policy)
                summaries.append(dict(seed=seed,arm=arm,policy=policy,epoch=epoch,prediction_path=str(path.resolve()),**m));events.extend(er)
            fit=dict(seed=seed,arm=arm,**cfg,status='completed',actual_new_fits=1,epochs=200,optimizer_steps=steps,
                rmse_epoch=epochs['rmse_selected'],timing_epoch=epochs['timing_selected'],
                old_trajectory_max_abs_error=replication,folder=str(folder),seconds=time.perf_counter()-start)
            fits.append(fit);dump(folder/'fit_audit.json',fit)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
            pd.DataFrame(summaries).to_csv(OUT/'validation_metrics.csv',index=False)
            pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False)
            event('predictor_completed',**fit)
    return fits,summaries


def decision(summaries):
    t=pd.DataFrame(summaries);t=t[t.policy.eq('timing_selected')];rows=[]
    for seed in SEEDS:
        c=t[t.seed.eq(seed)&t.arm.eq('F_mse')];q=t[t.seed.eq(seed)&t.arm.eq(PRIMARY)]
        if c.empty or q.empty:rows.append(dict(seed=seed,qualified=False,timing_improved=False,solved=False));continue
        c=c.iloc[0];q=q.iloc[0]
        requirements=dict(weighted_lag_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_events_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            high_guard=q.rmse_high<=1.1*c.rmse_high,event_amplitude_guard=q.event_peak_amplitude_rmse<=1.1*c.event_peak_amplitude_rmse)
        timing=all(requirements.values())
        solved=timing and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date
        rows.append(dict(seed=seed,qualified=True,requirements={k:bool(v) for k,v in requirements.items()},
                         timing_improved=bool(timing),highest_event_offset_days=int(q.highest_event_offset_days) if pd.notna(q.highest_event_offset_days) else None,
                         solved=bool(solved)))
    return dict(primary=PRIMARY,matched_control='F_mse',policy='timing_selected',results=rows,
        timing_improved_all_three=all(r['timing_improved'] for r in rows),lag_solved_all_three=all(r['solved'] for r in rows),
        no_automatic_adoption=True,no_outer_evaluation=True,exploratory=True)


def run():
    global SOURCES
    if (OUT/'training_started.json').exists():raise FileExistsError('Never silently refit')
    assert read(OUT/'protocol_before_training.json')['protocol']==protocol()
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,d in SOURCES.items():assert sha(p)==d,p
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    snapshot=OUT/'code_snapshot';snapshot.mkdir()
    for p in list(SOURCES):
        if Path(p).suffix=='.py':shutil.copyfile(p,snapshot/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),planned_new_predictor_fits=18,new_GAN_fits=0,
        protocol_sha256=sha(OUT/'protocol_before_training.json')))
    fits,summaries=train_all();d=decision(summaries);dump(OUT/'screening_decision.json',d)
    for p,h in SOURCES.items():assert sha(p)==h,p
    complete=dict(completed=True,time=now(),actual_new_predictor_fits=len(fits),new_GAN_fits=0,
        evaluation_rows=len(summaries),timing_improved_all_three=d['timing_improved_all_three'],
        lag_solved_all_three=d['lag_solved_all_three'],all_sources_unchanged=True,
        maximum_training_numeric_date='2021-02-21',maximum_evaluation_numeric_date='2022-02-28',
        no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('experiment_completed',**complete)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    if a.run:run()
    if not(a.prepare or a.run):p.error('choose --prepare or --run')


if __name__=='__main__':main()
