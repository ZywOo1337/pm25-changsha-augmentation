"""Nine new controlled fits: real five-day slope and DILATE-style objectives.

The frozen 46-input pointwise estimator, initial values, real/aux orders and
physics-GAN pools are retained. No future feature, output shift or outer test.
"""
from pathlib import Path
import argparse
import shutil
import time
import run_peak_timing_priority_20261018 as parent
from physics_delta_predictor_20261018 import EnvironmentDeltaMLP
import window_timing_loss_20261018 as wl
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_window_timing_20261018'
OLD=ROOT/'outputs/peak_environment_delta_20261018'
SEEDS=[42,2026,3407]
ARMS={'S_slope':dict(slope=.25,dilate=0.),'T_dilate':dict(slope=0.,dilate=.02),
      'J_joint':dict(slope=.25,dilate=.02)}
PRIMARY='J_joint';ALPHA=.5;GAMMA=.01;K=5
sha,read,dump,now=parent.sha,parent.read,parent.dump,parent.now
SOURCES={}

def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def bank(p):
    with np.load(track(p)) as z:return {k:z[k].copy() for k in z.files}
def event(name,**kw):
    row=dict(time=now(),event=name,**kw)
    print(parent.base.json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(parent.base.json.dumps(row,ensure_ascii=False)+'\n')

def protocol():
    return dict(version='real_window_slope_dilate_same_day_adaptation_v1',created= '2026-10-18',
        primary=PRIMARY,matched_control='D_mse (cached, no refit)',arms=ARMS,seeds=SEEDS,
        planned_new_predictor_fits=9,new_GAN_fits=0,
        training_end='2021-02-21',gap_days=7,validation=['2021-03-01','2022-02-28'],numeric_cap='2022-02-28',
        input='same46 original26 plus20current-minus-previousenvironment',
        model='same EnvironmentDeltaMLP 26+20->64->32->1 positive float64; identical initial state',
        optimizer='same Adam lr.001 betas(.9,.999) eps1e-8;200epochs;9steps/epoch;no clipping',
        point='unchanged (real squared normalized errors +.10aux squared errors)/(nreal+.10naux)',
        augmentation='byte-identical previous R1 repaired physics/season/history GAN109pool perseed; no synthetic chronology',
        window='real training129consecutive>75run first maxima; complete peak-2..peak+2 only;645positions583unique dates',
        window_orders='seed+181019 permutation of129windows each200epochs; partition across9real batches; same in all3arms',
        slope='mean((diff(f(x_window))-diff(y_window))^2), all4adjacent intervals; not a direct-delta output head',
        dilate='all321monotone5x5alignment paths; squared normalized distance; exact soft-DTW free energy/K and expected sum(path*(i-j)^2)/K^2; mean over windows',
        alpha=ALPHA,gamma=GAMMA,objective='point + lambda_slope*slope + lambda_dilate*(.5shape+.5time)',
        normalization_adaptation='shape/K and bothwindowmeans explicitly differ from literal author batch-sum implementation',
        coefficient_choice='fixed before any new fits; .25slope, .02DILATE; no validation-driven tuning or favorable-seed selection',
        inference='independent scalar perrow currentenv/current-minuspreviousenv and PMhistorythrough yesterday; no future inputs, no posthoc shift',
        timing_qualification='unchanged oldA guards allRMSE<=1.10A cleanRMSE<=1.05A missed<=A false<=A+1',
        timing_rank='unchanged weighted absolute event lag including3daymiss penalty; then negativeweightedontime,false,amplitudeRMSE,allRMSE,firstepoch',
        policies=['rmse_selected','timing_selected','fixed200'],no_eligible_epoch='explicit absence, no fallback',
        timing_success='primaryJ vs cachedD_mse same policy perseed:lowerweightedlag,no moremiss/false,lagSum<=control,highRMSE/eventamp<=1.10control',
        solved='timing success plus highest event offset0 and global predictedmaxdate=observedmaxdate in all3seeds',
        supplementary='daily threshold confusion plus strict-overlap mergedpredictedruns, diagnostic only; no change to frozen event matching',
        no_outer_evaluation=True,no_automatic_adoption=True,exploratory_reused_validation=True,
        reference_paper='https://thome.isir.upmc.fr/papers/DILATE_neurips19.pdf',
        reference_code='https://github.com/vincent-leguen/DILATE/blob/master/loss/dilate_loss.py',
        claim='short real-trajectory engineering adaptation, not full paper reproduction or established novel pollution method')

def prepare():
    if OUT.exists():raise FileExistsError('Unique run folder required')
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json','guard_reference_A.csv']:
        shutil.copyfile(track(OLD/name),OUT/name)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz')
    assert a['X_raw'].shape==(2178,46) and v['X_raw'].shape==(365,46)
    assert max(a['dates'].tolist())=='2021-02-21' and max(v['dates'].tolist())=='2022-02-28'
    dates=a['dates'].astype('datetime64[D]');assert np.all(np.diff(dates)==np.timedelta64(1,'D'))
    y=a['y_raw'];high=y>75
    starts=np.flatnonzero(high&~np.r_[False,high[:-1]]);ends=np.flatnonzero(high&~np.r_[high[1:],False])
    peaks=np.array([lo+int(np.argmax(y[lo:hi+1])) for lo,hi in zip(starts,ends)])
    keep=(peaks>=2)&(peaks<len(y)-2);assert keep.all()
    indices=peaks[:,None]+np.arange(-2,3)[None,:]
    assert indices.shape==(129,5) and len(np.unique(indices))==583
    np.savez_compressed(OUT/'real_training_windows.npz',indices=indices,peaks=peaks,
        dates=a['dates'][indices],y_raw=a['y_raw'][indices],y_normalized=a['y_normalized'][indices])
    dump(OUT/'window_support.json',dict(windows=129,positions=645,unique_dates=583,
        first_window_date=min(a['dates'][indices].ravel().tolist()),last_window_date=max(a['dates'][indices].ravel().tolist()),
        all_real=True,no_cross_cutoff=True,synthetic_windows=0))
    for seed in SEEDS:
        folder=OUT/f'shared/seed_{seed}';folder.mkdir(parents=True)
        for name in ['predictor_initial.pt','training_plan.npz']:
            shutil.copyfile(track(OLD/f'shared/seed_{seed}'/name),folder/name)
        rng=np.random.default_rng(seed+181019)
        np.savez_compressed(folder/'window_orders.npz',orders=np.stack([rng.permutation(len(indices)) for _ in range(200)]))
        gen=OUT/f'generation/seed_{seed}';gen.mkdir(parents=True)
        shutil.copyfile(track(OLD/f'generation/seed_{seed}/accepted.npz'),gen/'accepted.npz')
    controls=pd.read_csv(track(OLD/'validation_metrics.csv'),float_precision='round_trip')
    controls=controls[controls.arm.isin(['D_mse','D_p01'])].copy();controls['reused']=True
    controls.to_csv(OUT/'cached_controls.csv',index=False)
    for p in controls.prediction_path:track(p)
    for name in ['run_peak_window_timing_20261018.py','window_timing_loss_20261018.py','check_peak_window_20261018.py',
                 'run_peak_timing_priority_20261018.py','run_seasonal_hybrid_pilot_20261017.py',
                 'physics_delta_predictor_20261018.py','positive_endpoint_models_20261017.py','run_experiment.py']:
        track(ROOT/name)
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    event('prepared',windows=129,feature_count=46,planned_new_predictor_fits=9,new_GAN_fits=0)

def train_all():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    a=bank(OUT/'training_arrays.npz');v=bank(OUT/'validation_arrays.npz');w=bank(OUT/'real_training_windows.npz')
    ref=read(OUT/'training_reference.json');r=ref['reference'];parent.base.NAMES=ref['feature_names']
    guards=pd.read_csv(OUT/'guard_reference_A.csv',float_precision='round_trip').set_index('seed')
    x=torch.tensor(a['X_normalized'],dtype=torch.float64);y=torch.tensor(a['y_normalized'],dtype=torch.float64)
    vx=torch.tensor((v['X_raw']-a['X_mean'])/a['X_scale'],dtype=torch.float64)
    fits=[];summaries=[];events=[]
    for seed in SEEDS:
        initial=torch.load(OUT/f'shared/seed_{seed}/predictor_initial.pt',weights_only=True)
        plan=bank(OUT/f'shared/seed_{seed}/training_plan.npz');orders=plan['real_orders'];auxorders=plan['aux_orders']
        windoworders=bank(OUT/f'shared/seed_{seed}/window_orders.npz')['orders']
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz')
        ax=torch.tensor((aux['X_raw']-a['X_mean'])/a['X_scale'],dtype=torch.float64)
        ay=torch.tensor((aux['y_raw']-r['y_min'])/r['y_span'],dtype=torch.float64)
        for arm,cfg in ARMS.items():
            start=time.perf_counter();folder=OUT/f'predictor/seed_{seed}/arm_{arm}';folder.mkdir(parents=True)
            for policy in ['rmse_selected','timing_selected','fixed200']:(folder/policy).mkdir()
            model=EnvironmentDeltaMLP(r['y_min'],r['y_span'],r['y_mean']);model.load_state_dict(initial)
            opt=torch.optim.Adam(model.parameters(),**parent.base.ADAM)
            trajectory=[];history=[];steps=0;best_rmse=best_time=None
            event('predictor_started',seed=seed,arm=arm,**cfg)
            for ei,order in enumerate(orders):
                rb=[order[k:k+256] for k in range(0,len(order),256)]
                ab=np.array_split(auxorders[ei],len(rb));wb=np.array_split(windoworders[ei],len(rb));losses=[]
                for ids,auxids,winids in zip(rb,ab,wb):
                    rp=model(x[ids]);ap=model(ax[auxids])
                    point=((rp-y[ids]).square().sum()+.1*(ap-ay[auxids]).square().sum())/(len(ids)+.1*len(auxids))
                    wi=w['indices'][winids];wp=model(x[wi.reshape(-1)]).reshape(-1,K);wy=y[wi]
                    slope=wl.slope_loss(wp,wy) if cfg['slope'] else point.new_zeros(())
                    shape=temporal=point.new_zeros(())
                    if cfg['dilate']:shape,temporal=wl.dilate_parts(wp,wy,gamma=GAMMA)
                    loss=point+cfg['slope']*slope+cfg['dilate']*(ALPHA*shape+(1-ALPHA)*temporal)
                    assert torch.isfinite(loss),'Nonfinite loss; no silent repair'
                    opt.zero_grad(set_to_none=True);loss.backward()
                    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
                    witness=None
                    if steps==0:
                        witness=dict(before=parent.base.state(model),objective=float(loss.detach()),point_loss=float(point.detach()),
                            slope_loss=float(slope.detach()),shape_loss=float(shape.detach()),temporal_loss=float(temporal.detach()),
                            real_ids=ids,aux_ids=auxids,window_ids=winids,window_indices=wi,
                            real_X=x[ids],real_y=y[ids],aux_X=ax[auxids],aux_y=ay[auxids],
                            window_X=x[wi.reshape(-1)],window_y=wy,coefficients=cfg,alpha=ALPHA,gamma=GAMMA,
                            gradients={n:p.grad.detach().clone() for n,p in model.named_parameters()})
                    opt.step();steps+=1
                    if witness is not None:
                        witness.update(after=parent.base.state(model),optimizer_after=opt.state_dict());torch.save(witness,folder/'first_update_witness.pt')
                    losses.append([float(q.detach()) for q in [point,slope,shape,temporal,loss]])
                with torch.no_grad():pred=model.raw_output(vx).numpy().copy()
                assert np.isfinite(pred).all() and (pred>=0).all()
                trajectory.append(pred)
                m,_=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,'epoch')
                m.update(epoch=ei+1,optimizer_steps=steps,timing_eligible=parent.eligible(m,guards.loc[seed]))
                for name,value in zip(['point','slope','shape','temporal','total'],np.mean(losses,axis=0)):m['train_'+name]=float(value)
                history.append(m)
                if best_rmse is None or m['rmse_all']<best_rmse['rmse_all']:
                    best_rmse=m.copy();torch.save(parent.base.checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'rmse_selected/model.pt')
                if m['timing_eligible'] and (best_time is None or parent.rank(m)<parent.rank(best_time)):
                    best_time=m.copy();torch.save(parent.base.checkpoint(model,opt,ref,a,ei+1,seed,arm),folder/'timing_selected/model.pt')
            torch.save(parent.base.checkpoint(model,opt,ref,a,200,seed,arm),folder/'fixed200/model.pt')
            trajectory=np.stack(trajectory);pd.DataFrame(history).to_csv(folder/'training_history.csv',index=False)
            np.savez_compressed(folder/'validation_trajectory.npz',raw_predictions=trajectory)
            with torch.no_grad():
                p1=model.raw_output(vx[:1]);p2=model.raw_output(torch.cat([vx[:1],vx[1:2]*100+100]))[:1]
                torch.testing.assert_close(p1,p2,rtol=1e-12,atol=1e-10)
            epochs={'rmse_selected':best_rmse['epoch'],'fixed200':200,'timing_selected':best_time['epoch'] if best_time else None}
            for policy,epoch in epochs.items():
                if epoch is None:dump(folder/policy/'not_eligible.json',dict(reason='no epoch met frozen guards'));continue
                pred=trajectory[epoch-1];path=folder/policy/'predictions.csv'
                pd.DataFrame(dict(date=v['dates'],observed_pm25=v['y_raw'],observed_lag1=v['observed_lag1'],predicted_pm25=pred)).to_csv(path,index=False)
                m,er=parent.scores(v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,policy)
                summaries.append(dict(seed=seed,arm=arm,policy=policy,epoch=epoch,prediction_path=str(path.resolve()),reused=False,**m));events.extend(er)
            fit=dict(seed=seed,arm=arm,**cfg,status='completed',actual_new_fits=1,epochs=200,optimizer_steps=steps,
                rmse_epoch=epochs['rmse_selected'],timing_epoch=epochs['timing_selected'],
                pointwise_batch_invariance_checked=True,seconds=time.perf_counter()-start)
            fits.append(fit);dump(folder/'fit_audit.json',fit)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
            pd.DataFrame(summaries).to_csv(OUT/'validation_metrics.csv',index=False)
            pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False)
            event('predictor_completed',**fit)
    return fits,summaries

def decision(summaries):
    old=pd.read_csv(OUT/'cached_controls.csv',float_precision='round_trip');t=pd.concat([old,pd.DataFrame(summaries)],ignore_index=True)
    t=t[t.policy.eq('timing_selected')];rows=[]
    for seed in SEEDS:
        c=t[t.seed.eq(seed)&t.arm.eq('D_mse')];q=t[t.seed.eq(seed)&t.arm.eq(PRIMARY)]
        if c.empty or q.empty:rows.append(dict(seed=seed,qualified=False,timing_improved=False,solved=False));continue
        c=c.iloc[0];q=q.iloc[0]
        req=dict(weighted_lag_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_events_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            high_guard=q.rmse_high<=1.1*c.rmse_high,event_amplitude_guard=q.event_peak_amplitude_rmse<=1.1*c.event_peak_amplitude_rmse)
        ok=all(req.values());solved=bool(ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        rows.append(dict(seed=seed,qualified=True,requirements={k:bool(v) for k,v in req.items()},timing_improved=bool(ok),solved=solved,
            highest_event_offset_days=int(q.highest_event_offset_days) if pd.notna(q.highest_event_offset_days) else None))
    return dict(primary=PRIMARY,matched_control='D_mse',policy='timing_selected',results=rows,
        timing_improved_all_three=all(q['timing_improved'] for q in rows),lag_solved_all_three=all(q['solved'] for q in rows),
        no_outer_evaluation=True,no_adoption=True,exploratory=True)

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
    dump(OUT/'training_started.json',dict(time=now(),planned_new_predictor_fits=9,new_GAN_fits=0,
        protocol_sha256=sha(OUT/'protocol_before_training.json')))
    fits,summaries=train_all();d=decision(summaries);dump(OUT/'screening_decision.json',d)
    for p,h in SOURCES.items():assert sha(p)==h,p
    completed=dict(completed=True,time=now(),actual_new_predictor_fits=len(fits),new_GAN_fits=0,evaluation_rows=len(summaries),
        all_sources_unchanged=True,timing_improved_all_three=d['timing_improved_all_three'],lag_solved_all_three=d['lag_solved_all_three'],
        maximum_training_numeric_date='2021-02-21',maximum_evaluation_numeric_date='2022-02-28',no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'run_complete.json',completed);event('experiment_completed',**completed)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');args=p.parse_args()
    if args.prepare:prepare()
    if args.run:run()
    if not(args.prepare or args.run):p.error('choose --prepare or --run')

if __name__=='__main__':main()
