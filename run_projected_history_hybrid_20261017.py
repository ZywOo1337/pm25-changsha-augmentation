"""Frozen-budget repaired-pool study; zero new GAN fits,18 matched MLP fits."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import time
import run_seasonal_hybrid_pilot_20261017 as base
import range_projection_20261017 as projection
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/projected_history_hybrid_20261017'
OLDGAN=ROOT/'outputs/seasonal_hybrid_pilot_20261017'
HIST=ROOT/'outputs/history_compatible_hybrid_20261017'
SEEDS=[42,2026,3407]
WEIGHTS={f'{pool}_w{code}':w for pool in ['R0','R1'] for code,w in [('005',.05),('010',.1),('025',.25)]}
ARMS=list(WEIGHTS)
POOL={arm:arm.split('_')[0] for arm in ARMS}
PRIMARY='R1_w010'
NAMES=base.NAMES;EPOCHS=base.EPOCHS;BATCH=base.BATCH;ADAM=base.ADAM
PositiveEndpointMLP=base.PositiveEndpointMLP
state,state_sha,metrics,event_metrics,checkpoint=base.state,base.state_sha,base.metrics,base.event_metrics,base.checkpoint
sha,read,dump,now=base.sha,base.read,base.dump,base.now
SOURCES={}


def track(path):
    p=Path(path).resolve();d=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==d,p
    SOURCES[str(p)]=d;return p


def event(name,**kw):
    row=dict(time=now(),event=name);row.update(kw)
    print(base.json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(base.json.dumps(row,ensure_ascii=False)+'\n')


def protocol():
    return dict(version='failed_slot_projection_inner_v1',fit_end='2021-02-21',
        validation=['2021-03-01','2022-02-28'],gap_days=7,seeds=SEEDS,
        arms=ARMS,weights=WEIGHTS,primary=PRIMARY,planned_new_GAN_fits=0,
        reused_GANs=6,planned_new_MLP_fits=18,
        R0='previous seasonal+physics F frozen GAN candidate bank; project failed slots only',
        R1='previous class-mean+history-penalty P1 frozen bank; project failed slots only',
        projection='intersect18 primitive variable domains with frozen daily change interval; PM interval uses log1p; numerical inward nextafter; recompute WS/DI/RI, then exact original full acceptance',
        projection_scope='only slots having zero accepted original candidate; previously accepted slots/values/first-trial index unchanged',
        hard_acceptance='unchanged finite/domain/identity/trainPMmaximum/requestedAP/global21delta interval incl tolerance',
        budget='same109 native-context slots x64 frozen GAN noise candidates; no new noise/context/GANforward; up to64 extra arithmetic repairs/checks per previously failed slot explicitly counted',
        no_fallback='no substitution of real target, no partial pool training, no label relaxation',
        synthetic_ratio=.05,synthetic_rows=109,
        predictor='exact prior positive64/32MLP; shared real-only scaler/init/orders;200epochs; weighted auxiliary MSE',
        weight_grid='all .05/.10/.25 run for all pools and seeds; .10 fixed primary, not validation-selected',
        controls='A/B frozen prior predictions; R1 seed3407 w.25 must reproduce identical pre-projection P1 trajectory',
        selected='first exact minimum internal all365RMSE over200epochs; fixed200secondary',
        primary_gate='each seed highRMSE lower; all/clean/transition and >150RMSE no greater than A; true-highest-day absolute error no larger; event amplitude RMSE lower; missed events and matched absolute timing sum no larger',
        no_test_selection='all group/weight results reported; no survivor-only primary average; no outer evaluation or automatic adoption',
        physical='season and DI/RI soft constraints retained in reused GAN fits; derived identities rechecked after projection',
        limitations=['historical envelope empirical not chemical law','RI NO2+MDA8 proxy',
            'same inner year selects epochs and screens experiments; exploratory',
            'final imputation independence unverified','same-day environmental estimation, not certified advance forecast',
            'projection and weight changes are engineering extensions, not a proved novelty claim'],
        maximum_new_numeric_date='2022-02-28',maximum_generation_numeric_date='2021-02-21')


def prepare():
    if OUT.exists():raise RuntimeError('Existing study cannot be overwritten')
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_processing.json',dict(time=now(),protocol=protocol(),
        preregistration_before_new_predictions=True,preliminary_training_only_projection_check_disclosed=True,
        preliminary='no-fit six-pool feasibility check; no validation numeric rows read; used0.1*tolerance inward slack; final rule uses one-ULP nextafter and is rechecked'))
    for name in ['training_arrays.npz','training_reference.json','split.json','validation_arrays.npz',
                 'gan_training_bundle.npz','gan_metadata.json','AP_bridge.json','cluster_centers.csv']:
        shutil.copyfile(track(HIST/name),OUT/name)
    for seed in SEEDS:
        folder=OUT/f'shared/seed_{seed}';folder.mkdir(parents=True)
        for name in ['predictor_initial.pt','training_plan.npz','candidate_plan.npz']:
            shutil.copyfile(track(HIST/f'shared/seed_{seed}'/name),folder/name)
    with np.load(OUT/'gan_training_bundle.npz') as z:b={k:z[k].copy() for k in z.files}
    with np.load(OUT/'training_arrays.npz') as z:history=z['X_raw'][:,-6:].copy()
    assert read(OUT/'gan_metadata.json')['train_end']=='2021-02-21'
    centers=pd.read_csv(OUT/'cluster_centers.csv',float_precision='round_trip');info=read(OUT/'AP_bridge.json')
    generation=[]
    for seed in SEEDS:
        with np.load(OUT/f'shared/seed_{seed}/candidate_plan.npz') as z:plan={k:z[k].copy() for k in z.files}
        for pool,origin,arm in [('R0',OLDGAN,'F'),('R1',HIST,'P1')]:
            source=track(origin/f'generation/seed_{seed}/arm_{arm}/candidate_audit.npz')
            track(origin/f'gan/seed_{seed}/arm_{arm}/model.pt')
            with np.load(source) as z:original=z['raw'].copy();chosen=z['chosen_trial'].copy();original_mask=z['accepted'].copy()
            arrays,stats=projection.repair_pool(original,chosen,plan,b,centers,info)
            np.testing.assert_array_equal(projection.hard_checks(original,np.repeat(plan['source_positions'],64),
                np.repeat(plan['requested_AP'],64),b,centers,info)['accepted'],original_mask)
            folder=OUT/f'generation/seed_{seed}/arm_{pool}';folder.mkdir(parents=True)
            np.savez_compressed(folder/'candidate_audit.npz',**arrays)
            valid=arrays['chosen_trial']>=0;idx=np.flatnonzero(valid)*64+arrays['chosen_trial'][valid]
            raw=arrays['raw'][idx];positions=plan['source_positions'][valid]
            np.savez_compressed(folder/'accepted.npz',full_raw=raw,X_raw=np.column_stack([raw[:,1:],history[positions]]),
                y_raw=raw[:,0],source_positions=positions,context_ids=plan['context_ids'][valid],
                requested_AP=plan['requested_AP'][valid],chosen_trial=arrays['chosen_trial'][valid],
                source_high_run=plan['source_high_run'][valid])
            pd.DataFrame(raw,columns=base.FULL).to_csv(folder/'generated.csv',index=False)
            row=dict(seed=seed,arm=pool,origin=str(source),**stats)
            row.update(n_high=int((raw[:,0]>75).sum()),n_gt150=int((raw[:,0]>150).sum()),
                peak=float(raw[:,0].max()) if len(raw) else None,
                corr_pm_DI=float(np.corrcoef(raw[:,0],raw[:,19])[0,1]) if len(raw)>2 else None,
                corr_pm_RI=float(np.corrcoef(raw[:,0],raw[:,20])[0,1]) if len(raw)>2 else None)
            dump(folder/'quality.json',row);generation.append(row);event('generation_repaired',**row)
    pd.DataFrame(generation).to_csv(OUT/'generation_summary.csv',index=False)
    dump(OUT/'all_generation_frozen.json',dict(time=now(),pools=6,
        files={str(p):sha(p) for p in (OUT/'generation').rglob('*') if p.is_file()},
        reused_raw_candidates=sum(x['raw_candidates_reused'] for x in generation),
        arithmetic_projection_rows=sum(x['projected_candidate_rows'] for x in generation),
        new_GAN_fits=0,extra_GAN_forward_calls=0,new_validation_numeric_reads=0))
    for name in ['validation_metrics.csv','event_metrics.csv']:track(OLDGAN/name)
    oldmetrics=pd.read_csv(OLDGAN/'validation_metrics.csv')
    for value in oldmetrics.prediction_path:track(value)
    track(HIST/'predictor/seed_3407/arm_P1/validation_trajectory.npz')
    for name in ['run_projected_history_hybrid_20261017.py','range_projection_20261017.py',
                 'run_seasonal_hybrid_pilot_20261017.py','positive_endpoint_models_20261017.py',
                 'run_experiment.py','physics.py','full_environment_gan.py','optimization_utils.py']:
        track(ROOT/name)
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    event('prepared',pools=6,qualified=sum(x['qualified'] for x in generation),planned_MLP_fits=18)


def decision(table):
    rows=[]
    for seed in SEEDS:
        a=table[(table.seed==seed)&table.arm.eq('A')&table.policy.eq('selected')].iloc[0]
        c=table[(table.seed==seed)&table.arm.eq(PRIMARY)&table.policy.eq('selected')]
        if c.empty:rows.append(dict(seed=seed,qualified=False,passed=False));continue
        c=c.iloc[0]
        criteria=dict(high_lower=c.rmse_high<a.rmse_high,all_not_worse=c.rmse_all<=a.rmse_all,
            clean_not_worse=c.rmse_clean<=a.rmse_clean,transition_not_worse=c.rmse_transition_down<=a.rmse_transition_down,
            extreme_not_worse=c.rmse_gt150<=a.rmse_gt150,
            highest_day_absolute_error_not_worse=abs(c.peak_prediction-c.peak_observed)<=abs(a.peak_prediction-a.peak_observed),
            event_amplitude_lower=c.event_peak_amplitude_rmse<a.event_peak_amplitude_rmse,
            misses_not_more=c.n_missed_events<=a.n_missed_events,
            timing_sum_not_more=c.matched_peak_time_absolute_error_sum<=a.matched_peak_time_absolute_error_sum)
        rows.append(dict(seed=seed,qualified=True,passed=all(criteria.values()),criteria={k:bool(v) for k,v in criteria.items()}))
    return dict(primary=PRIMARY,policy='selected',results=rows,all_three_passed=all(x['passed'] for x in rows),
                exploratory=True,no_automatic_adoption=True,no_outer_evaluation=True)


def run():
    global SOURCES
    if (OUT/'training_started.json').exists():raise RuntimeError('Already started; no silent refitting')
    assert read(OUT/'protocol_before_processing.json')['protocol']==protocol()
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,d in SOURCES.items():assert sha(p)==d,p
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    snapshot=OUT/'code_snapshot';snapshot.mkdir()
    for p in list(SOURCES):
        if Path(p).suffix=='.py':shutil.copyfile(p,snapshot/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),new_GAN_fits=0,planned_new_MLP_fits=18,
        protocol_sha256=sha(OUT/'protocol_before_processing.json'),generation_frozen_before_predictions=True))
    pools=pd.read_csv(OUT/'generation_summary.csv').to_dict('records')
    expanded=[dict(row,arm=arm) for row in pools for arm in ARMS if POOL[arm]==row['arm']]
    fits=[];summaries=train_predictors(expanded,fits)
    oldmetrics=pd.read_csv(OLDGAN/'validation_metrics.csv');oldmetrics=oldmetrics[oldmetrics.arm.isin(['A','B'])]
    table=pd.concat([oldmetrics.assign(reused=True),pd.DataFrame(summaries).assign(reused=False)],ignore_index=True)
    table.to_csv(OUT/'validation_metrics.csv',index=False)
    oldevents=pd.read_csv(OLDGAN/'event_metrics.csv');oldevents=oldevents[oldevents.arm.isin(['A','B'])]
    newevents=pd.read_csv(OUT/'event_metrics.csv') if (OUT/'event_metrics.csv').exists() else pd.DataFrame()
    pd.concat([oldevents,newevents],ignore_index=True).to_csv(OUT/'event_metrics.csv',index=False)
    replication=None
    folder=OUT/'predictor/seed_3407/arm_R1_w025'
    if (folder/'validation_trajectory.npz').exists():
        with np.load(folder/'validation_trajectory.npz') as a,np.load(HIST/'predictor/seed_3407/arm_P1/validation_trajectory.npz') as b:
            replication=float(np.max(abs(a['raw_predictions']-b['raw_predictions'])))
            np.testing.assert_allclose(a['raw_predictions'],b['raw_predictions'],rtol=1e-12,atol=1e-10)
    result=decision(table);dump(OUT/'screening_decision.json',result)
    for p,d in SOURCES.items():assert sha(p)==d,p
    complete=dict(completed=True,time=now(),new_GAN_fits=0,reused_GANs=6,
        actual_new_MLP_fits=sum(x['actual_new_fits'] for x in fits),planned_new_MLP_fits=18,
        new_evaluation_rows=len(summaries),reused_evaluation_rows=len(oldmetrics),
        all_pools_qualified=all(x['qualified'] for x in pools),primary=PRIMARY,primary_gate_passed=result['all_three_passed'],
        unchanged_pool_replication_max_abs_error=replication,sources_unchanged=True,
        maximum_generation_numeric_date='2021-02-21',maximum_evaluation_numeric_date='2022-02-28',
        outer_numeric_rows=0,no_adoption=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('study_complete',**complete)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    if a.run:run()
    if not(a.prepare or a.run):p.error('choose --prepare or --run')


# Matched predictor function is inserted below as explicit source before freeze.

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
            aux_weight=WEIGHTS[arm]
            folder=OUT/f'predictor/seed_{seed}/arm_{arm}';folder.mkdir(parents=True,exist_ok=True)
            if arm!='A' and not gen[(seed,arm)]['qualified']:
                skipped=dict(seed=seed,arm=arm,fit_type='MLP',status='not_fitted_unqualified_pool',actual_new_fits=0,folder=str(folder))
                fits.append(skipped);dump(folder/'fit_audit.json',skipped)
                pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
                continue
            if arm=='A':ax=ay=None
            else:
                with np.load(OUT/f'generation/seed_{seed}/arm_{POOL[arm]}/accepted.npz') as z:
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
                        ap=model(ax[auxids]);loss=(rloss.sum()+aux_weight*(ap-ay[auxids]).square().sum())/(len(ids)+aux_weight*len(auxids))
                    if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite predictor loss')
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if any(not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):raise FloatingPointError('Nonfinite predictor gradients')
                    witness=None
                    if steps==0:
                        witness=dict(before=state(model),real_ids=torch.tensor(ids),aux_ids=torch.tensor(auxids if arm!='A' else [],dtype=torch.int64),
                            real_X=x[ids],real_y=y[ids],aux_X=ax[auxids] if arm!='A' else torch.empty((0,26),dtype=torch.float64),
                            aux_y=ay[auxids] if arm!='A' else torch.empty(0,dtype=torch.float64),
                            synthetic_weight=aux_weight,objective=loss.detach().clone(),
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
                folder=str(folder),synthetic_weight=aux_weight,pool=POOL[arm],epochs=200,optimizer_steps=steps,selected_epoch=best_epoch,
                initial_state_sha256=state_sha(initial),old_A_trajectory_max_abs_error=previous_error,
                seconds=time.perf_counter()-start)
            fits.append(record);dump(folder/'fit_audit.json',record)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
            pd.DataFrame(summaries).to_csv(OUT/'validation_metrics.csv',index=False)
            pd.DataFrame(events).to_csv(OUT/'event_metrics.csv',index=False)
            event('predictor_completed',**record)
    return summaries



if __name__=='__main__':main()
