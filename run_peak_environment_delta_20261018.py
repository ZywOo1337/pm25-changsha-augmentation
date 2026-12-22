"""Sequential9-fit follow-up: real environment change features plus peak order.

Same feature availability, all original26 kept,20 current-minus-previous fields
added. Original peak-order experiment remains frozen and separately reported.
"""
from pathlib import Path
import argparse
import shutil
import time
import run_peak_timing_priority_20261018 as parent
from physics_delta_predictor_20261018 import EnvironmentDeltaMLP
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_environment_delta_20261018'
OLD=ROOT/'outputs/peak_timing_priority_20261018'
ORIGINAL=ROOT/'outputs/projected_history_hybrid_20261017'
ARMS={'D_mse':dict(history_on=True,lam=0.),'D_p01':dict(history_on=True,lam=.1),'D_p05':dict(history_on=True,lam=.5)}
PRIMARY='D_p01';SEEDS=[42,2026,3407]
NAMES=parent.base.NAMES+['change1_'+n for n in parent.base.ENV]
SOURCES={}
sha,read,dump,now=parent.sha,parent.read,parent.dump,parent.now


def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def event(name,**kw):
    row=dict(time=now(),event=name);row.update(kw)
    print(parent.base.json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(parent.base.json.dumps(row,ensure_ascii=False)+'\n')


def prepare():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    proto=dict(version='environment_delta_peak_order_followup_v1',client_date='2026-10-18',
        sequential_after=sha(OLD/'run_complete.json'),new_predictor_fits=9,new_GAN_fits=0,
        arms=ARMS,primary=PRIMARY,matched_control='D_mse',feature_names=NAMES,
        design='retain26current/history inputs; append20current-minus-previous environmental changes',
        previous_data='for each row t previous20fields from real day t-1; synthetic row uses native real previous environment',
        architecture='26input original first layer +20input biasless delta branch into same64hidden; extra1280weights initialized0; original learnable values copied',
        comparison='feature expansion and parameter capacity change together; not pure loss-only effect',
        pair_loss='same129real high runs/504pairs, half truegap margin, lambdas0/.1/.5, auxiliary weight.1',
        epoch_selection='exact prior timing-first guards/rank and RMSE/fixed200 secondary; no relaxed guards',
        primary_reason='.1 chosen before these9fits; previous .5 had limited guard eligibility; exploratory sequential design',
        reference_control='previous F_mse/F_p01/F_p05 predictions, no refits of controls',
        feature_scaling='old26scalers byte values unchanged; extra20standardized with own eligible2178training rows only',
        inference='each row own current and previous environment; PM history onlythrough t-1; no next-day prediction shift',
        numeric_cap='2022-02-28',fit_end='2021-02-21',no_outer_evaluation=True,
        existing_work='older weather-history HGB phase experts already tried; this tests combination with shared MLP and real peak ordering, no novelty claim')
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=proto))
    with np.load(track(OLD/'training_arrays.npz')) as z:a={k:z[k].copy() for k in z.files}
    with np.load(track(OLD/'validation_arrays.npz')) as z:v={k:z[k].copy() for k in z.files}
    with np.load(track(ORIGINAL/'gan_training_bundle.npz')) as z:bundle={k:z[k].copy() for k in z.files}
    source=track(ROOT/'data/supplied_data.csv')
    n_prefix=2185+7+365
    data=pd.read_csv(source,nrows=n_prefix,float_precision='round_trip')
    data['date']=pd.to_datetime(data.Date.astype(str),format='%Y%m%d')
    assert len(data)==2557 and data.date.iloc[-1].strftime('%Y-%m-%d')=='2022-02-28'
    data=parent.base.ex.engineer(data)
    env=data[parent.base.ENV].to_numpy(float);prior_env=np.roll(env,1,axis=0)
    ti=a['endpoint_ids'];vi=np.flatnonzero(data.date.between('2021-03-01','2022-02-28'))
    assert len(vi)==365
    np.testing.assert_array_equal(env[ti],a['X_raw'][:,:20]);np.testing.assert_array_equal(env[vi],v['X_raw'][:,:20])
    np.testing.assert_array_equal(prior_env[ti],bundle['previous_full'][:,1:])
    train_delta=env[ti]-prior_env[ti];val_delta=env[vi]-prior_env[vi]
    mean=train_delta.mean(0);std=train_delta.std(0);scale=np.where(std>1e-12,std,1.)
    a['X_raw']=np.column_stack([a['X_raw'],train_delta])
    a['X_normalized']=np.column_stack([a['X_normalized'],(train_delta-mean)/scale])
    for key,extra in [('X_mean',mean),('X_std',std),('X_scale',scale)]:a[key]=np.r_[a[key],extra]
    v['X_raw']=np.column_stack([v['X_raw'],val_delta])
    np.savez_compressed(OUT/'training_arrays.npz',**a);np.savez_compressed(OUT/'validation_arrays.npz',**v)
    np.savez_compressed(OUT/'feature_build_arrays.npz',train_current=env[ti],train_previous=prior_env[ti],
        validation_current=env[vi],validation_previous=prior_env[vi],train_delta=train_delta,validation_delta=val_delta,
        train_extra_mean=mean,train_extra_std=std,train_extra_scale=scale,validation_ids=vi)
    ref=read(track(OLD/'training_reference.json'));ref['feature_names']=NAMES
    dump(OUT/'training_reference.json',ref)
    for name in ['real_peak_pairs.npz','training_pair_support.json','guard_reference_A.csv']:
        shutil.copyfile(track(OLD/name),OUT/name)
    for seed in SEEDS:
        folder=OUT/f'shared/seed_{seed}';folder.mkdir(parents=True)
        initial=torch.load(track(OLD/f'shared/seed_{seed}/predictor_initial.pt'),weights_only=True)
        initial['delta.weight']=torch.zeros((64,20),dtype=torch.float64)
        torch.save(initial,folder/'predictor_initial.pt')
        for name in ['training_plan.npz','pair_orders.npz']:shutil.copyfile(track(OLD/f'shared/seed_{seed}'/name),folder/name)
        with np.load(track(OLD/f'generation/seed_{seed}/accepted.npz')) as z:aux={k:z[k].copy() for k in z.files}
        delta=aux['full_raw'][:,1:]-bundle['previous_full'][aux['source_positions'],1:]
        aux['X_raw']=np.column_stack([aux['X_raw'],delta])
        gen=OUT/f'generation/seed_{seed}';gen.mkdir(parents=True)
        np.savez_compressed(gen/'accepted.npz',**aux)
        model=EnvironmentDeltaMLP(ref['reference']['y_min'],ref['reference']['y_span'],ref['reference']['y_mean']);model.load_state_dict(initial)
        original=parent.base.PositiveEndpointMLP(ref['reference']['y_min'],ref['reference']['y_span'],ref['reference']['y_mean'])
        original.load_state_dict({k:w for k,w in initial.items() if k!='delta.weight'})
        with torch.no_grad():
            x=torch.tensor(a['X_normalized'][:256],dtype=torch.float64)
            np.testing.assert_array_equal(model.raw_output(x),original.raw_output(x[:,:26]))
    for name in ['run_peak_environment_delta_20261018.py','physics_delta_predictor_20261018.py',
                 'run_peak_timing_priority_20261018.py','peak_order_loss_20261018.py',
                 'positive_endpoint_models_20261017.py','run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:
        track(ROOT/name)
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    dump(OUT/'feature_preflight.json',dict(passed=True,train_rows=2178,validation_rows=365,
        first26_inputs_unchanged=True,extra20_scale_training_only=True,initial_function_exact_old26=True,
        numeric_source_rows_read=2557,source_end='2022-02-28',future_rows_parsed=0,
        extra_features_have_current_and_previous_environment_only=True,model_fits=0))
    event('prepared',features=46,new_predictor_fits=9,new_GAN_fits=0)


def run():
    global SOURCES
    if (OUT/'training_started.json').exists():raise FileExistsError('No silent refit')
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,h in SOURCES.items():assert sha(p)==h,p
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    snapshot=OUT/'code_snapshot';snapshot.mkdir()
    for p in list(SOURCES):
        if Path(p).suffix=='.py':shutil.copyfile(p,snapshot/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),planned_new_predictor_fits=9,new_GAN_fits=0,
        protocol_sha256=sha(OUT/'protocol_before_training.json')))
    # Reuse exact frozen optimizer/point/pair/selection logic, with explicit new
    # output namespace, three arms,46-column arrays and zero-initial delta model.
    parent.OUT=OUT;parent.ARMS=ARMS;parent.PRIMARY=PRIMARY;parent.base.NAMES=NAMES
    parent.base.PositiveEndpointMLP=EnvironmentDeltaMLP
    fits,summaries=parent.train_all()
    # The frozen parent decision compares F names; evaluate this new matched
    # D_p01 versus D_mse pair with the identical criterion below.
    t=pd.DataFrame(summaries);s=t[t.policy.eq('timing_selected')];rows=[]
    for seed in SEEDS:
        c=s[s.seed.eq(seed)&s.arm.eq('D_mse')];q=s[s.seed.eq(seed)&s.arm.eq(PRIMARY)]
        if c.empty or q.empty:rows.append(dict(seed=seed,qualified=False,timing_improved=False,solved=False));continue
        c=c.iloc[0];q=q.iloc[0]
        req=dict(weighted_lag_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_events_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            high_guard=q.rmse_high<=1.1*c.rmse_high,event_amplitude_guard=q.event_peak_amplitude_rmse<=1.1*c.event_peak_amplitude_rmse)
        ok=all(req.values());solved=ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date
        rows.append(dict(seed=seed,qualified=True,requirements={k:bool(v) for k,v in req.items()},timing_improved=bool(ok),
            highest_event_offset_days=int(q.highest_event_offset_days) if pd.notna(q.highest_event_offset_days) else None,solved=bool(solved)))
    decision=dict(primary=PRIMARY,matched_control='D_mse',policy='timing_selected',results=rows,
        timing_improved_all_three=all(r['timing_improved'] for r in rows),lag_solved_all_three=all(r['solved'] for r in rows),no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'screening_decision.json',decision)
    for p,h in SOURCES.items():assert sha(p)==h,p
    complete=dict(completed=True,time=now(),actual_new_predictor_fits=len(fits),new_GAN_fits=0,
        evaluation_rows=len(summaries),feature_count=46,all_sources_unchanged=True,
        timing_improved_all_three=decision['timing_improved_all_three'],lag_solved_all_three=decision['lag_solved_all_three'],
        maximum_training_numeric_date='2021-02-21',maximum_evaluation_numeric_date='2022-02-28',no_outer_evaluation=True,no_adoption=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('experiment_completed',**complete)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    if a.run:run()
    if not(a.prepare or a.run):p.error('choose --prepare or --run')


if __name__=='__main__':main()
