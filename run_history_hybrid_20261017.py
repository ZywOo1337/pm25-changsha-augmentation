"""Predeclared training-only history compatibility factorial; inner pilot only.

P0 and A/B are immutable prior results. P1/Q0/Q1 are nine new GAN fits.
The imported predictor trainer and hard acceptance are deliberately unchanged.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import run_seasonal_hybrid_pilot_20261017 as prior
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/history_compatible_hybrid_20261017'
PREVIOUS = ROOT/'outputs/seasonal_hybrid_pilot_20261017'
SEEDS = [42, 2026, 3407]
ARMS = ['P0', 'P1', 'Q0', 'Q1']
GAN_ARMS = ['P1', 'Q0', 'Q1']
GAN_CFG = dict(prior.GAN_CFG, history_gradient_ratio=.1, history_std_floor=1e-5,
               history_gradient_floor=1e-12)
SOURCES = {}
sha, read, dump, now = prior.sha, prior.read, prior.dump, prior.now


def track(path):
    p=Path(path).resolve(); digest=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==digest
    SOURCES[str(p)]=digest
    return p


def event(name, **kw):
    row=dict(time=now(),event=name,**kw)
    print(prior.json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:
        f.write(prior.json.dumps(row,ensure_ascii=False)+'\n')


def protocol():
    return dict(version='history_compatible_hybrid_inner_v1',client_date='2026-10-17',
        prior_protocol_sha256=sha(PREVIOUS/'protocol_before_training.json'),
        data='byte copies of prior frozen own training prefix and inner validation arrays; no new CSV parsing or AP fit',
        fit_end='2021-02-21',validation=['2021-03-01','2022-02-28'],gap_days=7,
        seeds=SEEDS,arms=ARMS,new_GAN_arms=GAN_ARMS,planned_new_GAN_fits=9,
        planned_maximum_new_MLP_fits=9,workers=2,GAN=GAN_CFG,
        reused='P0 = previous F GAN/checkpoints/candidate results; A/B prediction references unchanged; no refits',
        factors={'P0':[False,False],'P1':[False,True],'Q0':[True,False],'Q1':[True,True]},
        factor_names=['last_context_weather_base','history_envelope_soft_loss'],
        context_base='PM remains class mean; other17 primitive base uses last context row only when context_anchor=True',
        season_on=True,physics_on=True,physical_map='unchanged smooth map and derived WS/DI/RI identities',
        history_loss='mean of squared lower and upper envelope violations over rows and21 raw delta variables, divided by real training delta population std (floor1e-5); PM delta uses log1p',
        history_bounds='same frozen own-training min/max with same tolerance as primary hard acceptance',
        history_application='adversarial phase only; warmup objective unchanged',
        history_weight='rho=.1 times RMS full-G parameter gradient norm of old complete G objective divided by RMS gradient norm of unweighted history loss, over all saved first-adversarial-epoch real minibatches after warmup; once per fit; fixed thereafter',
        calibration='no parameter/optimizer update; restore G/D values, gradients and CPU RNG; save per-batch norms and before/after content hashes; nonfinite or history RMS<=1e-12 is explicit failure',
        candidate_plan='byte-identical109slots x64noise, native contexts and requested AP; no added attempts/no slot switching',
        hard_acceptance='exact prior finite/domain/identities/train-PM-maximum/requested-AP/21-variable-history checks; first accepted candidate; all109required',
        predictor='unchanged positive64/32MLP, real-only scalers/init/orders,200epochs, weighted auxiliary MSE .25; no new predictor hyperparameters',
        selected='first exact minimum inner whole RMSE across epochs1..200; fixed200secondary',
        primary_candidate='Q1',
        gate='all3Q1qualified; each seed high RMSE lower and all/clean/transition RMSE no larger than A; event peak amplitude RMSE lower, missed events and matched absolute lag sum no larger',
        incomplete='no partial pool prediction training; missing results remain missing; no survivor-only primary mean',
        limitations=['empirical history envelope is not a chemical law','NO2+MDA8 is RI proxy',
            'same inner dates select epochs and screen arms; exploratory','imputation independence unverified',
            'same-day environmental inputs do not establish advance forecasting','not strict original B-triggered patent reproduction'],
        numeric_scope={'GAN_max':'2021-02-21','evaluation_max':'2022-02-28','outer_rows':0},
        no_automatic_adoption=True,no_automatic_outer_launch=True)


def prepare():
    if OUT.exists():raise RuntimeError('Use a unique folder; existing study must not be overwritten')
    assert read(PREVIOUS/'run_complete.json')['completed']
    OUT.mkdir(parents=True)
    files=['training_arrays.npz','training_reference.json','split.json','validation_arrays.npz',
        'gan_training_bundle.npz','gan_metadata.json','AP_bridge.json','AP_patent_reference.json',
        'cluster_centers.csv','eligible_training_clusters.csv']
    for name in files:shutil.copyfile(track(PREVIOUS/name),OUT/name)
    for seed in SEEDS:
        dst=OUT/f'shared/seed_{seed}';dst.mkdir(parents=True)
        for name in ['predictor_initial.pt','training_plan.npz','candidate_plan.npz']:
            shutil.copyfile(track(PREVIOUS/f'shared/seed_{seed}'/name),dst/name)
        folder=PREVIOUS/f'gan/seed_{seed}/arm_F'
        for p in folder.rglob('*'):
            if p.is_file():track(p)
        for p in (PREVIOUS/f'generation/seed_{seed}/arm_F').rglob('*'):
            if p.is_file():track(p)
    for name in ['validation_metrics.csv','event_metrics.csv','fit_inventory.csv',
                 'protocol_before_training.json','run_complete.json']:track(PREVIOUS/name)
    for p in (PREVIOUS/'predictor').rglob('*'):
        if p.is_file():track(p)
    with np.load(OUT/'gan_training_bundle.npz') as z:
        assert len(z['real'])==2178 and z['context'].shape==(2178,7,18)
    assert read(OUT/'gan_metadata.json')['train_end']=='2021-02-21'
    names=['run_history_hybrid_20261017.py','run_seasonal_hybrid_pilot_20261017.py',
           'seasonal_conditional_gan_20261017.py','positive_endpoint_models_20261017.py',
           'run_experiment.py','full_environment_gan.py','physics.py','optimization_utils.py']
    for name in names:track(ROOT/name)
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    event('prepared',new_GAN_fits=9,max_new_MLP_fits=9,reused_GAN=3,reused_MLP=6,
          new_source_data_reads=0,new_AP_fits=0)


def load_gan_bundle():
    with np.load(OUT/'gan_training_bundle.npz',allow_pickle=False) as z:bundle={k:z[k].copy() for k in z.files}
    meta=read(OUT/'gan_metadata.json')
    bundle.update(maximum=meta['maximum'],primitive_names=prior.PRIMITIVES,full_names=prior.FULL,metadata=meta)
    return bundle


def gan_worker(arm,seed):
    import history_compatible_gan_20261017 as module
    folder=OUT/f'gan/seed_{seed}/arm_{arm}';folder.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    try:
        result=module.train_generator(load_gan_bundle(),context_anchor=arm.startswith('Q'),
            history_on=arm.endswith('1'),seed=seed,out=folder,config=GAN_CFG)
        record=dict(result)
        record.update(fit_type='GAN',seed=seed,arm=arm,status='completed',actual_new_fits=1,
                      folder=str(folder),seconds=time.perf_counter()-start,reused=False)
        return record
    except Exception as exc:
        row=dict(fit_type='GAN',seed=seed,arm=arm,status='failed',actual_new_fits=1,
                 folder=str(folder),seconds=time.perf_counter()-start,error=repr(exc),reused=False)
        dump(folder/'failure.json',row);return row


def configure_prior():
    # Exact prior training and acceptance code, with only output/arm namespace changed.
    prior.OUT=OUT;prior.ARMS=ARMS;prior.GAN_ARMS=GAN_ARMS;prior.SOURCES={}


def generate_all(fits):
    """Call unchanged hard checker for nine new arms; restore is new-module-only."""
    import inspect
    # The same prior implementation is frozen into our snapshot as an explicit adapter.
    # No criterion, candidate budget, source selection or numerical tolerance changes.
    text=inspect.getsource(prior.generate_all)
    assert text.count('import seasonal_conditional_gan_20261017 as module')==1
    assert text.count("for arm in ['B']+GAN_ARMS:")==1
    text=text.replace('import seasonal_conditional_gan_20261017 as module',
                      'import history_compatible_gan_20261017 as module')
    text=text.replace("for arm in ['B']+GAN_ARMS:","for arm in GAN_ARMS:")
    namespace=dict(prior.__dict__)
    namespace.update(OUT=OUT,GAN_ARMS=GAN_ARMS,load_gan_bundle=load_gan_bundle,event=event)
    exec(compile(text,str(Path(__file__).resolve())+'::unchanged_acceptance_adapter','exec'),namespace)
    rows=namespace['generate_all'](fits)
    for seed in SEEDS:
        dst=OUT/f'generation/seed_{seed}/arm_P0';dst.mkdir(parents=True)
        src=PREVIOUS/f'generation/seed_{seed}/arm_F'
        for p in src.iterdir():
            if p.is_file():shutil.copyfile(p,dst/p.name)
        row=read(src/'quality.json');row.update(arm='P0',reused=True,origin=str(src))
        dump(dst/'quality.json',row);rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'generation_summary.csv',index=False)
    dump(OUT/'all_generation_frozen.json',dict(time=now(),rows=len(rows),
        new_candidates=9*109*64,reused_candidates=3*109*64,
        all_candidates_before_new_predictor_validation=True,
        files={str(p):sha(p) for p in (OUT/'generation').rglob('*') if p.is_file()}))
    return rows


def screening(summaries):
    table=pd.DataFrame(summaries);table=table[table.policy=='selected'];results=[]
    for seed in SEEDS:
        a=table[(table.seed==seed)&(table.arm=='A')].iloc[0]
        q=table[(table.seed==seed)&(table.arm=='Q1')]
        if q.empty:
            results.append(dict(seed=seed,qualified=False,passed=False,reason='Q1_pool_unqualified'));continue
        q=q.iloc[0]
        requirements={name:bool(value) for name,value in dict(high_lower=q.rmse_high<a.rmse_high,
            all_not_worse=q.rmse_all<=a.rmse_all,clean_not_worse=q.rmse_clean<=a.rmse_clean,
            transition_not_worse=q.rmse_transition_down<=a.rmse_transition_down,
            event_amplitude_lower=q.event_peak_amplitude_rmse<a.event_peak_amplitude_rmse,
            missed_events_not_more=q.n_missed_events<=a.n_missed_events,
            event_time_total_error_not_more=q.matched_peak_time_absolute_error_sum<=a.matched_peak_time_absolute_error_sum).items()}
        results.append(dict(seed=seed,qualified=True,passed=all(requirements.values()),requirements=requirements))
    result=dict(time=now(),primary_candidate='Q1',primary_policy='selected',results=results,
                all_three_passed=all(r['passed'] for r in results),no_automatic_adoption=True,
                exploratory_same_inner_dates_select_epoch_and_screen_arm=True)
    dump(OUT/'screening_decision.json',result);return result


def freeze_sources():
    global SOURCES
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,d in SOURCES.items():assert sha(p)==d,(p,'changed since prepare')
    for name in ['history_compatible_gan_20261017.py','check_history_compatible_gan_20261017.py']:
        track(ROOT/name)
    snap=OUT/'code_snapshot';snap.mkdir()
    for p in list(SOURCES):
        if Path(p).suffix=='.py':shutil.copyfile(p,snap/Path(p).name)
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),protocol_sha256=sha(OUT/'protocol_before_training.json'),
        planned_new_GAN_fits=9,planned_maximum_new_MLP_fits=9,prepared_before_any_new_fit=True))


def run():
    if (OUT/'training_started.json').exists():raise RuntimeError('Already started; never silently refit')
    assert read(OUT/'protocol_before_training.json')['protocol']==protocol()
    freeze_sources();configure_prior()
    oldfits=pd.read_csv(PREVIOUS/'fit_inventory.csv');fits=[]
    for _,row in oldfits[(oldfits.fit_type=='GAN')&(oldfits.arm=='F')].iterrows():
        record={k:v for k,v in row.to_dict().items() if pd.notna(v)}
        record.update(arm='P0',actual_new_fits=0,reused=True,origin_arm='F')
        fits.append(record)
    for _,row in oldfits[(oldfits.fit_type=='MLP')&oldfits.arm.isin(['A','B'])].iterrows():
        record={k:v for k,v in row.to_dict().items() if pd.notna(v)}
        record.update(actual_new_fits=0,reused=True);fits.append(record)
    event('GAN_training_started',planned_new=9,workers=2)
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(gan_worker,arm,seed):(seed,arm) for seed in SEEDS for arm in GAN_ARMS}
        for future in as_completed(pending):
            record=future.result();fits.append(record)
            pd.DataFrame(fits).to_csv(OUT/'fit_inventory.csv',index=False)
            event('GAN_training_completed',**{k:v for k,v in record.items() if k in ['seed','arm','status','seconds','error']})
    dump(OUT/'all_GAN_training_frozen.json',dict(time=now(),actual_new_fits=9,reused_fits=3,
        new_completed=sum(r['fit_type']=='GAN' and not r.get('reused',False) and r['status']=='completed' for r in fits),
        no_new_validation_predictions_yet=True))
    generation=generate_all(fits)
    summaries=prior.train_predictors(generation,fits)
    oldrows=pd.read_csv(PREVIOUS/'validation_metrics.csv');oldrows=oldrows[oldrows.arm.isin(['A','B'])]
    oldrows['reused']=True
    table=pd.concat([oldrows,pd.DataFrame(summaries).assign(reused=False)],ignore_index=True)
    table.to_csv(OUT/'validation_metrics.csv',index=False)
    oldevents=pd.read_csv(PREVIOUS/'event_metrics.csv');oldevents=oldevents[oldevents.arm.isin(['A','B'])]
    newevents=pd.read_csv(OUT/'event_metrics.csv') if (OUT/'event_metrics.csv').exists() else pd.DataFrame()
    pd.concat([oldevents,newevents],ignore_index=True).to_csv(OUT/'event_metrics.csv',index=False)
    decision=screening(table.to_dict('records'))
    for p,d in SOURCES.items():assert sha(p)==d,(p,'frozen source changed')
    complete=dict(completed=True,time=now(),actual_new_GAN_fits=9,
        new_GAN_completed=sum(r['fit_type']=='GAN' and not r.get('reused',False) and r['status']=='completed' for r in fits),
        actual_new_MLP_fits=sum(r.get('actual_new_fits',0) for r in fits if r['fit_type']=='MLP'),
        reused_GAN_fits=3,reused_MLP_fits=6,new_evaluation_rows=len(summaries),reused_evaluation_rows=len(oldrows),
        new_candidates=9*109*64,maximum_numeric_date='2022-02-28',GAN_maximum_numeric_date='2021-02-21',
        outer_numeric_rows_read=0,sources_unchanged=True,screening_passed=decision['all_three_passed'],
        no_adoption=True,inner_screening_only=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('pilot_complete',**complete)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.prepare:prepare()
    if a.run:run()
    if not a.prepare and not a.run:p.error('Choose --prepare or --run')


if __name__=='__main__':main()
