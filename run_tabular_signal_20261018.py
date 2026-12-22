"""Fixed strong-tabular benchmark and an equal-weight neural/tree combination.

Six real-only expanding-prefix fits diagnose training-period feasibility.
Twelve full-prefix fits cross calendar features with inherited physics-GAN
augmentation. No validation data are passed to the learner or select a tree.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import hashlib
import json
import shutil
import time
import run_experiment  # Initialize the compatible local numerical runtime.
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import catboost
from catboost import CatBoostRegressor, Pool
import run_peak_timing_priority_20261018 as scoring

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'outputs/sequence_context_20261018'
SYNC=ROOT/'outputs/synchronous_state_20261018'
OUT=ROOT/'outputs/tabular_signal_20261018'
SEEDS=[42,2026,3407]
ARMS={'C46_real':dict(calendar=False,gan=False),'C46_GAN':dict(calendar=False,gan=True),
      'C50_real':dict(calendar=True,gan=False),'C50_GAN':dict(calendar=True,gan=True)}
PRIMARY='H_half'
CALENDAR=['annual_sin','annual_cos','weekday_sin','weekday_cos']
PARAMS=dict(iterations=1200,depth=6,learning_rate=.03,l2_leaf_reg=5.,loss_function='RMSE',
    boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='Bayesian',bagging_temperature=1.,
    random_strength=1.,leaf_estimation_iterations=1,border_count=254,rsm=1.,has_time=False,
    task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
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
def event(kind,**values):
    row=dict(time=now(),event=kind);row.update(values)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def calendar(dates):
    d=pd.DatetimeIndex(dates)
    year_length=np.where(d.is_leap_year,366.,365.)
    annual=2*np.pi*(d.dayofyear.to_numpy()-1)/year_length
    weekly=2*np.pi*d.dayofweek.to_numpy()/7
    return np.column_stack([np.sin(annual),np.cos(annual),np.sin(weekly),np.cos(weekly)])


def protocol():
    return dict(version='strong_tabular_calendar_GAN_fixed_blend_v1',primary=PRIMARY,seeds=SEEDS,arms=ARMS,
        algorithm='CatBoost 1.2.10 numerical-feature Ordered symmetric boosting; not an atmospheric phase-lag algorithm',
        hyperparameters=PARAMS,planned_expanding_prefix_fits=6,planned_full_prefix_fits=12,total_new_fits=18,new_GAN_fits=0,
        training_end='2021-02-21',gap_days=7,validation=['2021-03-01','2022-02-28'],numeric_cap='2022-02-28',no_outer_evaluation=True,
        X46='exact original raw46 current environment, observed PM history and environmental differences; no current PM or future environment in predictors',
        X50='X46 plus known annual sin/cos with actual 365/366 year length and weekday sin/cos; no year number, unique date, selected peak identifier or target-derived calendar feature',
        augmentation='original109 R1 physics/season/history qualified GAN endpoints per seed,weight.10;calendar copied from native source date; no new GAN fits or synthetic trajectories',
        weight='real1,aux.10; no high-event weighting or clipping upper concentration; output only lower-clipped at0 for all tree arms',
        expanding_prefix='three folds inside original real training prefix only;fit through start-8days,validate entire following period;seed42/C46_real+C50_real=6fits;no reused full-prefix GAN or neural model inside OOF',
        feasibility_scope='OOF reports generalization and calendar contrast;does not select hyperparameters,arms,seeds,ensemble weight or final tree count;all18 fits fixed in advance',
        full_fit='fit all2178real rows plus109aux where specified;1200trees fixed;eval_set=None,no early stopping,no use_best_model,no init_model',
        primary_formula='H_half=.5*frozen P_pool rmse_selected+.5*C50_GAN fixed1200, same seed;0 new fits for blends; coefficient fixed before all new fits',
        controls='C46_real/C46_GAN/C50_real/C50_GAN and fixed H_half;P_pool cached. No post-validation alternative weights or favorable trees/seeds.',
        baseline_limit='Frozen neural baseline was previously selected on the reused internal validation year. Tree1200 fixed and neural selected are different policies/capacities; not a matched-capacity algorithm ablation.',
        gate='Each of3seeds:weighted timing cost lower,no more missed/false or matched lag sum,overall/high/ordinary RMSE<=P_pool,event amplitude RMSE<=P_pool;no automatic adoption',
        solved='all gate requirements in all3 seeds,highest true process matched with offset0 AND annual predicted maximum date equals observed maximum date in all3',
        support_diagnosis='training endpoints since2018-03-01,20 earlier standardized46 neighbours at least8days before query;query current PM used only in posthoc training group labels;descriptive geometry,not proof of unobservability',
        inference='same-day estimate,current environment and observed PM through yesterday;no future targets/environment or prediction time shifts',
        physics_limit='Inherited GAN soft DI/RI and identities; RI=NO2+MDA8 proxy, not chemical conservation. Tree and blend add no new physical law.',
        references=['https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html',
            'https://catboost.ai/docs/en/references/training-parameters/common','https://otexts.com/fpp3/practical.html#forecast-combinations'],
        exploratory='internal year repeatedly viewed;not blind preregistration;no independent outer result',
        metadata_scope_note='Preparatory inspection inadvertently displayed later-period values in two pre-existing diagnostic summaries. No later raw data loaded or used for the current diagnosis,model fitting,evaluation or parameter/arm/weight selection. This is not a global claim of zero post-cap metadata exposure.',
        novelty='Strong baseline,calendar encoding and equal-weight combination are existing methods,not claimed innovations. Any application contribution requires separate evidence.',
        no_automatic_adoption=True)


def support_diagnosis(a):
    x=a['X_normalized'];d=a['dates'].astype('datetime64[D]');y=a['y_raw'];lag=a['X_raw'][:,20]
    distance=cdist(x,x,metric='sqeuclidean')/46
    records=[]
    for i in np.flatnonzero(d>=np.datetime64('2018-03-01')):
        eligible=np.flatnonzero(d<=d[i]-np.timedelta64(8,'D'))
        ordered=eligible[np.argsort(distance[i,eligible],kind='stable')[:20]]
        delta=y[ordered]-lag[ordered];rise=(delta>0);current=y[i]-lag[i]
        records.append(dict(date=str(d[i]),observed=float(y[i]),observed_lag1=float(lag[i]),observed_delta=float(current),
            group='high_rise' if y[i]>75 and current>20 else 'high_fall' if y[i]>75 and current<-10 else 'other',
            nearest_date=str(d[ordered[0]]),latest_neighbour_date=str(d[ordered].max()),
            nearest_standardized_RMS=float(np.sqrt(distance[i,ordered[0]])),
            neighbour_y_mean=float(y[ordered].mean()),neighbour_y_std=float(y[ordered].std()),
            neighbour_delta_std=float(delta.std()),neighbour_rise_fraction=float(rise.mean()),
            both_signs=bool(rise.any() and (~rise).any()),
            opposite_sign_fraction=float(np.mean(rise!=(current>0)))))
    t=pd.DataFrame(records);t.to_csv(OUT/'training_only_neighbour_diagnosis.csv',index=False)
    summary=t.groupby('group').agg(n=('date','size'),both_signs_fraction=('both_signs','mean'),
        mean_opposite_sign_fraction=('opposite_sign_fraction','mean'),median_neighbour_y_std=('neighbour_y_std','median'),
        median_neighbour_delta_std=('neighbour_delta_std','median')).reset_index()
    summary.to_csv(OUT/'training_only_neighbour_summary.csv',index=False)
    dump(OUT/'training_only_neighbour_receipt.json',dict(new_model_fits=0,optimizer_steps=0,neighbours=20,
        latest_numeric_date='2021-02-21',queries=len(t),minimum_neighbour_age_days=8,
        no_query_current_PM_in_distance=True,interpretation='Correlated46-feature Euclidean geometry; mixed outcomes do not prove intrinsic irreducible uncertainty.'))


def prepare():
    assert not OUT.exists(),'New unique directory required.'
    OUT.mkdir(parents=True);dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    for name in ['training_arrays.npz','validation_arrays.npz','training_reference.json']:
        shutil.copyfile(track(OLD/name),OUT/name)
    a=bank(OUT/'training_arrays.npz');assert max(a['dates'])=='2021-02-21' and len(a['y_raw'])==2178
    assert np.isfinite(a['X_raw']).all()
    np.savez_compressed(OUT/'training_calendar.npz',calendar=calendar(a['dates']),dates=a['dates'])
    for seed in SEEDS:
        gen=OUT/f'generation/seed_{seed}';gen.mkdir(parents=True)
        shutil.copyfile(track(OLD/f'generation/seed_{seed}/accepted.npz'),gen/'accepted.npz')
        cached=pd.read_csv(track(OLD/f'predictor/seed_{seed}/arm_P_pool/rmse_selected/predictions.csv'),float_precision='round_trip')
        assert cached.date.iloc[-1]=='2022-02-28' and len(cached)==365
        dest=OUT/f'cached/seed_{seed}';dest.mkdir(parents=True)
        cached.to_csv(dest/'predictions.csv',index=False)
    support_diagnosis(a)
    folds=[]
    for name,start,end in FOLDS:
        start=np.datetime64(start);end=np.datetime64(end);cut=start-np.timedelta64(8,'D')
        dates=a['dates'].astype('datetime64[D]');train=np.flatnonzero(dates<=cut);val=np.flatnonzero((dates>=start)&(dates<=end))
        assert len(train)>700 and len(val)>300 and dates[val].max()<=np.datetime64('2021-02-21')
        folder=OUT/f'oof/fold_{name}';folder.mkdir(parents=True)
        np.savez_compressed(folder/'split.npz',train_positions=train,validation_positions=val)
        folds.append(dict(fold=name,train_end=str(dates[train].max()),validation_start=str(dates[val].min()),validation_end=str(dates[val].max()),ntrain=len(train),nvalidation=len(val)))
    dump(OUT/'expanding_splits.json',folds)
    dump(OUT/'preparatory_metadata_scope_incident.json',dict(occurred=True,
        files=['diagnostics/peak_analogue_support_20261016/peak_analogue_summary.csv','diagnostics/neighbor_support_20261015/neighbor_support_audit.json'],
        scope='Older diagnostic summaries contained later-period numerical examples and were accidentally displayed during historical-method inspection.',
        raw_later_rows_loaded=False,used_for_current_model_inputs_or_diagnosis=False,used_for_parameters_arms_or_weight_selection=False,
        corrective_boundary='All new numerical work uses explicitly capped cached training/validation arrays;no further old mixed-date diagnostic parsing.'))
    for name in ['run_tabular_signal_20261018.py','run_peak_timing_priority_20261018.py',
        'run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:
        track(ROOT/name)
    protected=read(SYNC/'legacy_protection_hashes.json')
    protected.update(read(SYNC/'source_hashes.json'))
    for p,h in protected.items():assert sha(p)==h,p
    for p in SYNC.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:protected[str(p.resolve())]=sha(p)
    dump(OUT/'legacy_protection_hashes.json',protected)
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    event('prepared',planned_new_predictor_fits=18,new_GAN_fits=0,catboost_version=catboost.__version__)


def fit_one(folder,X,y,weight,names,seed,phase,arm,fold):
    folder.mkdir(parents=True);start=time.perf_counter()
    np.savez_compressed(folder/'fit_arrays.npz',X=X,y=y,weight=weight,feature_names=np.asarray(names,dtype=str))
    event('fit_started',phase=phase,arm=arm,seed=seed,fold=fold,n=len(y),features=len(names))
    model=CatBoostRegressor(**PARAMS,random_seed=seed)
    model.fit(Pool(X,y,weight=weight,feature_names=names),use_best_model=False,verbose=False)
    assert model.tree_count_==1200 and set(model.get_evals_result())=={'learn'}
    model.save_model(str(folder/'model.cbm'));model.save_model(str(folder/'model.json'),format='json')
    dump(folder/'effective_parameters.json',model.get_all_params())
    dump(folder/'learn_metrics.json',model.get_evals_result())
    record=dict(phase=phase,arm=arm,seed=seed,fold=fold,status='completed',actual_new_fits=1,trees=model.tree_count_,
        training_rows=len(y),features=len(names),sample_weight_sum=float(weight.sum()),
        validation_passed_to_fit=False,early_stopping=False,best_iteration_selection=False,
        backend_version=catboost.__version__,seconds=time.perf_counter()-start)
    dump(folder/'fit_receipt.json',record);event('fit_completed',**record)
    return model,record


def save_prediction(folder,dates,y,lag,pred,seed,arm,phase,fold):
    raw=np.asarray(pred,dtype=float);assert np.isfinite(raw).all()
    pred=np.maximum(raw,0.)
    path=folder/'predictions.csv'
    pd.DataFrame(dict(date=dates,observed_pm25=y,observed_lag1=lag,predicted_pm25=pred,unclipped_prediction=raw)).to_csv(path,index=False)
    m,events=scoring.scores(dates,y,lag,pred,seed,arm,'fixed1200')
    return dict(seed=seed,arm=arm,phase=phase,fold=fold,policy='fixed1200',prediction_path=str(path.resolve()),**m),events


def gate(rows):
    result=[]
    for seed in SEEDS:
        c=rows[rows.seed.eq(seed)&rows.arm.eq('P_pool')].iloc[0]
        q=rows[rows.seed.eq(seed)&rows.arm.eq(PRIMARY)].iloc[0]
        req=dict(weighted_timing_lower=q.weighted_timing_cost<c.weighted_timing_cost,
            misses_not_more=q.n_missed_events<=c.n_missed_events,false_not_more=q.n_false_predicted_events<=c.n_false_predicted_events,
            matched_lag_sum_not_more=q.matched_peak_time_absolute_error_sum<=c.matched_peak_time_absolute_error_sum,
            all_RMSE_not_more=q.rmse_all<=c.rmse_all,high_RMSE_not_more=q.rmse_high<=c.rmse_high,
            ordinary_RMSE_not_more=q.rmse_clean<=c.rmse_clean,event_amplitude_RMSE_not_more=q.event_peak_amplitude_rmse<=c.event_peak_amplitude_rmse)
        ok=all(req.values());solved=bool(ok and q.highest_event_matched and q.highest_event_offset_days==0 and q.maximum_prediction_date==q.peak_date)
        result.append(dict(seed=seed,requirements={k:bool(v) for k,v in req.items()},improved=bool(ok),solved=solved))
    return dict(primary=PRIMARY,reference='P_pool',results=result,improved_all_three=all(q['improved'] for q in result),
        solved_all_three=all(q['solved'] for q in result),adopted=False)


def run():
    global SOURCES
    assert not (OUT/'training_started.json').exists(),'No silent refit or resume.'
    assert read(OUT/'protocol_before_training.json')['protocol']==protocol()
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,h in SOURCES.items():assert sha(p)==h,p
    for p in OUT.rglob('*'):
        if p.is_file() and p.name not in ['progress.jsonl','source_hashes.json']:track(p)
    snap=OUT/'code_snapshot';snap.mkdir()
    for p in SOURCES:
        if Path(p).suffix=='.py':shutil.copyfile(p,snap/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),planned_new_fits=18,new_GAN_fits=0,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    a=bank(OUT/'training_arrays.npz');names=read(OUT/'training_reference.json')['feature_names']
    cal=calendar(a['dates']);fit_records=[];oof=[];oof_events=[]
    for fold,_,_ in FOLDS:
        split=bank(OUT/f'oof/fold_{fold}/split.npz');ti,vi=split['train_positions'],split['validation_positions']
        for arm in ['C46_real','C50_real']:
            use=ARMS[arm]['calendar'];X=np.column_stack([a['X_raw'],cal]) if use else a['X_raw']
            fn=names+CALENDAR if use else names
            folder=OUT/f'oof/fold_{fold}/{arm}'
            model,record=fit_one(folder,X[ti],a['y_raw'][ti],np.ones(len(ti)),fn,42,'training_OOF',arm,fold)
            m,ee=save_prediction(folder,a['dates'][vi],a['y_raw'][vi],a['X_raw'][vi,20],model.predict(X[vi]),42,arm,'training_OOF',fold)
            for row in ee:row.update(fold=fold,phase='training_OOF')
            fit_records.append(record);oof.append(m);oof_events.extend(ee)
            pd.DataFrame(fit_records).to_csv(OUT/'fit_inventory.csv',index=False)
            pd.DataFrame(oof).to_csv(OUT/'training_OOF_metrics.csv',index=False)
    pd.DataFrame(oof_events).to_csv(OUT/'training_OOF_events.csv',index=False)
    # Only after all prescribed OOF fits do we parse the fixed internal validation arrays.
    v=bank(OUT/'validation_arrays.npz');assert max(v['dates'])=='2022-02-28' and len(v['y_raw'])==365
    vc=calendar(v['dates']);results=[];all_events=[]
    for seed in SEEDS:
        cached=pd.read_csv(OUT/f'cached/seed_{seed}/predictions.csv',float_precision='round_trip')
        assert cached.date.tolist()==v['dates'].tolist()
        np.testing.assert_array_equal(cached.observed_pm25,v['y_raw'])
        base_pred=cached.predicted_pm25.to_numpy()
        m,ee=scoring.scores(v['dates'],v['y_raw'],v['observed_lag1'],base_pred,seed,'P_pool','cached_rmse_selected')
        results.append(dict(seed=seed,arm='P_pool',phase='validation',fold='internal',policy='cached_rmse_selected',
            prediction_path=str((OUT/f'cached/seed_{seed}/predictions.csv').resolve()),**m));all_events.extend(ee)
        aux=bank(OUT/f'generation/seed_{seed}/accepted.npz');aux_dates=a['dates'][aux['source_positions']]
        for arm,cfg in ARMS.items():
            X=np.column_stack([a['X_raw'],cal]) if cfg['calendar'] else a['X_raw']
            VX=np.column_stack([v['X_raw'],vc]) if cfg['calendar'] else v['X_raw']
            fn=names+CALENDAR if cfg['calendar'] else names
            target=a['y_raw'];weights=np.ones(len(target))
            if cfg['gan']:
                AX=np.column_stack([aux['X_raw'],calendar(aux_dates)]) if cfg['calendar'] else aux['X_raw']
                X=np.concatenate([X,AX]);target=np.r_[target,aux['y_raw']];weights=np.r_[weights,np.full(109,.1)]
            folder=OUT/f'final/seed_{seed}/{arm}'
            model,record=fit_one(folder,X,target,weights,fn,seed,'full_prefix',arm,'internal')
            pred=model.predict(VX)
            m,ee=save_prediction(folder,v['dates'],v['y_raw'],v['observed_lag1'],pred,seed,arm,'validation','internal')
            fit_records.append(record);results.append(m);all_events.extend(ee)
            if arm=='C50_GAN':
                dest=OUT/f'final/seed_{seed}/H_half';dest.mkdir()
                blend=.5*base_pred+.5*np.maximum(pred,0.)
                mm,eee=save_prediction(dest,v['dates'],v['y_raw'],v['observed_lag1'],blend,seed,'H_half','validation','internal')
                mm['policy']='fixed_half';results.append(mm)
                for row in eee:row['policy']='fixed_half'
                all_events.extend(eee)
            pd.DataFrame(fit_records).to_csv(OUT/'fit_inventory.csv',index=False)
            pd.DataFrame(results).to_csv(OUT/'validation_metrics.csv',index=False)
            pd.DataFrame(all_events).to_csv(OUT/'event_metrics.csv',index=False)
    assert len(fit_records)==18 and len(results)==18
    decision=gate(pd.DataFrame(results));dump(OUT/'screening_decision.json',decision)
    for p,h in SOURCES.items():assert sha(p)==h,p
    complete=dict(completed=True,time=now(),actual_new_predictor_fits=len(fit_records),training_OOF_fits=6,full_prefix_fits=12,
        new_GAN_fits=0,blend_fits=0,evaluation_rows=len(results),event_rows=len(all_events),
        maximum_model_training_numeric_date='2021-02-21',maximum_evaluation_numeric_date='2022-02-28',
        no_outer_evaluation=True,primary_improved=decision['improved_all_three'],lag_solved=decision['solved_all_three'],adopted=False,
        metadata_scope_incident_documented=True,exploratory=True)
    dump(OUT/'run_complete.json',complete);event('experiment_completed',**complete)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.prepare:prepare()
    if args.run:run()
    if not(args.prepare or args.run):parser.error('choose --prepare or --run')


if __name__=='__main__':main()
