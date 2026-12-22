"""Complete the missing local-residual cell of the frozen spatial factorial.

Only nine new local56 residual trees; 27 frozen control models are reused.
Prepare performs zero fits. All values remain at or before 2021-02-21.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,hashlib,json,shutil,time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor,Pool
import catboost
import run_peak_timing_priority_20261018 as scoring

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/local_residual_factorial_20261019'
SHARED=ROOT/'outputs/shared_spatial_pilot_20261019'
CHEM=ROOT/'outputs/chemistry_spatial_pilot_20261019'
SEEDS=[42,2026,3407]
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
CACHED=['L56_local','S59_shared_direct','R59_shared_residual']
PRIMARY='L56_residual'
ARMS=CACHED+[PRIMARY]
PARAMS=dict(iterations=1200,depth=6,learning_rate=.03,l2_leaf_reg=5.,loss_function='RMSE',
    boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='Bayesian',bagging_temperature=1.,
    random_strength=1.,leaf_estimation_iterations=1,border_count=254,rsm=1.,has_time=False,
    task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
SOURCES={}


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def track(path):
    path=Path(path).resolve();h=sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==h,path
    SOURCES[str(path)]=h;return path
def bank(path):
    with np.load(track(path),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def check_hashes(path):
    for name,h in read(path).items():assert sha(name)==h,name
def log(seed,event,**kw):
    value=dict(time=now(),seed=seed,event=event,**kw)
    wd=OUT/f'worker_seed_{seed}';wd.mkdir(exist_ok=True)
    with (wd/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')
    print(json.dumps(value,ensure_ascii=False),flush=True)


def protocol():
    return dict(version='missing_local_residual_factorial_v1',primary=PRIMARY,seeds=SEEDS,arms=ARMS,
      task='Human-confirmed same-day concentration estimation; never claim day-ahead forecast repair.',
      numeric_cap='2021-02-21',original_internal_validation_not_read=True,no_outer_evaluation=True,
      folds=FOLDS,gap_days=7,train_end='evaluation_start minus8days inclusive; copied original split bytewise',
      design='2x2 sharing strategy(local56 vs shared59 including city indicators) by target coordinate(direct y vs y-b). This is not a pure sample-size factorial.',
      cached_controls='All27 original shared-study models/predictions:9L56_local,9S59_shared_direct,9R59_shared_residual. No control refits.',
      new_primary='9L56_residual: exact original L56 local CS rows/features/order/weights/seed/parameters, change target from y to y-b and decode b+tree only.',
      baseline='b=mean of other2 observed currentPM, excluding the target city; no fitted coefficient, label input or future value.',
      new_fits=9,new_GAN_fits=0,new_lowdim_fits=0,parameters=PARAMS,
      local_input='Exactly first56 original shared-study input columns, not the6 chemistry contrasts. Date-major local_train_rows=3*train_days. Target currentPM absent.',
      row_validity='No CS labels removed. Keep every negative residual target. Shared cached controls retain their original auxiliary-label masks; no new anomaly filtering.',
      training='Fixed1200trees,RMSE,unitweight,noevalset,noearlystop,nobesttree; separate3seed workers.',
      output='Final concentration floor0 only; no upper clip,time shift,truth-dependent gate,peak-specific rule or seed selection.',
      primary_gate='For EACH seed vs L56_local: pooled all/high/ordinary RMSE<=control,missed/false events<=control,matched absolute lag sum<=control,event amplitudeRMSE<=control;weighted timing strictlylower;timing lower in>=2folds. Nine requirements per seed.',
      repair_gate='All3seed primary gates AND all9fold-seed highest true processes matched offset0 AND predicted annualmaxdate equals true maxdate. No automatic adoption.',
      interaction='For EVERY date and seed: ([SE_Rshared-SE_Dshared]-[SE_Rlocal-SE_Dlocal]) using final floored concentration error; summarize fixed all/high(y>75)/ordinary(y<=75) byfold/seed and pooledseed. Positive means residual coordinate worsens squared error more under shared strategy.',
      comparisons='L56direct->L56residual isolates coordinate within local;S59direct->R59residual isolates coordinate within shared;L56->S59 and localresidual->R59 compare sharing policies at each coordinate. No choose-best replacement for primary.',
      expected_results=dict(fold_rows=36,event_rows=648,daily_rows=13068,pooled_rows=12,mean_rows=4,interaction_daily_rows=3267),
      physics='Original DI/RI_proxy derived inputs retained; no new generator,physicsprior or sign parameter. Historical GAN/constraint assets preserved, not fitted in these earlier folds.',
      provenance_limit='Final-table reference labels; CTGAN per-cell provenance and preprocessing fit scope not certified. RI_proxy=NO2+MDA8 is not exact chemical conservation.',
      historical_limit='All three historical folds have already been examined. Fixed missing-cell check is exploratory, not blind external evidence.',
      protection='Hash every file currently in completed SHARED and CHEM output directories, without editing either. Also freeze copied controls,features,splits,source and protocol before fit.')


def prepare():
    assert not OUT.exists(),'Unique new study directory required.'
    assert read(SHARED/'run_complete.json')['completed'] and read(CHEM/'run_complete.json')['completed']
    assert read(ROOT/'diagnostics/shared_spatial_review_20261019/audit_receipt.json')['verified']
    assert read(ROOT/'diagnostics/chemistry_spatial_review_20261019/audit_receipt.json')['verified']
    OUT.mkdir(parents=True);dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    protected={str(p.resolve()):sha(p) for root in [SHARED,CHEM] for p in root.rglob('*') if p.is_file()}
    dump(OUT/'legacy_protection_hashes.json',protected)
    shutil.copyfile(track(SHARED/'training_features.npz'),OUT/'training_features.npz')
    shutil.copyfile(track(SHARED/'feature_names.json'),OUT/'feature_names.json')
    a=bank(OUT/'training_features.npz');fn=read(track(OUT/'feature_names.json'))
    assert a['X'].shape==(2178,3,59) and len(fn)==59 and str(a['dates'][0])=='2015-03-08' and str(a['dates'][-1])=='2021-02-21'
    assert np.isfinite(a['X']).all() and np.isfinite(a['y']).all() and np.isfinite(a['base']).all()
    assert (a['y'][:,0]>=0).all()
    np.testing.assert_array_equal(a['base'][:,0],a['X'][:,0,54:56].mean(axis=1))
    oldprotocol=read(track(SHARED/'protocol_before_training.json'))['protocol']
    assert oldprotocol['parameters']==PARAMS and oldprotocol['seeds']==SEEDS and oldprotocol['folds']==[list(f) for f in FOLDS]
    copied=['model.json','model.cbm','fit_arrays.npz','predictions.csv','effective_parameters.json','learn_metrics.json','fit_receipt.json']
    for fold,start,end in FOLDS:
        dest=OUT/f'splits/fold_{fold}/split.npz';dest.parent.mkdir(parents=True)
        shutil.copyfile(track(SHARED/f'splits/fold_{fold}/split.npz'),dest)
        split=bank(dest);ti=split['train_days'];vi=split['evaluation_days']
        np.testing.assert_array_equal(split['local_train_rows'],ti*3)
        assert str(a['dates'][ti[-1]])==str(np.datetime64(start)-np.timedelta64(8,'D'))
        assert a['dates'][vi[0]]==start and a['dates'][vi[-1]]==end
        for seed in SEEDS:
            for arm in CACHED:
                src=SHARED/f'fits/seed_{seed}/fold_{fold}/{arm}';dst=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}'
                dst.mkdir(parents=True)
                for name in copied:
                    shutil.copyfile(track(src/name),dst/name);assert sha(src/name)==sha(dst/name)
                dump(dst/'reuse_receipt.json',dict(actual_new_fits=0,source=str(src.resolve()),seed=seed,fold=fold,arm=arm))
            control=bank(OUT/f'fits/seed_{seed}/fold_{fold}/L56_local/fit_arrays.npz')
            np.testing.assert_array_equal(control['X'],a['X'][ti,0,:56]);np.testing.assert_array_equal(control['y'],a['y'][ti,0])
            if 'row_ids' in control:np.testing.assert_array_equal(control['row_ids'],ti*3)
            dump(OUT/f'fits/seed_{seed}/fold_{fold}/L56_local/cached_input_alignment.json',dict(
                X_y_equal_in_original_chronological_order=True,row_ids_stored_in_original='row_ids' in control,
                derived_local_row_ids=(ti*3).tolist(),original_fit_array_keys=list(control),
                historical_seed42_array_schema_preserved=True,actual_new_fits=0))
    for name in ['run_local_residual_factorial_20261019.py','run_peak_timing_priority_20261018.py',
                 'run_seasonal_hybrid_pilot_20261017.py','run_experiment.py']:track(ROOT/name)
    for path in [OUT/'protocol_before_training.json',OUT/'training_features.npz',OUT/'feature_names.json',OUT/'legacy_protection_hashes.json']:track(path)
    for folder in [OUT/'splits',OUT/'fits']:
        for path in folder.rglob('*'):
            if path.is_file():track(path)
    snap=OUT/'code_snapshot';snap.mkdir()
    for path in list(SOURCES):
        if Path(path).suffix=='.py':shutil.copyfile(path,snap/Path(path).name)
    for path in snap.iterdir():track(path)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'prepared.json',dict(completed=True,time=now(),actual_new_fits=0,planned_new_fits=9,cached_control_models=27,
        maximum_numeric_date='2021-02-21',catboost_version=catboost.__version__,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    check_hashes(OUT/'legacy_protection_hashes.json')
    print(json.dumps(dict(prepared=True,actual_new_fits=0,planned_new_fits=9,cached=27),ensure_ascii=False))


def assert_prepared():
    assert read(OUT/'prepared.json')['completed']
    assert read(OUT/'protocol_before_training.json')['protocol']==json.loads(json.dumps(protocol()))
    check_hashes(OUT/'source_hashes.json');check_hashes(OUT/'legacy_protection_hashes.json')


def worker(seed):
    assert seed in SEEDS;assert_prepared()
    wd=OUT/f'worker_seed_{seed}';wd.mkdir(exist_ok=True)
    assert not (wd/'started.json').exists(),'No silent repeated fits.'
    dump(wd/'started.json',dict(time=now(),seed=seed,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    a=bank(OUT/'training_features.npz');fn=read(OUT/'feature_names.json')
    X=a['X'].reshape(-1,59);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    metrics=[];events=[];daily=[];inventory=[]
    for fold,_,_ in FOLDS:
        split=bank(OUT/f'splits/fold_{fold}/split.npz');rows=split['local_train_rows'];vi=split['evaluation_days'];vr=split['evaluation_rows']
        for arm in ARMS:
            folder=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}';cached=arm in CACHED
            if cached:
                frame=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
                frame['spatial_base']=B[vr]
                frame['coordinate_baseline']=B[vr] if arm=='R59_shared_residual' else 0.
                if 'tree_output' not in frame:frame['tree_output']=frame.unclipped_prediction-frame.coordinate_baseline
                actual=0
            else:
                assert not folder.exists();folder.mkdir(parents=True)
                fitX=X[rows,:56];target=Y[rows]-B[rows];weight=np.ones(len(rows))
                control=bank(OUT/f'fits/seed_{seed}/fold_{fold}/L56_local/fit_arrays.npz')
                np.testing.assert_array_equal(fitX,control['X']);np.testing.assert_array_equal(Y[rows],control['y'])
                np.testing.assert_array_equal(weight,control['weight'])
                if 'row_ids' in control:np.testing.assert_array_equal(rows,control['row_ids'])
                np.savez_compressed(folder/'fit_arrays.npz',X=fitX,y=target,absolute_y=Y[rows],base=B[rows],weight=weight,
                    row_ids=rows,feature_names=np.asarray(fn[:56]))
                start=time.perf_counter();log(seed,'fit_started',fold=fold,arm=arm,train_rows=len(rows),negative_residual_targets=int((target<0).sum()))
                model=CatBoostRegressor(**PARAMS,random_seed=seed)
                model.fit(Pool(fitX,target,weight=weight,feature_names=fn[:56]),use_best_model=False,verbose=False)
                assert model.tree_count_==1200 and set(model.get_evals_result())=={'learn'}
                model.save_model(str(folder/'model.cbm'));model.save_model(str(folder/'model.json'),format='json')
                dump(folder/'effective_parameters.json',model.get_all_params());dump(folder/'learn_metrics.json',model.get_evals_result())
                tree=model.predict(X[vr,:56]);raw=B[vr]+tree
                frame=pd.DataFrame(dict(date=a['dates'][vi],observed_pm25=Y[vr],observed_lag1=X[vr,20],spatial_base=B[vr],
                    coordinate_baseline=B[vr],tree_output=tree,unclipped_prediction=raw,predicted_pm25=np.maximum(raw,0)))
                frame.to_csv(folder/'predictions.csv',index=False)
                dump(folder/'fit_receipt.json',dict(seed=seed,fold=fold,arm=arm,actual_new_fits=1,trees=1200,ntrain=len(rows),features=56,
                    maximum_train_date=str(a['dates'][split['train_days'][-1]]),maximum_evaluation_date=str(a['dates'][vi[-1]]),
                    validation_passed_to_fit=False,early_stopping=False,best_tree_selection=False,negative_residual_targets_retained=int((target<0).sum()),
                    dropped_training_labels=0,seconds=time.perf_counter()-start,catboost_version=catboost.__version__))
                log(seed,'fit_completed',fold=fold,arm=arm,seconds=time.perf_counter()-start);actual=1
            assert frame.date.tolist()==a['dates'][vi].tolist()
            np.testing.assert_array_equal(frame.observed_pm25,Y[vr]);np.testing.assert_array_equal(frame.observed_lag1,X[vr,20])
            metric,ee=scoring.scores(a['dates'][vi],Y[vr],X[vr,20],frame.predicted_pm25.to_numpy(),seed,arm,'fixed1200')
            metrics.append(dict(seed=seed,fold=fold,arm=arm,**metric))
            for event in ee:event.update(fold=fold)
            events.extend(ee);frame['seed']=seed;frame['fold']=fold;frame['arm']=arm;daily.append(frame)
            inventory.append(dict(seed=seed,fold=fold,arm=arm,actual_new_fits=actual,cached_control=cached))
            pd.DataFrame(metrics).to_csv(wd/'fold_metrics.csv',index=False);pd.DataFrame(inventory).to_csv(wd/'fit_inventory.csv',index=False)
    assert len(inventory)==12 and sum(row['actual_new_fits'] for row in inventory)==3
    pd.DataFrame(events).to_csv(wd/'event_metrics.csv',index=False);pd.concat(daily,ignore_index=True).to_csv(wd/'daily_predictions.csv',index=False)
    dump(wd/'complete.json',dict(completed=True,time=now(),seed=seed,actual_new_fits=3,reused_control_models=9))
    assert_prepared()


def pool(frame,events,folds):
    y=frame.observed_pm25.to_numpy(float);p=frame.predicted_pm25.to_numpy(float)
    result=dict(n=len(y),n_high=int((y>75).sum()),n_clean=int((y<=75).sum()))
    for name,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75)]:
        error=p[mask]-y[mask];result.update({f'rmse_{name}':float(np.sqrt(np.mean(error**2))),f'mae_{name}':float(abs(error).mean()),f'bias_{name}':float(error.mean())})
    w=np.maximum(events.observed_peak.to_numpy(float)-75,1.)
    cost=np.where(events.matched.to_numpy(bool),abs(events.peak_offset_days.to_numpy(float)),3.)
    result.update(weighted_timing_cost=float(w@cost/w.sum()),n_observed_events=len(events),
        event_peak_amplitude_rmse=float(np.sqrt(np.mean(events.amplitude_error_at_observed_peak.to_numpy(float)**2))))
    for key in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','n_matched_events','on_time_events']:result[key]=int(folds[key].sum())
    result['matched_peak_time_mae']=result['matched_peak_time_absolute_error_sum']/result['n_matched_events'] if result['n_matched_events'] else None
    return result


def decision(fold,pooled):
    rows=[]
    for seed in SEEDS:
        table=pooled[pooled.seed.eq(seed)].set_index('arm');control=table.loc['L56_local'];primary=table.loc[PRIMARY]
        f=fold[fold.seed.eq(seed)&fold.arm.eq(PRIMARY)].set_index('fold');c=fold[fold.seed.eq(seed)&fold.arm.eq('L56_local')].set_index('fold')
        req={key+'_not_more':bool(primary[key]<=control[key]) for key in ['rmse_all','rmse_high','rmse_clean','n_missed_events',
            'n_false_predicted_events','matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        req.update(weighted_timing_lower=bool(primary.weighted_timing_cost<control.weighted_timing_cost),
            timing_lower_in_two_folds=bool((f.weighted_timing_cost<c.weighted_timing_cost).sum()>=2))
        aligned=bool((f.highest_event_matched&f.highest_event_offset_days.eq(0)&f.maximum_prediction_date.eq(f.peak_date)).all())
        rows.append(dict(seed=seed,requirements=req,primary_passed=all(req.values()),all_three_highest_processes_aligned=aligned))
    return dict(primary=PRIMARY,results=rows,primary_passed_all_three=all(row['primary_passed'] for row in rows),
        training_screen_repaired=all(row['primary_passed'] and row['all_three_highest_processes_aligned'] for row in rows),
        final_problem_solved=False,adopted=False,scope='Exploratory previously viewed historical-fold same-day estimation, not independent forecast confirmation.')


def interactions(daily):
    squared=daily.copy();squared['squared_error']=(squared.predicted_pm25-squared.observed_pm25)**2
    wide=squared.pivot(index=['seed','fold','date'],columns='arm',values='squared_error').reset_index()
    truth=daily[daily.arm.eq('L56_local')][['seed','fold','date','observed_pm25']]
    wide=wide.merge(truth,on=['seed','fold','date'],validate='one_to_one')
    assert len(wide)==3267 and wide[ARMS].notna().all().all()
    wide['coordinate_effect_shared_SE']=wide.R59_shared_residual-wide.S59_shared_direct
    wide['coordinate_effect_local_SE']=wide[PRIMARY]-wide.L56_local
    wide['sharing_by_coordinate_SE_interaction']=wide.coordinate_effect_shared_SE-wide.coordinate_effect_local_SE
    summaries=[]
    for scope,keys in [('fold',['seed','fold']),('pooled',['seed'])]:
        for key,g in wide.groupby(keys,sort=False):
            meta=dict(zip(keys,key if isinstance(key,tuple) else [key]))
            for group,mask in [('all',np.ones(len(g),bool)),('high',g.observed_pm25.gt(75)),('ordinary',g.observed_pm25.le(75))]:
                sub=g.loc[mask]
                summaries.append(dict(**meta,scope=scope,group=group,n=len(sub),
                    shared_coordinate_mean_SE_difference=float(sub.coordinate_effect_shared_SE.mean()),
                    local_coordinate_mean_SE_difference=float(sub.coordinate_effect_local_SE.mean()),
                    sharing_by_coordinate_mean_SE_interaction=float(sub.sharing_by_coordinate_SE_interaction.mean()),
                    not_independent_across_seeds_or_training_folds=True))
    return wide,pd.DataFrame(summaries)


def collect():
    assert_prepared();assert not (OUT/'run_complete.json').exists()
    metrics=[];events=[];daily=[];inventory=[]
    for seed in SEEDS:
        wd=OUT/f'worker_seed_{seed}';complete=read(wd/'complete.json')
        assert complete['completed'] and complete['actual_new_fits']==3 and complete['reused_control_models']==9
        metrics.append(pd.read_csv(wd/'fold_metrics.csv',float_precision='round_trip'));events.append(pd.read_csv(wd/'event_metrics.csv',float_precision='round_trip'))
        daily.append(pd.read_csv(wd/'daily_predictions.csv',float_precision='round_trip'));inventory.append(pd.read_csv(wd/'fit_inventory.csv',float_precision='round_trip'))
    m=pd.concat(metrics,ignore_index=True);e=pd.concat(events,ignore_index=True);d=pd.concat(daily,ignore_index=True);inv=pd.concat(inventory,ignore_index=True)
    assert len(m)==36 and len(e)==648 and len(d)==13068 and len(inv)==36 and inv.actual_new_fits.sum()==9
    assert d.date.max()=='2021-02-21' and d.groupby(['seed','arm']).size().eq(1089).all()
    m.to_csv(OUT/'fold_metrics.csv',index=False);e.to_csv(OUT/'event_metrics.csv',index=False);d.to_csv(OUT/'all_daily_predictions.csv',index=False);inv.to_csv(OUT/'fit_inventory.csv',index=False)
    pooled=[]
    for seed in SEEDS:
        for arm in ARMS:
            ss=lambda frame:frame.seed.eq(seed)&frame.arm.eq(arm)
            pooled.append(dict(seed=seed,arm=arm,**pool(d[ss(d)],e[ss(e)],m[ss(m)])))
    p=pd.DataFrame(pooled);assert len(p)==12
    p.to_csv(OUT/'pooled_metrics.csv',index=False);p.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'three_seed_means.csv')
    idaily,isummary=interactions(d);idaily.to_csv(OUT/'squared_error_interaction_daily.csv',index=False);isummary.to_csv(OUT/'squared_error_interaction_summary.csv',index=False)
    gate=decision(m,p);dump(OUT/'screening_decision.json',gate)
    assert_prepared()
    dump(OUT/'run_complete.json',dict(completed=True,time=now(),primary=PRIMARY,actual_new_tree_fits=9,cached_control_models=27,
        new_GAN_fits=0,new_lowdim_fits=0,actual_refits=0,maximum_numeric_date='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
        primary_passed_all_three=gate['primary_passed_all_three'],training_screen_repaired=gate['training_screen_repaired'],
        final_problem_solved=False,adopted=False,interaction_rows=len(idaily),interaction_summaries=len(isummary)))
    print(p[['seed','arm','rmse_all','rmse_high','rmse_clean','weighted_timing_cost','n_missed_events','n_false_predicted_events']].to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','worker','collect']);parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    if args.action=='worker':worker(args.seed)
    else:{'prepare':prepare,'collect':collect}[args.action]()
