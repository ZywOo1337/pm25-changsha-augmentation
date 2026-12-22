"""Masked-target cross-city reconstruction, with fixed direct/residual controls.

Three chronological folds and three seeds; 24 new fits and 3 cached controls.
All numerical inputs/labels/evaluation remain at or before 2021-02-21.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import hashlib
import json
import shutil
import time
import run_experiment as ex
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
import catboost
import run_peak_timing_priority_20261018 as scoring

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/shared_spatial_pilot_20261019'
PREFIX=ROOT/'data/multicity_training_prefix_20261018'
OLD=ROOT/'outputs/spatial_information_pilot_20261018'
REF=ROOT/'outputs/sequence_context_20261018'
SEEDS=[42,2026,3407]
CITIES=['长沙','湘潭','株洲']
NEIGHBOURS=[[1,2],[0,2],[0,1]]
ARMS=['L56_local','S59_shared_direct','R59_shared_residual']
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01','2021-02-21')]
PARAMS=dict(iterations=1200,depth=6,learning_rate=.03,l2_leaf_reg=5.,loss_function='RMSE',
    boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='Bayesian',bagging_temperature=1.,
    random_strength=1.,leaf_estimation_iterations=1,border_count=254,rsm=1.,has_time=False,
    task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
SOURCES={}


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def log(seed,kind,**kw):
    v=dict(time=now(),event=kind,seed=seed,**kw)
    path=OUT/f'worker_seed_{seed}/progress.jsonl';path.parent.mkdir(exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(v,ensure_ascii=False)+'\n')
    print(json.dumps(v,ensure_ascii=False),flush=True)


def protocol():
    return dict(version='masked_city_shared_regression_v1',primary='R59_shared_residual',seeds=SEEDS,arms=ARMS,
        task='Same-day concentration estimation, explicitly confirmed by human on 2026-10-19; not day-ahead forecast.',
        numeric_cap='2021-02-21',original_internal_validation_not_read=True,no_outer_evaluation=True,
        folds=FOLDS,gap_days=7,train_cut='first evaluation day minus8days inclusive, globally identical across3cities',
        parameters=PARAMS,planned_new_fits=24,cached_local_baselines=3,new_GAN_fits=0,
        fit_counts='6new local56 (seeds2026/3407)+9shared_direct+9shared_residual;seed42local56 replays previousS56 model/predictions exactly.',
        local56='Per-target-city exact original46, then other-city lag1/2/3 and lag1-lag2 for each of2neighbours, then other-city currentPM. CS first56 equal previousS56 bytewise.',
        shared59='Same56 plus3numeric target-city onehots. Local46 rebuilt from the target city, never copied from CS. Neighbour slots:CS->[XT,ZZ],XT->[CS,ZZ],ZZ->[CS,XT].',
        masking='Target-city PM(t) only in y, never in its own X or spatial baseline. Each inference row is independent; do not average or recycle predictions from other target masks.',
        chronology='Expand date-major with CS,XT,ZZ roles only after date split. All models use chronological row order with same seed/hyperparameters; no random city/date holdout.',
        label_validity='Only original absolute PM>=0 is a valid new auxiliary label. Exclude2known negativeXT labels from shared supervised rows, never exclude negative residuals. No CS labels dropped. Original CSV unchanged; raw negative neighbour inputs retained consistently with old control.',
        residual='b(t)=mean of the other2observed currentPM, excluding hidden target. R59 fit target=absolute_target-b, infer unclipped=b+tree_output. S59 fit absolute target, infer tree_output. Identical X/rowmask/order/weights in S59 and R59.',
        output='Only final concentration floor0, no upper clip, no time shift, no target-conditioned gate or favourable event/seed selection.',
        learning='1200trees fixed,RMSE,weight1,noevalset,noearlystop,nobesttree,nofeature/statistic fitting beyond own prefix. Three-seed jobs in isolated directories,thread4each.',
        attribution='L56->S59 measures pooled cross-city task plus city-role conditioning, not added inference observations. S59->R59 isolates known regional baseline/target coordinate. Residual regression and masked shared learning are existing approaches, not claimed innovations.',
        physics='DI=BLH*WS,WS=hypot(U10,V10),RI_proxy=NO2+MDA8 are derived inputs only. Existing physics-GAN assets unchanged. No new generator/chemistry loss and no claim of chemical conservation or coordinate-resolved transport.',
        GAN='Real-only information/task screen. Historical full-prefix GAN cannot be used in earlier folds; Changsha synthetic endpoints cannot be re-labelled as another city or combined with unconditioned true current neighbour PM.',
        preprocessing_limit='Final CTGAN data have no cell masks or fit-scope evidence; city identity by user files, no station metadata. Upstream cross-time/cross-city imputation leakage cannot be excluded.',
        evaluation='Only CS concentration outputs:1089 OOF days in3folds,54 observed threshold runs at>75. No mixing different cities/fold events. Use unchanged Hungarian event matching with missed-event3day penalty and excess weights.',
        primary_gate='For EACH of3seeds: pooled all/high/ordinary RMSE<=same-seedL56,pooled weighted timing strictlylower,missed/false events notmore,matched absolute lag sum notmore,event amplitude RMSE notmore,timing lower in>=2folds. Report R59 against S59 separately; do not substitute S59 if primary fails.',
        repair_gate='Primary gate all3seeds; EACH of9fold-seed cases has matched highest true process with offset0 AND predicted annual maximum date equals true maximum date. Only training-period evidence; not a blind external confirmation.',
        report='All3seed full-fold/pooled metrics,all486event rows,all9801daily rows,highest process amplitudes/dates/miss/false. Preserve unsuccessful results. No adaptive extra fits.',
        historical_limit='Training folds and later internal validation were repeatedly viewed in earlier work. New hypotheses fixed before these fits, not blind preregistration.',
        references=['https://proceedings.mlr.press/v97/wang19k.html','https://arxiv.org/abs/2006.07527'])


def assemble():
    names=read(track(REF/'training_reference.json'))['feature_names']
    frames=[pd.read_csv(track(PREFIX/f'{city}.csv'),float_precision='round_trip') for city in CITIES]
    dates=frames[0].Date.to_numpy(str)
    assert dates.tolist()==pd.date_range('2015-03-01','2021-02-21').strftime('%Y-%m-%d').tolist()
    env=[];ys=[];local=[]
    for f in frames:
        np.testing.assert_array_equal(f.Date.to_numpy(str),dates)
        assert np.isfinite(f.drop(columns='Date').to_numpy(float)).all()
        d=ex.engineer(f)
        for lag in [1,2,3]:d[f'PM25_lag{lag}']=d.PM25.shift(lag)
        previous=d.PM25.shift(1)
        d['PM25_past_mean3']=previous.rolling(3).mean()
        d['PM25_past_mean7']=previous.rolling(7).mean()
        d['PM25_past_std7']=previous.rolling(7).std(ddof=0)
        for name in names[26:]:d[name]=d[name.removeprefix('change1_')].diff()
        local.append(d[names].iloc[7:].to_numpy(float));ys.append(d.PM25.to_numpy(float))
        env.append(d[names[:20]].to_numpy(float))
    n=2178;X=[];base=[];y=[]
    for city in range(3):
        extras=[]
        for other in NEIGHBOURS[city]:
            s=pd.Series(ys[other])
            extras.extend([s.shift(lag).to_numpy(float)[7:] for lag in [1,2,3]])
            extras.append((s.shift(1)-s.shift(2)).to_numpy(float)[7:])
        current=np.column_stack([ys[j][7:] for j in NEIGHBOURS[city]])
        first56=np.column_stack([local[city],np.column_stack(extras),current])
        onehot=np.repeat(np.eye(3)[city][None,:],n,axis=0)
        X.append(np.column_stack([first56,onehot]));y.append(ys[city][7:]);base.append(current.mean(axis=1))
    X=np.stack(X,axis=1);y=np.stack(y,axis=1);base=np.stack(base,axis=1)
    old=bank(OLD/'training_features.npz')
    np.testing.assert_array_equal(X[:,0,:56],old['S56_neighbour_same_day'])
    np.testing.assert_array_equal(y[:,0],old['y']);np.testing.assert_array_equal(dates[7:],old['dates'])
    fn=names.copy()
    for k in [1,2]:fn += [f'N{k}_PM25_lag{i}' for i in [1,2,3]]+[f'N{k}_PM25_past_delta1']
    fn += ['N1_PM25_same_day','N2_PM25_same_day','target_CS','target_XT','target_ZZ']
    assert X.shape==(2178,3,59) and y.shape==base.shape==(2178,3) and len(fn)==59
    assert np.isfinite(X).all() and np.isfinite(base).all()
    assert int((y<0).sum())==2 and (y[:,0]>=0).all()
    return dict(X=X,y=y,base=base,dates=dates[7:],city=np.arange(3)),fn


def prepare():
    assert not OUT.exists(),'Unique new directory required.'
    OUT.mkdir(parents=True);dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    a,fn=assemble();np.savez_compressed(OUT/'training_features.npz',**a);dump(OUT/'feature_names.json',fn)
    dump(OUT/'human_task_confirmation.json',dict(date='2026-10-19',question='当天浓度估计或提前一天预报',
        answer='当天浓度估计，先改善现有实验',same_day_current_neighbour_control_now_in_scope=True))
    track(PREFIX/'source_manifest.json')
    splits=[]
    for fold,start,end in FOLDS:
        d=a['dates'].astype('datetime64[D]');cut=np.datetime64(start)-np.timedelta64(8,'D')
        ti=np.flatnonzero(d<=cut);vi=np.flatnonzero((d>=np.datetime64(start))&(d<=np.datetime64(end)))
        folder=OUT/f'splits/fold_{fold}';folder.mkdir(parents=True)
        full=np.repeat(ti,3)*3+np.tile(np.arange(3),len(ti))
        valid=a['y'].reshape(-1)[full]>=0;shared=full[valid]
        np.savez_compressed(folder/'split.npz',train_days=ti,evaluation_days=vi,shared_train_rows=shared,
            shared_invalid_rows=full[~valid],local_train_rows=ti*3,evaluation_rows=vi*3)
        assert len(shared)==len(ti)*3-(1 if fold=='2018' else 2)
        splits.append(dict(fold=fold,train_end=str(d[ti][-1]),start=start,end=end,n_train_dates=len(ti),
            n_shared_rows=len(shared),invalid_auxiliary_labels=int((~valid).sum()),n_CS_evaluation=len(vi)))
        dest=OUT/f'fits/seed_42/fold_{fold}/L56_local';dest.mkdir(parents=True)
        src=OLD/f'oof/fold_{fold}/S56_neighbour_same_day'
        for name in ['model.json','model.cbm','fit_arrays.npz','predictions.csv','effective_parameters.json','learn_metrics.json','fit_receipt.json']:
            shutil.copyfile(track(src/name),dest/name)
        with np.load(dest/'fit_arrays.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['X'],a['X'][ti,0,:56]);np.testing.assert_array_equal(z['y'],a['y'][ti,0])
        dump(dest/'reuse_receipt.json',dict(actual_new_fits=0,source=str(src.resolve()),seed=42,original_information_and_parameters_identical=True))
    dump(OUT/'expanding_splits.json',splits)
    protected=read(OLD/'legacy_protection_hashes.json')
    for p in OLD.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:protected[str(p.resolve())]=sha(p)
    for p,h in protected.items():assert sha(p)==h,p
    dump(OUT/'legacy_protection_hashes.json',protected)
    for name in ['run_shared_spatial_pilot_20261019.py','run_experiment.py','run_peak_timing_priority_20261018.py','run_seasonal_hybrid_pilot_20261017.py']:track(ROOT/name)
    for p in [OUT/'protocol_before_training.json',OUT/'training_features.npz',OUT/'feature_names.json',OUT/'expanding_splits.json',OUT/'human_task_confirmation.json']:track(p)
    for p in (OUT/'splits').rglob('*'):
        if p.is_file():track(p)
    snap=OUT/'code_snapshot';snap.mkdir()
    for p in SOURCES:
        if Path(p).suffix=='.py':shutil.copyfile(p,snap/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'prepared.json',dict(completed=True,time=now(),planned_new_fits=24,catboost_version=catboost.__version__,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    print(json.dumps(dict(prepared=True,new_fits=24,cached=3,splits=splits),ensure_ascii=False))


def worker(seed):
    assert seed in SEEDS
    assert read(OUT/'protocol_before_training.json')['protocol']==json.loads(json.dumps(protocol()))
    for p,h in read(OUT/'source_hashes.json').items():assert sha(p)==h,p
    wd=OUT/f'worker_seed_{seed}';wd.mkdir(exist_ok=True)
    assert not (wd/'started.json').exists(),'No silent repeated fits.'
    dump(wd/'started.json',dict(time=now(),seed=seed,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    a=bank(OUT/'training_features.npz');fn=read(OUT/'feature_names.json')
    X=a['X'].reshape(-1,59);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    metrics=[];events=[];daily=[];inventory=[]
    for fold,_,_ in FOLDS:
        split=bank(OUT/f'splits/fold_{fold}/split.npz');vi=split['evaluation_days'];vr=split['evaluation_rows']
        for arm in ARMS:
            folder=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}'
            cached=seed==42 and arm=='L56_local'
            if not cached:
                assert not folder.exists();folder.mkdir(parents=True)
                rows=split['local_train_rows'] if arm=='L56_local' else split['shared_train_rows']
                columns=56 if arm=='L56_local' else 59;target=Y[rows]-B[rows] if arm=='R59_shared_residual' else Y[rows]
                fitX=X[rows,:columns];weight=np.ones(len(rows))
                np.savez_compressed(folder/'fit_arrays.npz',X=fitX,y=target,absolute_y=Y[rows],base=B[rows],weight=weight,
                    row_ids=rows,feature_names=np.asarray(fn[:columns]))
                log(seed,'fit_started',fold=fold,arm=arm,rows=len(rows),features=columns)
                start=time.perf_counter();model=CatBoostRegressor(**PARAMS,random_seed=seed)
                model.fit(Pool(fitX,target,weight=weight,feature_names=fn[:columns]),use_best_model=False,verbose=False)
                assert model.tree_count_==1200 and set(model.get_evals_result())=={'learn'}
                model.save_model(str(folder/'model.cbm'));model.save_model(str(folder/'model.json'),format='json')
                dump(folder/'effective_parameters.json',model.get_all_params());dump(folder/'learn_metrics.json',model.get_evals_result())
                tree=model.predict(X[vr,:columns]);raw=tree+B[vr] if arm=='R59_shared_residual' else tree
                frame=pd.DataFrame(dict(date=a['dates'][vi],observed_pm25=Y[vr],observed_lag1=X[vr,20],
                    spatial_base=B[vr],tree_output=tree,unclipped_prediction=raw,predicted_pm25=np.maximum(raw,0)))
                frame.to_csv(folder/'predictions.csv',index=False)
                receipt=dict(seed=seed,fold=fold,arm=arm,actual_new_fits=1,trees=1200,ntrain=len(rows),features=columns,
                    n_distinct_training_dates=len(split['train_days']),maximum_train_date=str(a['dates'][split['train_days'][-1]]),
                    same_X_for_shared_arms=True,validation_passed_to_fit=False,early_stopping=False,best_tree_selection=False,
                    negative_auxiliary_labels_excluded=0 if arm=='L56_local' else len(split['shared_invalid_rows']),
                    seconds=time.perf_counter()-start,catboost_version=catboost.__version__)
                dump(folder/'fit_receipt.json',receipt);inventory.append(receipt)
                pd.DataFrame(inventory).to_csv(wd/'fit_inventory.csv',index=False)
                log(seed,'fit_completed',fold=fold,arm=arm,seconds=receipt['seconds'])
            else:
                frame=pd.read_csv(folder/'predictions.csv',float_precision='round_trip')
                frame['spatial_base']=B[vr];frame['tree_output']=frame.unclipped_prediction
            np.testing.assert_array_equal(frame.observed_pm25,Y[vr]);np.testing.assert_array_equal(frame.observed_lag1,X[vr,20])
            m,ee=scoring.scores(a['dates'][vi],Y[vr],X[vr,20],frame.predicted_pm25.to_numpy(),seed,arm,'fixed1200')
            metrics.append(dict(seed=seed,fold=fold,arm=arm,**m))
            for e in ee:e.update(fold=fold)
            events.extend(ee);frame['seed']=seed;frame['fold']=fold;frame['arm']=arm;daily.append(frame)
            pd.DataFrame(metrics).to_csv(wd/'fold_metrics.csv',index=False)
    pd.DataFrame(events).to_csv(wd/'event_metrics.csv',index=False)
    pd.concat(daily,ignore_index=True).to_csv(wd/'daily_predictions.csv',index=False)
    assert len(inventory)==(6 if seed==42 else 9)
    dump(wd/'complete.json',dict(completed=True,time=now(),seed=seed,actual_new_fits=len(inventory),cached=3 if seed==42 else 0))
    log(seed,'worker_completed',new_fits=len(inventory))


def pool(frame,events,folds):
    y=frame.observed_pm25.to_numpy(float);p=frame.predicted_pm25.to_numpy(float)
    m=dict(n=len(y),n_high=int((y>75).sum()),n_clean=int((y<=75).sum()))
    for name,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75)]:
        m['rmse_'+name]=float(np.sqrt(np.mean((p[mask]-y[mask])**2)))
    w=np.maximum(events.observed_peak.to_numpy(float)-75,1.)
    cost=np.where(events.matched.to_numpy(bool),abs(events.peak_offset_days.to_numpy(float)),3.)
    m.update(weighted_timing_cost=float(w@cost/w.sum()),n_observed_events=len(events),
        event_peak_amplitude_rmse=float(np.sqrt(np.mean(events.amplitude_error_at_observed_peak.to_numpy(float)**2))))
    for k in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','n_matched_events','on_time_events']:
        m[k]=int(folds[k].sum())
    m['matched_peak_time_mae']=m['matched_peak_time_absolute_error_sum']/m['n_matched_events']
    return m


def decision(fold,pooled):
    rows=[]
    for seed in SEEDS:
        t=pooled[pooled.seed.eq(seed)].set_index('arm');b=t.loc['L56_local'];r=t.loc['R59_shared_residual']
        f=fold[fold.seed.eq(seed)&fold.arm.eq('R59_shared_residual')].set_index('fold')
        c=fold[fold.seed.eq(seed)&fold.arm.eq('L56_local')].set_index('fold')
        req={k+'_not_more':bool(r[k]<=b[k]) for k in ['rmse_all','rmse_high','rmse_clean',
            'n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        req.update(weighted_timing_lower=bool(r.weighted_timing_cost<b.weighted_timing_cost),
            timing_lower_in_two_folds=bool((f.weighted_timing_cost<c.weighted_timing_cost).sum()>=2))
        aligned=bool((f.highest_event_matched & f.highest_event_offset_days.eq(0)&f.maximum_prediction_date.eq(f.peak_date)).all())
        rows.append(dict(seed=seed,requirements=req,primary_passed=all(req.values()),all_three_highest_processes_aligned=aligned))
    return dict(primary='R59_shared_residual',results=rows,primary_passed_all_three=all(r['primary_passed'] for r in rows),
        training_screen_repaired=all(r['primary_passed'] and r['all_three_highest_processes_aligned'] for r in rows),
        final_problem_solved=False,adopted=False,scope='Three-seed historical training-fold estimation; not blind external test or day-ahead forecast.')


def collect():
    assert not (OUT/'run_complete.json').exists()
    metrics=[];events=[];daily=[];inventory=[]
    for seed in SEEDS:
        wd=OUT/f'worker_seed_{seed}';assert read(wd/'complete.json')['completed']
        metrics.append(pd.read_csv(wd/'fold_metrics.csv',float_precision='round_trip'))
        events.append(pd.read_csv(wd/'event_metrics.csv',float_precision='round_trip'))
        daily.append(pd.read_csv(wd/'daily_predictions.csv',float_precision='round_trip'))
        inventory.append(pd.read_csv(wd/'fit_inventory.csv',float_precision='round_trip'))
    m=pd.concat(metrics,ignore_index=True);e=pd.concat(events,ignore_index=True);d=pd.concat(daily,ignore_index=True);inv=pd.concat(inventory,ignore_index=True)
    assert len(m)==27 and len(e)==486 and len(d)==9801 and len(inv)==24
    m.to_csv(OUT/'fold_metrics.csv',index=False);e.to_csv(OUT/'event_metrics.csv',index=False);d.to_csv(OUT/'all_daily_predictions.csv',index=False);inv.to_csv(OUT/'fit_inventory.csv',index=False)
    pooled=[]
    for seed in SEEDS:
        for arm in ARMS:
            ss=lambda a:a.seed.eq(seed)&a.arm.eq(arm)
            pooled.append(dict(seed=seed,arm=arm,**pool(d[ss(d)],e[ss(e)],m[ss(m)])))
    p=pd.DataFrame(pooled);p.to_csv(OUT/'pooled_metrics.csv',index=False)
    p.groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'three_seed_means.csv')
    gate=decision(m,p);dump(OUT/'screening_decision.json',gate)
    for path,h in read(OUT/'source_hashes.json').items():assert sha(path)==h,path
    for path,h in read(OUT/'legacy_protection_hashes.json').items():assert sha(path)==h,path
    dump(OUT/'run_complete.json',dict(completed=True,time=now(),new_predictor_fits=24,cached_baselines=3,new_GAN_fits=0,
        maximum_numeric_date='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,
        primary_passed_all_three=gate['primary_passed_all_three'],training_screen_repaired=gate['training_screen_repaired'],
        final_problem_solved=False,adopted=False,actual_refits=0))
    print(p[['seed','arm','rmse_all','rmse_high','rmse_clean','weighted_timing_cost','n_missed_events','n_false_predicted_events']].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','collect']);p.add_argument('--seed',type=int)
    args=p.parse_args()
    if args.action=='worker':worker(args.seed)
    else:{'prepare':prepare,'collect':collect}[args.action]()
