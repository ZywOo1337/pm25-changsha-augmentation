"""Training-prefix-only spatial information screen. Six new, fixed tree fits.

Existing identical local46 OOF controls are replayed, not retrained. The
contemporaneous-neighbour arm is explicitly a same-day estimation control.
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

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/spatial_information_pilot_20261018'
PREFIX = ROOT/'data/multicity_training_prefix_20261018'
OLD = ROOT/'outputs/tabular_signal_20261018'
LOCAL = ROOT/'outputs/sequence_context_20261018'
FOLDS = [('2018','2018-03-01','2019-02-28'),
         ('2019','2019-03-01','2020-02-29'),
         ('2020','2020-03-01','2021-02-21')]
ARMS = ['L46_local','P54_neighbour_past','S56_neighbour_same_day']
PARAMS = dict(iterations=1200,depth=6,learning_rate=.03,l2_leaf_reg=5.,loss_function='RMSE',
    boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='Bayesian',bagging_temperature=1.,
    random_strength=1.,leaf_estimation_iterations=1,border_count=254,rsm=1.,has_time=False,
    task_type='CPU',thread_count=4,allow_writing_files=False,use_best_model=False,verbose=False)
SOURCES = {}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v): Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat()
def track(p):
    p=Path(p).resolve(); h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h
    return p
def bank(p):
    with np.load(track(p),allow_pickle=False) as z: return {k:z[k].copy() for k in z.files}
def log(kind,**values):
    item=dict(time=now(),event=kind,**values)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(item,ensure_ascii=False)+'\n')
    print(json.dumps(item,ensure_ascii=False),flush=True)


def protocol():
    return dict(version='spatial_information_training_only_v1',time_scope='2015-03-01..2021-02-21 only',
        primary='P54_neighbour_past',same_day_control='S56_neighbour_same_day',seed=42,
        folds=FOLDS,gap_days=7,train_cut='fold_start minus 8 days, inclusive',
        new_predictor_fits=6,replayed_local_fits=3,new_GAN_fits=0,
        hyperparameters=PARAMS,no_eval_set=True,no_early_stopping=True,no_best_tree_selection=True,
        local='Exact cached46, including same-day full-day environmental variables, prior PM and environmental changes. No calendar or anomaly_score feature.',
        primary_features='For Xiangtan and Zhuzhou separately: PM(t-1), PM(t-2), PM(t-3), PM(t-1)-PM(t-2), eight added columns. Differences are algebraically redundant representations, not additional observations.',
        same_day_features='Primary54 plus observed Xiangtan PM(t) and Zhuzhou PM(t). Separate contemporaneous spatial estimation control; never counted as advance forecast skill.',
        availability='All arms are same-day estimates because local ENV includes day t. Primary neighbour pollutants are past-only. No claim of day-ahead forecast, wind-resolved transport or pollutant causality.',
        scaling='No feature scaling fitted or needed by CatBoost. Fixed columns, no feature/threshold selection from outcomes.',
        augmentation='Real-only feasibility screen. Full-prefix GAN endpoints would leak across early OOF cutoffs and are not reused. Existing physics-GAN assets remain immutable; this round does not claim new physics-constrained GAN training.',
        physical_limit='Retains local DI=BLH*hypot(U10,V10), RI_proxy=NO2+MDA8 as inputs. No new conservation law. RI proxy is not co-temporal ozone+NO2 chemistry. Explicit transport graph requires verified station/city geometry and time-scale checks.',
        provenance='City identity from user city-named workbooks; no station coordinate/city column. Upstream CTGAN fit scope and cell masks unavailable, so OOF is exploratory and may carry upstream preprocessing leakage.',
        events='Unchanged >75 consecutive observed/predicted runs; Hungarian one-to-one matching within one day of observed event interval. Miss penalty3 days. First tied maximum. Excess weight=max(observed peak-75,1). Do not shift curves.',
        pooling='All/high/ordinary errors pooled by squared error sums, not means of fold RMSE. Timing pooled by sum of each fold event excess-weighted costs; events not merged across model boundaries.',
        primary_signal_gate='Pooled all/high/ordinary RMSE <= local; pooled weighted timing strictly lower; total missed and false events <= local; timing lower in >=2/3 folds. No automatic adoption.',
        solved_gate='Signal gate plus each fold all/high/ordinary RMSE <= local, missed/false not more, matched peak lag sum not more; every fold highest true event matched with offset0 and predicted annual maximum date equals observed maximum date. Passing is only this training-period one-seed screen, not final confirmation.',
        diagnostics='All three fold highest process dates/amplitudes; every event; high rise/fall and threshold transitions; all daily outputs retained. No favourable seed, event, date or round selection.',
        prohibited='Do not load old 2021-03..2022 validation, post-2021-02-21 pollutant/weather rows, outer test, or full-prefix GAN for these fits. No tune/refit after results.',
        exploration='Earlier training folds used in other comparisons and internal validation repeatedly used historically. No blind external generalization, novelty or guaranteed repair claim.',
        deferred='Previously discussed seven-day GRU path experiment not implemented or fitted; deferred in favour of newly available genuine spatial observations.',
        references=['https://arxiv.org/abs/2002.12898','https://github.com/shuowang-ai/PM2.5-GNN',
                    'https://arxiv.org/html/2410.19892v2','https://github.com/decisionintelligence/Air-DualODE'])


def assemble():
    frames={city:pd.read_csv(track(PREFIX/f'{city}.csv'),float_precision='round_trip') for city in ['长沙','湘潭','株洲']}
    a=bank(LOCAL/'training_arrays.npz')
    names=read(track(LOCAL/'training_reference.json'))['feature_names']
    dates=frames['长沙'].Date.to_numpy(str)
    for city,f in frames.items():
        assert len(f)==2185 and np.array_equal(f.Date.to_numpy(str),dates)
        assert np.isfinite(f.drop(columns='Date').to_numpy(float)).all()
    assert dates.tolist()==pd.date_range('2015-03-01','2021-02-21').strftime('%Y-%m-%d').tolist()
    d=ex.engineer(frames['长沙'])
    for lag in [1,2,3]: d[f'PM25_lag{lag}']=d.PM25.shift(lag)
    previous=d.PM25.shift(1)
    d['PM25_past_mean3']=previous.rolling(3).mean()
    d['PM25_past_mean7']=previous.rolling(7).mean()
    d['PM25_past_std7']=previous.rolling(7).std(ddof=0)
    for name in names[26:]: d[name]=d[name.removeprefix('change1_')].diff()
    np.testing.assert_array_equal(d[names].iloc[7:].to_numpy(float),a['X_raw'])
    np.testing.assert_array_equal(d.PM25.iloc[7:].to_numpy(float),a['y_raw'])
    np.testing.assert_array_equal(dates[7:],a['dates'])
    extras=[]; enames=[]; current=[]; cnames=[]
    for city,code in [('湘潭','XT'),('株洲','ZZ')]:
        s=frames[city].PM25
        extras.extend([s.shift(i).to_numpy(float)[7:] for i in [1,2,3]])
        extras.append((s.shift(1)-s.shift(2)).to_numpy(float)[7:])
        enames.extend([f'{code}_PM25_lag{i}' for i in [1,2,3]]+[f'{code}_PM25_past_delta1'])
        current.append(s.to_numpy(float)[7:]); cnames.append(f'{code}_PM25_same_day')
    extra=np.column_stack(extras); cur=np.column_stack(current)
    assert extra.shape==(2178,8) and cur.shape==(2178,2) and np.isfinite(extra).all()
    matrices={ARMS[0]:a['X_raw'],ARMS[1]:np.column_stack([a['X_raw'],extra]),
              ARMS[2]:np.column_stack([a['X_raw'],extra,cur])}
    fn={ARMS[0]:names,ARMS[1]:names+enames,ARMS[2]:names+enames+cnames}
    return a,matrices,fn


def prepare():
    assert not OUT.exists(),'New unique study folder required.'
    OUT.mkdir(parents=True)
    dump(OUT/'protocol_before_training.json',dict(time=now(),protocol=protocol()))
    track(PREFIX/'source_manifest.json')
    a,x,names=assemble()
    np.savez_compressed(OUT/'training_features.npz',dates=a['dates'],y=a['y_raw'],lag=a['X_raw'][:,20],**x)
    dump(OUT/'feature_names.json',names)
    splits=[]
    for fold,start,end in FOLDS:
        dates=a['dates'].astype('datetime64[D]'); cut=np.datetime64(start)-np.timedelta64(8,'D')
        ti=np.flatnonzero(dates<=cut); vi=np.flatnonzero((dates>=np.datetime64(start))&(dates<=np.datetime64(end)))
        src=OLD/f'oof/fold_{fold}/C46_real'; dest=OUT/f'oof/fold_{fold}'
        dest.mkdir(parents=True)
        old_split=bank(OLD/f'oof/fold_{fold}/split.npz')
        np.testing.assert_array_equal(ti,old_split['train_positions'])
        np.testing.assert_array_equal(vi,old_split['validation_positions'])
        old_fit=bank(src/'fit_arrays.npz')
        np.testing.assert_array_equal(old_fit['X'],x[ARMS[0]][ti])
        np.testing.assert_array_equal(old_fit['y'],a['y_raw'][ti])
        np.testing.assert_array_equal(old_fit['weight'],np.ones(len(ti)))
        for key,value in PARAMS.items():
            p=read(track(OLD/'protocol_before_training.json'))['protocol']['hyperparameters']
            assert p[key]==value
        np.savez_compressed(dest/'split.npz',train_positions=ti,validation_positions=vi)
        cached=dest/ARMS[0]; cached.mkdir()
        for name in ['predictions.csv','model.json','effective_parameters.json','learn_metrics.json','fit_receipt.json']:
            shutil.copyfile(track(src/name),cached/name)
        dump(cached/'reuse_receipt.json',dict(new_fits=0,original_directory=str(src.resolve()),
            reason='Exact same46 inputs,targets,weights,seed42,1200 trees and split; original predictions replayed in independent audit.'))
        splits.append(dict(fold=fold,train_end=str(dates[ti].max()),start=start,end=end,ntrain=len(ti),nvalidation=len(vi)))
    dump(OUT/'expanding_splits.json',splits)
    protected=read(ROOT/'outputs/phase_coupled_decoder_20261018/legacy_protection_hashes.json')
    for p in (ROOT/'outputs/phase_coupled_decoder_20261018').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts: protected[str(p.resolve())]=sha(p)
    for p,h in protected.items(): assert sha(p)==h,p
    dump(OUT/'legacy_protection_hashes.json',protected)
    for name in ['run_spatial_information_pilot_20261018.py','run_experiment.py',
                 'run_peak_timing_priority_20261018.py','run_seasonal_hybrid_pilot_20261017.py']:
        track(ROOT/name)
    dump(OUT/'prepared_source_hashes.json',SOURCES)
    log('prepared',new_fits_planned=6,cached_baselines=3,rows=2178,numeric_cap='2021-02-21')


def pool_metrics(frame,events):
    y=frame.observed_pm25.to_numpy(float); p=frame.predicted_pm25.to_numpy(float)
    result=dict(n=len(y))
    for name,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75)]:
        result[f'n_{name}']=int(mask.sum())
        result[f'rmse_{name}']=float(np.sqrt(np.mean((p[mask]-y[mask])**2)))
    w=np.maximum(events.observed_peak.to_numpy(float)-75,1.)
    cost=np.where(events.matched.to_numpy(bool),abs(events.peak_offset_days.to_numpy(float)),3.)
    result.update(weighted_timing_cost=float(np.dot(w,cost)/w.sum()),n_observed_events=len(events),
        event_peak_amplitude_rmse=float(np.sqrt(np.mean(events.amplitude_error_at_observed_peak.to_numpy(float)**2))))
    return result


def screen(table,pooled):
    c=pooled[ARMS[0]]; q=pooled[ARMS[1]]
    cf=table[table.arm.eq(ARMS[0])].set_index('fold'); qf=table[table.arm.eq(ARMS[1])].set_index('fold')
    req={f'pooled_{k}_not_more':q[k]<=c[k] for k in ['rmse_all','rmse_high','rmse_clean']}
    req.update(pooled_weighted_timing_lower=q['weighted_timing_cost']<c['weighted_timing_cost'],
        missed_events_not_more=q['n_missed_events']<=c['n_missed_events'],
        false_events_not_more=q['n_false_predicted_events']<=c['n_false_predicted_events'],
        timing_lower_in_at_least_two_folds=int((qf.weighted_timing_cost<cf.weighted_timing_cost).sum())>=2)
    folds=[]
    for fold,_,_ in FOLDS:
        b=cf.loc[fold];r=qf.loc[fold]
        passed=all(r[k]<=b[k] for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events',
            'n_false_predicted_events','matched_peak_time_absolute_error_sum'])
        aligned=bool(r.highest_event_matched and r.highest_event_offset_days==0 and r.maximum_prediction_date==r.peak_date)
        folds.append(dict(fold=fold,guards=bool(passed),highest_process_and_annual_peak_aligned=aligned))
    signal=all(req.values())
    return dict(primary=ARMS[1],requirements={k:bool(v) for k,v in req.items()},signal_gate=bool(signal),
        folds=folds,screen_solved=bool(signal and all(r['guards'] and r['highest_process_and_annual_peak_aligned'] for r in folds)),
        final_problem_solved=False,adopted=False,scope='one fixed seed,training-period feasibility only')


def run():
    global SOURCES
    assert not (OUT/'training_started.json').exists(),'No silent refit or resume.'
    assert read(OUT/'protocol_before_training.json')['protocol']==json.loads(json.dumps(protocol()))
    SOURCES=read(OUT/'prepared_source_hashes.json')
    for p,h in SOURCES.items(): assert sha(p)==h,p
    for p in OUT.rglob('*'):
        if p.is_file() and p.name!='progress.jsonl': track(p)
    snap=OUT/'code_snapshot';snap.mkdir()
    for p in SOURCES:
        if Path(p).suffix=='.py':shutil.copyfile(p,snap/Path(p).name)
    dump(OUT/'source_hashes.json',SOURCES)
    dump(OUT/'training_started.json',dict(time=now(),new_fits=6,protocol_sha256=sha(OUT/'protocol_before_training.json')))
    b=bank(OUT/'training_features.npz'); names=read(OUT/'feature_names.json')
    metrics=[]; events=[]; inventory=[]; daily=[]
    for fold,_,_ in FOLDS:
        folder=OUT/f'oof/fold_{fold}'; split=bank(folder/'split.npz')
        ti,vi=split['train_positions'],split['validation_positions']
        for arm in ARMS:
            dest=folder/arm; X=b[arm]
            if arm!=ARMS[0]:
                dest.mkdir();start=time.perf_counter()
                np.savez_compressed(dest/'fit_arrays.npz',X=X[ti],y=b['y'][ti],weight=np.ones(len(ti)),feature_names=np.asarray(names[arm]))
                log('fit_started',fold=fold,arm=arm,seed=42,features=X.shape[1],rows=len(ti))
                model=CatBoostRegressor(**PARAMS,random_seed=42)
                model.fit(Pool(X[ti],b['y'][ti],weight=np.ones(len(ti)),feature_names=names[arm]),use_best_model=False,verbose=False)
                assert model.tree_count_==1200 and set(model.get_evals_result())=={'learn'}
                model.save_model(str(dest/'model.cbm'));model.save_model(str(dest/'model.json'),format='json')
                dump(dest/'effective_parameters.json',model.get_all_params());dump(dest/'learn_metrics.json',model.get_evals_result())
                raw=model.predict(X[vi])
                pd.DataFrame(dict(date=b['dates'][vi],observed_pm25=b['y'][vi],observed_lag1=b['lag'][vi],
                    predicted_pm25=np.maximum(raw,0.),unclipped_prediction=raw)).to_csv(dest/'predictions.csv',index=False)
                receipt=dict(fold=fold,arm=arm,seed=42,new_fits=1,trees=model.tree_count_,features=X.shape[1],
                    ntrain=len(ti),nvalidation=len(vi),train_last=str(b['dates'][ti].max()),
                    validation_passed_to_fit=False,early_stopping=False,best_tree_selection=False,
                    seconds=time.perf_counter()-start,catboost_version=catboost.__version__)
                dump(dest/'fit_receipt.json',receipt);inventory.append(receipt)
                pd.DataFrame(inventory).to_csv(OUT/'fit_inventory.csv',index=False)
                log('fit_completed',**receipt)
            f=pd.read_csv(dest/'predictions.csv',float_precision='round_trip')
            assert f.date.tolist()==b['dates'][vi].tolist()
            np.testing.assert_array_equal(f.observed_pm25,b['y'][vi]);np.testing.assert_array_equal(f.observed_lag1,b['lag'][vi])
            m,ee=scoring.scores(b['dates'][vi],b['y'][vi],b['lag'][vi],f.predicted_pm25.to_numpy(),42,arm,'fixed1200')
            metrics.append(dict(fold=fold,arm=arm,seed=42,**m))
            for e in ee:e.update(fold=fold)
            events.extend(ee);f['fold']=fold;f['arm']=arm;daily.append(f)
            pd.DataFrame(metrics).to_csv(OUT/'fold_metrics.csv',index=False)
    table=pd.DataFrame(metrics);ev=pd.DataFrame(events);df=pd.concat(daily,ignore_index=True)
    ev.to_csv(OUT/'event_metrics.csv',index=False);df.to_csv(OUT/'all_daily_predictions.csv',index=False)
    pooled={}
    for arm in ARMS:
        pooled[arm]=pool_metrics(df[df.arm.eq(arm)],ev[ev.arm.eq(arm)])
        for key in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','on_time_events']:
            pooled[arm][key]=int(table.loc[table.arm.eq(arm),key].sum())
        nmatch=int(table.loc[table.arm.eq(arm),'n_matched_events'].sum())
        pooled[arm]['matched_peak_time_mae']=pooled[arm]['matched_peak_time_absolute_error_sum']/nmatch if nmatch else None
    dump(OUT/'pooled_metrics.json',pooled);decision=screen(table,pooled);dump(OUT/'screening_decision.json',decision)
    for p,h in SOURCES.items():assert sha(p)==h,p
    for p,h in read(OUT/'legacy_protection_hashes.json').items():assert sha(p)==h,p
    dump(OUT/'run_complete.json',dict(completed=True,time=now(),new_predictor_fits=len(inventory),
        cached_local_baselines=3,new_GAN_fits=0,maximum_numeric_date='2021-02-21',
        old_internal_validation_read=False,outer_evaluation=False,signal_gate=decision['signal_gate'],
        screen_solved=decision['screen_solved'],final_problem_solved=False,adopted=False))
    log('completed',new_fits=len(inventory),signal_gate=decision['signal_gate'],screen_solved=decision['screen_solved'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);args=p.parse_args()
    {'prepare':prepare,'run':run}[args.action]()
