"""Two trajectory encodings x rising/phase replacements; 84 fixed learner fits."""
from pathlib import Path
import argparse
import ast
import json
import shutil
import time
import run_peak_rise_process_20261016 as prior  # sklearn before torch
import run_context_expansion_predictions_20261016 as helper
import environment_trajectory_features_20261016 as features
from environment_trajectory_models_20261016 import EnvironmentalTrajectoryComposite
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/environment_trajectory_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
BASELINE=ROOT/'outputs/peak_rise_process_20261016'
NAMES,BASE=list(prior.NAMES),list(prior.BASE)
assert NAMES[:17]==features.RAW_ENV17
CELLS={'baseline':('baseline',False,False),
       'stats_rise':('stats',True,False),'stats_phase':('stats',False,True),'stats_both':('stats',True,True),
       'raw_rise':('raw',True,False),'raw_phase':('raw',False,True),'raw_both':('raw',True,True)}
ENCODINGS=('stats','raw')
SOURCES,FITS={},[]


def track(path):
    path=Path(path).resolve();digest=prior.prev.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==digest,path
    SOURCES[str(path)]=digest
    return path


def merge_sources():
    for group in (prior.SOURCES,helper.SOURCES):
        for path,digest in group.items():
            track(path);assert SOURCES[str(Path(path).resolve())]==digest


def js(path):return json.loads(track(path).read_text(encoding='utf-8-sig'))
def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def event(name,**values):
    row=dict(event=name,**values)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)


def protocol():
    return dict(client_date='2026-10-16',experiment='fixed downstream environmental trajectories',
        cells={k:dict(encoding=e,new_rise=r,new_phase=p) for k,(e,r,p) in CELLS.items()},
        design='two encodings each with rising/phase 2x2; shared baseline, no cross-encoding hybrid cells',
        dimensions={e:len(features.feature_names(NAMES,e)) for e in ENCODINGS},
        raw_environment_names=features.RAW_ENV17,
        history='observed real t-7 through t-1 in chronological order, using actual original context IDs',
        raw='flatten 7x17 oldest-to-newest; append 119 to original38',
        stats='last3 means of raw17 except TP, then centered7 OLS slopes of raw17 with [-3..3]/28; append33',
        TP_mean3_omitted_because_original_TP_past_sum3_divided_by3=True,
        old_38_input_prefix_exact_and_unselected=True,
        current_generated_fields_and_all_rows_and_targets_unchanged=True,
        original_generated_pools_still_must_pass=True,
        rise_fit='full_delta>0, delta target, changed_full_weights positive subset unchanged',
        phase_fit='all rows, label full_delta>0, original_full_weights unchanged; not density weights',
        rise_parameters=dict(prior.prev.HGB,loss='quantile',quantile=.75),
        phase_parameters=dict(prior.prev.GATE),phase_score_not_naturally_calibrated=True,
        reused='old rise_q75_38 and same source p38, same-arm same-seed',
        frozen='nonrise,base,pollution gate,mixing fraction,spec,all weights,GAN/AP/physical proxy rules',
        formula='tail=max(0,lag+p*max(0,up)-(1-p)*down); final=base+mix*(tail-base)',
        no_upper_prediction_clamp=True,new_RNN_or_GAN_fits=0,new_generated_rows=0,
        new_rise_fits=42,new_phase_fits=42,total_new_fits=84,actual_training_bundles=21,
        saved_prediction_collections=189,baseline_reproductions=27,
        real_only_display_seeds_reuse_single_seed42_training_per_fold=True,
        folds=prior.prev.FOLDS,seeds=prior.prev.SEEDS,arms=prior.ARMS,
        validation_history='rolling observed histories through t-1, including preceding validation-day environment; no current or future PM in added inputs',
        task='same-day estimation with current environment',
        no_method_or_seed_selection=True,no_incumbent_replacement=True,
        existing_validation_is_repeated_exploration=True,no_new_blind_test_evidence=True,
        no_numeric_test_parse_after_20230831=True,no_new_independent_real_events=True,
        no_new_physical_law_or_global_novelty_claim=True,
        source_referenced_predictors_not_portable=True)


def snapshot():
    folder=OUT/'code_snapshot';folder.mkdir()
    pending,seen=[Path(__file__).resolve()],set()
    while pending:
        path=pending.pop().resolve()
        if path in seen:continue
        seen.add(path);track(path);shutil.copy2(path,folder/path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                local=ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:pending.append(local)
    dump(OUT/'code_snapshot_hashes.json',{str(p):prior.prev.sha(p) for p in sorted(seen)})


def prefix(fold):
    daily=helper.prefix(fold);merge_sources()
    assert daily.date.iloc[-1].strftime('%Y-%m-%d')==prior.prev.FOLDS[fold][0]
    assert daily.index.tolist()==list(range(len(daily)))
    return daily


def trajectory_arrays(arrays,daily):
    ids=arrays['context_id'].astype(int)
    history=features.history_windows(daily,ids)
    x=arrays['full_x38']
    np.testing.assert_array_equal(history[:,-1,features.RAW_ENV17.index('NO2')],x[:,NAMES.index('NO2_lag1')])
    expected_TP=np.mean(history[:,-3:,features.RAW_ENV17.index('TP')],axis=1)
    np.testing.assert_allclose(expected_TP,x[:,NAMES.index('TP_past_sum3')]/3,rtol=1e-12,atol=1e-14)
    result={e:features.augment(x,history,e) for e in ENCODINGS}
    for e in ENCODINGS:np.testing.assert_array_equal(result[e][:,:38],x)
    return history,result


def preflight():
    for run in (SOURCE,BASELINE):
        assert js(run/'integrity_audit.json')['verified']
        assert js(run/'experiment_complete.json')['completed']
    checks=[]
    for fold in prior.prev.FOLDS:
        daily=prefix(fold)
        for arm in prior.ARMS:
            for seed in ([42] if arm=='real_only' else prior.prev.SEEDS):
                parent=SOURCE/f'fold_{fold}/seed_{seed}'/arm
                arrays,audit,_=prior.load_source_arrays(parent);merge_sources()
                assert audit['fit_seed']==seed and audit['train_end']==prior.prev.FOLDS[fold][0]
                ids=arrays['context_id'].astype(int)
                np.testing.assert_array_equal(arrays['full_x38'][:audit['n_real'],:17],daily[features.RAW_ENV17].iloc[ids[:audit['n_real']]].to_numpy(float))
                history,encoded=trajectory_arrays(arrays,daily)
                if arm=='parent_epoch100':assert js(parent/'generator_quality.json')['passed']
                track(BASELINE/f'fold_{fold}/seed_{seed}'/arm/'fitted_rises/rise_q75_38.joblib')
                checks.append(dict(fold=fold,arm=arm,seed=seed,n_rows=len(ids),
                    history_sha256=prior.common.array_sha(history),shapes={e:list(x.shape) for e,x in encoded.items()}))
    assert len(checks)==21
    return dict(verified=True,new_fits=0,outer_numeric_inputs_read=False,checks=checks,
        expected_new_fits=84,expected_prediction_collections=189)


def validation_data(fold,daily):
    path=track(SOURCE/f'fold_{fold}/validation_inputs.csv');val=csv(path)
    assert val.context_date.min()>prior.prev.FOLDS[fold][0] and val.context_date.max()==prior.prev.FOLDS[fold][1]
    assert val.context_date.max()<='2023-08-31'
    ids=val.context_id.to_numpy(int)
    np.testing.assert_array_equal(ids,np.arange(len(daily),len(daily)+len(val)))
    raw=val[features.RAW_ENV17].copy();raw['date']=pd.to_datetime(val.context_date)
    expanded=pd.concat([daily[['date']+features.RAW_ENV17],raw],ignore_index=True)
    assert expanded.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    x=val[NAMES].to_numpy(float);history=features.history_windows(expanded,ids)
    np.testing.assert_array_equal(history[:,-1,1],x[:,NAMES.index('NO2_lag1')])
    encoded={'baseline':x,**{e:features.augment(x,history,e) for e in ENCODINGS}}
    return val,history,encoded


def fit_heads(folder,parent,baseline_folder,seed,source,daily):
    arrays,audit,source_path=prior.load_source_arrays(parent);merge_sources()
    folder.mkdir(parents=True)
    shutil.copy2(source_path,folder/'source_fit_arrays.npz')
    assert prior.prev.sha(folder/'source_fit_arrays.npz')==prior.prev.sha(source_path)
    history,encoded=trajectory_arrays(arrays,daily)
    np.savez_compressed(folder/'trajectory_arrays.npz',history7_raw17=history,
        full_x_stats=encoded['stats'],full_x_raw=encoded['raw'],context_id=arrays['context_id'])
    frozen=prior.frozen_hashes(source)
    shared=dict(source_npz_path=str(source_path),source_npz_sha256=prior.prev.sha(source_path),
        fit_seed=seed,train_end=audit['train_end'],n_real=audit['n_real'],n_generated=audit['n_generated'],
        full_array_sha256={k:prior.common.array_sha(v) for k,v in arrays.items()},
        history_sha256=prior.common.array_sha(history),frozen_hashes=frozen,
        encoded_sha256={e:prior.common.array_sha(x) for e,x in encoded.items()})
    dump(folder/'training_audit.json',shared)
    paths={'old_rise':track(baseline_folder/'fitted_rises/rise_q75_38.joblib')}
    mask=arrays['rise_mask']
    for encoding in ENCODINGS:
        for role in ('rise','phase'):
            mode=encoding+'_'+role
            x=encoded[encoding][mask] if role=='rise' else encoded[encoding]
            y=arrays['full_delta'][mask] if role=='rise' else mask.astype(int)
            w=arrays['changed_full_weights'][mask] if role=='rise' else arrays['original_full_weights']
            if role=='rise':
                params=dict(prior.prev.HGB,random_state=seed,loss='quantile',quantile=.75)
                estimator=HistGradientBoostingRegressor(**params)
                assert estimator.get_params()==source.rise.get_params()
            else:
                params=dict(prior.prev.GATE,random_state=seed)
                estimator=HistGradientBoostingClassifier(**params)
                assert estimator.get_params()==source.reference.classifier.get_params()
            record=dict(shared,mode=mode,encoding=encoding,role=role,parameters=params,
                feature_names=features.feature_names(NAMES,encoding),
                fit_X_sha256=prior.common.array_sha(x),fit_y_sha256=prior.common.array_sha(y),
                fit_weight_sha256=prior.common.array_sha(w),fit_weight_sum=float(w.sum()),
                n_train=len(y),actual_new_fits=1)
            dump(folder/f'{mode}_fit_audit.json',record)
            started=time.perf_counter();estimator.fit(x,y,sample_weight=w)
            if role=='phase':np.testing.assert_array_equal(estimator.classes_,[0,1])
            path=folder/f'{mode}.joblib';joblib.dump(estimator,path,compress=3)
            check=lambda obj:obj.predict_proba(x) if role=='phase' else obj.predict(x)
            np.testing.assert_array_equal(check(joblib.load(path)),check(estimator))
            paths[mode]=path
            FITS.append(dict(mode=mode,encoding=encoding,role=role,fit_seed=seed,actual_new_fits=1,
                model_path=str(path),source_npz_path=str(source_path),seconds=time.perf_counter()-started))
            pd.DataFrame(FITS).to_csv(OUT/'fit_counts.csv',index=False)
            assert prior.frozen_hashes(source)==frozen
            event('learner_fitted',mode=mode,cumulative_fits=len(FITS))
    return paths,shared


def save_prediction(folder,model,x,val,source):
    folder.mkdir(parents=True)
    d=model.predict_details(x);ref=source.predict_details(x[:,:38])
    for name in ('raw_nonrise_magnitude','nonrise_magnitude','base_prediction','gate_probability',
                 'mixing_fraction','original_prediction','reference_rise_probability'):
        np.testing.assert_array_equal(d[name],ref[name])
    np.testing.assert_array_equal(d['source_process_rise_probability'],ref['rise_probability'])
    if not model.use_new_phase:np.testing.assert_array_equal(d['rise_probability'],ref['rise_probability'])
    lag=val.PM25_lag1.to_numpy(float);p=d['rise_probability']
    expected=ref['base_prediction']+ref['mixing_fraction']*(np.maximum(0.,lag+p*np.maximum(0.,d['raw_rise_magnitude'])-(1-p)*ref['nonrise_magnitude'])-ref['base_prediction'])
    np.testing.assert_array_equal(d['predicted_pm25'],expected)
    joblib.dump(dict(model=model,feature_names=model.feature_names,task='same_day',
        formally_adopted=False,source_referenced_not_standalone=True),folder/'predictor.joblib',compress=3)
    reload=joblib.load(folder/'predictor.joblib')['model'].predict_details(x)
    assert reload.keys()==d.keys()
    for name in d:np.testing.assert_array_equal(reload[name],d[name])
    pd.DataFrame(dict(date=val.context_date.to_numpy(),observed_pm25=val.PM25.to_numpy(float),
        observed_lag1=lag,**d)).to_csv(folder/'predictions.csv',index=False)
    return d


def run():
    assert not OUT.exists(),'Refusing overwrite'
    checked=preflight()
    OUT.mkdir(parents=True);snapshot()
    dump(OUT/'protocol_before_fitting.json',protocol());dump(OUT/'preflight.json',checked)
    dump(OUT/'source_integrity_before.json',SOURCES)
    rows,phase_rows,pairings=[],[],[]
    for fold in prior.prev.FOLDS:
        daily=prefix(fold);val,history,encoded=validation_data(fold,daily)
        folder=OUT/f'fold_{fold}';folder.mkdir()
        shutil.copy2(track(SOURCE/f'fold_{fold}/validation_inputs.csv'),folder/'validation_inputs.csv')
        np.savez_compressed(folder/'validation_trajectory_arrays.npz',history7_raw17=history,
            full_x38=encoded['baseline'],full_x_stats=encoded['stats'],full_x_raw=encoded['raw'],context_id=val.context_id.to_numpy(int))
        cache={}
        for seed in prior.prev.SEEDS:
            for arm in prior.ARMS:
                actual_seed=42 if arm=='real_only' else seed
                parent=SOURCE/f'fold_{fold}/seed_{actual_seed}'/arm
                source_path=track(SOURCE/f'fold_{fold}/seed_{seed}'/arm/'density_y_delta_q75/predictor.joblib')
                source=joblib.load(source_path)['model']
                assert source.feature_names==NAMES and source.rise.random_state==actual_seed
                dest=folder/f'seed_{seed}'/arm;dest.mkdir(parents=True)
                key=(arm,actual_seed);reused=key in cache
                if reused:paths,audit=cache[key]
                else:
                    paths,audit=fit_heads(dest/'fitted_heads',parent,
                        BASELINE/f'fold_{fold}/seed_{actual_seed}'/arm,actual_seed,source,daily)
                    cache[key]=paths,audit
                assert prior.frozen_hashes(source)==audit['frozen_hashes']
                with np.load(track(parent/'fitted_rises/density_y_delta_q75_fit_arrays.npz'),allow_pickle=False) as z:
                    delta=z['full_delta'][:audit['n_real']];fast=float(np.quantile(delta[delta>0],.9))
                pairings.append(dict(fold=fold,seed=seed,arm=arm,fit_seed=actual_seed,
                    actual_new_fits=0 if reused else 4,cache_reused=reused,
                    source_density_model=str(source_path),source_training_parent=str(parent),
                    model_paths={k:str(v) for k,v in paths.items()},frozen_hashes=audit['frozen_hashes']))
                for mode,(encoding,new_rise,new_phase) in CELLS.items():
                    rise=paths[encoding+'_rise'] if new_rise else paths['old_rise']
                    phase=paths[encoding+'_phase'] if new_phase else None
                    model=EnvironmentalTrajectoryComposite(str(source_path),prior.prev.sha(source_path),
                        str(rise),prior.prev.sha(rise),str(phase) if phase else None,prior.prev.sha(phase) if phase else None,
                        NAMES if encoding=='baseline' else features.feature_names(NAMES,encoding),BASE,mode,encoding,new_rise,new_phase)
                    details=save_prediction(dest/mode,model,encoded[encoding],val,source)
                    if mode=='baseline':
                        old=csv(BASELINE/f'fold_{fold}/seed_{seed}'/arm/'rise_q75_38_soft/predictions.csv')
                        np.testing.assert_array_equal(old.date.to_numpy(str),val.context_date.to_numpy(str))
                        np.testing.assert_array_equal(old.observed_pm25.to_numpy(float),val.PM25.to_numpy(float))
                        np.testing.assert_array_equal(old.predicted_pm25.to_numpy(float),details['predicted_pm25'])
                    common=dict(fold=fold,seed=seed,arm=arm,mode=mode,encoding=encoding,
                        new_rise=new_rise,new_phase=new_phase,n_real=audit['n_real'],n_generated=audit['n_generated'])
                    rows.append(dict(common,predictions_path=str(dest/mode/'predictions.csv'),
                        **helper.metrics(val,details['predicted_pm25'],fast)))
                    phase_rows.append(dict(common,**prior.density.process.classifier_metrics(val,details['rise_probability'])))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(phase_rows).to_csv(OUT/'phase_classifier_metrics.csv',index=False)
                dump(OUT/'pairing_audits.json',pairings)
                event('arm_complete',fold=fold,seed=seed,arm=arm)
    merge_sources()
    assert len(FITS)==84 and len(rows)==len(phase_rows)==189 and len(pairings)==27
    assert sum(f['role']=='rise' for f in FITS)==sum(f['role']=='phase' for f in FITS)==42
    assert all(prior.prev.sha(path)==digest for path,digest in SOURCES.items())
    dump(OUT/'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,new_rise_fits=42,new_phase_fits=42,
        actual_new_fits=84,actual_training_bundles=21,prediction_collections=189,phase_metric_rows=189,
        baseline_collections_exactly_reproduced=27,new_GAN_fits=0,new_generated_rows=0,
        new_base_gate_nonrise_fits=0,no_selection=True,no_incumbent_replacement=True,
        no_test_numeric_parse_after_20230831=True,existing_validation_is_exploratory=True))
    event('experiment_complete',actual_new_fits=84)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--print-protocol',action='store_true');args=parser.parse_args()
    if sum((args.run,args.preflight,args.print_protocol))!=1:parser.error('Choose exactly one action')
    with threadpool_limits(4):
        if args.run:run()
        elif args.preflight:print(json.dumps(preflight(),ensure_ascii=False,indent=2))
        else:print(json.dumps(protocol(),ensure_ascii=False,indent=2))
