"""Independent zero-fit audit of the missing local-residual factorial cell.

No training runner is imported. Capped source CSVs rebuild all inputs; a pure
NumPy JSON tree oracle reconstructs predictions and paired squared errors.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib
import numpy as np
import pandas as pd
import audit_shared_spatial_20261019 as shared

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/local_residual_factorial_20261019'
OLD=ROOT/'outputs/shared_spatial_pilot_20261019'
PREFIX=ROOT/'data/multicity_training_prefix_20261018'
REVIEW=ROOT/'diagnostics/local_residual_factorial_review_20261019'
FOLDS=shared.FOLDS;SEEDS=[42,2026,3407]
CACHED=['L56_local','S59_shared_direct','R59_shared_residual'];PRIMARY='L56_residual';ARMS=CACHED+[PRIMARY]
SOURCES={}
close,field_error,json_predict=shared.close,shared.field_error,shared.json_predict


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();h=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h,p
    SOURCES[str(p)]=h;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def write(p,x):
    assert not p.exists(),p
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def normfold(frame):
    if 'fold' in frame:frame['fold']=frame.fold.astype(str)
    return frame
def equalframes(a,b):
    assert set(a)==set(b)
    pd.testing.assert_frame_equal(a.reindex(columns=b.columns).reset_index(drop=True),b.reset_index(drop=True),check_exact=True,check_dtype=False)
def sources_check():
    for p,h in js(OUT/'source_hashes.json').items():assert sha(track(p))==h,p
    for snap in (OUT/'code_snapshot').glob('*.py'):assert sha(track(snap))==sha(track(ROOT/snap.name))


def setup():
    manifest=js(PREFIX/'source_manifest.json');assert manifest['numeric_cap']=='2021-02-21'
    entries={r['city']:r for r in manifest['workbooks']};frames=[]
    for city in shared.CITIES:
        p=PREFIX/f'{city}.csv';assert sha(track(p))==entries[city]['prefix_sha256'];frames.append(csv(p))
    expected=shared.build(frames);a=bank(OUT/'training_features.npz')
    assert sha(OUT/'training_features.npz')==sha(track(OLD/'training_features.npz'))
    assert set(a)==set(expected)
    for key,value in expected.items():np.testing.assert_array_equal(a[key],value)
    names=js(OUT/'feature_names.json');assert names==js(OLD/'feature_names.json') and len(names)==59
    assert a['X'].shape==(2178,3,59) and a['dates'][-1]=='2021-02-21' and (a['y'][:,0]>=0).all()
    np.testing.assert_array_equal(a['base'][:,0],a['X'][:,0,54:56].mean(1))
    dependencies=[]
    for city in range(3):
        mutated=[f.copy() for f in frames];mutated[city].loc[1007,'PM25']+=11.
        b=shared.build(mutated);np.testing.assert_array_equal(a['X'][1000,city],b['X'][1000,city])
        assert a['base'][1000,city]==b['base'][1000,city] and a['y'][1000,city]!=b['y'][1000,city]
        dependencies.append(dict(city=shared.CITIES[city],target_current_excluded_from_own_X_and_b=True))
    dates=a['dates'].astype('datetime64[D]');splits={}
    for fold,start,end in FOLDS:
        split=bank(OUT/f'splits/fold_{fold}/split.npz')
        assert sha(OUT/f'splits/fold_{fold}/split.npz')==sha(track(OLD/f'splits/fold_{fold}/split.npz'))
        ti=np.flatnonzero(dates<=np.datetime64(start)-np.timedelta64(8,'D'))
        vi=np.flatnonzero((dates>=np.datetime64(start))&(dates<=np.datetime64(end)))
        full=(ti[:,None]*3+np.arange(3)).reshape(-1);valid=a['y'].reshape(-1)[full]>=0
        expected=dict(train_days=ti,evaluation_days=vi,shared_train_rows=full[valid],shared_invalid_rows=full[~valid],
                      local_train_rows=ti*3,evaluation_rows=vi*3)
        assert set(split)==set(expected)
        for key,value in expected.items():np.testing.assert_array_equal(split[key],value)
        assert len(ti)=={'2018':1082,'2019':1447,'2020':1813}[fold]
        assert (dates[vi[0]]-dates[ti[-1]])==np.timedelta64(8,'D')
        splits[fold]=split
    protocol=js(OUT/'protocol_before_training.json')['protocol'];oldp=js(OLD/'protocol_before_training.json')['protocol']
    assert protocol['primary']==PRIMARY and protocol['seeds']==SEEDS and protocol['arms']==ARMS
    assert protocol['parameters']==oldp['parameters'] and protocol['folds']==[list(r) for r in FOLDS]
    assert protocol['new_fits']==9 and protocol['new_GAN_fits']==protocol['new_lowdim_fits']==0
    assert protocol['numeric_cap']=='2021-02-21' and protocol['gap_days']==7
    assert protocol['original_internal_validation_not_read'] and protocol['no_outer_evaluation']
    for fold,_,_ in FOLDS:
        ti=splits[fold]['train_days']
        for seed in SEEDS:
            for arm in CACHED:
                source=OLD/f'fits/seed_{seed}/fold_{fold}/{arm}';dest=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}'
                for name in ['model.json','model.cbm','fit_arrays.npz','predictions.csv','effective_parameters.json','learn_metrics.json','fit_receipt.json']:
                    assert sha(track(source/name))==sha(track(dest/name))
                assert js(dest/'reuse_receipt.json')==dict(actual_new_fits=0,source=str(source.resolve()),seed=seed,fold=fold,arm=arm)
            folder=OUT/f'fits/seed_{seed}/fold_{fold}/L56_local'
            fit=bank(folder/'fit_arrays.npz');alignment=js(folder/'cached_input_alignment.json')
            np.testing.assert_array_equal(fit['X'],a['X'][ti,0,:56]);np.testing.assert_array_equal(fit['y'],a['y'][ti,0])
            np.testing.assert_array_equal(fit['weight'],np.ones(len(ti)))
            assert alignment==dict(X_y_equal_in_original_chronological_order=True,row_ids_stored_in_original='row_ids' in fit,
                derived_local_row_ids=(ti*3).tolist(),original_fit_array_keys=list(fit),historical_seed42_array_schema_preserved=True,actual_new_fits=0)
            if 'row_ids' in fit:np.testing.assert_array_equal(fit['row_ids'],ti*3)
            else:assert seed==42 and set(fit)=={'X','y','weight','feature_names'}
    prepared=js(OUT/'prepared.json')
    assert prepared['completed'] and prepared['actual_new_fits']==0 and prepared['planned_new_fits']==9 and prepared['cached_control_models']==27
    assert prepared['protocol_sha256']==sha(OUT/'protocol_before_training.json')
    sources_check()
    return a,names,splits,protocol,dependencies


def precheck():
    assert not (REVIEW/'precheck_receipt.json').exists()
    a,names,splits,protocol,dependencies=setup();REVIEW.mkdir(parents=True,exist_ok=True)
    legacy=js(OUT/'legacy_protection_hashes.json')
    for p,h in legacy.items():assert sha(track(p))==h,p
    result=dict(verified=True,audit_fits=0,new_models_replayed=0,maximum_numeric_date='2021-02-21',
        all59_features_independently_bitwise_rebuilt=True,all_three_city_target_current_dependency_tests=dependencies,
        local_CS_training_rows=[len(splits[f]['local_train_rows']) for f,_,_ in FOLDS],
        shared_negative_label_masks_unchanged=True,all27controls_sevenfiles_byte_identical=True,
        original_seed42_local_schema_preserved_and_alignment_proven=True,
        parameters_seeds_global_splits_seven_day_gaps_identical=True,planned_new_fits=9,
        sources_verified=len(SOURCES),legacy_files_unchanged=len(legacy),auditor_sha256=sha(__file__))
    write(REVIEW/'precheck_source_hashes.json',SOURCES);write(REVIEW/'precheck_receipt.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def model_check(seed,fold,arm,a,names,split,protocol):
    folder=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}'
    X=a['X'].reshape(-1,59);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    vi,vr=split['evaluation_days'],split['evaluation_rows']
    if arm in CACHED:
        checked,frame=shared.model_check(seed,fold,arm,a,names,split,protocol)
        for p,h in shared.SOURCES.items():assert sha(track(p))==h,p
        frame['coordinate_baseline']=B[vr] if arm=='R59_shared_residual' else 0.
        checked.update(actual_new_fits=0,cached_control=True)
        return checked,frame
    rows=split['local_train_rows'];target=Y[rows]-B[rows]
    expected=dict(X=X[rows,:56],y=target,absolute_y=Y[rows],base=B[rows],weight=np.ones(len(rows)),
                  row_ids=rows,feature_names=np.asarray(names[:56]))
    fit=bank(folder/'fit_arrays.npz');assert set(fit)==set(expected)
    for key,value in expected.items():np.testing.assert_array_equal(fit[key],value)
    control=bank(OUT/f'fits/seed_{seed}/fold_{fold}/L56_local/fit_arrays.npz')
    for key in ['X','weight']:np.testing.assert_array_equal(fit[key],control[key])
    np.testing.assert_array_equal(fit['absolute_y'],control['y'])
    assert (target<0).any() and (Y[rows]>=0).all()
    receipt=js(folder/'fit_receipt.json')
    assert receipt['seed']==seed and receipt['fold']==fold and receipt['arm']==PRIMARY and receipt['actual_new_fits']==1
    assert receipt['trees']==1200 and receipt['ntrain']==len(rows) and receipt['features']==56
    assert receipt['maximum_train_date']==str(a['dates'][split['train_days'][-1]])
    assert receipt['maximum_evaluation_date']==str(a['dates'][vi[-1]])
    assert receipt['negative_residual_targets_retained']==int((target<0).sum()) and receipt['dropped_training_labels']==0
    assert not receipt['validation_passed_to_fit'] and not receipt['early_stopping'] and not receipt['best_tree_selection']
    parameters=js(folder/'effective_parameters.json')
    for key,value in protocol['parameters'].items():
        if key in parameters:
            if isinstance(value,float):np.testing.assert_allclose(parameters[key],value,atol=1e-9,rtol=1e-6)
            else:assert parameters[key]==value,(key,parameters[key],value)
    assert parameters['random_seed']==seed and not parameters['use_best_model']
    learn=js(folder/'learn_metrics.json')
    assert set(learn)=={'learn'} and set(learn['learn'])=={'RMSE'} and len(learn['learn']['RMSE'])==1200
    assert np.isfinite(learn['learn']['RMSE']).all();track(folder/'model.cbm')
    model=js(folder/'model.json');assert len(model['oblivious_trees'])==1200
    assert [f['feature_id'] for f in model['features_info']['float_features']]==names[:56]
    assert not model['features_info'].get('categorical_features')
    tree=json_predict(model,X[vr,:56]);np.testing.assert_array_equal(json_predict(model,X[vr[:1],:56]),tree[:1])
    raw=B[vr]+tree;frame=csv(folder/'predictions.csv')
    assert set(frame)=={'date','observed_pm25','observed_lag1','spatial_base','coordinate_baseline','tree_output','unclipped_prediction','predicted_pm25'}
    np.testing.assert_array_equal(frame.date.to_numpy(str),a['dates'][vi]);np.testing.assert_array_equal(frame.observed_pm25,Y[vr])
    np.testing.assert_array_equal(frame.observed_lag1,X[vr,20]);np.testing.assert_array_equal(frame.spatial_base,B[vr])
    np.testing.assert_array_equal(frame.coordinate_baseline,B[vr])
    error=max(close(frame.tree_output,tree,1e-9,1e-12),close(frame.unclipped_prediction,raw,1e-9,1e-12),
              close(frame.predicted_pm25,np.maximum(raw,0),1e-9,1e-12))
    np.testing.assert_array_equal(frame.unclipped_prediction,frame.spatial_base.to_numpy()+frame.tree_output.to_numpy())
    return dict(seed=seed,fold=fold,arm=arm,passed=True,actual_new_fits=1,cached_control=False,trees=1200,
                features=56,train_rows=len(rows),negative_residuals_retained=int((target<0).sum()),max_JSON_forward_error=error),frame


def pool(frame,events,folds):
    y=frame.observed_pm25.to_numpy(float);p=frame.predicted_pm25.to_numpy(float)
    result=dict(n=len(y),n_high=int((y>75).sum()),n_clean=int((y<=75).sum()))
    for name,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75)]:
        error=p[mask]-y[mask]
        result.update({f'rmse_{name}':float(np.sqrt(np.dot(error,error)/mask.sum())),
                       f'mae_{name}':float(abs(error).mean()),f'bias_{name}':float(error.mean())})
    weight=np.array([max(e['observed_peak']-75.,1.) for e in events])
    cost=np.array([abs(e['peak_offset_days']) if e['matched'] else 3. for e in events]);amp=np.array([e['amplitude_error_at_observed_peak'] for e in events])
    result.update(weighted_timing_cost=float(weight@cost/weight.sum()),n_observed_events=len(events),event_peak_amplitude_rmse=float(np.sqrt(np.dot(amp,amp)/len(amp))))
    for key in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','n_matched_events','on_time_events']:
        result[key]=int(sum(f[key] for f in folds))
    result['matched_peak_time_mae']=result['matched_peak_time_absolute_error_sum']/result['n_matched_events'] if result['n_matched_events'] else None
    return result


def gate_check(metrics,pools,decision):
    rows=[]
    for seed in SEEDS:
        c=pools[(seed,'L56_local')];p=pools[(seed,PRIMARY)]
        required={k+'_not_more':bool(p[k]<=c[k]) for k in ['rmse_all','rmse_high','rmse_clean','n_missed_events',
                    'n_false_predicted_events','matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        pf={r['fold']:r for r in metrics if r['seed']==seed and r['arm']==PRIMARY}
        cf={r['fold']:r for r in metrics if r['seed']==seed and r['arm']=='L56_local'}
        required.update(weighted_timing_lower=bool(p['weighted_timing_cost']<c['weighted_timing_cost']),
                        timing_lower_in_two_folds=sum(pf[f]['weighted_timing_cost']<cf[f]['weighted_timing_cost'] for f,_,_ in FOLDS)>=2)
        aligned=all(r['highest_event_matched'] and r['highest_event_offset_days']==0 and r['maximum_prediction_date']==r['peak_date'] for r in pf.values())
        rows.append(dict(seed=seed,requirements=required,primary_passed=all(required.values()),all_three_highest_processes_aligned=bool(aligned)))
    assert decision['primary']==PRIMARY and decision['results']==rows
    passed=all(r['primary_passed'] for r in rows);repaired=all(r['primary_passed'] and r['all_three_highest_processes_aligned'] for r in rows)
    assert decision['primary_passed_all_three']==passed and decision['training_screen_repaired']==repaired
    assert not decision['final_problem_solved'] and not decision['adopted']
    return passed,repaired


def interactions(a,splits,frames):
    """Rowwise four-cell identity, without pivoting or importing collect()."""
    rows=[]
    for seed in SEEDS:
        for fold,_,_ in FOLDS:
            vi=splits[fold]['evaluation_days'];truth=a['y'][vi,0]
            se={arm:(frames[(seed,fold,arm)].predicted_pm25.to_numpy(float)-truth)**2 for arm in ARMS}
            shared_effect=se['R59_shared_residual']-se['S59_shared_direct']
            local_effect=se[PRIMARY]-se['L56_local']
            for i,pos in enumerate(vi):
                rows.append(dict(seed=seed,fold=fold,date=str(a['dates'][pos]),
                    **{arm:float(se[arm][i]) for arm in ARMS},observed_pm25=float(truth[i]),
                    coordinate_effect_shared_SE=float(shared_effect[i]),coordinate_effect_local_SE=float(local_effect[i]),
                    sharing_by_coordinate_SE_interaction=float(shared_effect[i]-local_effect[i])))
    # Public collector sorts the pivot's multi-index, independently mirror its order.
    daily=pd.DataFrame(rows).sort_values(['seed','fold','date']).reset_index(drop=True)
    summaries=[]
    for scope in ['fold','pooled']:
        for seed in SEEDS:
            fs=[f for f,_,_ in FOLDS] if scope=='fold' else [None]
            for fold in fs:
                part=daily[daily.seed.eq(seed)]
                if fold is not None:part=part[part.fold.eq(fold)]
                for group,mask in [('all',np.ones(len(part),bool)),('high',part.observed_pm25.to_numpy()>75),('ordinary',part.observed_pm25.to_numpy()<=75)]:
                    subset=part.loc[mask]
                    summaries.append(dict(seed=seed,fold=fold,scope=scope,group=group,n=len(subset),
                        shared_coordinate_mean_SE_difference=float(subset.coordinate_effect_shared_SE.mean()),
                        local_coordinate_mean_SE_difference=float(subset.coordinate_effect_local_SE.mean()),
                        sharing_by_coordinate_mean_SE_interaction=float(subset.sharing_by_coordinate_SE_interaction.mean()),
                        not_independent_across_seeds_or_training_folds=True))
    return daily,pd.DataFrame(summaries)


def audit_final():
    assert not (REVIEW/'audit_receipt.json').exists()
    assert js(REVIEW/'precheck_receipt.json')['verified']
    for p,h in js(REVIEW/'precheck_source_hashes.json').items():assert sha(track(p))==h,p
    complete=js(OUT/'run_complete.json')
    assert complete['completed'] and complete['primary']==PRIMARY and complete['actual_new_tree_fits']==9 and complete['cached_control_models']==27
    assert complete['new_GAN_fits']==complete['new_lowdim_fits']==complete['actual_refits']==0
    assert complete['maximum_numeric_date']=='2021-02-21' and not complete['old_internal_validation_read'] and not complete['outer_evaluation']
    assert not complete['final_problem_solved'] and not complete['adopted']
    a,names,splits,protocol,dependencies=setup()
    actual_metrics=normfold(csv(OUT/'fold_metrics.csv'));actual_events=normfold(csv(OUT/'event_metrics.csv'))
    checks=[];metrics=[];events=[];daily=[];detection=[];inventory_rows=[];keyed_frames={}
    for seed in SEEDS:
        wd=OUT/f'worker_seed_{seed}';done=js(wd/'complete.json')
        assert done['completed'] and done['seed']==seed and done['actual_new_fits']==3 and done['reused_control_models']==9
        assert js(wd/'started.json')['protocol_sha256']==sha(OUT/'protocol_before_training.json')
        progress=[json.loads(line) for line in track(wd/'progress.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        started=[r for r in progress if r['event']=='fit_started'];finished=[r for r in progress if r['event']=='fit_completed']
        expected={(f,PRIMARY) for f,_,_ in FOLDS}
        assert len(started)==len(finished)==3 and {(r['fold'],r['arm']) for r in started}=={(r['fold'],r['arm']) for r in finished}==expected
        for item in started:
            positions=splits[item['fold']]['train_days'];r=a['y'][positions,0]-a['base'][positions,0]
            assert item['train_rows']==len(positions) and item['negative_residual_targets']==int((r<0).sum())
        for fold,_,_ in FOLDS:
            split=splits[fold];vi=split['evaluation_days']
            for arm in ARMS:
                check,frame=model_check(seed,fold,arm,a,names,split,protocol);checks.append(check)
                keyed_frames[(seed,fold,arm)]=frame.copy()
                m,ee=shared.metric_oracle.scores(a['dates'][vi],a['y'][vi,0],a['X'][vi,0,20],frame.predicted_pm25.to_numpy(float))
                selected=actual_metrics[actual_metrics.seed.eq(seed)&actual_metrics.fold.eq(fold)&actual_metrics.arm.eq(arm)]
                assert len(selected)==1 and set(m)-set(selected.columns)=={'n_all','mae_all','bias_all'}
                assert set(selected.columns)-set(m)=={'seed','fold','arm'}
                assert m['n_all']==m['n'];close(m['mae_all'],m['mae'],1e-12,1e-12)
                for key,value in m.items():
                    if key in selected.columns:field_error(selected.iloc[0][key],value)
                metrics.append(dict(seed=seed,fold=fold,arm=arm,**m))
                selected_events=actual_events[actual_events.seed.eq(seed)&actual_events.fold.eq(fold)&actual_events.arm.eq(arm)].sort_values('event_id')
                assert len(selected_events)==len(ee)
                for (_,row),expected_event in zip(selected_events.iterrows(),ee):
                    for key,value in expected_event.items():field_error(row[key],value)
                    events.append(dict(seed=seed,fold=fold,arm=arm,**expected_event))
                dd=shared.preceding.daily_confusion(a['y'][vi,0],frame.predicted_pm25.to_numpy(float),fold,arm)
                dd.update(seed=seed,reused=arm in CACHED);detection.append(dd)
                frame['seed'],frame['fold'],frame['arm']=seed,fold,arm;daily.append(frame)
                inventory_rows.append(dict(seed=seed,fold=fold,arm=arm,actual_new_fits=check['actual_new_fits'],cached_control=arm in CACHED))
    assert len(checks)==len(actual_metrics)==36 and len(events)==len(actual_events)==648
    expected_daily=pd.concat(daily,ignore_index=True);actual_daily=normfold(csv(OUT/'all_daily_predictions.csv'));equalframes(actual_daily,expected_daily)
    assert len(actual_daily)==13068 and actual_daily.groupby(['seed','arm']).size().eq(1089).all()
    assert actual_events.policy.eq('fixed1200').all()
    pooled_rows=[];pools={};saved_pool=csv(OUT/'pooled_metrics.csv');assert len(saved_pool)==12
    for seed in SEEDS:
        for arm in ARMS:
            frame=expected_daily[expected_daily.seed.eq(seed)&expected_daily.arm.eq(arm)]
            ee=[r for r in events if r['seed']==seed and r['arm']==arm];mm=[r for r in metrics if r['seed']==seed and r['arm']==arm]
            summary=pool(frame,ee,mm);assert summary['n']==1089 and summary['n_observed_events']==54
            selected=saved_pool[saved_pool.seed.eq(seed)&saved_pool.arm.eq(arm)];assert len(selected)==1
            assert set(selected.columns)==set(summary)|{'seed','arm'}
            for key,value in summary.items():field_error(selected.iloc[0][key],value)
            pools[(seed,arm)]=summary;pooled_rows.append(dict(seed=seed,arm=arm,**summary))
    means=pd.DataFrame(pooled_rows).groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed')
    saved_means=csv(OUT/'three_seed_means.csv').set_index('arm');assert means.index.tolist()==saved_means.index.tolist()
    for arm in ARMS:
        for key in means.columns:field_error(saved_means.loc[arm,key],means.loc[arm,key])
    passed,repaired=gate_check(metrics,pools,js(OUT/'screening_decision.json'))
    assert complete['primary_passed_all_three']==passed and complete['training_screen_repaired']==repaired
    interaction_daily,interaction_summary=interactions(a,splits,keyed_frames)
    saved_interaction=normfold(csv(OUT/'squared_error_interaction_daily.csv'))
    equalframes(saved_interaction,interaction_daily)
    assert len(interaction_daily)==complete['interaction_rows']==3267
    saved_summary=csv(OUT/'squared_error_interaction_summary.csv')
    assert len(saved_summary)==len(interaction_summary)==complete['interaction_summaries']==36
    assert set(saved_summary)==set(interaction_summary)
    for (_,row),(_,expected_row) in zip(saved_summary.iterrows(),interaction_summary.iterrows()):
        for key,value in expected_row.items():
            if key=='fold':field_error(None if pd.isna(row[key]) else str(int(row[key])),value)
            else:field_error(row[key],value)
    # Independent all=weighted(high,ordinary) identity and MSE interaction.
    for seed in SEEDS:
        for scope in ['fold','pooled']:
            summaries=interaction_summary[interaction_summary.seed.eq(seed)&interaction_summary.scope.eq(scope)]
            groups=[summaries[summaries.fold.eq(f)] for f,_,_ in FOLDS] if scope=='fold' else [summaries]
            for group in groups:
                q=group.set_index('group')
                assert q.loc['all','n']==q.loc['high','n']+q.loc['ordinary','n']
                for key in ['shared_coordinate_mean_SE_difference','local_coordinate_mean_SE_difference','sharing_by_coordinate_mean_SE_interaction']:
                    close(q.loc['all',key],sum(q.loc[s,key]*q.loc[s,'n'] for s in ['high','ordinary'])/q.loc['all','n'],1e-10,1e-12)
    inventory=normfold(csv(OUT/'fit_inventory.csv'));equalframes(inventory,pd.DataFrame(inventory_rows))
    assert len(inventory)==36 and inventory.actual_new_fits.sum()==9 and inventory.cached_control.sum()==27
    assert inventory.groupby('seed').actual_new_fits.sum().to_dict()=={42:3,2026:3,3407:3}
    for seed in SEEDS:
        wd=OUT/f'worker_seed_{seed}'
        for filename,combined in [('fold_metrics.csv',actual_metrics),('event_metrics.csv',actual_events),('daily_predictions.csv',actual_daily),('fit_inventory.csv',inventory)]:
            equalframes(normfold(csv(wd/filename)),combined[combined.seed.eq(seed)].reset_index(drop=True))
    sources_check();legacy=js(OUT/'legacy_protection_hashes.json')
    for p,h in legacy.items():assert sha(track(p))==h,p
    for filename in ['audit_shared_spatial_20261019.py','audit_spatial_information_20261018.py','audit_peak_window_timing_20261018.py','audit_seasonal_pilot_20261017.py']:track(ROOT/filename)
    pd.DataFrame(metrics).to_csv(REVIEW/'independent_fold_metrics.csv',index=False)
    pd.DataFrame(events).to_csv(REVIEW/'independent_event_metrics.csv',index=False)
    pd.DataFrame(detection).to_csv(REVIEW/'independent_daily_detection.csv',index=False)
    pd.DataFrame(pooled_rows).to_csv(REVIEW/'independent_pooled_metrics.csv',index=False)
    interaction_daily.to_csv(REVIEW/'independent_SE_interaction_daily.csv',index=False)
    interaction_summary.to_csv(REVIEW/'independent_SE_interaction_summary.csv',index=False)
    mean_fields=['shared_coordinate_mean_SE_difference','local_coordinate_mean_SE_difference','sharing_by_coordinate_mean_SE_interaction']
    # Summarize seed variability without treating repeated dates as new samples.
    cross_seed=interaction_summary.copy();cross_seed['fold']=cross_seed.fold.fillna('all_folds')
    cross_seed=cross_seed.groupby(['scope','fold','group'],sort=False)[mean_fields].agg(['mean','std']).reset_index()
    cross_seed.columns=['_'.join(k for k in column if k) if isinstance(column,tuple) else column for column in cross_seed.columns]
    assert len(cross_seed)==12
    cross_seed.to_csv(REVIEW/'independent_SE_interaction_seed_means.csv',index=False)
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),actual_new_tree_fits=9,cached_control_models=27,
        new_GAN_fits=0,new_lowdim_fits=0,audit_fits=0,actual_refits=0,maximum_numeric_date='2021-02-21',
        old_internal_validation_read=False,outer_evaluation=False,original_workbooks_opened=0,all59_features_bitwise_rebuilt=True,
        all27controls_sevenfiles_byte_unchanged=True,original_seed42_schema_preserved=True,
        exact_CS_local_direct_residual_X_rows_order_weights=True,all_negative_residual_targets_retained=True,
        same1200_parameters_seeds_and_global_splits=True,seven_day_gap_verified=True,
        target_current_dependency_tests=dependencies,JSON_models_checked=36,JSON_trees_evaluated=43200,
        max_JSON_forward_error=max(r['max_JSON_forward_error'] for r in checks),greedy_tree_training_replayed=False,
        daily_rows=13068,event_rows=648,fold_metrics=36,pooled_rows=12,three_seed_means=4,per_seed_arm_days=1089,per_seed_arm_events=54,
        interaction_daily_rows=3267,interaction_summary_rows=36,interaction_uses_final_floored_daily_SE=True,
        interaction_all_high_ordinary_and_fold_pooled_rebuilt=True,interaction_not_RMSE_difference=True,
        interaction_three_seed_means_and_SD_rows=12,seeds_not_counted_as_independent_dates=True,
        shared_has_city_indicators_not_pure_sample_size_factorial=True,all_metrics_events_pools_and_gates_independently_recomputed=True,
        primary_passed_all_three=passed,training_screen_repaired=repaired,final_problem_solved=False,adopted=False,
        repeated_folds_not_independent_blind_evidence=True,CTGAN_fit_scope_and_daily_release_times_unverified=True,
        RI_MDA8_proxy_not_chemical_conservation=True,legacy_files_unchanged=len(legacy),sources_verified=len(SOURCES),checks=checks)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:v for k,v in result.items() if k!='checks'};receipt.update(auditor_sha256=sha(__file__),integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--precheck',action='store_true');parser.add_argument('--audit',action='store_true');args=parser.parse_args()
    if args.precheck:precheck()
    else:audit_final()
