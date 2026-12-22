"""Independent zero-fit feature, convex baseline, tree and event audit.

Baseline stationarity is checked against saved coefficients; the audit never
re-solves a model on experiment data. No training runner is imported.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,hashlib
import audit_shared_spatial_20261019 as shared
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/chemistry_spatial_pilot_20261019'
OLD=ROOT/'outputs/shared_spatial_pilot_20261019'
PREFIX=ROOT/'data/multicity_training_prefix_20261018'
REVIEW=ROOT/'diagnostics/chemistry_spatial_review_20261019'
SEEDS=[42,2026,3407]
FOLDS=shared.FOLDS
NEW=['B65_new_chem','U65_learned_base','P65_softphysics']
CACHED=['L56_local','R59_shared_residual']
ARMS=CACHED+NEW
EXTRA=['other_NO2_mean','other_DI_mean','other_RI_proxy_mean','contrast_NO2','contrast_DI','contrast_RI_proxy']
BASE_NAMES=['other_PM_mean','contrast_NO2','contrast_DI','contrast_RI_proxy','target_CS','target_XT','target_ZZ']
SOURCES={}
close,field_error,json_predict=shared.close,shared.field_error,shared.json_predict
metrics_oracle=shared.metric_oracle


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p).resolve();value=sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==value,p
    SOURCES[str(p)]=value;return p
def js(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {key:z[key].copy() for key in z.files}
def write(p,value):
    assert not Path(p).exists(),p
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def source_checks():
    for p,h in js(OUT/'source_hashes.json').items():assert sha(track(p))==h,p
    for p in (OUT/'code_snapshot').glob('*.py'):assert sha(track(p))==sha(track(ROOT/p.name))
def same(left,right):
    a,b=np.asarray(left),np.asarray(right)
    return a.dtype.str==b.dtype.str and a.shape==b.shape and a.tobytes()==b.tobytes()


def extended_features(original):
    values=np.zeros((2178,3,65));values[:,:,:59]=original['X']
    for city,others in enumerate(shared.NEIGHBOURS):
        mean=np.stack([original['X'][:,other][:,[1,18,19]] for other in others],axis=1).mean(1)
        values[:,city,59:62]=mean
        values[:,city,62:65]=original['X'][:,city][:,[1,18,19]]-mean
    return values


def feature_setup():
    manifest=js(PREFIX/'source_manifest.json');assert manifest['numeric_cap']=='2021-02-21'
    entries={r['city']:r for r in manifest['workbooks']}
    frames=[]
    for city in shared.CITIES:
        p=PREFIX/f'{city}.csv';assert sha(track(p))==entries[city]['prefix_sha256']
        frames.append(csv(p))
    original=shared.build(frames)
    for key,value in bank(OLD/'training_features.npz').items():np.testing.assert_array_equal(value,original[key])
    expected=extended_features(original)
    a=bank(OUT/'training_features.npz');assert set(a)==set(original)
    np.testing.assert_array_equal(a['X'],expected)
    for key in ['y','base','dates','city']:np.testing.assert_array_equal(a[key],original[key])
    names=js(OLD/'feature_names.json')+EXTRA
    assert js(OUT/'feature_names.json')==names and len(names)==65
    for city in range(3):
        altered=[f.copy() for f in frames];altered[city].loc[1007,'PM25']+=11.
        changed=shared.build(altered);changed65=extended_features(changed)
        np.testing.assert_array_equal(changed65[1000,city],expected[1000,city])
        assert changed['base'][1000,city]==original['base'][1000,city]
        assert changed['y'][1000,city]!=original['y'][1000,city]
    splits={}
    dates=a['dates'].astype('datetime64[D]')
    for fold,start,end in FOLDS:
        split=bank(OUT/f'splits/fold_{fold}/split.npz')
        assert sha(OUT/f'splits/fold_{fold}/split.npz')==sha(track(OLD/f'splits/fold_{fold}/split.npz'))
        ti=np.flatnonzero(dates<=np.datetime64(start)-np.timedelta64(8,'D'))
        vi=np.flatnonzero((dates>=np.datetime64(start))&(dates<=np.datetime64(end)))
        full=(ti[:,None]*3+np.arange(3)).reshape(-1);valid=a['y'].reshape(-1)[full]>=0
        expected_split=dict(train_days=ti,evaluation_days=vi,shared_train_rows=full[valid],shared_invalid_rows=full[~valid],
                            local_train_rows=ti*3,evaluation_rows=vi*3)
        for key,value in expected_split.items():np.testing.assert_array_equal(split[key],value)
        assert len(split['shared_train_rows'])=={'2018':3245,'2019':4339,'2020':5437}[fold]
        splits[fold]=split
    source_checks()
    return a,names,splits


def objective(h,target,theta,eta):
    error=h@theta-target
    violation=np.array([-theta[1],theta[2],-theta[3]])
    positive=np.maximum(violation,0.)
    mse=float(np.mean(error**2));ridge=float(.001*np.sum(theta[:4]**2));penalty=float(eta*np.sum(positive**2))
    gradient=2*(h*error[:,None]).mean(0);gradient[:4]+=.002*theta[:4]
    gradient[[1,2,3]]+=2*eta*positive*np.array([-1.,1.,-1.])
    return dict(objective=mse+ridge+penalty,mse=mse,ridge_term=ridge,sign_penalty=penalty,
                gradient=gradient,gradient_Linf=float(abs(gradient).max()),actual_active_regime=(violation>0).tolist())


def baseline_checks(a,splits):
    completed=js(OUT/'baselines_complete.json')
    assert completed['completed'] and completed['actual_lowdim_model_fits']==6
    assert completed['actual_candidate_linear_systems']==27 and completed['seed_replications']==0
    assert js(OUT/'baseline_started.json')['planned_lowdim_models']==6
    X=a['X'].reshape(-1,65);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    checks=[];models={};aliases={};all_records=[]
    for fold,_,_ in FOLDS:
        rows=splits[fold]['shared_train_rows'];folder=OUT/f'baselines/fold_{fold}'
        z=np.column_stack([B[rows],X[rows,62:65]]);city=X[rows,56:59]
        mean=z.mean(0);scale=z.std(0,ddof=0);sres=float((Y[rows]-B[rows]).std(ddof=0))
        assert (scale>0).all() and sres>0 and (city.sum(0)>0).all()
        h=np.column_stack([(z-mean)/scale,city]);target=(Y[rows]-B[rows])/sres
        expected=dict(z=z,city_onehot=city,h=h,target=target,absolute_y=Y[rows],base=B[rows],row_ids=rows)
        actual_fit=bank(folder/'fit_arrays.npz');assert set(actual_fit)==set(expected)
        for key,value in actual_fit.items():np.testing.assert_array_equal(value,expected[key])
        gram=h.T@h/len(rows);rhs=h.T@target/len(rows)
        for kind,eta in [('U',0.),('P',.2)]:
            model=bank(folder/f'{kind}_model.npz');record=js(folder/f'{kind}_fit_receipt.json')
            assert set(model)=={'theta','mean','scale','s_res','baseline_feature_names','eta','ridge'}
            for key,value in [('mean',mean),('scale',scale),('s_res',np.asarray(sres)),('baseline_feature_names',np.asarray(BASE_NAMES))]:
                np.testing.assert_array_equal(model[key],value)
            assert float(model['eta'])==eta and float(model['ridge'])==.001
            assert record['fold']==fold and record['kind']==kind and record['actual_lowdim_model_fits']==1
            assert record['train_rows']==len(rows) and record['city_counts']==np.bincount(rows%3,minlength=3).tolist()
            assert record['latest_training_date']==str(a['dates'][splits[fold]['train_days'][-1]])
            assert record['feature_names']==BASE_NAMES and record['in_sample_decomposition_not_OOF_stacking']
            for key,value in [('mean',mean),('scale',scale),('s_res',sres)]:close(record[key],value,0,0)
            assert record['linear_systems']==(1 if kind=='U' else 8)
            assert record['eta']==eta and record['ridge']==.001
            assert len(record['candidates'])==record['linear_systems']
            errors=dict(normal_equation=0.,objective=0.,gradient=0.)
            for candidate in record['candidates']:
                theta=np.asarray(candidate['theta']);regime=candidate['regime']
                penalty=np.r_[np.full(4,.001),np.zeros(3)]
                for j,active in zip([1,2,3],regime):penalty[j]+=eta*active
                normal=gram+np.diag(penalty)
                errors['normal_equation']=max(errors['normal_equation'],float(abs(normal@theta-rhs).max()))
                np.testing.assert_allclose(normal@theta,rhs,atol=2e-12,rtol=2e-11)
                close(candidate['normal_equation_residual_Linf'],float(abs(normal@theta-rhs).max()),2e-13,2e-10)
                minimum=float(np.linalg.eigvalsh(normal).min());assert minimum>0
                close(candidate['minimum_eigenvalue'],minimum,2e-13,2e-11)
                close(candidate['condition_number'],float(np.linalg.cond(normal)),2e-11,2e-10)
                details=objective(h,target,theta,eta)
                for key in ['objective','mse','ridge_term','sign_penalty','gradient_Linf']:
                    errors['objective']=max(errors['objective'],close(candidate[key],details[key],2e-12,2e-11))
                errors['gradient']=max(errors['gradient'],close(candidate['gradient'],details['gradient'],2e-12,2e-10))
                assert candidate['actual_active_regime']==details['actual_active_regime']
                violation=np.array([-theta[1],theta[2],-theta[3]])
                consistent=all(v>=-1e-10 if active else v<=1e-10 for v,active in zip(violation,regime)) if eta else True
                assert candidate['consistent']==consistent
            selected=record['candidates'][record['selected_candidate']]
            assert selected['consistent']
            np.testing.assert_array_equal(model['theta'],selected['theta'])
            details=objective(h,target,model['theta'],eta)
            assert details['gradient_Linf']<1e-10
            for key in ['objective','mse','ridge_term','sign_penalty','gradient_Linf']:close(record[key],details[key],2e-12,2e-11)
            close(record['gradient'],details['gradient'],2e-12,2e-10)
            assert record['actual_active_regime']==details['actual_active_regime']
            valid=[(i,c) for i,c in enumerate(record['candidates']) if c['consistent']]
            assert record['selected_candidate']==min(valid,key=lambda p:(p[1]['objective'],p[0]))[0]
            models[(fold,kind)]=model;all_records.append(record)
            checks.append(dict(fold=fold,kind=kind,verified=True,train_rows=len(rows),theta=model['theta'].tolist(),
                               gradient_Linf=details['gradient_Linf'],actual_active_regime=details['actual_active_regime'],errors=errors))
        u,p=models[(fold,'U')],models[(fold,'P')]
        fields=['theta','mean','scale','s_res','baseline_feature_names'];expected_checks={key:same(u[key],p[key]) for key in fields}
        alias=js(folder/'alias_decision.json');assert alias['checks']==expected_checks
        assert alias['P_aliases_U']==all(expected_checks.values())
        aliases[fold]=alias['P_aliases_U']
    assert js(OUT/'baseline_fit_inventory.json')==all_records
    assert completed['expected_new_tree_fits']==27-3*sum(aliases.values())
    assert {r['fold']:r['P_aliases_U'] for r in completed['alias_decisions']}==aliases
    for path,digest in js(OUT/'baseline_source_hashes.json').items():assert sha(track(path))==digest,path
    return models,aliases,checks


def baseline_predict(X,base,model):
    z=np.column_stack([base,X[:,62:65]])
    h=np.column_stack([(z-model['mean'])/model['scale'],X[:,56:59]])
    return base+(h@model['theta'])*float(model['s_res'])


def audit_features():
    assert not (REVIEW/'feature_precheck_receipt.json').exists()
    a,names,splits=feature_setup();X=a['X'].reshape(-1,65);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    support=[]
    for fold,_,_ in FOLDS:
        rows=splits[fold]['shared_train_rows'];z=np.column_stack([B[rows],X[rows,62:65]])
        mean=z.mean(0);scale=z.std(0,ddof=0);sres=float((Y[rows]-B[rows]).std(ddof=0))
        assert (scale>0).all() and sres>0
        h=np.column_stack([(z-mean)/scale,X[rows,56:59]])
        minimum=float(np.linalg.eigvalsh(h.T@h/len(rows)+np.diag([.001]*4+[0.]*3)).min())
        assert minimum>0 and (np.bincount(rows%3,minlength=3)>0).all()
        support.append(dict(fold=fold,rows=len(rows),negative_absolute_labels_excluded=len(splits[fold]['shared_invalid_rows']),
                            mean=mean.tolist(),scale=scale.tolist(),s_res=sres,normal_matrix_minimum_eigenvalue=minimum))
    REVIEW.mkdir(parents=True,exist_ok=True)
    result=dict(verified=True,audit_experiment_fits=0,actual_models_read=0,linear_systems_solved=0,
                maximum_numeric_date='2021-02-21',all65_features_bitwise_rebuilt=True,
                fold_masks_and_training_only_scalers_verified=True,target_current_perturbation_cases=3,
                hessian_SPD_before_baseline_fitting=True,support=support,auditor_sha256=sha(__file__))
    write(REVIEW/'feature_precheck_source_hashes.json',SOURCES)
    write(REVIEW/'feature_precheck_receipt.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def audit_baselines():
    assert not (REVIEW/'baseline_audit_receipt.json').exists()
    assert js(REVIEW/'feature_precheck_receipt.json')['verified']
    for p,h in js(REVIEW/'feature_precheck_source_hashes.json').items():assert sha(track(p))==h,p
    a,names,splits=feature_setup();models,aliases,checks=baseline_checks(a,splits)
    REVIEW.mkdir(parents=True,exist_ok=True)
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                actual_lowdim_model_fits=6,candidate_linear_systems_verified=27,audit_experiment_fits=0,
                actual_tree_models_read=0,maximum_numeric_date='2021-02-21',
                all65_features_rebuilt_bitwise=True,legal_fold_scalers_and_mask_checked=True,
                normal_equations_objectives_gradients_SPD_and_aliases_verified=True,
                alias_decisions=aliases,expected_new_tree_fits=27-3*sum(aliases.values()),checks=checks,
                auditor_sha256=sha(__file__))
    write(REVIEW/'baseline_audit_source_hashes.json',SOURCES)
    write(REVIEW/'baseline_audit_receipt.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def tree_check(seed,fold,arm,a,names,split,models,aliases,protocol):
    """Rebuild every saved prediction with a standalone JSON tree oracle."""
    folder=OUT/f'fits/seed_{seed}/fold_{fold}/{arm}'
    X=a['X'].reshape(-1,65);Y=a['y'].reshape(-1);B=a['base'].reshape(-1)
    vi,vr=split['evaluation_days'],split['evaluation_rows']
    cached=arm in CACHED;aliased=arm=='P65_softphysics' and aliases[fold]
    if cached:
        source=OLD/f'fits/seed_{seed}/fold_{fold}/{arm}'
        for filename in ['model.json','model.cbm','fit_arrays.npz','predictions.csv',
                         'effective_parameters.json','learn_metrics.json','fit_receipt.json']:
            assert sha(track(folder/filename))==sha(track(source/filename)),(seed,fold,arm,filename)
        reuse=js(folder/'reuse_receipt.json')
        assert reuse==dict(actual_new_tree_fits=0,source=str(source.resolve()),seed=seed,fold=fold,arm=arm)
        # This earlier independent checker imports no runner, fits no model,
        # and handles the seed42 local model's original neighbour-name aliases.
        old_data={**a,'X':a['X'][:,:,:59]}
        check,frame=shared.model_check(seed,fold,arm,old_data,names[:59],split,protocol)
        for path,digest in shared.SOURCES.items():assert sha(track(path))==digest,path
        frame['learned_baseline']=B[vr] if arm=='R59_shared_residual' else 0.
        check.update(cached_control=True,aliased=False,actual_new_tree_fits=0)
        return check,frame
    rows=split['shared_train_rows']
    g=B if arm=='B65_new_chem' else baseline_predict(X,B,models[(fold,'U' if arm=='U65_learned_base' else 'P')])
    expected=dict(X=X[rows],y=Y[rows]-g[rows],absolute_y=Y[rows],baseline=g[rows],spatial_base=B[rows],
                  weight=np.ones(len(rows)),row_ids=rows,feature_names=np.asarray(names))
    fit=bank(folder/'fit_arrays.npz');assert set(fit)==set(expected)
    for key,value in expected.items():np.testing.assert_array_equal(fit[key],value)
    assert (fit['absolute_y']>=0).all() and (fit['y']<0).any()
    receipt=js(folder/'fit_receipt.json')
    assert receipt['seed']==seed and receipt['fold']==fold and receipt['arm']==arm and receipt['trees']==1200
    if aliased:
        source=OUT/f'fits/seed_{seed}/fold_{fold}/U65_learned_base'
        assert receipt['actual_new_tree_fits']==0 and receipt['aliased_from']=='U65_learned_base'
        assert receipt['training_state_bitwise_equal'] and receipt['no_evaluation_based_selection']
        expected_files=['model.json','model.cbm','fit_arrays.npz','predictions.csv','effective_parameters.json','learn_metrics.json']
        assert set(receipt['source_file_sha256'])==set(expected_files)
        for filename in expected_files:
            assert sha(track(folder/filename))==sha(track(source/filename))==receipt['source_file_sha256'][filename]
        gu=baseline_predict(X,B,models[(fold,'U')]);np.testing.assert_array_equal(g,gu)
        np.testing.assert_array_equal(Y[rows]-g[rows],Y[rows]-gu[rows])
    else:
        assert receipt['actual_new_tree_fits']==1 and receipt['ntrain']==len(rows) and receipt['features']==65
        assert receipt['maximum_training_date']==str(a['dates'][split['train_days'][-1]])
        assert receipt['in_sample_baseline_decomposition']
        assert not receipt['validation_passed_to_fit'] and not receipt['early_stopping'] and not receipt['best_tree_selection']
        track(folder/'model.cbm')
    parameters=js(folder/'effective_parameters.json')
    for key,value in protocol['parameters'].items():
        if key in parameters:
            if isinstance(value,float):np.testing.assert_allclose(parameters[key],value,atol=1e-9,rtol=1e-6)
            else:assert parameters[key]==value,(key,parameters[key],value)
    assert parameters['random_seed']==seed and not parameters['use_best_model']
    learn=js(folder/'learn_metrics.json')
    assert set(learn)=={'learn'} and set(learn['learn'])=={'RMSE'} and len(learn['learn']['RMSE'])==1200
    assert np.isfinite(learn['learn']['RMSE']).all()
    model=js(folder/'model.json');assert len(model['oblivious_trees'])==1200
    assert [f['feature_id'] for f in model['features_info']['float_features']]==names
    assert not model['features_info'].get('categorical_features')
    tree=json_predict(model,X[vr]);np.testing.assert_array_equal(json_predict(model,X[vr[:1]]),tree[:1])
    raw=g[vr]+tree;frame=csv(folder/'predictions.csv')
    assert set(frame)=={'date','observed_pm25','observed_lag1','spatial_base','learned_baseline','tree_output',
                        'unclipped_prediction','predicted_pm25'}
    np.testing.assert_array_equal(frame.date.to_numpy(str),a['dates'][vi])
    np.testing.assert_array_equal(frame.observed_pm25,Y[vr])
    np.testing.assert_array_equal(frame.observed_lag1,X[vr,20])
    np.testing.assert_array_equal(frame.spatial_base,B[vr])
    np.testing.assert_array_equal(frame.learned_baseline,g[vr])
    error=max(close(frame.tree_output,tree,1e-9,1e-12),close(frame.unclipped_prediction,raw,1e-9,1e-12),
              close(frame.predicted_pm25,np.maximum(raw,0),1e-9,1e-12))
    np.testing.assert_array_equal(frame.unclipped_prediction,frame.learned_baseline.to_numpy()+frame.tree_output.to_numpy())
    return dict(seed=seed,fold=fold,arm=arm,passed=True,cached_control=False,aliased=bool(aliased),
                actual_new_tree_fits=0 if aliased else 1,trees=1200,features=65,train_rows=len(rows),
                negative_residual_labels_kept=int((fit['y']<0).sum()),max_JSON_forward_error=error),frame


def independent_pool(frame,events,folds):
    # A pooled metric uses all daily errors, not the mean of three fold RMSEs.
    y=frame.observed_pm25.to_numpy(float);p=frame.predicted_pm25.to_numpy(float)
    result=dict(n=len(y),n_high=int((y>75).sum()),n_clean=int((y<=75).sum()))
    for label,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75)]:
        error=p[mask]-y[mask];result['rmse_'+label]=float(np.sqrt(np.dot(error,error)/mask.sum()))
    weight=np.array([max(e['observed_peak']-75,1.) for e in events])
    cost=np.array([abs(e['peak_offset_days']) if e['matched'] else 3. for e in events])
    amp=np.array([e['amplitude_error_at_observed_peak'] for e in events])
    result.update(weighted_timing_cost=float(weight@cost/weight.sum()),n_observed_events=len(events),
                  event_peak_amplitude_rmse=float(np.sqrt(np.dot(amp,amp)/len(amp))))
    for key in ['n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','n_matched_events','on_time_events']:
        result[key]=int(sum(f[key] for f in folds))
    result['matched_peak_time_mae']=result['matched_peak_time_absolute_error_sum']/result['n_matched_events'] if result['n_matched_events'] else None
    return result


def primary_gate(metrics,pools,decision):
    expected=[]
    for seed in SEEDS:
        reference=pools[(seed,'L56_local')];primary=pools[(seed,'P65_softphysics')]
        required={key+'_not_more':bool(primary[key]<=reference[key]) for key in ['rmse_all','rmse_high','rmse_clean',
                    'n_missed_events','n_false_predicted_events','matched_peak_time_absolute_error_sum','event_peak_amplitude_rmse']}
        p={r['fold']:r for r in metrics if r['seed']==seed and r['arm']=='P65_softphysics'}
        c={r['fold']:r for r in metrics if r['seed']==seed and r['arm']=='L56_local'}
        required.update(weighted_timing_lower=bool(primary['weighted_timing_cost']<reference['weighted_timing_cost']),
                        timing_lower_in_two_folds=sum(p[f]['weighted_timing_cost']<c[f]['weighted_timing_cost'] for f,_,_ in FOLDS)>=2)
        aligned=all(r['highest_event_matched'] and r['highest_event_offset_days']==0
                    and r['maximum_prediction_date']==r['peak_date'] for r in p.values())
        expected.append(dict(seed=seed,requirements=required,primary_passed=all(required.values()),
                             all_three_highest_processes_aligned=bool(aligned)))
    assert decision['primary']=='P65_softphysics' and decision['results']==expected
    passed=all(r['primary_passed'] for r in expected)
    repaired=all(r['primary_passed'] and r['all_three_highest_processes_aligned'] for r in expected)
    assert decision['primary_passed_all_three']==passed and decision['training_screen_repaired']==repaired
    assert not decision['final_problem_solved'] and not decision['adopted']
    return passed,repaired


def normalize_fold(frame):
    if 'fold' in frame:frame['fold']=frame.fold.astype(str)
    return frame


def frames_equal(actual,expected):
    # Column insertion order can differ for byte-preserved cached predictions.
    assert set(actual)==set(expected),(actual.columns.tolist(),expected.columns.tolist())
    pd.testing.assert_frame_equal(actual.reindex(columns=expected.columns).reset_index(drop=True),
                                  expected.reset_index(drop=True),check_exact=True,check_dtype=False)


def audit_final():
    assert not (REVIEW/'audit_receipt.json').exists(),'Never overwrite completed independent audit.'
    repair=js(REVIEW/'audit_implementation_repair.json')
    assert repair['occurred'] and repair['audit_fits']==repair['audit_optimizer_steps']==0
    assert not repair['training_sources_modified'] and not repair['model_results_modified']
    assert js(REVIEW/'baseline_audit_receipt.json')['verified']
    for p,h in js(REVIEW/'baseline_audit_source_hashes.json').items():assert sha(track(p))==h,p
    complete=js(OUT/'run_complete.json')
    assert complete['completed'] and complete['actual_new_tree_fits']==24 and complete['logical_new_tree_arms']==27
    assert complete['P_tree_aliases']==3 and complete['reused_control_models']==18
    assert complete['actual_lowdim_model_fits']==6 and complete['candidate_linear_systems']==27
    assert complete['new_GAN_fits']==complete['actual_refits']==0
    assert complete['maximum_numeric_date']=='2021-02-21'
    assert not complete['old_internal_validation_read'] and not complete['outer_evaluation']
    assert not complete['final_problem_solved'] and not complete['adopted']
    protocol=js(OUT/'protocol_before_training.json')['protocol']
    assert protocol['primary']=='P65_softphysics' and protocol['seeds']==SEEDS and protocol['arms']==ARMS
    assert protocol['folds']==[list(row) for row in FOLDS] and protocol['gap_days']==7
    assert protocol['numeric_cap']=='2021-02-21' and protocol['no_old_internal_validation'] and protocol['no_outer_evaluation']
    prepared=js(OUT/'prepared.json')
    assert prepared['completed'] and prepared['actual_new_fits']==0 and prepared['planned_lowdim_models']==6
    assert prepared['cached_control_models']==18 and prepared['protocol_sha256']==sha(OUT/'protocol_before_training.json')
    # The actual human clarification is frozen by the parent study's source manifest.
    confirmation=js(OLD/'human_task_confirmation.json')
    assert confirmation['answer']=='当天浓度估计，先改善现有实验' and confirmation['same_day_current_neighbour_control_now_in_scope']
    a,names,splits=feature_setup();models,aliases,baseline_details=baseline_checks(a,splits)
    assert aliases=={'2018':True,'2019':False,'2020':False}
    actual_metrics=normalize_fold(csv(OUT/'fold_metrics.csv'))
    actual_events=normalize_fold(csv(OUT/'event_metrics.csv'))
    checks=[];frames=[];metrics=[];events=[];detection=[];inventory_rows=[]
    for seed in SEEDS:
        worker=OUT/f'worker_seed_{seed}'
        finished=js(worker/'complete.json')
        assert finished['completed'] and finished['seed']==seed and finished['actual_new_tree_fits']==8
        assert finished['reused_control_models']==6 and finished['P_tree_aliases']==1 and finished['new_lowdim_models']==0
        assert js(worker/'started.json')['protocol_sha256']==sha(OUT/'protocol_before_training.json')
        progress=[json.loads(line) for line in track(worker/'progress.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        started=[r for r in progress if r['event']=='tree_fit_started'];done=[r for r in progress if r['event']=='tree_fit_completed']
        expected={(f,arm) for f,_,_ in FOLDS for arm in NEW if not (arm=='P65_softphysics' and aliases[f])}
        assert len(started)==len(done)==len(expected)==8
        assert {(r['fold'],r['arm']) for r in started}=={(r['fold'],r['arm']) for r in done}==expected
        assert all(r['seed']==seed and r['features']==65 and r['rows']==len(splits[r['fold']]['shared_train_rows']) for r in started)
        assert min(datetime.fromisoformat(r['time']) for r in started)>datetime.fromisoformat(js(OUT/'baselines_complete.json')['time'])
        for fold,_,_ in FOLDS:
            split=splits[fold];vi=split['evaluation_days']
            for arm in ARMS:
                check,frame=tree_check(seed,fold,arm,a,names,split,models,aliases,protocol);checks.append(check)
                m,ee=metrics_oracle.scores(a['dates'][vi],a['y'][vi,0],a['X'][vi,0,20],frame.predicted_pm25.to_numpy(float))
                selected=actual_metrics[actual_metrics.seed.eq(seed)&actual_metrics.fold.eq(fold)&actual_metrics.arm.eq(arm)]
                assert len(selected)==1
                # The independent scorer additionally exposes these diagnostics;
                # n/mae remain present under the runner's public field names.
                independent_only={'n_all','mae_all','bias_all'}
                assert set(m)-set(selected.columns)==independent_only
                assert set(selected.columns)-set(m)=={'seed','fold','arm'}
                assert m['n_all']==m['n'];close(m['mae_all'],m['mae'],1e-12,1e-12)
                for key,value in m.items():
                    if key in selected.columns:field_error(selected.iloc[0][key],value)
                metrics.append(dict(seed=seed,fold=fold,arm=arm,**m))
                observed=actual_events[actual_events.seed.eq(seed)&actual_events.fold.eq(fold)&actual_events.arm.eq(arm)].sort_values('event_id')
                assert len(observed)==len(ee)
                for (_,row),expected_event in zip(observed.iterrows(),ee):
                    for key,value in expected_event.items():field_error(row[key],value)
                    events.append(dict(seed=seed,fold=fold,arm=arm,**expected_event))
                daily=shared.preceding.daily_confusion(a['y'][vi,0],frame.predicted_pm25.to_numpy(float),fold,arm)
                daily.update(seed=seed,reused=arm in CACHED,aliased=arm=='P65_softphysics' and aliases[fold]);detection.append(daily)
                frame['seed'],frame['fold'],frame['arm']=seed,fold,arm;frames.append(frame)
                inventory_rows.append(dict(seed=seed,fold=fold,arm=arm,actual_new_tree_fits=check['actual_new_tree_fits'],
                                           cached_control=arm in CACHED,aliased=arm=='P65_softphysics' and aliases[fold]))
            # New arms differ only in the training target and its matching decoder.
            fits={arm:bank(OUT/f'fits/seed_{seed}/fold_{fold}/{arm}/fit_arrays.npz') for arm in NEW}
            for arm in NEW[1:]:
                for key in ['X','absolute_y','spatial_base','weight','row_ids','feature_names']:
                    np.testing.assert_array_equal(fits[NEW[0]][key],fits[arm][key])
    assert len(checks)==len(actual_metrics)==45 and len(events)==len(actual_events)==810
    expected_daily=pd.concat(frames,ignore_index=True)
    actual_daily=normalize_fold(csv(OUT/'all_daily_predictions.csv'));frames_equal(actual_daily,expected_daily)
    assert len(actual_daily)==16335 and actual_daily.groupby(['seed','arm']).size().eq(1089).all()
    assert actual_events.policy.eq('fixed1200').all()
    pools={};pool_rows=[];actual_pool=csv(OUT/'pooled_metrics.csv');assert len(actual_pool)==15
    for seed in SEEDS:
        for arm in ARMS:
            ff=expected_daily[expected_daily.seed.eq(seed)&expected_daily.arm.eq(arm)]
            ee=[r for r in events if r['seed']==seed and r['arm']==arm]
            mm=[r for r in metrics if r['seed']==seed and r['arm']==arm]
            summary=independent_pool(ff,ee,mm);assert summary['n']==1089 and summary['n_observed_events']==54
            selected=actual_pool[actual_pool.seed.eq(seed)&actual_pool.arm.eq(arm)];assert len(selected)==1
            for key,value in summary.items():field_error(selected.iloc[0][key],value)
            pools[(seed,arm)]=summary;pool_rows.append(dict(seed=seed,arm=arm,**summary))
    means=pd.DataFrame(pool_rows).groupby('arm',sort=False).mean(numeric_only=True).drop(columns='seed')
    actual_means=csv(OUT/'three_seed_means.csv').set_index('arm');assert list(means.index)==list(actual_means.index)
    for arm in ARMS:
        for key in means.columns:field_error(actual_means.loc[arm,key],means.loc[arm,key])
    secondary=[]
    for seed in SEEDS:
        for left,right,label in [('R59_shared_residual','B65_new_chem','new_chemistry'),('B65_new_chem','U65_learned_base','learned_baseline'),
                                  ('U65_learned_base','P65_softphysics','soft_proxy_prior'),('R59_shared_residual','P65_softphysics','full_primary_vs_old_residual')]:
            row=dict(seed=seed,left=left,right=right,contrast=label)
            for key in ['rmse_all','rmse_high','rmse_clean','weighted_timing_cost','n_missed_events','n_false_predicted_events']:
                row[key]=float(pools[(seed,right)][key]-pools[(seed,left)][key])
            secondary.append(row)
    saved_secondary=csv(OUT/'secondary_comparisons.csv');assert len(saved_secondary)==len(secondary)==12
    for (_,row),expected in zip(saved_secondary.iterrows(),secondary):
        assert set(row.index)==set(expected)
        for key,value in expected.items():field_error(row[key],value)
    passed,repaired=primary_gate(metrics,pools,js(OUT/'screening_decision.json'))
    assert complete['primary_passed_all_three']==passed and complete['training_screen_repaired']==repaired
    inventory=normalize_fold(csv(OUT/'fit_inventory.csv'));expected_inventory=pd.DataFrame(inventory_rows)
    frames_equal(inventory,expected_inventory)
    assert len(inventory)==45 and inventory.actual_new_tree_fits.sum()==24 and inventory.cached_control.sum()==18 and inventory.aliased.sum()==3
    assert inventory.groupby('seed').actual_new_tree_fits.sum().to_dict()=={42:8,2026:8,3407:8}
    for seed in SEEDS:
        worker=OUT/f'worker_seed_{seed}'
        for filename,combined in [('fold_metrics.csv',actual_metrics),('event_metrics.csv',actual_events),
                                  ('daily_predictions.csv',actual_daily),('fit_inventory.csv',inventory)]:
            individual=normalize_fold(csv(worker/filename));part=combined[combined.seed.eq(seed)].reset_index(drop=True)
            frames_equal(individual,part)
    source_checks()
    legacy=js(OUT/'legacy_protection_hashes.json')
    for p,h in legacy.items():assert sha(track(p))==h,p
    # The manifest itself is frozen; do not reopen any of its older data files.
    assert str((OLD/'legacy_protection_hashes.json').resolve()) in legacy
    for filename in ['audit_shared_spatial_20261019.py','audit_spatial_information_20261018.py','audit_peak_window_timing_20261018.py',
                     'audit_seasonal_pilot_20261017.py','check_chemistry_baseline_math_20261019.py']:track(ROOT/filename)
    pd.DataFrame(events).to_csv(REVIEW/'independent_event_metrics.csv',index=False)
    pd.DataFrame(metrics).to_csv(REVIEW/'independent_fold_metrics.csv',index=False)
    pd.DataFrame(detection).to_csv(REVIEW/'independent_daily_detection.csv',index=False)
    pd.DataFrame(pool_rows).to_csv(REVIEW/'independent_pooled_metrics.csv',index=False)
    pd.DataFrame(secondary).to_csv(REVIEW/'independent_secondary_comparisons.csv',index=False)
    result=dict(verified=True,time=datetime.now(timezone(timedelta(hours=8))).isoformat(),actual_new_tree_fits=24,
        logical_new_tree_arms=27,cached_control_models=18,P_tree_aliases=3,actual_lowdim_model_fits=6,
        candidate_linear_systems_verified=27,new_GAN_fits=0,audit_fits=0,audit_linear_systems_solved=0,actual_refits=0,
        maximum_numeric_date='2021-02-21',old_internal_validation_read=False,outer_evaluation=False,original_workbooks_opened=0,
        same_day_task_human_confirmed=True,all65_features_bitwise_rebuilt=True,target_current_dependency_tests=3,
        own_current_target_excluded_from_own_inference_row=True,negative_absolute_labels_excluded=[1,2,2],
        negative_residual_labels_retained=True,training_only_scalers_objectives_gradients_aliases_verified=True,
        date_major_global_folds_seven_day_gap_verified=True,baseline_seed_replications=0,
        in_sample_baseline_decomposition_not_OOF_stacking=True,soft_signs_not_final_prediction_guarantee=True,
        identical_newarm_X_rows_weights=True,cached_control_all7files_byte_identical=True,
        aliased_P_all6files_byte_identical=True,JSON_models_checked=45,JSON_trees_evaluated=54000,
        max_JSON_forward_error=max(c['max_JSON_forward_error'] for c in checks),greedy_tree_training_replayed=False,
        fixed1200_no_eval_earlystop_besttree_verified=True,daily_rows=16335,event_rows=810,
        per_seed_arm_evaluation_days=1089,per_seed_arm_observed_events=54,fold_metrics=45,pooled_rows=15,three_seed_means=5,
        secondary_comparisons=12,all_metrics_events_pools_secondary_differences_and_gates_recomputed=True,
        sole_primary_gate_against_L56=True,R59_direct_contrast_secondary_only=True,primary_passed_all_three=passed,
        independent_scorer_extra_field_contract_repair_disclosed=True,
        training_screen_repaired=repaired,final_problem_solved=False,adopted=False,
        repeated_training_folds_not_blind_evidence=True,CTGAN_upstream_fit_scope_unverified=True,
        actual_daily_release_times_unverified=True,RI_MDA8_proxy_not_chemical_conservation=True,
        immediate_shared_output_files_unchanged=len(legacy),grandparent_manifest_frozen_without_reopening_later_data=True,
        sources_verified=len(SOURCES),baseline_checks=baseline_details,model_checks=checks)
    write(REVIEW/'source_hashes.json',SOURCES);write(REVIEW/'integrity_audit.json',result)
    receipt={k:v for k,v in result.items() if k not in ['baseline_checks','model_checks']}
    receipt.update(auditor_sha256=sha(__file__),integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group()
    group.add_argument('--features',action='store_true');group.add_argument('--baselines',action='store_true');group.add_argument('--audit',action='store_true');args=parser.parse_args()
    if args.features:audit_features()
    elif args.baselines:audit_baselines()
    else:audit_final()
