"""Independent zero-fit audit: process features change only the phase score.

No experimental runner is imported and no estimator is fitted. The earlier
independent audit supplies only generic hash, source-data and arithmetic
helpers; all 12 process inputs, new training labels, policies and selection
are reconstructed here independently.
"""
from pathlib import Path
import ast
import json
import traceback

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
import joblib
from threadpoolctl import threadpool_limits
import audit_rise_amplitude_20261015 as core

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/process_phase_20261015'
PRIOR=ROOT/'outputs/rise_amplitude_20261015'
OLD=ROOT/'outputs/class_consistency_20261013'
HIGH=ROOT/'outputs/high_concentration_optimization_20261014'
BASE=list(core.NAMES)
PROCESS=['PM25_change1','PM25_change_mean3','DI_lag1','log_DI_ratio1',
    'NO2_lag1','NO2_change1','RI_change1','BLH_change1','RH_change1',
    'TP_past_sum3','doy_sin','doy_cos']
NAMES=BASE+PROCESS
EXISTING=['original_hgb','phase_mse','rise_q75','rise_fast4']
NEW=['q75_process_phase','old_phase_guarded','process_guarded']
CANDIDATES=EXISTING[1:]+NEW
FIXED=EXISTING+NEW
OBJECTIVES=FIXED+['training_selected']
GATE=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=20,
    l2_regularization=1.,early_stopping=False)
SOURCES={}
core.SOURCES=SOURCES
sha=core.sha
tracked=core.tracked
read=core.read
csv=core.csv
load=core.load
same=core.same
array_sha=core.array_sha
semantic_hash=core.semantic_hash
check_numbers=core.check_numbers


def frame38(frame,data,ids):
    ids=np.asarray(ids)
    # This checks actual day alignment and all six strictly past PM fields.
    frame=core.independent_frame(frame,data,ids)
    lag=data.iloc[ids-1].reset_index(drop=True)
    frame['PM25_change1']=frame.PM25_lag1-frame.PM25_lag2
    frame['PM25_change_mean3']=frame.PM25_lag1-frame.PM25_past_mean3
    frame['DI_lag1']=lag.DI.to_numpy(float)
    frame['log_DI_ratio1']=np.log1p(frame.DI.to_numpy(float))-np.log1p(lag.DI.to_numpy(float))
    frame['NO2_lag1']=lag.NO2.to_numpy(float)
    frame['NO2_change1']=frame.NO2.to_numpy(float)-lag.NO2.to_numpy(float)
    frame['RI_change1']=frame.RI_proxy.to_numpy(float)-lag.RI_proxy.to_numpy(float)
    frame['BLH_change1']=frame.BLH.to_numpy(float)-lag.BLH.to_numpy(float)
    frame['RH_change1']=frame.RH.to_numpy(float)-lag.RH.to_numpy(float)
    frame['TP_past_sum3']=data.TP.shift(1).rolling(3,min_periods=3).sum().iloc[ids].to_numpy(float)
    day=data.date.iloc[ids].dt.dayofyear.to_numpy(float)
    frame['doy_sin']=np.sin(2*np.pi*day/365.25)
    frame['doy_cos']=np.cos(2*np.pi*day/365.25)
    assert np.isfinite(frame[NAMES].to_numpy(float)).all() and 'PM25' not in NAMES
    return frame


def input_file(path,expected,data,generated=False):
    core.check_input_file(path,expected,data,is_generated=generated)
    stored=csv(path)
    # Process fields are float64 even when the generated endpoints are float32.
    for name in PROCESS:same(stored[name],expected[name],0.)


def arrays(real,extra):
    frame=real if extra is None else pd.concat([real,extra],ignore_index=True)
    x=frame[NAMES].to_numpy(float);y=frame.PM25.to_numpy(float)
    label=(y>frame.PM25_lag1.to_numpy(float)).astype(int)
    raw=np.where(real.PM25.to_numpy(float)>75,8.,1.)
    w=np.r_[raw/raw.mean(),np.full(len(frame)-len(real),.25)]
    same(w[:len(real)].sum(),len(real))
    return frame,x,y,label,w


def bins(model,x):
    assert len(model._bin_mapper.bin_thresholds_)==38
    maximum=0.
    for column,stored in zip(x.T,model._bin_mapper.bin_thresholds_):
        column=np.sort(column);distinct=np.unique(column).astype(np.float64)
        if len(distinct)<=model.max_bins:expected=(distinct[:-1]+distinct[1:])*.5
        else:expected=np.percentile(column,np.linspace(0,100,num=model.max_bins+1)[1:-1],method='midpoint').astype(np.float64)
        maximum=max(maximum,same(stored,expected,0.))
    return maximum


def check_classifier(folder,classifier,real,frame,x,y,label,w,seed,cutoff,reference,stage,key):
    audit=read(folder/'training_audit.json')
    assert audit['stage']==stage and audit['key']==key and audit['fit_seed']==seed and audit['train_end']==cutoff
    assert audit['parameters']==dict(GATE,random_state=seed)
    assert audit['feature_names']==NAMES and audit['original_expert_names']==BASE
    check_numbers(dict(n_real=len(real),n_generated=len(frame)-len(real),n_rise=int(label.sum()),
        n_nonrise=int((label==0).sum()),real_weight_sum=float(w[:len(real)].sum()),
        generated_weight_sum=float(w[len(real):].sum())),audit,0.)
    for name,values in [('full_x38',x),('original_x26',x[:,:26]),('current_y',y),
        ('phase_labels',label),('sample_weight',w),('context_id',frame.context_id.to_numpy(int))]:
        assert audit[name+'_sha256']==array_sha(values),(folder,name)
    assert audit['original_phase_classifier_hash']==joblib.hash(reference.phase_tail.classifier)
    for name,member in [('frozen_rise_q75_hash',reference.phase_tail.rise),
        ('frozen_nonrise_hash',reference.phase_tail.nonrise),('frozen_base_hash',reference.original.base),
        ('frozen_pollution_gate_hash',reference.original.gate)]:assert audit[name]==joblib.hash(member)
    assert frame.context_date.le(cutoff).all()
    saved=load(folder/'classifier.joblib')
    assert semantic_hash(saved)==semantic_hash(classifier)
    assert type(classifier) is HistGradientBoostingClassifier
    for name,value in dict(GATE,random_state=seed).items():assert classifier.get_params(deep=False)[name]==value
    assert classifier.n_features_in_==38 and classifier.n_iter_==200 and len(classifier._predictors)==200
    assert not classifier.do_early_stopping_ and not classifier.warm_start
    same(classifier.classes_,[0,1],0.)
    probability=float(np.average(label,weights=w));baseline=float(np.log(probability/(1-probability)))
    baseline_error=same(classifier._baseline_prediction.ravel()[0],baseline,1e-14)
    bin_error=bins(classifier,x)
    old=reference.phase_tail.classifier
    assert old.n_features_in_==26 and old.random_state==seed
    for oldb,newb in zip(old._bin_mapper.bin_thresholds_,classifier._bin_mapper.bin_thresholds_[:26]):same(oldb,newb,0.)
    leaf_error,leaves=core.check_first_five_newton_steps(classifier,x,label,w,'classifier')
    return dict(stage=stage,key=key,fit_seed=seed,n_train=len(frame),n_real=len(real),n_generated=len(frame)-len(real),
        X38_y_labels_weights_context_hashes_exact=True,all38_numpy_bin_threshold_max_error=bin_error,
        original26_bin_thresholds_unchanged=True,weighted_logit_baseline_max_error=baseline_error,
        first5_Newton_leaf_max_error=leaf_error,first5_verified_leaves=leaves)


def original_details(control,x):
    old=control.original;lag=x[:,BASE.index('PM25_lag1')]
    base=old.base.predict(x);old_tail=old.tail.predict(x)
    if old.spec['mode']=='gate':gate=old.gate.predict_proba(x)[:,1];fraction=gate**old.spec['power']
    else:
        assert old.spec['mode']=='blend';gate=np.zeros(len(x));fraction=np.full(len(x),old.spec['alpha'])
    original=base+fraction*(old_tail-base)
    if control.mode=='original_hgb':
        details=dict(tail_prediction=old_tail,raw_tail_prediction=old_tail,tail_floor_applied=np.zeros(len(x),bool));p=original
        assert control.phase_tail is None
    else:
        tail=control.phase_tail
        assert tail.lag_index==BASE.index('PM25_lag1')
        probability=tail.classifier.predict_proba(x)[:,1]
        raw_rise=tail.rise.predict(x);raw_fall=tail.nonrise.predict(x)
        rise=np.maximum(0.,raw_rise);fall=np.clip(raw_fall,0.,lag)
        raw=lag+probability*raw_rise-(1-probability)*raw_fall
        mixed=lag+probability*rise-(1-probability)*fall
        details=dict(tail_prediction=np.maximum(0.,mixed),raw_tail_prediction=raw,
            rise_probability=probability,raw_rise_magnitude=raw_rise,raw_nonrise_magnitude=raw_fall,
            phase_class_prediction=probability>=.5,predicted_tail_increment=mixed-lag,
            rise_magnitude=rise,nonrise_magnitude=fall,rise_floor_applied=raw_rise<0,
            nonrise_floor_applied=raw_fall<0,nonrise_upper_applied=raw_fall>lag,tail_floor_applied=mixed<0)
        p=base+fraction*(details['tail_prediction']-base)
    details.update(predicted_pm25=p,original_prediction=original,base_prediction=base,
        gate_probability=gate,mixing_fraction=fraction)
    actual=control.predict_details(x);assert set(actual)==set(details)
    for name,value in details.items():same(actual[name],value,0.)
    return details


def controls_at(parent,frame,spec):
    controls={};paths={};x=frame[BASE].to_numpy(float)
    for mode in EXISTING:
        path=parent/mode/'predictor.joblib';control=load(path)['model']
        assert control.feature_names==BASE and control.mode==mode and control.spec==spec
        stored=csv(path.parent/'predictions.csv')
        same(stored.date,frame.context_date,0.);same(stored.observed_pm25,frame.PM25,0.)
        d=original_details(control,x);same(control.predict(x),stored.predicted_pm25,0.)
        for name,value in d.items():same(stored[name],value,0.)
        controls[mode]=control;paths[mode]=str(path)
    # Every inherited q75/fast4 policy preserves the exact original and all
    # experts other than its own previously trained rising-magnitude estimator.
    original_state=semantic_hash(controls['original_hgb'].original)
    for mode in EXISTING[1:]:
        assert semantic_hash(controls[mode].original)==original_state
        for member in ['classifier','nonrise']:
            assert semantic_hash(getattr(controls[mode].phase_tail,member))==semantic_hash(getattr(controls['rise_q75'].phase_tail,member))
    return controls,paths


def prediction(folder,frame,controls,classifier,mode):
    blob=load(folder/'predictor.joblib');model=blob['model']
    assert model.feature_names==blob['feature_names']==NAMES and model.base_names==blob['base_gate_expert_names']==BASE
    assert model.mode==blob['mode']==mode and blob['task']=='same_day' and blob['exploratory'] and not blob['formally_adopted']
    ref=controls[mode] if mode in EXISTING else controls['rise_q75']
    assert semantic_hash(model.reference)==semantic_hash(ref)
    if mode in ['q75_process_phase','process_guarded']:assert semantic_hash(model.classifier)==semantic_hash(classifier)
    else:assert model.classifier is None
    x=frame[NAMES].to_numpy(float);x26=x[:,:26];d=original_details(ref,x26)
    endpoint=None
    if mode in NEW:
        oldp=d['rise_probability'].copy();oldq=d['predicted_pm25'].copy()
        p=oldp if mode=='old_phase_guarded' else classifier.predict_proba(x)[:,1]
        assert (p>=0).all() and (p<=1).all()
        lag=x26[:,BASE.index('PM25_lag1')];up=d['rise_magnitude'];down=d['nonrise_magnitude']
        raw=lag+p*d['raw_rise_magnitude']-(1-p)*d['raw_nonrise_magnitude']
        phase_tail=np.maximum(0.,lag+p*up-(1-p)*down)
        q=d['base_prediction']+d['mixing_fraction']*(phase_tail-d['base_prediction'])
        guarded=mode in ['old_phase_guarded','process_guarded'];weight=p if guarded else np.ones(len(x))
        original=d['original_prediction'];prediction=original+weight*(q-original) if guarded else q
        old_tail=ref.original.tail.predict(x26)
        effective_tail=old_tail+weight*(phase_tail-old_tail) if guarded else phase_tail
        effective_raw=old_tail+weight*(raw-old_tail) if guarded else raw
        d.update(predicted_pm25=prediction,tail_prediction=effective_tail,raw_tail_prediction=effective_raw,
            raw_phase_tail_prediction=raw,phase_tail_prediction=phase_tail,rise_probability=p,
            reference_rise_probability=oldp,reference_q75_prediction=oldq,phase_q75_prediction=q,
            correction_weight=weight,correction_before_shrink=q-original,correction_after_shrink=prediction-original,
            phase_class_prediction=p>=.5,predicted_tail_increment=effective_tail-lag,phase_predicted_increment=phase_tail-lag,
            tail_floor_applied=np.zeros(len(x),bool),phase_tail_floor_applied=(lag+p*up-(1-p)*down)<0,
            original_tail_prediction=old_tail)
        # Endpoints are model-support diagnostics, never physical caps or
        # validation-dependent clipping. The guarded policy also contains old.
        lo=d['base_prediction']+d['mixing_fraction']*(lag-down-d['base_prediction'])
        hi=d['base_prediction']+d['mixing_fraction']*(lag+up-d['base_prediction'])
        assert (q>=lo-1e-10).all() and (q<=hi+1e-10).all()
        if guarded:
            assert (prediction>=np.minimum(lo,original)-1e-10).all()
            assert (prediction<=np.maximum(hi,original)+1e-10).all()
            same(prediction-original,weight*(q-original),1e-13)
        peak=int(np.argmax(frame.PM25.to_numpy(float)))
        endpoint=dict(mode=mode,date=frame.context_date.iloc[peak],observed=float(frame.PM25.iloc[peak]),
            original=float(original[peak]),score=float(p[peak]),prediction=float(prediction[peak]),
            fixed_expert_lower=float(lo[peak]),fixed_expert_upper=float(hi[peak]),
            prediction_bound_upper=float(max(hi[peak],original[peak])) if guarded else float(hi[peak]),
            signed_negative_corrections=int(((q-original)<0).sum()),bounds_are_not_physical_caps=True)
    state=semantic_hash(model);actual=model.predict_details(x)
    assert set(actual)==set(d);maximum=0.
    for name,value in d.items():maximum=max(maximum,same(actual[name],value,0.))
    maximum=max(maximum,same(model.predict(x),d['predicted_pm25'],0.));assert semantic_hash(model)==state
    saved=csv(folder/'predictions.csv');same(saved.date,frame.context_date,0.)
    same(saved.observed_pm25,frame.PM25,0.);same(saved.observed_lag1,frame.PM25_lag1,0.)
    for name,value in d.items():maximum=max(maximum,same(saved[name],value,0.))
    assert np.isfinite(d['predicted_pm25']).all() and (d['predicted_pm25']>=0).all()
    return d['predicted_pm25'],d,maximum,endpoint


def classifier_metrics(frame,p):
    truth=(frame.PM25.to_numpy(float)>frame.PM25_lag1.to_numpy(float)).astype(int);pred=p>=.5
    result=dict(n=len(truth),n_rise=int(truth.sum()),brier_natural=float(brier_score_loss(truth,p)),
        logloss_natural=float(log_loss(truth,p,labels=[0,1])),auc_natural=float(roc_auc_score(truth,p)),
        accuracy_threshold_0p5=float((pred==truth).mean()),true_positive=int((pred&(truth==1)).sum()),
        false_positive=int((pred&(truth==0)).sum()),true_negative=int((~pred&(truth==0)).sum()),false_negative=int((~pred&(truth==1)).sum()))
    y=frame.PM25.to_numpy(float)
    for name,mask in [('all_rise',truth==1),('all_nonrise',truth==0),('high_rise',(y>75)&(truth==1)),('high_nonrise',(y>75)&(truth==0))]:
        result['n_'+name]=int(mask.sum());result['mean_probability_'+name]=float(p[mask].mean()) if mask.any() else None
    return result


def run():
    assert (OUT/'experiment_complete.json').exists(),'Wait for completion'
    done=read(OUT/'experiment_complete.json');protocol=read(OUT/'protocol_before_fitting.json');frozen=read(OUT/'inner_selection_frozen.json')
    assert done['completed'] and done['actual_new_phase_classifier_fits']==25 and done['new_inner_classifier_fits']==4 and done['new_outer_classifier_fits']==21
    for name in ['actual_new_regressor_fits','new_GAN_fits','new_base_fits','new_pollution_gate_fits']:assert done[name]==0
    check_numbers(dict(inner_metric_rows=35,outer_prediction_rows=216,outer_bin_rows=1080,phase_rows=1296,
        inner_classifier_diagnostic_rows=10,outer_classifier_diagnostic_rows=54),done,0.)
    assert protocol['new_policies']==NEW and protocol['selectable_candidates']==CANDIDATES and protocol['fixed_methods']==FIXED
    assert protocol['raw_input_names']==protocol['new_phase_classifier_names']==NAMES and protocol['base_gate_amplitude_names']==BASE
    assert protocol['process_features']==PROCESS and protocol['classifier_parameters']==GATE
    assert protocol['expected_actual_fits']==dict(inner_phase_classifiers=4,outer_phase_classifiers=21,total_phase_classifiers=25,
        new_regressors=0,new_GAN=0,new_base=0,new_pollution_gate=0)
    assert protocol['expected_rows']==dict(inner=35,outer=216,bins=1080,posthoc_phase=1296,inner_classifier_diagnostics=10,outer_classifier_diagnostics=54)
    assert protocol['signed_corrections_retained'] and protocol['no_tuned_score_threshold_or_power']
    assert protocol['no_outer_selection'] and protocol['no_test_scoring'] and not protocol['old_incumbents_replaced']
    assert protocol['existing_controls_inherited'] and protocol['original_GAN_physics_AP_and_quotas_unchanged']
    assert protocol['current_observed_PM_phase_not_in_inference_inputs'] and protocol['no_upper_concentration_clamp']
    assert protocol['existing_validation_is_exploratory'] and protocol['arms']==['real_only','bootstrap','parent_epoch100'] and protocol['seeds']==[42,2026,3407]
    expected_folds={'main':['2022-02-28','2023-08-31',[2020,2021]],'historical_2020':['2020-02-29','2021-02-28',[2018,2019]],'historical_2021':['2021-02-28','2022-02-28',[2019,2020]]}
    assert protocol['folds']==expected_folds
    check_numbers(dict(max_high_ratio=1.05,mean_high_ratio=.98,max_all_ratio=1.05,max_clean_ratio=1.10,
        mean_absolute_bias_ratio=.95,near_zero_abs_bias_threshold=1.),protocol['guards'],0.)
    assert frozen['no_outer_data_used'] and frozen['protocol_sha256']==sha(OUT/'protocol_before_fitting.json') and frozen['inner_metrics_sha256']==sha(OUT/'inner_metrics.csv')
    before=read(OUT/'source_integrity_before.json');after=read(OUT/'source_integrity_after.json');assert after['unchanged']
    for path,digest in before.items():assert after['source_sha256'][path]==digest
    for path,digest in after['source_sha256'].items():assert sha(tracked(path))==digest,path
    for path in (OUT/'code_snapshot').iterdir():assert sha(tracked(path))==sha(ROOT/path.name)==before[str((ROOT/path.name).resolve())]
    tree=ast.parse(tracked(ROOT/'process_phase_models.py').read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):assert node.func.attr!='fit'
    tracked(__file__);tracked(ROOT/'audit_rise_amplitude_20261015.py')
    specs={f:r['environment_history_26']['guarded']['spec'] for f,r in read(HIGH/'inner_selection_frozen.json')['decisions'].items()}
    assert specs==protocol['frozen_specs']
    fits=csv(OUT/'fit_counts.csv');assert len(fits)==25 and fits.actual_new_classifier_fits.eq(1).all()
    assert fits.stage.eq('inner').sum()==4 and fits.stage.eq('outer').sum()==21 and fits.seconds.ge(0).all()
    assert len(fits[['stage','key']].drop_duplicates())==25
    inner=csv(OUT/'inner_metrics.csv');diag=csv(OUT/'inner_classifier_diagnostics.csv');pairings=read(OUT/'inner_pairing_audits.json');summaries=read(OUT/'inner_candidate_summaries.json')
    assert len(inner)==35 and len(diag)==10 and len(pairings)==5 and len(summaries)==18
    needed={}
    for fold,(_,_,years) in protocol['folds'].items():
        for year in years:needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
    data=core.load_data('2022-02-28');imap={};fit_checks=[];protection=[];bounds=[]
    prediction_error=metric_error=bin_error=phase_error=classifier_diag_error=0.
    for year,routes in sorted(needed.items()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1);cutoff=str((start-pd.Timedelta(days=1)).date())
        r0=data.iloc[7:].loc[data.iloc[7:].date.lt(start)];v0=data.loc[data.date.between(start,end)]
        real=frame38(r0,data,r0.index.to_numpy(int));val=frame38(v0,data,v0.index.to_numpy(int));folder=OUT/'inner'/f'year_{year}'
        input_file(folder/'real_training_inputs.csv',real,data);input_file(folder/'validation_inputs.csv',val,data)
        frame,x,y,label,w=arrays(real,None);classifier=load(folder/'fitted_classifier/classifier.joblib');first=None
        for sid,spec in routes.items():
            parent=PRIOR/'inner'/f'year_{year}'/sid;controls,paths=controls_at(parent,val,spec)
            pairing=next(p for p in pairings if p['year']==year and p['spec_id']==sid)
            assert pairing==dict(year=year,spec_id=sid,source_models=paths,shared_same_year_classifier=True)
            if first is None:first=controls['rise_q75']
            for mode in FIXED:
                p,d,error,bound=prediction(folder/sid/mode,val,controls,classifier,mode);prediction_error=max(prediction_error,error)
                row=inner.loc[inner.year.eq(year)&inner.spec_id.eq(sid)&inner.candidate.eq(mode)];assert len(row)==1;row=row.iloc[0]
                assert row.train_end==cutoff and row.n_train==len(real)
                mm=core.metrics(val.PM25.to_numpy(float),p);metric_error=max(metric_error,check_numbers({k:v for k,v in mm.items() if k in row},row));imap[(year,sid,mode)]=mm
                protection.append(dict(stage='inner',year=year,spec_id=sid,mode=mode,**{k:int(v.sum()) for k,v in d.items() if k.endswith('_applied')}))
                if bound:bounds.append(dict(stage='inner',year=year,spec_id=sid,**bound))
            for variant,prob in [('history26',controls['rise_q75'].phase_tail.classifier.predict_proba(val[BASE].to_numpy(float))[:,1]),('process38',classifier.predict_proba(val[NAMES].to_numpy(float))[:,1])]:
                row=diag.loc[diag.year.eq(year)&diag.spec_id.eq(sid)&diag.classifier_variant.eq(variant)];assert len(row)==1
                classifier_diag_error=max(classifier_diag_error,check_numbers(classifier_metrics(val,prob),row.iloc[0]))
        fit_checks.append(check_classifier(folder/'fitted_classifier',classifier,real,frame,x,y,label,w,42,cutoff,first,'inner',f'year_{year}'))
    # Rebuild all 18 guard evaluations before opening any outer scores.
    decisions=[]
    for fold,(_,_,years) in protocol['folds'].items():
        sid=specs[fold]['id'];comparisons=[]
        for candidate in CANDIDATES:
            outcomes=[]
            for year in years:
                old,new=[imap[(year,sid,m)] for m in ['original_hgb',candidate]];ob,nb=abs(old['bias_high']),abs(new['bias_high'])
                outcomes.append(dict(year=year,high_ratio=new['rmse_high']/old['rmse_high'],overall_ratio=new['rmse_all']/old['rmse_all'],
                    clean_ratio=new['rmse_clean']/old['rmse_clean'],abs_bias_ratio=nb/ob if ob>=1 else None,near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True))
            mh=float(np.mean([r['high_ratio'] for r in outcomes]));ma=float(np.mean([r['overall_ratio'] for r in outcomes]));relative=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None];mb=float(np.mean(relative)) if relative else 1.
            eligible=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98 and max(r['overall_ratio'] for r in outcomes)<=1.05
                and max(r['clean_ratio'] for r in outcomes)<=1.10 and (mb<=.95 if relative else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            record=dict(fold=fold,candidate=candidate,outcomes=outcomes,inner_years=years,mean_high_ratio=mh,
                mean_abs_bias_ratio=mb,mean_overall_ratio=ma,eligible=eligible,score=.6*mh+.3*mb+.1*ma)
            assert record==next(r for r in summaries if r['fold']==fold and r['candidate']==candidate);comparisons.append(record)
        valid=[r for r in comparisons if r['eligible']];selected=min(valid,key=lambda r:(r['score'],r['candidate']))['candidate'] if valid else 'original_hgb'
        assert frozen['decisions'][fold]==dict(selected_candidate=selected,spec=specs[fold],inner_years=years,fallback=not bool(valid),comparisons=comparisons)
        decisions.append(dict(fold=fold,selected=selected,comparisons=comparisons))
    data=core.load_data('2023-08-31');outer=csv(OUT/'validation_metrics.csv');bins_table=csv(OUT/'concentration_bin_metrics.csv')
    phases=csv(OUT/'phase_metrics.csv');diag=csv(OUT/'classifier_diagnostics.csv');pairings=read(OUT/'outer_pairing_audits.json')
    assert len(outer)==216 and len(bins_table)==1080 and len(phases)==1296 and len(diag)==54 and len(pairings)==27
    bundles=aliases=0;qualities=[];model_checks=[]
    for fold,(cutoff,val_end,_) in protocol['folds'].items():
        folder=OUT/f'fold_{fold}';inventory=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv');ids=inventory.endpoint_id.to_numpy(int)
        real=frame38(data.iloc[ids],data,ids);v0=data.loc[data.date.gt(cutoff)&data.date.le(val_end)];val=frame38(v0,data,v0.index.to_numpy(int))
        input_file(folder/'real_training_inputs.csv',real,data);input_file(folder/'validation_inputs.csv',val,data)
        quota=read(OLD/f'fold_{fold}/quota_capped_inverse.json');prep=read(OLD/f'fold_{fold}/fold_preprocessing.json');centers=csv(OLD/f'fold_{fold}/cluster_centers.csv')
        yv=val.PM25.to_numpy(float);selected=frozen['decisions'][fold]['selected_candidate'];real_classifier=None
        for seed in protocol['seeds']:
            for arm in protocol['arms']:
                dest=folder/f'seed_{seed}'/arm;controls,paths=controls_at(PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm,val,specs[fold])
                reference=controls['rise_q75'];extra=core.generated(data,fold,seed,arm,cutoff)
                if extra is not None:
                    extra=frame38(extra,data,extra.context_id.to_numpy(int));input_file(dest/'generated_training.csv',extra,data,generated=arm=='parent_epoch100')
                    if arm=='parent_epoch100':
                        quality=core.physical_quality(extra,data.loc[data.date.le(cutoff)],quota['total']);check_numbers(quality,read(dest/'generator_quality.json'));assert quality['passed']
                        same(core.classify(extra,prep['selection']['selected'],centers,prep['clustering']),extra.assigned_cluster.to_numpy(int),0.)
                        counts=np.bincount(extra.requested_cluster.to_numpy(int),minlength=len(quota['quotas']));same(counts,np.asarray(quota['quotas']),0.)
                        assert (counts<=3*np.asarray(quota['ap_counts'])).all();qualities.append(dict(fold=fold,seed=seed,AP_exact=True,quotas_exact=True,**quality))
                frame,x,y,label,w=arrays(real,extra);reused=arm=='real_only' and seed!=42;fit_seed=int(reference.phase_tail.classifier.random_state)
                pairing=next(r for r in pairings if r['fold']==fold and r['seed']==seed and r['arm']==arm)
                assert pairing==dict(fold=fold,seed=seed,arm=arm,source_models=paths,actual_new_classifier_fits=0 if reused else 1,
                    fit_seed=fit_seed,cache_reused=reused,n_real=len(real),n_generated=len(frame)-len(real),
                    x38_sha256=array_sha(x),phase_labels_sha256=array_sha(label),weights_sha256=array_sha(w))
                if reused:
                    assert not (dest/'fitted_classifier').exists();classifier=real_classifier;aliases+=1
                else:
                    classifier=load(dest/'fitted_classifier/classifier.joblib');bundles+=1
                    fit_checks.append(check_classifier(dest/'fitted_classifier',classifier,real,frame,x,y,label,w,fit_seed,cutoff,reference,'outer',f'{fold}/{seed}/{arm}'))
                    if arm=='real_only':real_classifier=classifier
                predictions={}
                for objective in OBJECTIVES:
                    mode=selected if objective=='training_selected' else objective
                    p,d,error,bound=prediction(dest/objective,val,controls,classifier,mode);prediction_error=max(prediction_error,error);predictions[objective]=p
                    row=outer.loc[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)&outer.objective.eq(objective)];assert len(row)==1;row=row.iloc[0]
                    assert row.selected_candidate==selected and row.n_real==len(real) and row.n_generated==len(frame)-len(real)
                    mm=core.metrics(yv,p);metric_error=max(metric_error,check_numbers({k:v for k,v in mm.items() if k in row},row))
                    peak=int(np.argmax(yv));maximum=int(np.argmax(p));assert row.peak_date==val.context_date.iloc[peak] and row.maximum_prediction_date==val.context_date.iloc[maximum]
                    check_numbers(dict(peak_observed=yv[peak],peak_prediction=p[peak],maximum_prediction=p[maximum],observed_at_maximum_prediction=yv[maximum]),row,0.)
                    if objective!='training_selected':
                        protection.append(dict(stage='outer',fold=fold,seed=seed,arm=arm,mode=mode,**{k:int(v.sum()) for k,v in d.items() if k.endswith('_applied')}))
                        if bound:bounds.append(dict(stage='outer',fold=fold,seed=seed,arm=arm,**bound))
                    br=bins_table.loc[bins_table.fold.eq(fold)&bins_table.seed.eq(seed)&bins_table.arm.eq(arm)&bins_table.objective.eq(objective)];assert len(br)==5
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(yv>lo)&(yv<=hi);e=p[mask]-yv[mask];r=br.loc[br.bin_index.eq(index)];assert len(r)==1
                        bin_error=max(bin_error,check_numbers(dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,bias=float(e.mean()) if len(e) else None),r.iloc[0]))
                    pr=phases.loc[phases.fold.eq(fold)&phases.seed.eq(seed)&phases.arm.eq(arm)&phases.objective.eq(objective)];assert len(pr)==6;change=yv-val.PM25_lag1.to_numpy(float)
                    for phase,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(yv),bool)),('high',yv>75)]:
                            mask=pmask&bmask;e=p[mask]-yv[mask];r=pr.loc[pr.phase.eq(phase)&pr.band.eq(band)];assert len(r)==1
                            phase_error=max(phase_error,check_numbers(dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,
                                bias=float(e.mean()) if len(e) else None,mae=float(np.mean(abs(e))) if len(e) else None),r.iloc[0]))
                    model_checks.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,frozen_all_regressors_base_gate_route_exact=True,
                        new_input38_old_experts26_only=True,policy_formula_and_saved_model_reload_exact=True))
                same(predictions['training_selected'],predictions[selected],0.)
                assert sha(dest/'training_selected/predictor.joblib')==sha(dest/selected/'predictor.joblib')
                for variant,prob in [('history26',reference.phase_tail.classifier.predict_proba(val[BASE].to_numpy(float))[:,1]),('process38',classifier.predict_proba(val[NAMES].to_numpy(float))[:,1])]:
                    row=diag.loc[diag.fold.eq(fold)&diag.seed.eq(seed)&diag.arm.eq(arm)&diag.classifier_variant.eq(variant)];assert len(row)==1
                    classifier_diag_error=max(classifier_diag_error,check_numbers(classifier_metrics(val,prob),row.iloc[0]))
    assert bundles==21 and aliases==6 and len(fit_checks)==25 and len(qualities)==9 and len(model_checks)==216
    assert len(list(OUT.glob('inner/year_*/fitted_classifier/training_audit.json')))==4 and len(list(OUT.glob('fold_*/seed_*/*/fitted_classifier/training_audit.json')))==21
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==216
    events=[json.loads(line) for line in tracked(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[r for r in events if r['event']=='classifier_fitted'];assert len(fitted)==25 and [r['cumulative_fits'] for r in fitted]==list(range(1,26))
    selected_event=next(i for i,r in enumerate(events) if r['event']=='selection_frozen')
    assert all(i>selected_event for i,r in enumerate(events) if r.get('stage')=='outer' or r['event']=='outer_arm_complete')
    assert events[-1]['event']=='experiment_complete' and events[-1]['actual_new_phase_classifier_fits']==25
    for path,digest in SOURCES.items():assert sha(path)==digest,path
    result=dict(verified=True,status='passed',new_model_fits_by_audit=0,actual_new_phase_classifier_fits=25,
        new_inner_classifier_fits=4,new_outer_classifier_fits=21,new_regressor_fits=0,new_GAN_fits=0,new_base_fits=0,new_pollution_gate_fits=0,
        inner_metric_rows=35,outer_prediction_rows=216,outer_bin_rows=1080,outer_phase_rows=1296,
        inner_classifier_diagnostic_rows=10,outer_classifier_diagnostic_rows=54,real_only_reused_display_slots=6,
        saved_prediction_max_abs_difference=prediction_error,metric_max_abs_difference=metric_error,
        bin_max_abs_difference=bin_error,phase_max_abs_difference=phase_error,classifier_diagnostic_max_abs_difference=classifier_diag_error,
        all25_X38_y_labels_weights_and_context_ids_verified=True,all25_all38_bin_thresholds_verified=True,
        all25_original26_bin_thresholds_unchanged=True,all25_weighted_logit_baselines_verified=True,
        all25_first5_Newton_tree_leaves_verified=True,all_original_controls_reloaded_exactly=True,
        all_regressor_states_old_phase_base_pollution_gate_and_specs_frozen=True,
        current_observed_PM_or_phase_not_in_inference_inputs=True,TP_sum_uses_shift1_rolling3=True,
        all_training_selection_reconstructed_before_outer_scores=True,inherited_candidates_reselected_by_same_guards=True,
        signed_guarded_corrections_retained=True,phase_scores_tail_weighted_not_naturally_calibrated=True,
        expert_endpoint_bounds_verified_not_physical_caps=True,original_GAN_AP_quotas_and_physics_9of9_passed=True,
        generated_current_float32_plus_actual_aligned_past_preserved=True,no_old_test_target_parse_after_20230831=True,
        no_test_scoring=True,no_incumbent_replacement=True,existing_validation_is_exploratory=True,
        old_sources_and_code_snapshots_unchanged=True,decisions=decisions,fit_checks=fit_checks,
        GAN_quality_checks=qualities,outer_model_checks=model_checks,protection_counts=protection,
        fixed_expert_peak_endpoint_diagnostics=bounds,source_sha256=SOURCES,auditor_script_sha256=sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    omit=['decisions','fit_checks','GAN_quality_checks','outer_model_checks','protection_counts','fixed_expert_peak_endpoint_diagnostics','source_sha256']
    print(json.dumps({k:v for k,v in result.items() if k not in omit},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    try:
        with threadpool_limits(4):run()
    except Exception:
        if OUT.exists():(OUT/'integrity_audit_failed.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
