"""Only the phase classifier gains process inputs; frozen amplitude experts.

Three new fixed policies, one of which is a zero-fit matched shrinkage control.
Only 25 process38 classifiers are fitted; no regression or GAN is refitted.
"""
from pathlib import Path
import json
import shutil
import time
import run_high_concentration_optimization as prev  # sklearn before torch
import run_phase_increment_20261015 as phase
import run_rise_amplitude_20261015 as rise
import run_peak_process_optimization as process
import run_tail_augmentation_hgb_20261015 as common
import full_environment_gan as joint
from high_concentration_models import raw_tail_weights
from process_phase_models import ProcessPhaseComposite
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
from threadpoolctl import threadpool_limits

ROOT=prev.ROOT
OUT=ROOT/'outputs/process_phase_20261015'
PRIOR=ROOT/'outputs/rise_amplitude_20261015'
BASE=list(prev.FEATURES['environment_history_26'])
NAMES=BASE+list(process.PROCESS)
EXISTING=('original_hgb','phase_mse','rise_q75','rise_fast4')
NEW=('q75_process_phase','old_phase_guarded','process_guarded')
CANDIDATES=(*EXISTING[1:],*NEW)
FIXED=(*EXISTING,*NEW)
ARMS=('real_only','bootstrap','parent_epoch100')
SOURCES,FITS={},[]


def track(path):
    path=Path(path).resolve();digest=prev.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==digest
    SOURCES[str(path)]=digest
    return path


def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def js(path):return json.loads(track(path).read_text(encoding='utf-8'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def event(name,**values):
    row=dict(event=name,**values)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)


def prepare(frame,data,ids):
    ids=np.asarray(ids)
    result=phase.prepare_frame(frame,data,ids)
    result=process.add_process(result,data,ids)
    assert result.context_id.to_numpy(int).tolist()==ids.tolist()
    assert np.isfinite(result[NAMES].to_numpy(float)).all()
    return result


def training_arrays(real,extra):
    frame=real if extra is None else pd.concat([real,extra],ignore_index=True)
    x,y=frame[NAMES].to_numpy(float),frame.PM25.to_numpy(float)
    label=(y>frame.PM25_lag1.to_numpy(float)).astype(int)
    rw=raw_tail_weights(real.PM25.to_numpy(float),'flat_8');rw=rw/rw.mean()
    weights=np.r_[rw,np.full(len(frame)-len(real),.25)]
    return frame,x,y,label,weights


def fit_classifier(stage,key,real,extra,seed,cutoff,reference,folder):
    folder.mkdir(parents=True)
    frame,x,y,label,weights=training_arrays(real,extra)
    assert frame.context_date.le(cutoff).all() and set(label)=={0,1}
    parameters=dict(prev.GATE,random_state=seed)
    audit=dict(stage=stage,key=key,fit_seed=seed,train_end=cutoff,parameters=parameters,
        n_real=len(real),n_generated=len(frame)-len(real),n_rise=int(label.sum()),n_nonrise=int((label==0).sum()),
        full_x38_sha256=common.array_sha(x),original_x26_sha256=common.array_sha(x[:,:26]),
        current_y_sha256=common.array_sha(y),phase_labels_sha256=common.array_sha(label),sample_weight_sha256=common.array_sha(weights),
        context_id_sha256=common.array_sha(frame.context_id.to_numpy(int)),real_weight_sum=float(weights[:len(real)].sum()),
        generated_weight_sum=float(weights[len(real):].sum()),feature_names=NAMES,original_expert_names=BASE,
        original_phase_classifier_hash=joblib.hash(reference.phase_tail.classifier),
        frozen_rise_q75_hash=joblib.hash(reference.phase_tail.rise),frozen_nonrise_hash=joblib.hash(reference.phase_tail.nonrise),
        frozen_base_hash=joblib.hash(reference.original.base),frozen_pollution_gate_hash=joblib.hash(reference.original.gate))
    dump(folder/'training_audit.json',audit)
    start=time.perf_counter()
    model=HistGradientBoostingClassifier(**parameters).fit(x,label,sample_weight=weights)
    np.testing.assert_array_equal(model.classes_,[0,1])
    joblib.dump(model,folder/'classifier.joblib',compress=3)
    FITS.append(dict(stage=stage,key=key,fit_seed=seed,actual_new_classifier_fits=1,folder=str(folder),seconds=time.perf_counter()-start))
    pd.DataFrame(FITS).to_csv(OUT/'fit_counts.csv',index=False)
    event('classifier_fitted',stage=stage,key=key,cumulative_fits=len(FITS))
    return model


def compose(controls,classifier,mode):
    return ProcessPhaseComposite(controls[mode] if mode in EXISTING else controls['rise_q75'],
        classifier if mode in ('q75_process_phase','process_guarded') else None,list(NAMES),list(BASE),mode)


def save_result(folder,model,frame,reference,copy_from=None):
    folder.mkdir(parents=True)
    details=model.predict_details(frame[NAMES].to_numpy(float));ref=reference.predict_details(frame[BASE].to_numpy(float))
    for name in ('base_prediction','gate_probability','mixing_fraction','original_prediction'):
        np.testing.assert_array_equal(details[name],ref[name])
    if model.mode in NEW:
        for name in ('raw_rise_magnitude','rise_magnitude','raw_nonrise_magnitude','nonrise_magnitude',
                     'rise_floor_applied','nonrise_floor_applied','nonrise_upper_applied'):
            np.testing.assert_array_equal(details[name],ref[name])
    p=details['predicted_pm25'];assert np.isfinite(p).all() and (p>=0).all()
    if copy_from is None:joblib.dump(dict(model=model,feature_names=NAMES,base_gate_expert_names=BASE,mode=model.mode,
        task='same_day',exploratory=True,formally_adopted=False),folder/'predictor.joblib',compress=3)
    else:shutil.copy2(copy_from,folder/'predictor.joblib')
    np.testing.assert_array_equal(joblib.load(folder/'predictor.joblib')['model'].predict(frame[NAMES].to_numpy(float)),p)
    pd.DataFrame(dict(date=frame.context_date.to_numpy(),observed_pm25=frame.PM25.to_numpy(float),
        observed_lag1=frame.PM25_lag1.to_numpy(float),**details)).to_csv(folder/'predictions.csv',index=False)
    return p


def classifier_metrics(frame,p):
    y,lag=frame.PM25.to_numpy(float),frame.PM25_lag1.to_numpy(float);truth=(y>lag).astype(int);pred=p>=.5
    result=dict(n=len(y),n_rise=int(truth.sum()),brier_natural=float(brier_score_loss(truth,p)),
        logloss_natural=float(log_loss(truth,p,labels=[0,1])),auc_natural=float(roc_auc_score(truth,p)),
        accuracy_threshold_0p5=float((pred==truth).mean()),
        true_positive=int((pred&(truth==1)).sum()),false_positive=int((pred&(truth==0)).sum()),
        true_negative=int((~pred&(truth==0)).sum()),false_negative=int((~pred&(truth==1)).sum()))
    for name,mask in [('all_rise',truth==1),('all_nonrise',truth==0),('high_rise',(y>75)&(truth==1)),('high_nonrise',(y>75)&(truth==0))]:
        result['n_'+name]=int(mask.sum());result['mean_probability_'+name]=float(p[mask].mean()) if mask.any() else None
    return result


def read_controls(parent,frame,spec):
    controls,paths={},{}
    for mode in EXISTING:
        source=track(parent/mode/'predictor.joblib');old=joblib.load(source)['model']
        assert old.feature_names==BASE and old.spec==spec
        saved=csv(source.parent/'predictions.csv');assert saved.date.tolist()==frame.context_date.tolist()
        np.testing.assert_array_equal(saved.observed_pm25.to_numpy(float),frame.PM25.to_numpy(float))
        np.testing.assert_array_equal(old.predict(frame[BASE].to_numpy(float)),saved.predicted_pm25.to_numpy(float))
        controls[mode]=old;paths[mode]=str(source)
    return controls,paths


def inner_stage(data,specs):
    needed,rows,pairings,diagnostics={},[],[],[]
    for fold,(_,_,years) in prev.FOLDS.items():
        for year in years:needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
    for year,routes in sorted(needed.items()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1);cutoff=str((start-pd.Timedelta(days=1)).date())
        real0=data.iloc[7:][data.iloc[7:].date.lt(start)];val0=data[data.date.between(start,end)]
        real=prepare(real0,data,real0.index.to_numpy(int));val=prepare(val0,data,val0.index.to_numpy(int))
        folder=OUT/'inner'/f'year_{year}';folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv',index=False);val.to_csv(folder/'validation_inputs.csv',index=False)
        sources={sid:read_controls(PRIOR/'inner'/f'year_{year}'/sid,val,spec) for sid,spec in routes.items()}
        first=next(iter(sources.values()))[0]['rise_q75'];assert first.phase_tail.classifier.random_state==42
        classifier=fit_classifier('inner',f'year_{year}',real,None,42,cutoff,first,folder/'fitted_classifier')
        for sid,(controls,paths) in sources.items():
            for mode in FIXED:
                model=compose(controls,classifier,mode);dest=folder/sid/mode;p=save_result(dest,model,val,controls['rise_q75'])
                if mode in EXISTING:np.testing.assert_array_equal(p,controls[mode].predict(val[BASE].to_numpy(float)))
                rows.append(dict(year=year,spec_id=sid,candidate=mode,n_train=len(real),train_end=cutoff,
                    model_path=str(dest/'predictor.joblib'),predictions_path=str(dest/'predictions.csv'),**common.metrics(val.PM25.to_numpy(float),p)))
            for variant,p in [('history26',controls['rise_q75'].phase_tail.classifier.predict_proba(val[BASE].to_numpy(float))[:,1]),
                              ('process38',classifier.predict_proba(val[NAMES].to_numpy(float))[:,1])]:
                diagnostics.append(dict(year=year,spec_id=sid,classifier_variant=variant,**classifier_metrics(val,p)))
            pairings.append(dict(year=year,spec_id=sid,source_models=paths,shared_same_year_classifier=True))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(OUT/'inner_classifier_diagnostics.csv',index=False)
    assert len(rows)==35 and len(FITS)==4
    prior=csv(PRIOR/'inner_metrics.csv')
    for row in rows:
        if row['candidate'] in EXISTING:
            matched=prior[prior.year.eq(row['year'])&prior.spec_id.eq(row['spec_id'])&prior.candidate.eq(row['candidate'])];assert len(matched)==1
            for metric in ('rmse_all','rmse_high','rmse_clean','bias_high'):assert row[metric]==float(matched.iloc[0][metric])
    table=pd.DataFrame(rows);choices,summaries={},[]
    for fold,(_,_,years) in prev.FOLDS.items():
        comparisons=[]
        for candidate in CANDIDATES:
            outcomes=[]
            for year in years:
                pair=table[table.year.eq(year)&table.spec_id.eq(specs[fold]['id'])].set_index('candidate');old,new=pair.loc['original_hgb'],pair.loc[candidate]
                ob,nb=abs(old.bias_high),abs(new.bias_high)
                outcomes.append(dict(year=year,high_ratio=float(new.rmse_high/old.rmse_high),overall_ratio=float(new.rmse_all/old.rmse_all),clean_ratio=float(new.rmse_clean/old.rmse_clean),
                    abs_bias_ratio=float(nb/ob) if ob>=1 else None,near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True))
            mh=float(np.mean([r['high_ratio'] for r in outcomes]));ma=float(np.mean([r['overall_ratio'] for r in outcomes]));bb=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None];mb=float(np.mean(bb)) if bb else 1.
            eligible=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98 and max(r['overall_ratio'] for r in outcomes)<=1.05
                and max(r['clean_ratio'] for r in outcomes)<=1.10 and (mb<=.95 if bb else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            record=dict(fold=fold,candidate=candidate,outcomes=outcomes,inner_years=years,mean_high_ratio=mh,mean_abs_bias_ratio=mb,mean_overall_ratio=ma,eligible=eligible,score=.6*mh+.3*mb+.1*ma)
            comparisons.append(record);summaries.append(record)
        valid=[r for r in comparisons if r['eligible']];selected=min(valid,key=lambda r:(r['score'],r['candidate']))['candidate'] if valid else 'original_hgb'
        choices[fold]=dict(selected_candidate=selected,spec=specs[fold],inner_years=years,fallback=not bool(valid),comparisons=comparisons)
    dump(OUT/'inner_pairing_audits.json',pairings);dump(OUT/'inner_candidate_summaries.json',summaries)
    dump(OUT/'inner_selection_frozen.json',dict(decisions=choices,no_outer_data_used=True,inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv'),protocol_sha256=prev.sha(OUT/'protocol_before_fitting.json')))
    event('selection_frozen',choices={f:r['selected_candidate'] for f,r in choices.items()});return choices


def generated_frame(data,fold,seed,arm):
    if arm=='real_only':return None
    prefix=prev.OLD/f'fold_{fold}';labels=csv(prefix/'eligible_training_clusters.csv');quota=js(prefix/'quota_capped_inverse.json')
    if arm=='bootstrap':
        rng=np.random.default_rng(seed+811);chosen=np.concatenate([rng.choice(np.flatnonzero(labels.cluster.to_numpy()==c),size=q,replace=True) for c,q in enumerate(quota['quotas']) if q])
        ids=labels.endpoint_id.to_numpy(int)[chosen];frame=data.iloc[ids][joint.FULL_NAMES+prev.HISTORY].copy().reset_index(drop=True);frame['requested_cluster']=labels.cluster.to_numpy(int)[chosen]
    else:
        frame=csv(prefix/f'seed_{seed}/class_and_moments/final/synthetic.csv');assert np.isfinite(frame.context_id).all() and np.equal(frame.context_id,np.floor(frame.context_id)).all()
        frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32);ids=frame.context_id.to_numpy(int)
        for name in prev.HISTORY:frame[name]=data.iloc[ids][name].to_numpy(float)
        quality=joint.accepted_physics(frame,data[data.date.le(prev.FOLDS[fold][0])],quota['total']);counts=np.bincount(frame.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
        assert quality['passed'] and np.array_equal(counts,np.asarray(quota['quotas']))
        dest=OUT/f'fold_{fold}'/f'seed_{seed}'/arm;dest.mkdir(parents=True);dump(dest/'generator_quality.json',quality)
    assert data.date.iloc[ids].le(prev.FOLDS[fold][0]).all()
    return prepare(frame,data,ids)


def outer_stage(data,choices):
    rows,bins,phases,pairings,diagnostics=[],[],[],[],[]
    for fold,(end,val_end,_) in prev.FOLDS.items():
        inventory=csv(prev.OLD/f'fold_{fold}/eligible_training_clusters.csv');ids=inventory.endpoint_id.to_numpy(int)
        real=prepare(data.iloc[ids],data,ids);assert real.context_date.le(end).all()
        val0=data[data.date.gt(end)&data.date.le(val_end)];val=prepare(val0,data,val0.index.to_numpy(int))
        folder=OUT/f'fold_{fold}';folder.mkdir(parents=True);real.to_csv(folder/'real_training_inputs.csv',index=False);val.to_csv(folder/'validation_inputs.csv',index=False)
        yv=val.PM25.to_numpy(float);cache={}
        for seed in prev.SEEDS:
            for arm in ARMS:
                controls,paths=read_controls(PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm,val,choices[fold]['spec'])
                reference=controls['rise_q75'];extra=generated_frame(data,fold,seed,arm);dest=folder/f'seed_{seed}'/arm;dest.mkdir(parents=True,exist_ok=True)
                if extra is not None:extra.to_csv(dest/'generated_training.csv',index=False)
                frame,x,y,label,w=training_arrays(real,extra);fit_seed=int(reference.phase_tail.classifier.random_state)
                key=(common.array_sha(x),common.array_sha(label),common.array_sha(w),fit_seed);reused=arm=='real_only' and key in cache
                if reused:classifier=cache[key]
                else:
                    classifier=fit_classifier('outer',f'{fold}/{seed}/{arm}',real,extra,fit_seed,end,reference,dest/'fitted_classifier')
                    if arm=='real_only':cache[key]=classifier
                pairings.append(dict(fold=fold,seed=seed,arm=arm,source_models=paths,actual_new_classifier_fits=0 if reused else 1,
                    fit_seed=fit_seed,cache_reused=reused,n_real=len(real),n_generated=len(frame)-len(real),
                    x38_sha256=key[0],phase_labels_sha256=key[1],weights_sha256=key[2]))
                models={mode:compose(controls,classifier,mode) for mode in FIXED};selected=choices[fold]['selected_candidate'];models['training_selected']=models[selected]
                for objective,model in models.items():
                    target=dest/objective;p=save_result(target,model,val,reference,copy_from=dest/selected/'predictor.joblib' if objective=='training_selected' else None)
                    if objective in EXISTING:np.testing.assert_array_equal(p,controls[objective].predict(val[BASE].to_numpy(float)))
                    peak=int(np.argmax(yv));maximum=int(np.argmax(p))
                    rows.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,selected_candidate=selected,model_path=str(target/'predictor.joblib'),predictions_path=str(target/'predictions.csv'),
                        n_real=len(real),n_generated=len(frame)-len(real),peak_date=val.context_date.iloc[peak],peak_observed=float(yv[peak]),peak_prediction=float(p[peak]),
                        maximum_prediction_date=val.context_date.iloc[maximum],maximum_prediction=float(p[maximum]),observed_at_maximum_prediction=float(yv[maximum]),**common.metrics(yv,p)))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(yv>lo)&(yv<=hi);e=p[mask]-yv[mask];bins.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,bin_index=index,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,bias=float(e.mean()) if len(e) else None))
                    change=yv-val.PM25_lag1.to_numpy(float)
                    for name,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(yv),bool)),('high',yv>75)]:
                            mask=pmask&bmask;e=p[mask]-yv[mask];phases.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,phase=name,band=band,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,bias=float(e.mean()) if len(e) else None,mae=float(np.mean(abs(e))) if len(e) else None))
                for variant,p in [('history26',reference.phase_tail.classifier.predict_proba(val[BASE].to_numpy(float))[:,1]),
                                  ('process38',classifier.predict_proba(val[NAMES].to_numpy(float))[:,1])]:
                    diagnostics.append(dict(fold=fold,seed=seed,arm=arm,classifier_variant=variant,**classifier_metrics(val,p)))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False);pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False);pd.DataFrame(phases).to_csv(OUT/'phase_metrics.csv',index=False)
                pd.DataFrame(diagnostics).to_csv(OUT/'classifier_diagnostics.csv',index=False);dump(OUT/'outer_pairing_audits.json',pairings)
                event('outer_arm_complete',fold=fold,seed=seed,arm=arm,selected=selected)
    assert len(rows)==216 and len(bins)==1080 and len(phases)==1296 and len(diagnostics)==54 and len(FITS)==25


def main():
    if OUT.exists():raise FileExistsError('Refusing to overwrite fixed experiment')
    OUT.mkdir(parents=True)
    for path in [Path(__file__),ROOT/'process_phase_models.py',ROOT/'run_peak_process_optimization.py',ROOT/'run_phase_increment_20261015.py',
        ROOT/'run_rise_amplitude_20261015.py',ROOT/'rise_amplitude_models.py',ROOT/'phase_increment_models.py',ROOT/'run_high_concentration_optimization.py',
        ROOT/'run_tail_augmentation_hgb_20261015.py',ROOT/'full_environment_gan.py',ROOT/'high_concentration_models.py',ROOT/'run_experiment.py',prev.SOURCE]:track(path)
    frozen=js(prev.OUT/'inner_selection_frozen.json');specs={f:r['environment_history_26']['guarded']['spec'] for f,r in frozen['decisions'].items()}
    protocol=dict(client_date='2026-10-15',new_policies=NEW,selectable_candidates=CANDIDATES,fixed_methods=FIXED,
        raw_input_names=NAMES,base_gate_amplitude_names=BASE,new_phase_classifier_names=NAMES,
        process_features=process.PROCESS,process_builder='exact existing add_process; current generated drivers plus actual aligned past context',
        phase_target='PMt > observed lag1, nonrise includes equality',classifier_parameters=prev.GATE,
        real_weights='flat8 >75 normalized only within real to sum=Nreal',generated_per_row_weight=.25,
        frozen='original base/pollution gate/spec and all rise/nonrise amplitude experts including q75, old phase26 classifier',
        q75_process_phase='only replace p26 with p38 in frozen q75 rise/nonrise phase reconstruction',
        old_phase_guarded='original + p26*(old_rise_q75-original)',
        process_guarded='original + p38*(q75_process_phase-original)',
        signed_corrections_retained=True,no_tuned_score_threshold_or_power=True,
        score_scope='tail-weighted classifier score, not natural-frequency calibration; guarded is repeated score gating, not a conditional expectation identity',
        existing_controls_inherited=True,original_GAN_physics_AP_and_quotas_unchanged=True,
        no_new_physical_conservation_or_independent_events=True,process_features_are_statistical_drivers=True,
        same_frozen_expert_endpoint_limits_remain=True,no_upper_concentration_clamp=True,
        guards=dict(max_high_ratio=1.05,mean_high_ratio=.98,max_all_ratio=1.05,max_clean_ratio=1.10,
            mean_absolute_bias_ratio=.95,near_zero_abs_bias_threshold=1.,near_zero_bias_rule='nonworse; exclude relative mean'),
        score='.6*mean_high_ratio+.3*mean_abs_bias_ratio+.1*mean_overall_ratio; candidate lexical tie-break',fallback='original_hgb',
        folds=prev.FOLDS,seeds=prev.SEEDS,arms=ARMS,frozen_specs=specs,
        expected_actual_fits=dict(inner_phase_classifiers=4,outer_phase_classifiers=21,total_phase_classifiers=25,
            new_regressors=0,new_GAN=0,new_base=0,new_pollution_gate=0),
        real_only_three_display_seeds_share_one_actual_seed42_classifier=True,
        expected_rows=dict(inner=35,outer=216,bins=1080,posthoc_phase=1296,inner_classifier_diagnostics=10,outer_classifier_diagnostics=54),
        task='same-day estimation; current environment and observed history through t-1',
        current_observed_PM_phase_not_in_inference_inputs=True,no_outer_selection=True,no_test_scoring=True,
        existing_validation_is_exploratory=True,old_incumbents_replaced=False)
    dump(OUT/'protocol_before_fitting.json',protocol);snapshot=OUT/'code_snapshot';snapshot.mkdir()
    for path in SOURCES:
        if path.endswith('.py'):shutil.copy2(path,snapshot/Path(path).name)
    dump(OUT/'source_integrity_before.json',SOURCES)
    with threadpool_limits(4):
        data=prev.load_data();choices=inner_stage(data[data.date.le('2022-02-28')].copy(),specs);outer_stage(data,choices)
    assert all(prev.sha(path)==digest for path,digest in SOURCES.items())
    dump(OUT/'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,actual_new_phase_classifier_fits=25,new_inner_classifier_fits=4,new_outer_classifier_fits=21,
        actual_new_regressor_fits=0,new_GAN_fits=0,new_base_fits=0,new_pollution_gate_fits=0,inner_metric_rows=35,
        outer_prediction_rows=216,outer_bin_rows=1080,phase_rows=1296,inner_classifier_diagnostic_rows=10,outer_classifier_diagnostic_rows=54,
        no_test_scoring=True,no_incumbent_replacement=True,only_training_inner_selection=True,existing_validation_is_exploratory=True))
    event('experiment_complete',actual_new_phase_classifier_fits=25)


if __name__=='__main__':main()
