"""Chronological tail-only delta and constrained phase-factorization experiment.

One frozen protocol, two selectable candidates, no new GAN/pollution gate.
The current observed phase is a training label and posthoc diagnostic only.
"""
from pathlib import Path
import json
import shutil
import time
import run_high_concentration_optimization as prev  # sklearn before torch
import run_tail_augmentation_hgb_20261015 as common
import full_environment_gan as joint
from high_concentration_models import raw_tail_weights
from phase_increment_models import DeltaTail, PhaseIncrementTail, IncrementComposite
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from threadpoolctl import threadpool_limits

ROOT = prev.ROOT
OUT = ROOT/'outputs/phase_increment_20261015'
CONTROLS = ROOT/'outputs/quantile_tail_optimization_20261014/inner'
NAMES = list(prev.FEATURES['environment_history_26'])
LAG = NAMES.index('PM25_lag1')
ARMS = ('real_only','bootstrap','parent_epoch100')
CANDIDATES = ('delta_hgb','phase_increment')
FIXED = ('original_hgb',*CANDIDATES)
SOURCES, FIT_RECORDS, BUNDLE_RECORDS = {}, [], []


def track(path):
    path = Path(path).resolve()
    digest = prev.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path),float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def event(name,**fields):
    row = dict(event=name,**fields)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)


def prepare_frame(frame,data,ids):
    ids = np.asarray(ids)
    assert np.issubdtype(ids.dtype,np.integer) and len(ids)==len(frame)
    assert ids.min()>=7 and ids.max()<len(data)
    assert (data.date.iloc[ids].to_numpy()-data.date.iloc[ids-1].to_numpy()==np.timedelta64(1,'D')).all()
    frame = frame.copy().reset_index(drop=True)
    for name in prev.HISTORY:
        np.testing.assert_array_equal(frame[name].to_numpy(float),data.iloc[ids][name].to_numpy(float))
    frame['context_id'] = ids
    frame['context_date'] = data.date.iloc[ids].dt.strftime('%Y-%m-%d').to_numpy()
    assert np.isfinite(frame[NAMES+['PM25']].to_numpy(float)).all()
    assert (frame[['PM25','PM25_lag1']].to_numpy(float)>=0).all()
    return frame


def fit_bundle(stage,key,frame,weights,seed,cutoff,old,folder):
    folder.mkdir(parents=True)
    x,y = frame[NAMES].to_numpy(float),frame.PM25.to_numpy(float)
    delta = y-x[:,LAG]
    rise = delta>0
    assert rise.any() and (~rise).any() and frame.context_date.le(cutoff).all()
    assert np.isfinite(weights).all() and (weights>0).all()
    parts = [('delta',np.ones(len(y),bool),delta,'regressor'),
             ('phase_classifier',np.ones(len(y),bool),rise.astype(int),'classifier'),
             ('rise_magnitude',rise,delta,'regressor'),
             ('nonrise_magnitude',~rise,-delta,'regressor')]
    input_audit = dict(stage=stage,key=key,fit_seed=seed,train_end=cutoff,
        n_train=len(y),n_rise=int(rise.sum()),n_nonrise=int((~rise).sum()),n_unchanged=int((delta==0).sum()),
        x_sha256=common.array_sha(x),y_sha256=common.array_sha(y),delta_sha256=common.array_sha(delta),
        phase_sha256=common.array_sha(rise.astype(int)),sample_weight_sha256=common.array_sha(weights),
        context_id_sha256=common.array_sha(frame.context_id.to_numpy(int)),
        original_base_hash=joblib.hash(old.base),original_gate_hash=joblib.hash(old.gate),
        feature_names=NAMES,experts_keep_original_subset_weights_without_renormalizing=True)
    dump(folder/'training_audit.json',input_audit)
    fitted = {}
    for name,mask,target,kind in parts:
        parameters = dict(prev.GATE if kind=='classifier' else prev.HGB,random_state=seed)
        fit_audit = dict(member=name,kind=kind,parameters=parameters,n=int(mask.sum()),
            x_sha256=common.array_sha(x[mask]),target_sha256=common.array_sha(target[mask]),
            weights_sha256=common.array_sha(weights[mask]),mask_sha256=common.array_sha(mask),
            weight_sum=float(weights[mask].sum()))
        dump(folder/f'{name}_fit_audit.json',fit_audit)
        cls = HistGradientBoostingClassifier if kind=='classifier' else HistGradientBoostingRegressor
        start = time.perf_counter()
        fitted[name] = cls(**parameters).fit(x[mask],target[mask],sample_weight=weights[mask])
        if kind=='classifier':np.testing.assert_array_equal(fitted[name].classes_,[0,1])
        FIT_RECORDS.append(dict(stage=stage,key=key,member=name,kind=kind,fit_seed=seed,
            n_train=int(mask.sum()),seconds=time.perf_counter()-start,actual_new_fits=1))
        pd.DataFrame(FIT_RECORDS).to_csv(OUT/'fit_counts.csv',index=False)
    tails = dict(delta_hgb=DeltaTail(fitted['delta'],LAG),
        phase_increment=PhaseIncrementTail(fitted['phase_classifier'],fitted['rise_magnitude'],fitted['nonrise_magnitude'],LAG))
    joblib.dump(tails,folder/'tails.joblib',compress=3)
    BUNDLE_RECORDS.append(dict(folder=str(folder),**input_audit))
    dump(OUT/'training_bundles.json',BUNDLE_RECORDS)
    event('bundle_fitted',stage=stage,key=key,bundles=len(BUNDLE_RECORDS),actual_new_fits=len(FIT_RECORDS))
    return tails


def compose(old,tails,mode):
    return IncrementComposite(old,None if mode=='original_hgb' else tails[mode],list(NAMES),mode)


def save_result(folder,model,frame,reference,copy_from=None):
    folder.mkdir(parents=True)
    x = frame[NAMES].to_numpy(float)
    details = model.predict_details(x)
    for key,expected in [('base_prediction',reference[1]),('gate_probability',reference[3]),('mixing_fraction',reference[4])]:
        np.testing.assert_array_equal(details[key],expected)
    p = details['predicted_pm25']
    assert np.isfinite(p).all() and (p>=0).all()
    if copy_from is None:
        joblib.dump(dict(model=model,feature_names=NAMES,mode=model.mode,task='same_day',
            exploratory=True,formally_adopted=False),folder/'predictor.joblib',compress=3)
    else:
        shutil.copy2(copy_from,folder/'predictor.joblib')
    np.testing.assert_array_equal(joblib.load(folder/'predictor.joblib')['model'].predict(x),p)
    pd.DataFrame(dict(date=frame.context_date.to_numpy(),observed_pm25=frame.PM25.to_numpy(float),
        observed_lag1=frame.PM25_lag1.to_numpy(float),**details)).to_csv(folder/'predictions.csv',index=False)
    return p


def phase_diagnostics(model,frame):
    details = model.predict_details(frame[NAMES].to_numpy(float))
    y,lag = frame.PM25.to_numpy(float),frame.PM25_lag1.to_numpy(float)
    delta,truth = y-lag,(y>lag).astype(int)
    p = details['rise_probability']; predicted=p>=.5
    result = dict(n=len(y),n_rise=int(truth.sum()),n_nonrise=int((truth==0).sum()),
        brier_natural=float(brier_score_loss(truth,p)),logloss_natural=float(log_loss(truth,p,labels=[0,1])),
        auc_natural=float(roc_auc_score(truth,p)),accuracy_threshold_0p5=float((predicted==truth).mean()),
        true_positive=int((predicted&(truth==1)).sum()),false_positive=int((predicted&(truth==0)).sum()),
        true_negative=int((~predicted&(truth==0)).sum()),false_negative=int((~predicted&(truth==1)).sum()),
        rise_magnitude_MAE_on_true_rise=float(np.mean(abs(details['rise_magnitude'][truth==1]-delta[truth==1]))),
        nonrise_magnitude_MAE_on_true_nonrise=float(np.mean(abs(details['nonrise_magnitude'][truth==0]+delta[truth==0]))))
    for label,mask in [('high_rise',(y>75)&(truth==1)),('high_nonrise',(y>75)&(truth==0))]:
        result['n_'+label]=int(mask.sum())
        result['mean_probability_'+label]=float(p[mask].mean()) if mask.any() else None
    return result


def inner_stage(data,specs):
    needed,rows,pairings,diagnostics = {},[],[],[]
    for fold,(_,_,years) in prev.FOLDS.items():
        for year in years:
            needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
    for year,routes in sorted(needed.items()):
        start=pd.Timestamp(f'{year}-03-01'); end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        cutoff=str((start-pd.Timedelta(days=1)).date())
        real0=data.iloc[7:][data.iloc[7:].date.lt(start)]
        val0=data[data.date.between(start,end)]
        real=prepare_frame(real0,data,real0.index.to_numpy(int))
        validation=prepare_frame(val0,data,val0.index.to_numpy(int))
        folder=OUT/'inner'/f'year_{year}'; folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv',index=False)
        validation.to_csv(folder/'validation_inputs.csv',index=False)
        weights=raw_tail_weights(real.PM25.to_numpy(float),'flat_8'); weights=weights/weights.mean()
        controls={}
        for sid,spec in routes.items():
            source=track(CONTROLS/f'year_{year}'/sid/'squared_error/predictor.joblib')
            old=joblib.load(source)['model']
            assert old.spec==spec and old.feature_names==NAMES and old.tail.random_state==42
            saved=csv(source.parent/'predictions.csv')
            np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),validation.PM25.to_numpy())
            assert saved.date.tolist()==validation.context_date.tolist()
            np.testing.assert_allclose(old.predict(validation[NAMES].to_numpy(float)),saved.predicted_pm25.to_numpy(),rtol=0,atol=1e-10)
            controls[sid]=(old,source)
        first=next(iter(controls.values()))[0]
        assert all(joblib.hash(old.base)==joblib.hash(first.base) and joblib.hash(old.tail)==joblib.hash(first.tail) for old,_ in controls.values())
        tails=fit_bundle('inner',f'year_{year}',real,weights,42,cutoff,first,folder/'fitted_bundle')
        for sid,(old,source) in controls.items():
            reference=old.predict_components(validation[NAMES].to_numpy(float))
            for mode in FIXED:
                model=compose(old,tails,mode); dest=folder/sid/mode
                p=save_result(dest,model,validation,reference)
                if mode=='original_hgb': np.testing.assert_array_equal(p,reference[0])
                rows.append(dict(year=year,spec_id=sid,candidate=mode,n_train=len(real),train_end=cutoff,
                    model_path=str(dest/'predictor.joblib'),predictions_path=str(dest/'predictions.csv'),
                    **common.metrics(validation.PM25.to_numpy(float),p)))
                if mode=='phase_increment':diagnostics.append(dict(year=year,spec_id=sid,**phase_diagnostics(model,validation)))
            pairings.append(dict(year=year,spec_id=sid,source_model=str(source),
                base_hash=joblib.hash(old.base),gate_hash=joblib.hash(old.gate),shared_same_year_bundle=True))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(OUT/'inner_phase_classifier_diagnostics.csv',index=False)
    assert len(rows)==15 and len(FIT_RECORDS)==16 and len(BUNDLE_RECORDS)==4
    table=pd.DataFrame(rows); choices,summaries={},[]
    for fold,(_,_,years) in prev.FOLDS.items():
        comparisons=[]
        for candidate in CANDIDATES:
            outcomes=[]
            for year in years:
                pair=table[table.year.eq(year)&table.spec_id.eq(specs[fold]['id'])].set_index('candidate')
                old,new=pair.loc['original_hgb'],pair.loc[candidate]
                ob,nb=abs(old.bias_high),abs(new.bias_high)
                outcomes.append(dict(year=year,high_ratio=float(new.rmse_high/old.rmse_high),
                    overall_ratio=float(new.rmse_all/old.rmse_all),clean_ratio=float(new.rmse_clean/old.rmse_clean),
                    abs_bias_ratio=float(nb/ob) if ob>=1 else None,
                    near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True))
            mh=float(np.mean([r['high_ratio'] for r in outcomes])); ma=float(np.mean([r['overall_ratio'] for r in outcomes]))
            biases=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]; mb=float(np.mean(biases)) if biases else 1.
            eligible=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98
                and max(r['overall_ratio'] for r in outcomes)<=1.05 and max(r['clean_ratio'] for r in outcomes)<=1.10
                and (mb<=.95 if biases else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            record=dict(fold=fold,candidate=candidate,outcomes=outcomes,inner_years=years,
                mean_high_ratio=mh,mean_abs_bias_ratio=mb,mean_overall_ratio=ma,eligible=eligible,score=.6*mh+.3*mb+.1*ma)
            comparisons.append(record); summaries.append(record)
        valid=[r for r in comparisons if r['eligible']]
        selected=min(valid,key=lambda r:(r['score'],r['candidate']))['candidate'] if valid else 'original_hgb'
        choices[fold]=dict(selected_candidate=selected,spec=specs[fold],inner_years=years,fallback=not bool(valid),comparisons=comparisons)
    dump(OUT/'inner_pairing_audits.json',pairings)
    dump(OUT/'inner_candidate_summaries.json',summaries)
    dump(OUT/'inner_selection_frozen.json',dict(decisions=choices,no_outer_data_used=True,
        inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv'),protocol_sha256=prev.sha(OUT/'protocol_before_fitting.json')))
    event('selection_frozen',choices={f:r['selected_candidate'] for f,r in choices.items()})
    return choices


def generated_frame(data,fold,seed,arm):
    if arm=='real_only':return None
    prefix=prev.OLD/f'fold_{fold}'; labels=csv(prefix/'eligible_training_clusters.csv'); quota=js(prefix/'quota_capped_inverse.json')
    if arm=='bootstrap':
        rng=np.random.default_rng(seed+811)
        chosen=np.concatenate([rng.choice(np.flatnonzero(labels.cluster.to_numpy()==c),size=q,replace=True)
            for c,q in enumerate(quota['quotas']) if q])
        ids=labels.endpoint_id.to_numpy(int)[chosen]
        frame=data.iloc[ids][joint.FULL_NAMES+prev.HISTORY].copy().reset_index(drop=True)
        frame['requested_cluster']=labels.cluster.to_numpy(int)[chosen]
    else:
        frame=csv(prefix/f'seed_{seed}/class_and_moments/final/synthetic.csv')
        assert np.isfinite(frame.context_id).all() and np.equal(frame.context_id,np.floor(frame.context_id)).all()
        frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
        ids=frame.context_id.to_numpy(int)
        for name in prev.HISTORY:frame[name]=data.iloc[ids][name].to_numpy(float)
        quality=joint.accepted_physics(frame,data[data.date.le(prev.FOLDS[fold][0])],quota['total'])
        counts=np.bincount(frame.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
        assert quality['passed'] and np.array_equal(counts,np.asarray(quota['quotas']))
        dest=OUT/f'fold_{fold}'/f'seed_{seed}'/arm;dest.mkdir(parents=True)
        dump(dest/'generator_quality.json',quality)
    assert data.date.iloc[ids].le(prev.FOLDS[fold][0]).all()
    return prepare_frame(frame,data,ids)


def outer_stage(data,choices):
    rows,bins,phases,pairings,diagnostics=[],[],[],[],[]
    mapping=dict(real_only='real_only',bootstrap='bootstrap',parent_epoch100='original_direction')
    for fold,(end,val_end,_) in prev.FOLDS.items():
        inventory=csv(prev.OLD/f'fold_{fold}/eligible_training_clusters.csv');ids=inventory.endpoint_id.to_numpy(int)
        real=prepare_frame(data.iloc[ids],data,ids)
        assert real.context_date.le(end).all()
        val0=data[data.date.gt(end)&data.date.le(val_end)]
        validation=prepare_frame(val0,data,val0.index.to_numpy(int))
        folder=OUT/f'fold_{fold}';folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv',index=False);validation.to_csv(folder/'validation_inputs.csv',index=False)
        yv=validation.PM25.to_numpy(float);cache={}
        for seed in prev.SEEDS:
            for arm in ARMS:
                source=track(prev.OUT/f'fold_{fold}'/f'seed_{seed}/environment_history_26'/mapping[arm]/'guarded/predictor.joblib')
                old=joblib.load(source)['model'];assert old.spec==choices[fold]['spec'] and old.feature_names==NAMES
                reference=old.predict_components(validation[NAMES].to_numpy(float));saved=csv(source.parent/'predictions.csv')
                np.testing.assert_allclose(reference[0],saved.predicted_pm25.to_numpy(),rtol=0,atol=1e-10)
                np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),yv);assert saved.date.tolist()==validation.context_date.tolist()
                extra=generated_frame(data,fold,seed,arm)
                inputs=folder/f'seed_{seed}'/arm;inputs.mkdir(parents=True,exist_ok=True)
                if extra is not None:extra.to_csv(inputs/'generated_training.csv',index=False)
                frame=real if extra is None else pd.concat([real,extra],ignore_index=True)
                n_fake=0 if extra is None else len(extra)
                rw=raw_tail_weights(real.PM25.to_numpy(float),'flat_8');rw=rw/rw.mean()
                weights=np.r_[rw,np.full(n_fake,.25)];fit_seed=int(old.tail.random_state)
                key=(common.array_sha(frame[NAMES].to_numpy(float)),common.array_sha(frame.PM25.to_numpy(float)),common.array_sha(weights),fit_seed)
                reused=arm=='real_only' and key in cache
                if reused:tails=cache[key]
                else:
                    tails=fit_bundle('outer',f'{fold}/{seed}/{arm}',frame,weights,fit_seed,end,old,inputs/'fitted_bundle')
                    if arm=='real_only':cache[key]=tails
                pairings.append(dict(fold=fold,seed=seed,arm=arm,actual_new_bundle=not reused,cache_reused=reused,
                    fit_seed=fit_seed,source_model=str(source),x_sha256=key[0],y_sha256=key[1],sample_weight_sha256=key[2],
                    n_real=len(real),n_generated=n_fake,real_weight_sum=float(rw.sum()),synthetic_weight_sum=.25*n_fake,
                    base_hash=joblib.hash(old.base),gate_hash=joblib.hash(old.gate),tails_hash=joblib.hash(tails)))
                models={mode:compose(old,tails,mode) for mode in FIXED};selected=choices[fold]['selected_candidate'];models['training_selected']=models[selected]
                for objective,model in models.items():
                    dest=inputs/objective
                    p=save_result(dest,model,validation,reference,copy_from=inputs/selected/'predictor.joblib' if objective=='training_selected' else None)
                    peak=int(np.argmax(yv));maximum=int(np.argmax(p))
                    rows.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,selected_candidate=selected,
                        model_path=str(dest/'predictor.joblib'),predictions_path=str(dest/'predictions.csv'),n_real=len(real),n_generated=n_fake,
                        peak_date=validation.context_date.iloc[peak],peak_observed=float(yv[peak]),peak_prediction=float(p[peak]),
                        maximum_prediction_date=validation.context_date.iloc[maximum],maximum_prediction=float(p[maximum]),
                        observed_at_maximum_prediction=float(yv[maximum]),**common.metrics(yv,p)))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(yv>lo)&(yv<=hi);error=p[mask]-yv[mask]
                        bins.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,bin_index=index,n=int(mask.sum()),
                            rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,bias=float(error.mean()) if len(error) else None))
                    change=yv-validation.PM25_lag1.to_numpy(float)
                    for phase,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(yv),bool)),('high',yv>75)]:
                            mask=pmask&bmask;error=p[mask]-yv[mask]
                            phases.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,phase=phase,band=band,n=int(mask.sum()),
                                rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                                bias=float(error.mean()) if len(error) else None,mae=float(np.mean(abs(error))) if len(error) else None))
                    if objective=='phase_increment':diagnostics.append(dict(fold=fold,seed=seed,arm=arm,**phase_diagnostics(model,validation)))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
                pd.DataFrame(phases).to_csv(OUT/'phase_metrics.csv',index=False)
                pd.DataFrame(diagnostics).to_csv(OUT/'phase_classifier_diagnostics.csv',index=False)
                dump(OUT/'outer_pairing_audits.json',pairings)
                event('outer_arm_complete',fold=fold,seed=seed,arm=arm,selected=selected)
    assert len(rows)==108 and len(bins)==540 and len(phases)==648
    assert len(FIT_RECORDS)==100 and len(BUNDLE_RECORDS)==25


def main():
    if OUT.exists():raise FileExistsError('Refusing to overwrite a fixed experiment')
    OUT.mkdir(parents=True)
    for path in [Path(__file__),ROOT/'phase_increment_models.py',ROOT/'run_high_concentration_optimization.py',
                 ROOT/'run_tail_augmentation_hgb_20261015.py',ROOT/'full_environment_gan.py',ROOT/'high_concentration_models.py',
                 ROOT/'run_experiment.py',prev.SOURCE]:track(path)
    frozen=js(prev.OUT/'inner_selection_frozen.json')
    specs={f:r['environment_history_26']['guarded']['spec'] for f,r in frozen['decisions'].items()}
    protocol=dict(client_date='2026-10-15',candidates=CANDIDATES,fixed_methods=FIXED,feature_names=NAMES,
        phase_label='delta=y-current_observed_lag1; rise=delta>0; nonrise=delta<=0 includes unchanged',
        delta_formula='tail=max(0,lag1+HGB_delta(X))',
        phase_formula='tail=lag1+p(X)*max(0,HGB_rise(X))-(1-p(X))*clip(HGB_nonrise(X),0,lag1)',
        classifier_parameters=prev.GATE,regressor_parameters=prev.HGB,
        probability_scope='training tail-weighted distribution, not naturally calibrated probability',
        expert_weights='same original subset weights; no within-branch normalization or class balancing',
        real_weights='flat8 >75, normalize within original real only sum=Nreal',synthetic_per_row_weight=.25,
        inference_inputs='original environment_history26 only; no current PM, true delta or true phase',
        generated_context='old float32 current endpoint with actual history restored from integer context_id; never shift generated rows',
        generator_qualification='unchanged DI/RI directions, domain/identity/peak constraints and exact AP quotas',
        routing='original base, pollution gate and spec frozen; replace tail only; no new gates in original route',
        scientific_scope='statistical tail factorization, not new physical conservation or independent events',
        controls='delta modeling existed previously; matched flat8 tail-only delta is a control for phase factorization',
        nonnegative_output_protection=True,no_upper_concentration_clamp=True,
        guards=dict(max_high_ratio=1.05,mean_high_ratio=.98,max_all_ratio=1.05,max_clean_ratio=1.10,
                    mean_absolute_bias_ratio=.95,near_zero_abs_bias_threshold=1.,near_zero_bias_rule='nonworse, exclude from relative mean'),
        score='.6*mean_high_ratio+.3*mean_abs_bias_ratio+.1*mean_overall_ratio; lexicographic candidate tie-break',
        fallback='original_hgb',folds=prev.FOLDS,seeds=prev.SEEDS,arms=ARMS,frozen_specs=specs,
        expected_actual_fits=dict(bundles=25,inner_bundles=4,outer_bundles=21,regressors=75,phase_classifiers=25,total=100,new_GAN=0,new_pollution_gate=0),
        real_only_display_slots_share_one_actual_seed42_bundle=True,
        expected_rows=dict(inner=15,outer=108,concentration_bins=540,posthoc_phase=648),
        diagnostics='Brier/logloss/AUC/confusion threshold .5, conditional amplitude MAE and observed phase errors; no diagnostic tuning',
        no_outer_selection=True,no_test_scoring=True,old_incumbents_replaced=False,existing_validation_is_exploratory=True,
        task='same-day estimation, contemporaneous environment and observed history through t-1')
    dump(OUT/'protocol_before_fitting.json',protocol)
    snapshot=OUT/'code_snapshot';snapshot.mkdir()
    for path in SOURCES:
        if path.endswith('.py'):shutil.copy2(path,snapshot/Path(path).name)
    dump(OUT/'source_integrity_before.json',SOURCES)
    with threadpool_limits(4):
        data=prev.load_data()
        choices=inner_stage(data[data.date.le('2022-02-28')].copy(),specs)
        outer_stage(data,choices)
    assert all(prev.sha(path)==digest for path,digest in SOURCES.items())
    dump(OUT/'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,actual_new_regressor_fits=75,actual_new_phase_classifier_fits=25,
        total_actual_new_fits=100,new_GAN_fits=0,new_pollution_gate_fits=0,inner_bundles=4,outer_bundles=21,
        inner_metric_rows=15,outer_prediction_rows=108,outer_bin_rows=540,phase_rows=648,
        no_test_scoring=True,old_incumbents_replaced=False,only_training_inner_selection=True,existing_validation_is_exploratory=True))
    event('experiment_complete',total_actual_new_fits=100)


if __name__=='__main__':main()
