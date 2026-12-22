"""Only the phase model's rising magnitude changes; all gates stay frozen."""
from pathlib import Path
import json
import shutil
import time
import run_high_concentration_optimization as prev  # sklearn before torch
import run_phase_increment_20261015 as phase
import run_tail_augmentation_hgb_20261015 as common
import full_environment_gan as joint
from high_concentration_models import raw_tail_weights
from phase_increment_models import PhaseIncrementTail
from rise_amplitude_models import RiseAmplitudeComposite
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT=prev.ROOT
OUT=ROOT/'outputs/rise_amplitude_20261015'
PRIOR=ROOT/'outputs/phase_increment_20261015'
NAMES=list(prev.FEATURES['environment_history_26'])
LAG=NAMES.index('PM25_lag1')
ARMS=('real_only','bootstrap','parent_epoch100')
NEW=('rise_q75','rise_fast4')
CANDIDATES=('phase_mse',*NEW)
FIXED=('original_hgb',*CANDIDATES)
SOURCES,FITS,THRESHOLDS={ },[],[]


def track(path):
    path=Path(path).resolve();value=prev.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)]==value
    SOURCES[str(path)]=value
    return path


def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def js(path):return json.loads(track(path).read_text(encoding='utf-8'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def event(name,**values):
    row=dict(event=name,**values)
    with (OUT/'progress.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)


def threshold_for(real,key,cutoff):
    assert real.context_date.le(cutoff).all()
    delta=real.PM25.to_numpy(float)-real.PM25_lag1.to_numpy(float)
    positive=delta[delta>0];q=float(np.quantile(positive,.90,method='linear'))
    value=dict(key=key,train_end=cutoff,quantile=.90,method='linear',comparison='>=',
        threshold=q,n_real=len(real),n_positive=len(positive),n_fast=int((delta>=q).sum()),
        positive_delta_sha256=common.array_sha(positive),real_context_id_sha256=common.array_sha(real.context_id.to_numpy(int)),
        only_real_eligible_training_endpoints=True)
    THRESHOLDS.append(value);dump(OUT/'training_thresholds.json',THRESHOLDS)
    return value


def arrays(real,extra=None):
    frame=real if extra is None else pd.concat([real,extra],ignore_index=True)
    x,y=frame[NAMES].to_numpy(float),frame.PM25.to_numpy(float)
    rw=raw_tail_weights(real.PM25.to_numpy(float),'flat_8');rw=rw/rw.mean()
    w=np.r_[rw,np.full(len(frame)-len(real),.25)]
    return frame,x,y,w


def fit_rises(stage,key,real,extra,seed,cutoff,control,threshold,folder):
    folder.mkdir(parents=True)
    frame,x,y,w=arrays(real,extra);delta=y-x[:,LAG];rise=delta>0
    real_rise=rise&(np.arange(len(y))<len(real));fast=real_rise&(delta>=threshold['threshold'])
    assert real_rise.any() and frame.context_date.le(cutoff).all()
    factors=np.where(fast,4.,1.)
    scale=float(w[real_rise].sum()/np.sum(w[real_rise]*factors[real_rise]))
    changed=w.copy();changed[real_rise]=w[real_rise]*factors[real_rise]*scale
    np.testing.assert_allclose(changed[real_rise].sum(),w[real_rise].sum(),rtol=1e-14)
    np.testing.assert_array_equal(changed[~real_rise],w[~real_rise])
    assert (w[len(real):]==.25).all() and (changed[len(real):]==.25).all()
    audit=dict(stage=stage,key=key,fit_seed=seed,train_end=cutoff,n_real=len(real),n_generated=len(frame)-len(real),
        n_rise=int(rise.sum()),n_real_rise=int(real_rise.sum()),n_real_fast=int(fast.sum()),threshold=threshold,
        full_x_sha256=common.array_sha(x),full_y_sha256=common.array_sha(y),original_weights_sha256=common.array_sha(w),
        rise_mask_sha256=common.array_sha(rise),real_rise_mask_sha256=common.array_sha(real_rise),fast_real_mask_sha256=common.array_sha(fast),
        rise_x_sha256=common.array_sha(x[rise]),rise_target_sha256=common.array_sha(delta[rise]),
        full_changed_weights_sha256=common.array_sha(changed),real_rise_mass_before=float(w[real_rise].sum()),
        real_rise_mass_after=float(changed[real_rise].sum()),synthetic_mass_before=float(w[len(real):].sum()),
        synthetic_mass_after=float(changed[len(real):].sum()),real_rise_rescale=scale,
        frozen_phase_classifier_hash=joblib.hash(control.tail.classifier),frozen_nonrise_hash=joblib.hash(control.tail.nonrise),
        frozen_base_hash=joblib.hash(control.original.base),frozen_pollution_gate_hash=joblib.hash(control.original.gate),feature_names=NAMES)
    dump(folder/'training_audit.json',audit)
    result={}
    for candidate in NEW:
        params=dict(prev.HGB,random_state=seed)
        if candidate=='rise_q75':params.update(loss='quantile',quantile=.75)
        weights=w if candidate=='rise_q75' else changed
        record=dict(candidate=candidate,parameters=params,x_sha256=common.array_sha(x[rise]),
            target_sha256=common.array_sha(delta[rise]),sample_weight_sha256=common.array_sha(weights[rise]),
            n_train=int(rise.sum()),weight_sum=float(weights[rise].sum()))
        dump(folder/f'{candidate}_fit_audit.json',record)
        start=time.perf_counter()
        result[candidate]=HistGradientBoostingRegressor(**params).fit(x[rise],delta[rise],sample_weight=weights[rise])
        joblib.dump(result[candidate],folder/f'{candidate}.joblib',compress=3)
        FITS.append(dict(stage=stage,key=key,candidate=candidate,fit_seed=seed,actual_new_fits=1,
            n_train=int(rise.sum()),folder=str(folder),seconds=time.perf_counter()-start))
        pd.DataFrame(FITS).to_csv(OUT/'fit_counts.csv',index=False)
    event('rises_fitted',stage=stage,key=key,cumulative_fits=len(FITS))
    return result


def compose(control,rises,mode):
    tail=control.tail
    if mode in NEW:tail=PhaseIncrementTail(tail.classifier,rises[mode],tail.nonrise,tail.lag_index)
    return RiseAmplitudeComposite(control.original,None if mode=='original_hgb' else tail,list(NAMES),mode)


def save_result(folder,model,frame,control,copy_from=None):
    folder.mkdir(parents=True)
    x=frame[NAMES].to_numpy(float);reference=control.predict_details(x);details=model.predict_details(x)
    for name in ('base_prediction','gate_probability','mixing_fraction','original_prediction'):
        np.testing.assert_array_equal(details[name],reference[name])
    if model.mode!='original_hgb':
        for name in ('rise_probability','raw_nonrise_magnitude','nonrise_magnitude','nonrise_floor_applied','nonrise_upper_applied'):
            np.testing.assert_array_equal(details[name],reference[name])
    p=details['predicted_pm25'];assert np.isfinite(p).all() and (p>=0).all()
    if copy_from is None:joblib.dump(dict(model=model,feature_names=NAMES,mode=model.mode,task='same_day',exploratory=True,formally_adopted=False),folder/'predictor.joblib',compress=3)
    else:shutil.copy2(copy_from,folder/'predictor.joblib')
    np.testing.assert_array_equal(joblib.load(folder/'predictor.joblib')['model'].predict(x),p)
    pd.DataFrame(dict(date=frame.context_date.to_numpy(),observed_pm25=frame.PM25.to_numpy(float),
        observed_lag1=frame.PM25_lag1.to_numpy(float),**details)).to_csv(folder/'predictions.csv',index=False)
    return p


def inner_stage(data,specs):
    needed,rows,pairings={},[],[]
    for fold,(_,_,years) in prev.FOLDS.items():
        for year in years:needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
    for year,routes in sorted(needed.items()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1);cutoff=str((start-pd.Timedelta(days=1)).date())
        real0=data.iloc[7:][data.iloc[7:].date.lt(start)];val0=data[data.date.between(start,end)]
        real=phase.prepare_frame(real0,data,real0.index.to_numpy(int));val=phase.prepare_frame(val0,data,val0.index.to_numpy(int))
        folder=OUT/'inner'/f'year_{year}';folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv',index=False);val.to_csv(folder/'validation_inputs.csv',index=False)
        threshold=threshold_for(real,f'inner_year_{year}',cutoff);controls={}
        for sid,spec in routes.items():
            source=track(PRIOR/'inner'/f'year_{year}'/sid/'phase_increment/predictor.joblib');control=joblib.load(source)['model']
            assert control.spec==spec and control.feature_names==NAMES and control.tail.rise.random_state==42
            saved=csv(source.parent/'predictions.csv')
            assert saved.date.tolist()==val.context_date.tolist();np.testing.assert_array_equal(saved.observed_pm25,val.PM25)
            np.testing.assert_array_equal(control.predict(val[NAMES].to_numpy(float)),saved.predicted_pm25.to_numpy(float))
            controls[sid]=(control,source)
        first=next(iter(controls.values()))[0]
        for control,_ in controls.values():
            for name in ('classifier','rise','nonrise'):assert joblib.hash(getattr(control.tail,name))==joblib.hash(getattr(first.tail,name))
        rises=fit_rises('inner',f'year_{year}',real,None,42,cutoff,first,threshold,folder/'fitted_rises')
        for sid,(control,source) in controls.items():
            for mode in FIXED:
                dest=folder/sid/mode;model=compose(control,rises,mode);p=save_result(dest,model,val,control)
                if mode=='phase_mse':np.testing.assert_array_equal(p,control.predict(val[NAMES].to_numpy(float)))
                rows.append(dict(year=year,spec_id=sid,candidate=mode,n_train=len(real),train_end=cutoff,
                    model_path=str(dest/'predictor.joblib'),predictions_path=str(dest/'predictions.csv'),**common.metrics(val.PM25.to_numpy(float),p)))
            pairings.append(dict(year=year,spec_id=sid,source_phase_model=str(source),same_year_rises_shared=True))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv',index=False)
    assert len(rows)==20 and len(FITS)==8
    prior_metrics=csv(PRIOR/'inner_metrics.csv')
    for row in rows:
        if row['candidate'] in ('original_hgb','phase_mse'):
            match=prior_metrics[prior_metrics.year.eq(row['year'])&prior_metrics.spec_id.eq(row['spec_id'])&prior_metrics.candidate.eq('phase_increment' if row['candidate']=='phase_mse' else 'original_hgb')]
            assert len(match)==1
            for metric in ('rmse_high','rmse_clean','bias_high','rmse_all'):assert row[metric]==float(match.iloc[0][metric])
    table=pd.DataFrame(rows);choices,summaries={},[]
    for fold,(_,_,years) in prev.FOLDS.items():
        comparisons=[]
        for candidate in CANDIDATES:
            outcomes=[]
            for year in years:
                pair=table[table.year.eq(year)&table.spec_id.eq(specs[fold]['id'])].set_index('candidate');old,new=pair.loc['original_hgb'],pair.loc[candidate]
                ob,nb=abs(old.bias_high),abs(new.bias_high)
                outcomes.append(dict(year=year,high_ratio=float(new.rmse_high/old.rmse_high),overall_ratio=float(new.rmse_all/old.rmse_all),
                    clean_ratio=float(new.rmse_clean/old.rmse_clean),abs_bias_ratio=float(nb/ob) if ob>=1 else None,near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True))
            mh=float(np.mean([r['high_ratio'] for r in outcomes]));ma=float(np.mean([r['overall_ratio'] for r in outcomes]));bb=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None];mb=float(np.mean(bb)) if bb else 1.
            eligible=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98 and max(r['overall_ratio'] for r in outcomes)<=1.05
                and max(r['clean_ratio'] for r in outcomes)<=1.10 and (mb<=.95 if bb else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            record=dict(fold=fold,candidate=candidate,outcomes=outcomes,inner_years=years,mean_high_ratio=mh,mean_abs_bias_ratio=mb,mean_overall_ratio=ma,eligible=eligible,score=.6*mh+.3*mb+.1*ma)
            comparisons.append(record);summaries.append(record)
        valid=[r for r in comparisons if r['eligible']];selected=min(valid,key=lambda r:(r['score'],r['candidate']))['candidate'] if valid else 'original_hgb'
        choices[fold]=dict(selected_candidate=selected,spec=specs[fold],inner_years=years,fallback=not bool(valid),comparisons=comparisons)
    dump(OUT/'inner_pairing_audits.json',pairings);dump(OUT/'inner_candidate_summaries.json',summaries)
    dump(OUT/'inner_selection_frozen.json',dict(decisions=choices,no_outer_data_used=True,inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv'),protocol_sha256=prev.sha(OUT/'protocol_before_fitting.json')))
    event('selection_frozen',choices={f:r['selected_candidate'] for f,r in choices.items()})
    return choices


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
    return phase.prepare_frame(frame,data,ids)


def outer_stage(data,choices):
    rows,bins,phases,pairings=[],[],[],[]
    for fold,(end,val_end,_) in prev.FOLDS.items():
        labels=csv(prev.OLD/f'fold_{fold}/eligible_training_clusters.csv');ids=labels.endpoint_id.to_numpy(int)
        real=phase.prepare_frame(data.iloc[ids],data,ids);assert real.context_date.le(end).all()
        val0=data[data.date.gt(end)&data.date.le(val_end)];val=phase.prepare_frame(val0,data,val0.index.to_numpy(int))
        folder=OUT/f'fold_{fold}';folder.mkdir(parents=True);real.to_csv(folder/'real_training_inputs.csv',index=False);val.to_csv(folder/'validation_inputs.csv',index=False)
        threshold=threshold_for(real,f'outer_{fold}',end);yv=val.PM25.to_numpy(float);cache={}
        for seed in prev.SEEDS:
            for arm in ARMS:
                source=track(PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm/'phase_increment/predictor.joblib');control=joblib.load(source)['model']
                assert control.spec==choices[fold]['spec'] and control.feature_names==NAMES
                saved=csv(source.parent/'predictions.csv');assert saved.date.tolist()==val.context_date.tolist();np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),yv)
                np.testing.assert_array_equal(control.predict(val[NAMES].to_numpy(float)),saved.predicted_pm25.to_numpy())
                extra=generated_frame(data,fold,seed,arm);inputs=folder/f'seed_{seed}'/arm;inputs.mkdir(parents=True,exist_ok=True)
                if extra is not None:extra.to_csv(inputs/'generated_training.csv',index=False)
                frame,x,y,w=arrays(real,extra);fit_seed=int(control.tail.rise.random_state)
                key=(common.array_sha(x),common.array_sha(y),common.array_sha(w),fit_seed);reused=arm=='real_only' and key in cache
                if reused:rises=cache[key]
                else:
                    rises=fit_rises('outer',f'{fold}/{seed}/{arm}',real,extra,fit_seed,end,control,threshold,inputs/'fitted_rises')
                    if arm=='real_only':cache[key]=rises
                pairings.append(dict(fold=fold,seed=seed,arm=arm,source_phase_model=str(source),fit_seed=fit_seed,actual_new_fits=0 if reused else 2,
                    cache_reused=reused,n_real=len(real),n_generated=len(frame)-len(real),x_sha256=key[0],y_sha256=key[1],original_weights_sha256=key[2],threshold=threshold))
                models={mode:compose(control,rises,mode) for mode in FIXED};selected=choices[fold]['selected_candidate'];models['training_selected']=models[selected]
                for objective,model in models.items():
                    dest=inputs/objective;p=save_result(dest,model,val,control,copy_from=inputs/selected/'predictor.joblib' if objective=='training_selected' else None)
                    if objective=='phase_mse':np.testing.assert_array_equal(p,saved.predicted_pm25.to_numpy())
                    peak=int(np.argmax(yv));maximum=int(np.argmax(p))
                    rows.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,selected_candidate=selected,model_path=str(dest/'predictor.joblib'),predictions_path=str(dest/'predictions.csv'),
                        n_real=len(real),n_generated=len(frame)-len(real),peak_date=val.context_date.iloc[peak],peak_observed=float(yv[peak]),peak_prediction=float(p[peak]),
                        maximum_prediction_date=val.context_date.iloc[maximum],maximum_prediction=float(p[maximum]),observed_at_maximum_prediction=float(yv[maximum]),**common.metrics(yv,p)))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(yv>lo)&(yv<=hi);e=p[mask]-yv[mask];bins.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,bin_index=index,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,bias=float(e.mean()) if len(e) else None))
                    change=yv-val.PM25_lag1.to_numpy(float)
                    for name,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(yv),bool)),('high',yv>75)]:
                            mask=pmask&bmask;e=p[mask]-yv[mask];phases.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,phase=name,band=band,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,bias=float(e.mean()) if len(e) else None,mae=float(np.mean(abs(e))) if len(e) else None))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False);pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False);pd.DataFrame(phases).to_csv(OUT/'phase_metrics.csv',index=False)
                dump(OUT/'outer_pairing_audits.json',pairings);event('outer_arm_complete',fold=fold,seed=seed,arm=arm,selected=selected)
    assert len(rows)==135 and len(bins)==675 and len(phases)==810 and len(FITS)==50


def main():
    if OUT.exists():raise FileExistsError('Refusing to overwrite fixed experiment')
    OUT.mkdir(parents=True)
    for path in [Path(__file__),ROOT/'rise_amplitude_models.py',ROOT/'phase_increment_models.py',ROOT/'run_phase_increment_20261015.py',
        ROOT/'run_high_concentration_optimization.py',ROOT/'run_tail_augmentation_hgb_20261015.py',ROOT/'full_environment_gan.py',ROOT/'high_concentration_models.py',ROOT/'run_experiment.py',prev.SOURCE]:track(path)
    track(ROOT/'diagnose_rise_amplitude_design_20261015.py')
    for path in sorted((ROOT/'diagnostics/rise_amplitude_design_20261015').rglob('*')):
        if path.is_file():track(path)
    frozen=js(prev.OUT/'inner_selection_frozen.json');specs={f:r['environment_history_26']['guarded']['spec'] for f,r in frozen['decisions'].items()}
    protocol=dict(client_date='2026-10-15',new_candidates=NEW,selectable_candidates=CANDIDATES,fixed_methods=FIXED,feature_names=NAMES,
        baseline='original_hgb; retain prior phase_mse as existing zero-fit candidate, independently reproduce old metrics',
        rise_q75='fit weighted conditional positive-delta .75 quantile with old branch weights; final mixed concentration is not a .75 quantile',
        rise_fast4='only real rise delta >= unweighted real training-rise q90: x4 then rescale all real rise to original absolute mass; generated weights remain .25',
        threshold=dict(q=.90,method='linear',comparison='>=',uses='only eligible real training endpoints with delta>0'),
        frozen='phase classifier, nonrise expert, original base, pollution gate, spec and original26 inputs',
        parameters=prev.HGB,quantile=.75,fast_factor=4.,
        regularization_note='l2 parameter stays 1; sklearn pinball leaf line search ignores L2, so not equivalent effective regularization across losses',
        real_weights='original real flat8 >75, normalized within original real only sum=Nreal',synthetic_per_row_weight=.25,
        statistical_scope='intentional upper-tail/cost tilt of rising magnitude; phase probability and experts no longer one conditional-mean distribution',
        no_new_independent_events=True,no_new_physical_conservation=True,
        generated_context='old float32 endpoint, actual history via integer context_id; no shifting generated rows',
        original_GAN_physics_and_AP_quotas_unchanged=True,
        guards=dict(max_high_ratio=1.05,mean_high_ratio=.98,max_all_ratio=1.05,max_clean_ratio=1.10,mean_absolute_bias_ratio=.95,near_zero_abs_bias_threshold=1.,near_zero_bias_rule='nonworse; omit relative mean'),
        score='.6*mean_high_ratio+.3*mean_abs_bias_ratio+.1*mean_overall_ratio; candidate lexical tie-break',
        fallback='original_hgb',folds=prev.FOLDS,seeds=prev.SEEDS,arms=ARMS,frozen_specs=specs,
        expected_fits=dict(inner=8,outer=42,total=50,new_phase_classifier=0,new_nonrise=0,new_base=0,new_pollution_gate=0,new_GAN=0),
        threshold_metadata_computations=7,real_only_three_display_seeds_share_one_actual_seed42_fit=True,
        expected_rows=dict(inner=20,outer=135,concentration_bins=675,posthoc_phase=810),
        current_observed_PM_phase_or_fast_mask_never_inference_inputs=True,no_upper_concentration_clamp=True,
        diagnostics='observed rise/fall/unchanged groups are posthoc only; assess false peaks and all dates, do not tune from them',
        no_outer_selection=True,no_test_scoring=True,old_incumbents_replaced=False,existing_validation_is_exploratory=True,
        task='same-day estimation using current environment and observed history through t-1')
    dump(OUT/'protocol_before_fitting.json',protocol);snapshot=OUT/'code_snapshot';snapshot.mkdir()
    for path in SOURCES:
        if path.endswith('.py'):shutil.copy2(path,snapshot/Path(path).name)
    dump(OUT/'source_integrity_before.json',SOURCES)
    with threadpool_limits(4):
        data=prev.load_data();choices=inner_stage(data[data.date.le('2022-02-28')].copy(),specs);outer_stage(data,choices)
    assert all(prev.sha(path)==value for path,value in SOURCES.items())
    dump(OUT/'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,actual_new_regressor_fits=50,new_inner_fits=8,new_outer_fits=42,
        new_phase_classifier_fits=0,new_nonrise_fits=0,new_base_fits=0,new_pollution_gate_fits=0,new_GAN_fits=0,
        threshold_metadata_computations=len(THRESHOLDS),inner_metric_rows=20,outer_prediction_rows=135,outer_bin_rows=675,phase_rows=810,
        no_test_scoring=True,no_incumbent_replacement=True,only_training_inner_selection=True,existing_validation_is_exploratory=True))
    event('experiment_complete',actual_new_regressor_fits=50)


if __name__=='__main__':main()
