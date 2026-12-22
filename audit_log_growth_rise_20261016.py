"""Independent zero-fit log-growth target and inverse-transform audit.

No fitting runner or its target/inverse helpers are imported. The earlier
independent audit supplies source, binning and pinball-leaf equations only.
"""
from pathlib import Path
import json
import traceback
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from threadpoolctl import threadpool_limits
import audit_peak_rise_process_20261016 as A

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/log_growth_rise_20261016'
SOURCE=ROOT/'outputs/peak_rise_process_20261016'
ORIGINAL=ROOT/'outputs/class_consistency_20261013'
NAMES=list(A.NAMES);BASE=list(A.BASE);LAG=BASE.index('PM25_lag1')
NEW='log_growth_q75_38_soft'
CASES=['rise_q75_38_soft',NEW]
FIXED=['original_hgb',*CASES]
SOURCES={}
A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;js=A.js;csv=A.csv;load=A.load;npz=A.npz;same=A.same
FOLDS=A.FOLDS
FIT_CHECKS=[];PREDICTION_CHECKS=[]


def frozen_hashes(source):
    return dict(source_absolute_rise=joblib.hash(source.rise),whole_source_absolute=joblib.hash(source),
                **A.frozen_hashes(source.reference))


def independently_transform(y,lag):
    y,lag=np.asarray(y,float),np.asarray(lag,float)
    assert y.shape==lag.shape and np.isfinite(y).all() and np.isfinite(lag).all()
    assert (y>=0).all() and (lag>=0).all()
    return np.log1p(y)-np.log1p(lag)


def independently_inverse(g,lag):
    with np.errstate(over='raise',invalid='raise'):
        result=(lag+1.)*np.expm1(g)
    assert np.isfinite(result).all()
    return result


def check_fit(folder,source_folder,real,extra,cutoff,seed,reference):
    path=source_folder/'source_fit_arrays.npz'
    arrays=A.check_source_arrays(path,real,extra,cutoff)
    copied=npz(folder/'source_fit_arrays.npz')
    assert set(copied)==set(arrays)
    for key in arrays:same(copied[key],arrays[key])
    assert A.core.sha(folder/'source_fit_arrays.npz')==A.core.sha(path)
    shared=js(folder/'training_audit.json')
    assert Path(shared['source_npz_path']).resolve()==path.resolve()
    assert shared['source_npz_sha256']==A.core.sha(path)
    assert shared['frozen_hashes']==frozen_hashes(reference)
    assert shared['train_end']==cutoff and shared['fit_seed']==seed
    assert not shared['density_or_weight_recomputed'] and shared['target_offset_c']==1.
    assert shared['n_real']==len(real) and shared['n_generated']==(0 if extra is None else len(extra))
    for key,value in arrays.items():assert shared['full_array_sha256'][key]==A.core.array_sha(value)
    x,y,mask,w=[arrays[k] for k in ('full_x38','full_y','rise_mask','changed_full_weights')]
    lag=x[:,LAG];g=independently_transform(y,lag)
    assert (g[mask]>0).all()
    roundtrip_error=same(independently_inverse(g,lag),arrays['full_delta'],2e-12)
    xx,target,weight=x[mask],g[mask],w[mask]
    target_saved=npz(folder/'log_growth_target_arrays.npz')
    target_arrays=dict(full_log_growth=g,rise_log_growth=target,
        source_rise_mask=mask,source_full_x38=x,source_changed_full_weights=w)
    assert set(target_saved)==set(target_arrays)
    for key,value in target_arrays.items():same(target_saved[key],value)
    audit=js(folder/f'{NEW}_fit_audit.json');model=load(folder/f'{NEW}.joblib')
    assert type(model) is HistGradientBoostingRegressor
    parameters=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,
        l2_regularization=1.,early_stopping=False,loss='quantile',quantile=.75,random_state=seed)
    assert audit['parameters']==parameters and audit['dimension']==38 and audit['quantile']==.75
    assert audit['kind']==NEW and audit['feature_names']==NAMES and audit['fit_seed']==seed
    assert audit['n_train']==len(target) and model.n_features_in_==38 and model.n_iter_==200
    assert not model.warm_start and not model.do_early_stopping_ and len(model._predictors)==200
    for key,value in parameters.items():assert model.get_params()[key]==value
    for key,value in [('fit_X',xx),('fit_y',target),('fit_weight',weight),
                      ('full_log_growth',g),('full_weights',w)]:
        assert audit[key+'_sha256']==A.core.array_sha(value)
    same(audit['fit_weight_sum'],weight.sum())
    baseline_error=same(model._baseline_prediction.ravel()[0],A.quantile(target,weight,.75),1e-13)
    bin_error=A.check_bins(model,xx)
    leaf_error,leaves=A.check_pinball_leaves(model,xx,target,weight)
    FIT_CHECKS.append(dict(folder=str(folder),fit_seed=seed,
        exact_original_inputs_weights_mask_and_new_g_target=True,
        full_target_roundtrip_max_abs_error=roundtrip_error,
        q75_baseline_abs_error=baseline_error,all38_bin_threshold_max_abs_error=bin_error,
        first5_pinball_leaf_max_abs_error=leaf_error,first5_verified_leaves=leaves))
    return model


def check_prediction(row,frame,parent,rise,mode):
    saved=csv(row['predictions_path']);blob=load(row['model_path']);model=blob['model']
    assert blob['feature_names']==NAMES and blob['source_referenced_not_standalone']
    assert blob['task']=='same_day' and blob['exploratory'] and not blob['formally_adopted']
    assert model.feature_names==NAMES and model.base_names==BASE and model.mode==mode
    x=frame[NAMES].to_numpy(float);y=frame.PM25.to_numpy(float);lag=x[:,LAG]
    assert saved.date.tolist()==frame.context_date.tolist()
    same(saved.observed_pm25,y);same(saved.observed_lag1,lag)
    details=model.predict_details(x)
    for key,value in details.items():same(saved[key],value)
    same(model.predict(x),saved.predicted_pm25)
    if mode==NEW:
        source_path=parent/'rise_q75_38_soft/predictor.joblib'
        source=csv(source_path.parent/'predictions.csv')
        assert Path(model.source_path).resolve()==source_path.resolve()
        assert model.source_sha256==A.core.sha(source_path)
        assert model.rise_sha256==A.core.sha(model.rise_path)
        assert A.core.semantic_hash(model.rise)==A.core.semantic_hash(rise)
        # Independent inverse: current observed y/phase is absent here.
        raw_g=rise.predict(x);g=np.maximum(0.,raw_g)
        raw_up=independently_inverse(raw_g,lag);up=independently_inverse(g,lag)
        p=source.rise_probability.to_numpy(float)
        down=source.nonrise_magnitude.to_numpy(float)
        raw_down=source.raw_nonrise_magnitude.to_numpy(float)
        raw_tail=lag+p*raw_up-(1-p)*raw_down
        unfloored=lag+p*up-(1-p)*down
        tail=np.maximum(0.,unfloored)
        base=source.base_prediction.to_numpy(float)
        prediction=base+source.mixing_fraction.to_numpy(float)*(tail-base)
        expected=dict(raw_log_growth=raw_g,log_growth=g,log_growth_floor_applied=raw_g<0,
            raw_rise_magnitude=raw_up,rise_magnitude=up,rise_floor_applied=raw_g<0,
            predicted_pm25=prediction,tail_prediction=tail,raw_tail_prediction=raw_tail,
            raw_phase_tail_prediction=raw_tail,phase_tail_prediction=tail,
            phase_tail_floor_applied=unfloored<0,predicted_tail_increment=tail-lag,
            phase_predicted_increment=tail-lag,phase_weight_used=p,
            reference_absolute_raw_rise_magnitude=source.raw_rise_magnitude.to_numpy(float))
        for key,value in expected.items():same(saved[key],value)
        for key in ('rise_probability','reference_rise_probability','phase_weight_used',
                    'raw_nonrise_magnitude','nonrise_magnitude','nonrise_floor_applied',
                    'nonrise_upper_applied','base_prediction','gate_probability',
                    'mixing_fraction','original_prediction','source_density_raw_rise_magnitude'):
            same(saved[key],source[key])
    else:
        source_path=parent/mode/'predictor.joblib'
        source=csv(source_path.parent/'predictions.csv')
        assert Path(model.source_path).resolve()==source_path.resolve()
        assert model.source_sha256==A.core.sha(source_path)
        for key in details:same(saved[key],source[key])
    p=saved.predicted_pm25.to_numpy(float)
    mm=A.core.metrics(y,p)
    A.core.check_numbers({k:v for k,v in mm.items() if k in row},row)
    PREDICTION_CHECKS.append(dict(model_path=row['model_path'],mode=mode,
        reload_frozen_soft_components_and_independent_inverse_formula_exact=True))
    return p


def rebuilt_selection(inner,specs):
    decisions={}
    for fold,(_,_,years) in FOLDS.items():
        candidates=[]
        for mode in CASES:
            stats=[]
            for year in years:
                pair=inner[inner.year.eq(year)&inner.spec_id.eq(specs[fold]['id'])].set_index('candidate')
                a,b=pair.loc['original_hgb'],pair.loc[mode]
                ob,nb=abs(a.bias_high),abs(b.bias_high)
                stats.append((b.rmse_high/a.rmse_high,b.rmse_all/a.rmse_all,
                    b.rmse_clean/a.rmse_clean,nb/ob if ob>=1 else None,nb<=ob if ob<1 else True))
            mh=float(np.mean([s[0] for s in stats]));ma=float(np.mean([s[1] for s in stats]))
            bs=[s[3] for s in stats if s[3] is not None];mb=float(np.mean(bs)) if bs else 1.
            eligible=bool(max(s[0] for s in stats)<=1.05 and mh<=.98 and max(s[1] for s in stats)<=1.05
                and max(s[2] for s in stats)<=1.10 and (mb<=.95 if bs else True) and all(s[4] for s in stats))
            if eligible:candidates.append((.6*mh+.3*mb+.1*ma,mode))
        decisions[fold]=min(candidates)[1] if candidates else 'original_hgb'
    return decisions


def main():
    assert OUT.is_dir() and js(OUT/'experiment_complete.json')['completed']
    assert not (OUT/'integrity_audit.json').exists(),'Refusing audit overwrite'
    track(__file__);track(A.__file__)
    prior_audit=js(SOURCE/'integrity_audit.json')
    assert prior_audit['verified'] and prior_audit['status']=='passed'
    protocol=js(OUT/'protocol_before_fitting.json')
    assert protocol['fixed_methods']==FIXED and protocol['selectable_candidates']==CASES
    assert protocol['input_names']==protocol['rise_input_names']==NAMES
    assert protocol['target_offset_c']==1.
    assert protocol['parameters']['loss']=='quantile' and protocol['parameters']['quantile']==.75
    integrity=js(OUT/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():
        assert A.core.sha(path)==digest,path
        track(path)
    for path,digest in js(OUT/'code_snapshot_hashes.json').items():
        assert A.core.sha(path)==digest and A.core.sha(OUT/'code_snapshot'/Path(path).name)==digest
    fits=csv(OUT/'fit_counts.csv')
    assert len(fits)==25 and fits.actual_new_rise_fits.eq(1).all() and fits.kind.eq(NEW).all()
    assert fits.stage.eq('inner').sum()==4 and fits.stage.eq('outer').sum()==21
    assert len(fits.folder.unique())==25 and len(fits[['stage','key']].drop_duplicates())==25
    frozen=js(OUT/'inner_selection_frozen.json');assert frozen['no_outer_data_used']
    assert frozen['inner_metrics_sha256']==A.core.sha(OUT/'inner_metrics.csv')
    assert frozen['protocol_sha256']==A.core.sha(OUT/'protocol_before_fitting.json')
    choices=frozen['decisions'];specs={f:r['spec'] for f,r in choices.items()}
    assert specs==protocol['frozen_specs']
    inner=csv(OUT/'inner_metrics.csv');assert len(inner)==15 and set(inner.candidate)==set(FIXED)
    inner_pairings=js(OUT/'inner_pairing_audits.json');assert len(inner_pairings)==5
    data=A.core.load_data('2022-02-28')
    for year in sorted(inner.year.unique()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        cutoff=str((start-pd.Timedelta(days=1)).date());folder=OUT/'inner'/f'year_{year}'
        r0=data.iloc[7:].loc[data.iloc[7:].date.lt(start)];v0=data.loc[data.date.between(start,end)]
        real=A.process.frame38(r0,data,r0.index.to_numpy(int))
        val=A.process.frame38(v0,data,v0.index.to_numpy(int))
        A.process.input_file(folder/'real_training_inputs.csv',real,data)
        A.process.input_file(folder/'validation_inputs.csv',val,data)
        assert A.core.sha(folder/'real_training_inputs.csv')==A.core.sha(SOURCE/'inner'/f'year_{year}'/'real_training_inputs.csv')
        group=inner[inner.year.eq(year)];parent=SOURCE/'inner'/f'year_{year}'
        first=load(parent/group.iloc[0].spec_id/'rise_q75_38_soft/predictor.joblib')['model']
        rise=check_fit(folder/'fitted_rises',parent/'fitted_rises',real,None,cutoff,42,first)
        for sid,sub in group.groupby('spec_id',sort=False):
            reference=load(parent/sid/'rise_q75_38_soft/predictor.joblib')['model']
            paired=next(p for p in inner_pairings if p['year']==int(year) and p['spec_id']==sid)
            assert paired['frozen_hashes']==frozen_hashes(reference)
            for name in ('source_absolute_rise','process_classifier','old_phase_classifier','nonrise'):
                assert frozen_hashes(reference)[name]==frozen_hashes(first)[name]
            for row in sub.to_dict('records'):
                assert row['train_end']==cutoff and row['n_train']==len(real)
                check_prediction(row,val,parent/sid,rise,row['candidate'])
        print(f'Inner year {year}: independent log target, q75 leaves and inverse checked.',flush=True)
    assert len(FIT_CHECKS)==4
    rebuilt=rebuilt_selection(inner,specs)
    assert rebuilt=={f:r['selected_candidate'] for f,r in choices.items()}
    print('Inner selection independently rebuilt before outer numeric reads.',flush=True)
    data=A.core.load_data('2023-08-31')
    outer=csv(OUT/'validation_metrics.csv');assert len(outer)==108
    bins=csv(OUT/'concentration_bin_metrics.csv');assert len(bins)==540
    phases=csv(OUT/'phase_metrics.csv');assert len(phases)==648
    pairings=js(OUT/'outer_pairing_audits.json');assert len(pairings)==27
    assert sum(p['actual_new_rise_fits'] for p in pairings)==21
    physical=[];aliases=0;bin_error=phase_error=0.
    for fold,(cutoff,val_end,_) in FOLDS.items():
        folder=OUT/f'fold_{fold}'
        inventory=csv(ORIGINAL/f'fold_{fold}'/'eligible_training_clusters.csv')
        ids=inventory.endpoint_id.to_numpy(int)
        real=A.process.frame38(data.iloc[ids],data,ids)
        v0=data.loc[data.date.gt(cutoff)&data.date.le(val_end)]
        val=A.process.frame38(v0,data,v0.index.to_numpy(int))
        A.process.input_file(folder/'real_training_inputs.csv',real,data)
        A.process.input_file(folder/'validation_inputs.csv',val,data)
        quota=js(ORIGINAL/f'fold_{fold}'/'quota_capped_inverse.json')
        prep=js(ORIGINAL/f'fold_{fold}'/'fold_preprocessing.json')
        centers=csv(ORIGINAL/f'fold_{fold}'/'cluster_centers.csv')
        real_rise=None;real_predictions=None
        for seed in (42,2026,3407):
            for arm in ('real_only','bootstrap','parent_epoch100'):
                parent=SOURCE/f'fold_{fold}'/f'seed_{seed}'/arm
                actual_parent=SOURCE/f'fold_{fold}'/f'seed_{42 if arm=="real_only" else seed}'/arm
                dest=folder/f'seed_{seed}'/arm
                reference=load(parent/'rise_q75_38_soft/predictor.joblib')['model']
                fit_seed=int(reference.rise.random_state)
                pairing=next(p for p in pairings if p['fold']==fold and p['seed']==seed and p['arm']==arm)
                assert pairing['frozen_hashes']==frozen_hashes(reference) and pairing['fit_seed']==fit_seed
                assert Path(pairing['source_training_parent']).resolve()==actual_parent.resolve()
                extra=A.core.generated(data,fold,seed,arm,cutoff)
                if extra is not None:
                    extra=A.process.frame38(extra,data,extra.context_id.to_numpy(int))
                    A.process.input_file(dest/'generated_training.csv',extra,data,generated=arm=='parent_epoch100')
                    assert A.core.sha(dest/'generated_training.csv')==A.core.sha(parent/'generated_training.csv')
                    if arm=='parent_epoch100':
                        quality=A.core.physical_quality(extra,data.loc[data.date.le(cutoff)],quota['total'])
                        A.core.check_numbers(quality,js(dest/'generator_quality.json'));assert quality['passed']
                        same(A.core.classify(extra,prep['selection']['selected'],centers,prep['clustering']),extra.assigned_cluster.to_numpy(int))
                        counts=np.bincount(extra.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
                        same(counts,np.asarray(quota['quotas']));assert (counts<=3*np.asarray(quota['ap_counts'])).all()
                        physical.append(dict(fold=fold,seed=seed,AP_and_quotas_exact=True,**quality))
                reused=arm=='real_only' and seed!=42
                assert pairing['cache_reused']==reused and pairing['actual_new_rise_fits']==(0 if reused else 1)
                if reused:
                    assert not (dest/'fitted_rises').exists()
                    rise=real_rise;aliases+=1
                else:
                    rise=check_fit(dest/'fitted_rises',actual_parent/'fitted_rises',real,extra,cutoff,fit_seed,reference)
                    if arm=='real_only':real_rise=rise
                group=outer[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)];assert len(group)==4
                predictions={}
                for row in group.to_dict('records'):
                    objective=row['objective'];mode=choices[fold]['selected_candidate'] if objective=='training_selected' else objective
                    assert row['selected_candidate']==choices[fold]['selected_candidate']
                    assert row['n_real']==len(real) and row['n_generated']==(0 if extra is None else len(extra))
                    p=check_prediction(row,val,parent,rise,mode);predictions[objective]=p
                    y=val.PM25.to_numpy(float);delta=y-val.PM25_lag1.to_numpy(float)
                    peak,maximum=int(np.argmax(y)),int(np.argmax(p))
                    assert row['peak_date']==val.context_date.iloc[peak] and row['maximum_prediction_date']==val.context_date.iloc[maximum]
                    A.core.check_numbers(dict(peak_observed=y[peak],peak_prediction=p[peak],maximum_prediction=p[maximum],observed_at_maximum_prediction=y[maximum]),row)
                    br=bins[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)&bins.objective.eq(objective)];assert len(br)==5
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        m=(y>lo)&(y<=hi);error=p[m]-y[m];rr=br[br.bin_index.eq(index)];assert len(rr)==1
                        bin_error=max(bin_error,A.core.check_numbers(dict(n=int(m.sum()),
                            rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                            bias=float(error.mean()) if len(error) else None),rr.iloc[0]))
                    ph=phases[phases.fold.eq(fold)&phases.seed.eq(seed)&phases.arm.eq(arm)&phases.objective.eq(objective)];assert len(ph)==6
                    for phase,pm in [('rise',delta>0),('fall',delta<0),('unchanged',delta==0)]:
                        for band,bm in [('all',np.ones(len(y),bool)),('high',y>75)]:
                            m=pm&bm;error=p[m]-y[m];rr=ph[ph.phase.eq(phase)&ph.band.eq(band)];assert len(rr)==1
                            phase_error=max(phase_error,A.core.check_numbers(dict(n=int(m.sum()),
                                rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                                bias=float(error.mean()) if len(error) else None,
                                mae=float(np.mean(abs(error))) if len(error) else None),rr.iloc[0]))
                same(predictions['training_selected'],predictions[choices[fold]['selected_candidate']])
                assert A.core.sha(dest/'training_selected/predictor.joblib')==A.core.sha(dest/choices[fold]['selected_candidate']/'predictor.joblib')
                if arm=='real_only':
                    if real_predictions is None:real_predictions=predictions
                    else:
                        for mode in predictions:same(predictions[mode],real_predictions[mode])
        print(f'Outer fold {fold}: inverse formula, source contexts and G/AP checks passed.',flush=True)
    assert len(FIT_CHECKS)==25 and aliases==6 and len(physical)==9
    assert len(PREDICTION_CHECKS)==123
    assert len(list(OUT.glob('inner/year_*/fitted_rises/*_fit_audit.json')))==4
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_rises/*_fit_audit.json')))==21
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==108
    events=[json.loads(line) for line in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[r for r in events if r['event']=='rise_fitted']
    assert len(fitted)==25 and [r['cumulative_fits'] for r in fitted]==list(range(1,26))
    si=next(i for i,r in enumerate(events) if r['event']=='selection_frozen')
    assert all(i>si for i,r in enumerate(events) if r.get('stage')=='outer' or r['event']=='outer_arm_complete')
    assert events[-1]['event']=='experiment_complete'
    assert all(A.core.sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,
        actual_new_rise_regressor_fits=25,inner_rise_fits=4,outer_rise_fits=21,
        all25_NPZ_copies_weights_masks_input_and_independent_log_target_exact=True,
        all25_q75_baselines_first5_pinball_leaves_and38bins_verified=True,
        all123_reloaded_predictions_independent_growth_inverse_and_soft_formula_exact=True,
        all_frozen_absolute_reference_p38_p26_nonrise_base_gate_GAN_components_unchanged=True,
        inner_selection_reconstructed_before_outer=True,inner_prediction_rows=15,outer_prediction_rows=108,
        bin_rows_verified=540,phase_rows_verified=648,bin_max_abs_error=bin_error,phase_max_abs_error=phase_error,
        real_only_alias_slots=6,real_only_display_slot_predictions_identical=True,
        all9_GAN_physics_AP_and_quota_checks_passed=True,
        raw_g_dimensionless_and_inverse_amplitude_ugm3_fields_distinct=True,
        no_original_test_numeric_parse_after_20230831=True,no_new_fits_by_audit=True,
        source_files_and_code_snapshots_unchanged=True,existing_validation_is_exploratory=True,
        final_composite_not_a_calibrated_quantile=True,no_incumbent_replacement=True,
        selected=rebuilt,fit_checks=FIT_CHECKS,prediction_checks=PREDICTION_CHECKS,
        GAN_quality_checks=physical,source_sha256=SOURCES,auditor_script_sha256=A.core.sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('fit_checks','prediction_checks',
        'GAN_quality_checks','source_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:
        with threadpool_limits(4):main()
    except Exception:
        traceback.print_exc()
        raise
