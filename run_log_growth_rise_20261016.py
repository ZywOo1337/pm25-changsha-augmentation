"""Pre-frozen 25-fit log-growth target comparison with fixed q75/process38/soft.

Only one new log-growth rise regressor is fitted per staged bundle. Inputs and
weights remain exact source NPZ values. The target alone is transformed.
Explicit --run required. --preflight and --print-protocol create no OUT.
"""
from pathlib import Path
import argparse
import ast
import json
import shutil
import time
import run_high_concentration_optimization as prev  # sklearn before torch
import run_density_rise_20261015 as density
import run_tail_augmentation_hgb_20261015 as common
import run_peak_rise_process_20261016 as absolute
from log_growth_rise_models_20261016 import (FrozenPredictorReference,
    LogGrowthRiseComposite, log_growth_target, inverse_growth)
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = prev.ROOT
OUT = ROOT/'outputs/log_growth_rise_20261016'
PRIOR = ROOT/'outputs/peak_rise_process_20261016'
BASE, NAMES = list(density.BASE), list(density.NAMES)
LAG = BASE.index('PM25_lag1')
ARMS = tuple(density.ARMS)
NEW = 'log_growth_q75_38_soft'
CANDIDATES = ('rise_q75_38_soft', NEW)
FIXED = ('original_hgb', *CANDIDATES)
SOURCES, FITS = {}, []


def track(path):
    path = Path(path).resolve()
    digest = prev.sha(path)
    if str(path) in SOURCES:
        assert SOURCES[str(path)] == digest, f'Changed source: {path}'
    SOURCES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False), encoding='utf-8')


def event(name, **values):
    row = dict(event=name, **values)
    with (OUT/'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def protocol(specs):
    return dict(client_date='2026-10-16',experiment='fixed q75 process38 soft: absolute increment versus log-growth target',
        fixed_methods=FIXED,selectable_candidates=CANDIDATES,fallback='original_hgb',
        input_names=NAMES,rise_input_names=NAMES,new_method=NEW,
        source_input_arrays=['full_x38','full_y','full_delta','rise_mask','changed_full_weights'],
        source_arrays='exact staged source_fit_arrays.npz from audited peak_rise_process; original density NPZ byte-identical',
        target='g=log1p(full_y)-log1p(full_x38[:,20]); c=1 fixed',target_offset_c=1.,
        inverse='raw_up=(lag+1)*expm1(raw_g); up=(lag+1)*expm1(max(0,raw_g))',
        raw_growth_field='raw_log_growth',floored_growth_field='log_growth',growth_floor_field='log_growth_floor_applied',
        raw_rise_magnitude_units='ug/m3 inverse-transformed amplitude, not dimensionless g',
        training_mask='unchanged source rise_mask',sample_weights='unchanged changed_full_weights[rise_mask]',
        density_weights_AP_quotas_generated_rows_history_contexts_physical_GAN_rules_unchanged=True,
        parameters=dict(prev.HGB,loss='quantile',quantile=.75),
        routing='continuous frozen p38 soft only',phase_weight_used='same frozen p38; no threshold selection',
        frozen='source absolute q75_38, p38/p26, nonrise, base, pollution gate, original tail/spec, all GAN',
        formula='tail=max(0,lag+p38*up-(1-p38)*down); prediction=base+mix*(tail-base)',
        no_new_physical_mechanism_or_information=True,no_novelty_claim=True,
        infinite_conditional_quantile_monotone_transform_adds_no_information=True,
        finite_model_log_target_pinball_and_absolute_increment_pinball_are_different_objectives=True,
        final_composite_is_not_calibrated_q75=True,no_upper_prediction_clamp=True,
        expm1_overflow='raise; no silent clipping',
        guards=dict(max_high_ratio=1.05,mean_high_ratio=.98,max_all_ratio=1.05,max_clean_ratio=1.10,
            mean_absolute_bias_ratio=.95,near_zero_abs_bias_threshold=1.,near_zero_bias_rule='nonworse; exclude relative mean'),
        score='.6*mean_high_ratio+.3*mean_abs_bias_ratio+.1*mean_overall_ratio; lexical tie-break',
        inner_selection_against='original_hgb',inner_selection_before_outer=True,
        folds=prev.FOLDS,seeds=prev.SEEDS,arms=ARMS,frozen_specs=specs,
        expected_actual_fits=dict(inner_rise_regressors=4,outer_rise_regressors=21,total=25,
            new_GAN=0,new_classifier=0,new_nonrise=0,new_base=0,new_pollution_gate=0),
        expected_rows=dict(inner=15,outer=108,bins=540,posthoc_phase=648,actual_fit_bundles=25,outer_pairings=27),
        staged_fit_bundles='4 inner +21 outer; no cross-stage de-duplication; not independent datasets',
        real_only_three_display_seeds_share_one_actual_seed42_model=True,
        source_referenced_models_depend_on_absolute_source_paths=True,runtime_cache_not_serialized=True,
        task='same-day estimation; current environment and observed history through t-1',
        true_current_PM_and_phase_absent_from_inference=True,no_test_read_or_scoring=True,
        existing_validation_is_exploratory=True,no_incumbent_replacement=True)

def frozen_hashes(source):
    assert source.mode=='rise_q75_38_soft' and source.dimension==38 and source.quantile==.75 and source.route=='soft'
    return dict(source_absolute_rise=joblib.hash(source.rise),whole_source_absolute=joblib.hash(source),
        **absolute.frozen_hashes(source.reference))

def load_source_arrays(parent):
    folder=Path(parent)/'fitted_rises'
    audit=js(folder/'training_audit.json')
    path=track(folder/'source_fit_arrays.npz')
    with np.load(path,allow_pickle=False) as stored:
        arrays={k:stored[k].copy() for k in stored.files}
    for key,value in arrays.items():
        assert common.array_sha(value)==audit['full_array_sha256'][key],(path,key)
    assert prev.sha(path)==audit['source_npz_sha256']
    track(audit['source_npz_path']);assert prev.sha(audit['source_npz_path'])==prev.sha(path)
    x,y,delta,rise,w=(arrays[k] for k in ('full_x38','full_y','full_delta','rise_mask','changed_full_weights'))
    assert x.shape==(len(delta),38) and rise.dtype==bool and w.shape==delta.shape
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(w).all() and (w>0).all()
    np.testing.assert_array_equal(x[:,:26],arrays['full_x26'])
    np.testing.assert_array_equal(delta,y-x[:,LAG]);np.testing.assert_array_equal(rise,delta>0)
    np.testing.assert_array_equal(w[rise],arrays['rise_weights'])
    assert len(x)==audit['n_real']+audit['n_generated'] and (w[audit['n_real']:] ==.25).all()
    g=log_growth_target(y,x[:,LAG])
    assert np.isfinite(g).all() and (g[rise]>0).all()
    np.testing.assert_allclose(inverse_growth(g,x[:,LAG]),delta,rtol=1e-12,atol=1e-12)
    return arrays,audit,path

def fit_rises(stage,key,parent,seed,reference,folder):
    arrays,old_audit,source=load_source_arrays(parent)
    assert old_audit['fit_seed']==seed
    folder.mkdir(parents=True)
    shutil.copy2(source,folder/'source_fit_arrays.npz')
    assert prev.sha(folder/'source_fit_arrays.npz')==SOURCES[str(source)]
    refhash=frozen_hashes(reference)
    shared=dict(stage=stage,key=key,fit_seed=seed,train_end=old_audit['train_end'],
        n_real=old_audit['n_real'],n_generated=old_audit['n_generated'],n_rise=old_audit['n_rise'],
        source_npz_path=str(source),source_npz_sha256=prev.sha(source),saved_npz_path=str(folder/'source_fit_arrays.npz'),
        source_training_audit_path=str(Path(parent)/'fitted_rises/training_audit.json'),
        full_array_sha256={k:common.array_sha(v) for k,v in arrays.items()},frozen_hashes=refhash,
        density_or_weight_recomputed=False,target_offset_c=1.)
    dump(folder/'training_audit.json',shared)
    x,y,rise,w=(arrays[k] for k in ('full_x38','full_y','rise_mask','changed_full_weights'))
    g=log_growth_target(y,x[:,LAG])
    fit_x,fit_y,fit_w=x[rise],g[rise],w[rise]
    np.savez_compressed(folder/'log_growth_target_arrays.npz',full_log_growth=g,rise_log_growth=fit_y,
        source_rise_mask=rise,source_full_x38=x,source_changed_full_weights=w)
    params=dict(prev.HGB,random_state=seed,loss='quantile',quantile=.75)
    assert reference.rise.get_params()==HistGradientBoostingRegressor(**params).get_params()
    record=dict(shared,kind=NEW,dimension=38,quantile=.75,parameters=params,feature_names=NAMES,
        n_train=len(fit_y),actual_new_rise_fits=1,fit_X_sha256=common.array_sha(fit_x),
        fit_y_sha256=common.array_sha(fit_y),fit_weight_sha256=common.array_sha(fit_w),
        full_log_growth_sha256=common.array_sha(g),fit_weight_sum=float(fit_w.sum()),
        full_weights_sha256=common.array_sha(w),target_units='dimensionless log((y+1)/(lag+1))')
    dump(folder/f'{NEW}_fit_audit.json',record)
    started=time.perf_counter()
    model=HistGradientBoostingRegressor(**params).fit(fit_x,fit_y,sample_weight=fit_w)
    path=folder/f'{NEW}.joblib';joblib.dump(model,path,compress=3)
    np.testing.assert_array_equal(joblib.load(path).predict(fit_x),model.predict(fit_x))
    FITS.append(dict(stage=stage,key=key,kind=NEW,dimension=38,quantile=.75,fit_seed=seed,
        actual_new_rise_fits=1,folder=str(folder),model_path=str(path),source_npz_path=str(source),
        seconds=time.perf_counter()-started))
    pd.DataFrame(FITS).to_csv(OUT/'fit_counts.csv',index=False)
    assert frozen_hashes(reference)==refhash
    event('rise_fitted',stage=stage,key=key,kind=NEW,cumulative_fits=len(FITS))
    return path,shared

def source_models(parent,frame,spec):
    original_path=track(Path(parent)/'original_hgb/predictor.joblib')
    absolute_path=track(Path(parent)/'rise_q75_38_soft/predictor.joblib')
    original=joblib.load(original_path)['model'];source=joblib.load(absolute_path)['model']
    assert original.spec==source.spec==spec and original.feature_names==source.feature_names==NAMES
    frozen_hashes(source)
    x=frame[NAMES].to_numpy(float)
    for model,path in [(original,original_path),(source,absolute_path)]:
        saved=csv(path.parent/'predictions.csv')
        assert saved.date.tolist()==frame.context_date.tolist()
        np.testing.assert_array_equal(saved.observed_pm25.to_numpy(float),frame.PM25.to_numpy(float))
        np.testing.assert_array_equal(model.predict(x),saved.predicted_pm25.to_numpy(float))
    return source,original_path,absolute_path

def compose(original_path,absolute_path,rise_path):
    models={'original_hgb':FrozenPredictorReference(str(original_path),prev.sha(original_path),NAMES,BASE),
        'rise_q75_38_soft':FrozenPredictorReference(str(absolute_path),prev.sha(absolute_path),NAMES,BASE,'rise_q75_38_soft'),
        NEW:LogGrowthRiseComposite(str(absolute_path),prev.sha(absolute_path),str(Path(rise_path).resolve()),
            prev.sha(rise_path),NAMES,BASE)}
    assert tuple(models)==FIXED
    return models

def save_result(folder,model,frame,source,copy_from=None):
    folder.mkdir(parents=True)
    x=frame[NAMES].to_numpy(float)
    details,ref=model.predict_details(x),source.predict_details(x)
    for name in ('base_prediction','gate_probability','mixing_fraction','original_prediction'):
        np.testing.assert_array_equal(details[name],ref[name])
    if model.mode!='original_hgb':
        for name in ('rise_probability','phase_weight_used','reference_rise_probability',
                     'raw_nonrise_magnitude','nonrise_magnitude','nonrise_floor_applied','nonrise_upper_applied'):
            np.testing.assert_array_equal(details[name],ref[name])
    if isinstance(model,LogGrowthRiseComposite):
        assert frozen_hashes(model.reference)==frozen_hashes(source)
        np.testing.assert_array_equal(details['raw_log_growth'],model.rise.predict(x))
        np.testing.assert_array_equal(details['log_growth'],np.maximum(0.,details['raw_log_growth']))
        np.testing.assert_array_equal(details['rise_magnitude'],inverse_growth(details['log_growth'],x[:,LAG]))
        np.testing.assert_array_equal(details['raw_rise_magnitude'],inverse_growth(details['raw_log_growth'],x[:,LAG]))
    elif model.mode=='original_hgb':
        np.testing.assert_array_equal(details['predicted_pm25'],ref['original_prediction'])
    else:
        for key in ref:np.testing.assert_array_equal(details[key],ref[key])
    prediction=details['predicted_pm25']
    assert np.isfinite(prediction).all() and (prediction>=0).all()
    if copy_from is None:
        joblib.dump(dict(model=model,feature_names=NAMES,mode=model.mode,task='same_day',exploratory=True,
            formally_adopted=False,source_referenced_not_standalone=True),folder/'predictor.joblib',compress=3)
    else:shutil.copy2(copy_from,folder/'predictor.joblib')
    reloaded=joblib.load(folder/'predictor.joblib')['model'].predict_details(x)
    assert reloaded.keys()==details.keys()
    for key in details:np.testing.assert_array_equal(reloaded[key],details[key])
    pd.DataFrame(dict(date=frame.context_date.to_numpy(),observed_pm25=frame.PM25.to_numpy(float),
        observed_lag1=frame.PM25_lag1.to_numpy(float),**details)).to_csv(folder/'predictions.csv',index=False)
    return prediction

def select_inner(rows,specs):
    table = pd.DataFrame(rows)
    choices,summaries = {},[]
    for fold,(_,_,years) in prev.FOLDS.items():
        comparisons = []
        for candidate in CANDIDATES:
            outcomes = []
            for year in years:
                pair = table[table.year.eq(year)&table.spec_id.eq(specs[fold]['id'])].set_index('candidate')
                old,new = pair.loc['original_hgb'],pair.loc[candidate]
                ob,nb = abs(old.bias_high),abs(new.bias_high)
                outcomes.append(dict(year=year,high_ratio=float(new.rmse_high/old.rmse_high),
                    overall_ratio=float(new.rmse_all/old.rmse_all),clean_ratio=float(new.rmse_clean/old.rmse_clean),
                    abs_bias_ratio=float(nb/ob) if ob>=1 else None,
                    near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True))
            mh = float(np.mean([r['high_ratio'] for r in outcomes]))
            ma = float(np.mean([r['overall_ratio'] for r in outcomes]))
            bb = [r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]
            mb = float(np.mean(bb)) if bb else 1.
            eligible = bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98
                and max(r['overall_ratio'] for r in outcomes)<=1.05
                and max(r['clean_ratio'] for r in outcomes)<=1.10
                and (mb<=.95 if bb else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            row = dict(fold=fold,candidate=candidate,outcomes=outcomes,inner_years=years,
                mean_high_ratio=mh,mean_abs_bias_ratio=mb,mean_overall_ratio=ma,
                eligible=eligible,score=.6*mh+.3*mb+.1*ma)
            comparisons.append(row);summaries.append(row)
        valid = [r for r in comparisons if r['eligible']]
        selected = min(valid,key=lambda r:(r['score'],r['candidate']))['candidate'] if valid else 'original_hgb'
        choices[fold] = dict(selected_candidate=selected,spec=specs[fold],inner_years=years,
            fallback=not bool(valid),comparisons=comparisons)
    dump(OUT/'inner_candidate_summaries.json',summaries)
    dump(OUT/'inner_selection_frozen.json',dict(decisions=choices,no_outer_data_used=True,
        inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv'),
        protocol_sha256=prev.sha(OUT/'protocol_before_fitting.json')))
    event('selection_frozen',choices={f:r['selected_candidate'] for f,r in choices.items()})
    return choices


def inner_stage(specs):
    needed,rows,pairings = {},[],[]
    for fold,(_,_,years) in prev.FOLDS.items():
        for year in years:
            needed.setdefault(year,{})[specs[fold]['id']] = specs[fold]
    for year,routes in sorted(needed.items()):
        source_parent = PRIOR/'inner'/f'year_{year}'
        real = csv(source_parent/'real_training_inputs.csv')
        val = csv(source_parent/'validation_inputs.csv')
        cutoff = str((pd.Timestamp(f'{year}-03-01')-pd.Timedelta(days=1)).date())
        assert real.context_date.le(cutoff).all()
        folder = OUT/'inner'/f'year_{year}';folder.mkdir(parents=True)
        shutil.copy2(track(source_parent/'real_training_inputs.csv'),folder/'real_training_inputs.csv')
        shutil.copy2(track(source_parent/'validation_inputs.csv'),folder/'validation_inputs.csv')
        controls = {sid:source_models(source_parent/sid,val,spec) for sid,spec in routes.items()}
        reference = next(iter(controls.values()))[0]
        for other,_,_ in controls.values():
            for name in ('source_absolute_rise','process_classifier','old_phase_classifier','nonrise'):
                assert frozen_hashes(other)[name] == frozen_hashes(reference)[name]
        rises,training = fit_rises('inner',f'year_{year}',source_parent,42,reference,folder/'fitted_rises')
        assert training['n_real'] == len(real) and training['n_generated'] == 0
        for sid,(source,original_path,absolute_path) in controls.items():
            models = compose(original_path,absolute_path,rises)
            for mode,model in models.items():
                dest = folder/sid/mode
                prediction = save_result(dest,model,val,source)
                rows.append(dict(year=year,spec_id=sid,candidate=mode,n_train=len(real),train_end=cutoff,
                    model_path=str(dest/'predictor.joblib'),predictions_path=str(dest/'predictions.csv'),
                    **common.metrics(val.PM25.to_numpy(float),prediction)))
            pairings.append(dict(year=year,spec_id=sid,source_original_model=str(original_path),
                source_absolute_model=str(absolute_path),shared_same_year_rises=True,
                actual_new_rise_fits_per_unique_year=1,frozen_hashes=frozen_hashes(source)))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv',index=False)
    assert len(FITS) == 4 and len(rows) == 15
    dump(OUT/'inner_pairing_audits.json',pairings)
    return select_inner(rows,specs)


def outer_stage(choices):
    assert (OUT/'inner_selection_frozen.json').is_file()
    selection_sha = prev.sha(OUT/'inner_selection_frozen.json')
    rows,bins,phases,pairings = [],[],[],[]
    for fold,(cutoff,_,_) in prev.FOLDS.items():
        source_parent = PRIOR/f'fold_{fold}'
        real = csv(source_parent/'real_training_inputs.csv')
        val = csv(source_parent/'validation_inputs.csv')
        assert real.context_date.le(cutoff).all()
        folder = OUT/f'fold_{fold}';folder.mkdir(parents=True)
        shutil.copy2(track(source_parent/'real_training_inputs.csv'),folder/'real_training_inputs.csv')
        shutil.copy2(track(source_parent/'validation_inputs.csv'),folder/'validation_inputs.csv')
        cache = {}
        for seed in prev.SEEDS:
            for arm in ARMS:
                parent = source_parent/f'seed_{seed}'/arm
                actual_parent = source_parent/'seed_42'/arm if arm=='real_only' else parent
                source,original_path,absolute_path = source_models(parent,val,choices[fold]['spec'])
                fit_seed = int(source.rise.random_state)
                dest = folder/f'seed_{seed}'/arm;dest.mkdir(parents=True)
                if arm!='real_only':
                    shutil.copy2(track(parent/'generated_training.csv'),dest/'generated_training.csv')
                if arm=='parent_epoch100':
                    quality_path = track(parent/'generator_quality.json')
                    assert js(quality_path)['passed']
                    shutil.copy2(quality_path,dest/'generator_quality.json')
                key = (str(actual_parent),fit_seed)
                reused = arm=='real_only' and key in cache
                if reused:
                    rises,training = cache[key]
                else:
                    rises,training = fit_rises('outer',f'{fold}/{seed}/{arm}',actual_parent,
                        fit_seed,source,dest/'fitted_rises')
                    if arm=='real_only':cache[key] = rises,training
                assert training['train_end']==cutoff and training['n_real']==len(real)
                models = compose(original_path,absolute_path,rises)
                selected = choices[fold]['selected_candidate']
                models['training_selected'] = models[selected]
                pairings.append(dict(fold=fold,seed=seed,arm=arm,source_original_model=str(original_path),
                    source_absolute_model=str(absolute_path),source_training_parent=str(actual_parent),
                    fit_seed=fit_seed,actual_new_rise_fits=0 if reused else 1,cache_reused=reused,
                    n_real=training['n_real'],n_generated=training['n_generated'],
                    frozen_hashes=frozen_hashes(source),rise_model_path=str(rises)))
                observed = val.PM25.to_numpy(float)
                for objective,model in models.items():
                    target = dest/objective
                    prediction = save_result(target,model,val,source,
                        copy_from=dest/selected/'predictor.joblib' if objective=='training_selected' else None)
                    peak,maximum = int(np.argmax(observed)),int(np.argmax(prediction))
                    rows.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,selected_candidate=selected,
                        model_path=str(target/'predictor.joblib'),predictions_path=str(target/'predictions.csv'),
                        n_real=training['n_real'],n_generated=training['n_generated'],
                        peak_date=val.context_date.iloc[peak],peak_observed=float(observed[peak]),
                        peak_prediction=float(prediction[peak]),maximum_prediction_date=val.context_date.iloc[maximum],
                        maximum_prediction=float(prediction[maximum]),observed_at_maximum_prediction=float(observed[maximum]),
                        **common.metrics(observed,prediction)))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(observed>lo)&(observed<=hi);error=prediction[mask]-observed[mask]
                        bins.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,bin_index=index,
                            n=int(mask.sum()),rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                            bias=float(error.mean()) if len(error) else None))
                    change=observed-val.PM25_lag1.to_numpy(float)
                    for phase,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(observed),bool)),('high',observed>75)]:
                            mask=pmask&bmask;error=prediction[mask]-observed[mask]
                            phases.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,phase=phase,
                                band=band,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                                bias=float(error.mean()) if len(error) else None,
                                mae=float(np.mean(abs(error))) if len(error) else None))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
                pd.DataFrame(phases).to_csv(OUT/'phase_metrics.csv',index=False)
                dump(OUT/'outer_pairing_audits.json',pairings)
                assert prev.sha(OUT/'inner_selection_frozen.json')==selection_sha
                event('outer_arm_complete',fold=fold,seed=seed,arm=arm,selected=selected)
    assert len(FITS)==25 and len(rows)==108 and len(bins)==540 and len(phases)==648


def snapshot_code():
    snapshot=OUT/'code_snapshot';snapshot.mkdir()
    pending=[Path(__file__).resolve(),ROOT/'log_growth_rise_models_20261016.py']
    seen=set()
    while pending:
        path=pending.pop().resolve()
        if path in seen:continue
        seen.add(path);track(path);shutil.copy2(path,snapshot/path.name)
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                local=ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:pending.append(local)
    dump(OUT/'code_snapshot_hashes.json',{str(path):prev.sha(path) for path in sorted(seen)})


def preflight(specs):
    """No fitting/writing. Verify inner arrays and target roundtrip only."""
    needed={year for _,_,years in prev.FOLDS.values() for year in years}
    verified=[]
    for year in sorted(needed):
        parent=PRIOR/'inner'/f'year_{year}'
        a,audit,path=load_source_arrays(parent)
        assert audit['fit_seed']==42 and audit['n_generated']==0
        lag=a['full_x38'][:,LAG];g=log_growth_target(a['full_y'],lag)
        error=float(np.max(np.abs(inverse_growth(g,lag)-a['full_delta'])))
        verified.append(dict(year=year,rows=len(g),rise_rows=int(a['rise_mask'].sum()),
            maximum_roundtrip_absolute_error=error,source_npz_sha256=prev.sha(path)))
    missing=[]
    for fold in prev.FOLDS:
        for seed in prev.SEEDS:
            for arm in ARMS:
                parent=PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm
                actual=PRIOR/f'fold_{fold}'/'seed_42'/arm if arm=='real_only' else parent
                for path in (actual/'fitted_rises/source_fit_arrays.npz',parent/'rise_q75_38_soft/predictor.joblib'):
                    if not path.is_file():missing.append(str(path))
    return dict(verified=not missing,new_fits=0,output_created=False,outer_numeric_inputs_read=False,
        inner_array_and_roundtrip_checks=verified,missing_source_paths=missing,
        expected_new_fits=25,expected_inner_rows=15,expected_outer_rows=108)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--print-protocol',action='store_true')
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    if sum((args.run,args.print_protocol,args.preflight))!=1:
        parser.error('Exactly one of --run, --print-protocol or --preflight is required')
    frozen=js(PRIOR/'inner_selection_frozen.json')
    specs={fold:row['spec'] for fold,row in frozen['decisions'].items()}
    fixed_protocol=protocol(specs)
    if args.print_protocol:
        print(json.dumps(fixed_protocol,ensure_ascii=False,indent=2));return
    if args.preflight:
        print(json.dumps(preflight(specs),ensure_ascii=False,indent=2));return
    if OUT.exists():raise FileExistsError('Refusing to overwrite fixed experiment: '+str(OUT))
    OUT.mkdir(parents=True)
    integrity=js(PRIOR/'source_integrity_after.json')
    assert integrity['unchanged']
    for path,expected in integrity['source_sha256'].items():
        track(path);assert SOURCES[str(Path(path).resolve())]==expected
    audit=js(PRIOR/'integrity_audit.json');assert audit['verified'] and audit['status']=='passed'
    track(PRIOR/'experiment_complete.json')
    snapshot_code()
    dump(OUT/'protocol_before_fitting.json',fixed_protocol)
    dump(OUT/'source_integrity_before.json',SOURCES)
    with threadpool_limits(4):
        choices=inner_stage(specs)
        outer_stage(choices)
    assert all(prev.sha(path)==digest for path,digest in SOURCES.items())
    dump(OUT/'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,actual_new_rise_regressor_fits=25,
        inner_rise_fits=4,outer_rise_fits=21,new_GAN_fits=0,new_classifier_fits=0,
        new_base_fits=0,new_pollution_gate_fits=0,new_nonrise_fits=0,
        inner_metric_rows=15,outer_prediction_rows=108,outer_bin_rows=540,phase_rows=648,
        actual_fit_bundles=25,only_training_inner_selection=True,
        no_test_read_or_scoring=True,no_incumbent_replacement=True,
        existing_validation_is_exploratory=True))
    event('experiment_complete',actual_new_rise_regressor_fits=25)


if __name__=='__main__':
    main()
