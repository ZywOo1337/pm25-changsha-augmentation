"""Pre-frozen 75-fit rise process/quantile comparison with soft/hard routing.

Only the three new rise regressors are fitted. Every input, target and weight is
read exactly from the audited density source NPZ; no density is recomputed.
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
from peak_rise_process_models_20261016 import (FrozenPredictorReference,
    PeakRiseProcessComposite)
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = prev.ROOT
OUT = ROOT/'outputs/peak_rise_process_20261016'
PRIOR = ROOT/'outputs/density_rise_20261015'
BASE, NAMES = list(density.BASE), list(density.NAMES)
LAG = BASE.index('PM25_lag1')
ARMS = tuple(density.ARMS)
LEARNERS = {'rise_q75_26': (26, .75), 'rise_q75_38': (38, .75),
            'rise_q90_26': (26, .90), 'rise_q90_38': (38, .90)}
NEW = ('rise_q75_38', 'rise_q90_26', 'rise_q90_38')
CANDIDATES = tuple(f'{name}_{route}' for name in LEARNERS for route in ('soft', 'hard'))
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
    return dict(client_date='2026-10-16', experiment='rise feature x quantile x fixed routing',
        fixed_methods=FIXED, selectable_candidates=CANDIDATES, fallback='original_hgb',
        raw_input_names=NAMES, history_rise_input_names=BASE,
        process_rise_input_names=NAMES, learner_cells=LEARNERS,
        new_learners=NEW, reused_rise_learner='density_y_delta_q75 history26 q75',
        training_source='exact density_y_delta_q75_fit_arrays.npz; no input/target/weight reconstruction for fitting',
        exact_reused_arrays=['full_x38', 'full_delta', 'rise_mask', 'changed_full_weights'],
        training_rows='full_x38[rise_mask,:dimension]', target='full_delta[rise_mask]',
        sample_weight='changed_full_weights[rise_mask]',
        weight_density_and_G_budget_recomputed=False,
        parameters={name:dict(prev.HGB, loss='quantile', quantile=LEARNERS[name][1]) for name in NEW},
        routing=dict(soft='p38', hard='float(p38>=.5)', threshold=.5,
            threshold_tuned=False, continuous_score_field='rise_probability', used_route_field='phase_weight_used'),
        formula='tail=max(0,lag+r*max(0,up)-(1-r)*clip(down,0,lag)); prediction=base+mix*(tail-base)',
        frozen='p38, p26, nonrise, original base, pollution gate, original tail/spec, source density learner',
        all_physical_GAN_rules_AP_quotas_history_contexts_and_generated_rows_unchanged=True,
        new_GAN_samples_or_independent_events=False, no_new_physical_mechanism=True,
        no_upper_prediction_clamp=True, tail_floor_zero=True,
        final_composite_is_not_a_calibrated_conditional_quantile=True,
        hard_route_is_not_calibrated_probability=True, no_novelty_claim=True,
        guards=dict(max_high_ratio=1.05, mean_high_ratio=.98, max_all_ratio=1.05,
            max_clean_ratio=1.10, mean_absolute_bias_ratio=.95,
            near_zero_abs_bias_threshold=1., near_zero_bias_rule='nonworse; exclude relative mean'),
        score='.6*mean_high_ratio+.3*mean_abs_bias_ratio+.1*mean_overall_ratio; lexical tie-break',
        inner_selection_against='original_hgb', inner_selection_before_outer=True,
        folds=prev.FOLDS, seeds=prev.SEEDS, arms=ARMS, frozen_specs=specs,
        expected_actual_fits=dict(inner_rise_regressors=12, outer_rise_regressors=63,
            total=75, new_GAN=0, new_classifier=0, new_base=0, new_pollution_gate=0, new_nonrise=0),
        expected_rows=dict(inner=45, outer=270, bins=1350, posthoc_phase=1620,
            actual_fit_bundles=25, outer_pairings=27),
        staged_fit_bundles='4 inner + 21 outer; no cross-stage fit deduplication; bundles are not independent datasets',
        real_only_three_display_seeds_share_one_actual_seed42_triple=True,
        source_referenced_models_depend_on_absolute_source_paths=True,
        source_reference_SHA256_verified_on_first_load=True, runtime_cache_not_serialized=True,
        task='same-day estimation; current environment and observed history through t-1',
        true_current_PM_and_phase_absent_from_inference=True, no_test_read_or_scoring=True,
        existing_validation_is_exploratory=True, no_incumbent_replacement=True)


def frozen_hashes(source):
    assert source.mode == 'density_y_delta_q75'
    return dict(source_density_rise=joblib.hash(source.rise),
        whole_source_density=joblib.hash(source),
        **density.frozen_hashes(source.reference))


def load_source_arrays(parent):
    folder = Path(parent)/'fitted_rises'
    audit = js(folder/'training_audit.json')
    fit_audit = js(folder/'density_y_delta_q75_fit_audit.json')
    path = track(folder/'density_y_delta_q75_fit_arrays.npz')
    with np.load(path, allow_pickle=False) as stored:
        arrays = {k:stored[k].copy() for k in stored.files}
    checks = {'full_x38':'full_x38_sha256', 'full_x26':'full_x26_sha256',
        'full_y':'full_y_sha256', 'full_delta':'full_delta_sha256',
        'rise_mask':'rise_mask_sha256', 'original_full_weights':'original_weights_sha256',
        'context_id':'context_id_sha256'}
    for key, name in checks.items():
        assert common.array_sha(arrays[key]) == audit[name], (path, key)
    assert common.array_sha(arrays['changed_full_weights']) == fit_audit['full_weights_sha256']
    assert common.array_sha(arrays['rise_weights']) == fit_audit['rise_weights_sha256']
    x, delta, rise, w = (arrays[k] for k in ('full_x38','full_delta','rise_mask','changed_full_weights'))
    assert x.shape == (len(delta), 38) and rise.dtype == bool and w.shape == delta.shape
    assert np.isfinite(x).all() and np.isfinite(delta).all() and np.isfinite(w).all() and (w > 0).all()
    np.testing.assert_array_equal(x[:, :26], arrays['full_x26'])
    np.testing.assert_array_equal(delta, arrays['full_y']-x[:, LAG])
    np.testing.assert_array_equal(rise, delta > 0)
    np.testing.assert_array_equal(w[rise], arrays['rise_weights'])
    assert len(x) == audit['n_real']+audit['n_generated']
    assert (w[audit['n_real']:] == .25).all()
    return arrays, audit, path


def fit_rises(stage, key, parent, seed, reference, folder):
    arrays, old_audit, source = load_source_arrays(parent)
    assert old_audit['fit_seed'] == seed
    folder.mkdir(parents=True)
    shutil.copy2(source, folder/'source_fit_arrays.npz')
    assert prev.sha(folder/'source_fit_arrays.npz') == SOURCES[str(source)]
    refhash = frozen_hashes(reference)
    shared = dict(stage=stage, key=key, fit_seed=seed, train_end=old_audit['train_end'],
        n_real=old_audit['n_real'], n_generated=old_audit['n_generated'],
        n_rise=old_audit['n_rise'], source_npz_path=str(source), source_npz_sha256=prev.sha(source),
        saved_npz_path=str(folder/'source_fit_arrays.npz'),
        source_training_audit_path=str(Path(parent)/'fitted_rises/training_audit.json'),
        full_array_sha256={k:common.array_sha(v) for k,v in arrays.items()}, frozen_hashes=refhash,
        fitting_array_source='unchanged source NPZ only', density_or_weight_recomputed=False)
    dump(folder/'training_audit.json', shared)
    x, delta, rise, w = (arrays[k] for k in ('full_x38','full_delta','rise_mask','changed_full_weights'))
    result = {'rise_q75_26':track(Path(parent)/'fitted_rises/density_y_delta_q75.joblib')}
    for name in NEW:
        dim, quantile = LEARNERS[name]
        params = dict(prev.HGB, random_state=seed, loss='quantile', quantile=quantile)
        old_params = reference.rise.get_params().copy()
        old_params['quantile'] = quantile
        assert old_params == HistGradientBoostingRegressor(**params).get_params()
        fit_x, fit_y, fit_w = x[rise, :dim], delta[rise], w[rise]
        record = dict(shared, kind=name, dimension=dim, quantile=quantile, parameters=params,
            feature_names=NAMES[:dim], n_train=len(fit_y), actual_new_rise_fits=1,
            fit_X_sha256=common.array_sha(fit_x), fit_y_sha256=common.array_sha(fit_y),
            fit_weight_sha256=common.array_sha(fit_w), fit_weight_sum=float(fit_w.sum()),
            full_weights_sha256=common.array_sha(w), target_units='ug/m3 daily increment')
        dump(folder/f'{name}_fit_audit.json', record)
        started = time.perf_counter()
        model = HistGradientBoostingRegressor(**params).fit(fit_x, fit_y, sample_weight=fit_w)
        path = folder/f'{name}.joblib'
        joblib.dump(model, path, compress=3)
        np.testing.assert_array_equal(joblib.load(path).predict(fit_x), model.predict(fit_x))
        result[name] = path
        FITS.append(dict(stage=stage, key=key, kind=name, dimension=dim, quantile=quantile,
            fit_seed=seed, actual_new_rise_fits=1, folder=str(folder), model_path=str(path),
            source_npz_path=str(source), seconds=time.perf_counter()-started))
        pd.DataFrame(FITS).to_csv(OUT/'fit_counts.csv', index=False)
        assert frozen_hashes(reference) == refhash
        event('rise_fitted', stage=stage, key=key, kind=name, cumulative_fits=len(FITS))
    return result, shared


def source_models(parent, frame, spec):
    original_path = track(Path(parent)/'original_hgb/predictor.joblib')
    density_path = track(Path(parent)/'density_y_delta_q75/predictor.joblib')
    original = joblib.load(original_path)['model']
    source = joblib.load(density_path)['model']
    assert original.spec == source.spec == spec
    assert original.feature_names == source.feature_names == NAMES
    x = frame[NAMES].to_numpy(float)
    for name, model, path in [('original_hgb',original,original_path), ('density_y_delta_q75',source,density_path)]:
        saved = csv(path.parent/'predictions.csv')
        assert saved.date.tolist() == frame.context_date.tolist()
        np.testing.assert_array_equal(saved.observed_pm25.to_numpy(float), frame.PM25.to_numpy(float))
        np.testing.assert_array_equal(model.predict(x), saved.predicted_pm25.to_numpy(float))
    return source, original_path, density_path


def compose(original_path, density_path, rises):
    models = {'original_hgb':FrozenPredictorReference(str(original_path),prev.sha(original_path),NAMES,BASE)}
    for name, (dim, quantile) in LEARNERS.items():
        path = Path(rises[name]).resolve()
        for route in ('soft','hard'):
            mode = f'{name}_{route}'
            models[mode] = PeakRiseProcessComposite(str(density_path),prev.sha(density_path),
                str(path),prev.sha(path),NAMES,BASE,mode,dim,quantile,route)
    assert tuple(models) == FIXED
    return models


def save_result(folder, model, frame, source, copy_from=None):
    folder.mkdir(parents=True)
    x = frame[NAMES].to_numpy(float)
    details, ref = model.predict_details(x), source.predict_details(x)
    for name in ('base_prediction','gate_probability','mixing_fraction','original_prediction'):
        np.testing.assert_array_equal(details[name],ref[name])
    if isinstance(model, PeakRiseProcessComposite):
        for name in ('rise_probability','reference_rise_probability','raw_nonrise_magnitude',
                     'nonrise_magnitude','nonrise_floor_applied','nonrise_upper_applied'):
            np.testing.assert_array_equal(details[name],ref[name])
        assert frozen_hashes(model.reference) == frozen_hashes(source)
        expected_route = ref['rise_probability'] if model.route == 'soft' else (ref['rise_probability']>=.5).astype(float)
        np.testing.assert_array_equal(details['phase_weight_used'],expected_route)
        if model.mode == 'rise_q75_26_soft':
            np.testing.assert_array_equal(details['predicted_pm25'],ref['predicted_pm25'])
            np.testing.assert_array_equal(details['raw_rise_magnitude'],ref['raw_rise_magnitude'])
    else:
        np.testing.assert_array_equal(details['predicted_pm25'],ref['original_prediction'])
    prediction = details['predicted_pm25']
    assert np.isfinite(prediction).all() and (prediction >= 0).all()
    if copy_from is None:
        joblib.dump(dict(model=model, feature_names=NAMES, mode=model.mode, task='same_day',
            exploratory=True, formally_adopted=False, source_referenced_not_standalone=True),
            folder/'predictor.joblib',compress=3)
    else:
        shutil.copy2(copy_from,folder/'predictor.joblib')
    reloaded = joblib.load(folder/'predictor.joblib')['model'].predict_details(x)
    assert reloaded.keys() == details.keys()
    for key in details:
        np.testing.assert_array_equal(reloaded[key],details[key])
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
            for name in ('source_density_rise','process_classifier','old_phase_classifier','nonrise'):
                assert frozen_hashes(other)[name] == frozen_hashes(reference)[name]
        rises,training = fit_rises('inner',f'year_{year}',source_parent,42,reference,folder/'fitted_rises')
        assert training['n_real'] == len(real) and training['n_generated'] == 0
        for sid,(source,original_path,density_path) in controls.items():
            models = compose(original_path,density_path,rises)
            for mode,model in models.items():
                dest = folder/sid/mode
                prediction = save_result(dest,model,val,source)
                rows.append(dict(year=year,spec_id=sid,candidate=mode,n_train=len(real),train_end=cutoff,
                    model_path=str(dest/'predictor.joblib'),predictions_path=str(dest/'predictions.csv'),
                    **common.metrics(val.PM25.to_numpy(float),prediction)))
            pairings.append(dict(year=year,spec_id=sid,source_original_model=str(original_path),
                source_density_model=str(density_path),shared_same_year_rises=True,
                actual_new_rise_fits_per_unique_year=3,frozen_hashes=frozen_hashes(source)))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv',index=False)
    assert len(FITS) == 12 and len(rows) == 45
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
                source,original_path,density_path = source_models(parent,val,choices[fold]['spec'])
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
                models = compose(original_path,density_path,rises)
                selected = choices[fold]['selected_candidate']
                models['training_selected'] = models[selected]
                pairings.append(dict(fold=fold,seed=seed,arm=arm,source_original_model=str(original_path),
                    source_density_model=str(density_path),source_training_parent=str(actual_parent),
                    fit_seed=fit_seed,actual_new_rise_fits=0 if reused else 3,cache_reused=reused,
                    n_real=training['n_real'],n_generated=training['n_generated'],
                    frozen_hashes=frozen_hashes(source),rise_model_paths={k:str(v) for k,v in rises.items()}))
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
    assert len(FITS)==75 and len(rows)==270 and len(bins)==1350 and len(phases)==1620


def snapshot_code():
    snapshot=OUT/'code_snapshot';snapshot.mkdir()
    pending=[Path(__file__).resolve(),ROOT/'peak_rise_process_models_20261016.py']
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
    """No fitting/writing. Verify four inner NPZs and outer path existence only."""
    needed={year for _,_,years in prev.FOLDS.values() for year in years}
    verified=[]
    for year in sorted(needed):
        parent=PRIOR/'inner'/f'year_{year}'
        arrays,audit,path=load_source_arrays(parent)
        assert audit['fit_seed']==42 and audit['n_generated']==0
        verified.append(dict(year=year,rows=len(arrays['full_delta']),rise_rows=int(arrays['rise_mask'].sum()),
            source_npz_sha256=prev.sha(path)))
    for fold in prev.FOLDS:
        for seed in prev.SEEDS:
            for arm in ARMS:
                parent=PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm
                actual=PRIOR/f'fold_{fold}'/'seed_42'/arm if arm=='real_only' else parent
                assert (actual/'fitted_rises/density_y_delta_q75_fit_arrays.npz').is_file()
                assert (parent/'density_y_delta_q75/predictor.joblib').is_file()
    return dict(verified=True,new_fits=0,output_created=False,outer_numeric_inputs_read=False,
        inner_array_checks=verified,expected_new_fits=75,expected_inner_rows=45,expected_outer_rows=270)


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
    dump(OUT/'experiment_complete.json',dict(completed=True,actual_new_rise_regressor_fits=75,
        inner_rise_fits=12,outer_rise_fits=63,new_GAN_fits=0,new_classifier_fits=0,
        new_base_fits=0,new_pollution_gate_fits=0,new_nonrise_fits=0,
        inner_metric_rows=45,outer_prediction_rows=270,outer_bin_rows=1350,phase_rows=1620,
        actual_fit_bundles=25,only_training_inner_selection=True,
        no_test_read_or_scoring=True,no_incumbent_replacement=True,
        existing_validation_is_exploratory=True))
    event('experiment_complete',actual_new_rise_regressor_fits=75)


if __name__=='__main__':
    main()
