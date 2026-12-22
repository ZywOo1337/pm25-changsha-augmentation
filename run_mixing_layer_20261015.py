"""One fixed physical-proxy representation ablation; real chronological selection."""
from pathlib import Path
import json
import shutil
import time
import run_high_concentration_optimization as prev  # sklearn before torch
import run_tail_augmentation_hgb_20261015 as common
import full_environment_gan as joint
from high_concentration_models import raw_tail_weights
from mixing_layer_models import prefix_boundaries, mixing_features, MixingLayerRegressor
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = prev.ROOT
OUT = ROOT/'outputs/mixing_layer_20261015'
CONTROLS = ROOT/'outputs/quantile_tail_optimization_20261014/inner'
BASE = list(prev.FEATURES['environment_history_26'])
INPUTS = BASE+['BLH_lag1']
TAIL = BASE+['BLH_lag1','log_H_ratio','PM_dilution_proxy']
ARMS = ('real_only','bootstrap','parent_epoch100')
FIXED = ('original_hgb','mixing_hgb','proxy_routed','proxy_unrouted')
OBJECTIVES = (*FIXED,'training_selected')
SOURCES, FIT_RECORDS, BOUND_RECORDS = {}, [], []


def track(path):
    path = Path(path).resolve()
    digest = prev.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def event(name, **fields):
    value = dict(event=name, **fields)
    with (OUT/'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False)+'\n')
    print(json.dumps(value, ensure_ascii=False), flush=True)


def bounds_for(data, cutoff, key):
    prefix = data[data.date.le(cutoff)]
    assert str(prefix.date.max().date()) == cutoff
    value = prefix_boundaries(prefix[['date','BLH']])
    folder = OUT/'boundary_metadata'/key
    folder.mkdir(parents=True)
    dump(folder/'boundaries.json', value)
    row = dict(key=key, cutoff=cutoff, path=str(folder/'boundaries.json'),
               prefix_height_sha256=common.array_sha(prefix.BLH.to_numpy(float)), **value)
    BOUND_RECORDS.append(row)
    dump(OUT/'boundary_metadata_computations.json', BOUND_RECORDS)
    return value


def add_inputs(frame, data, ids, boundaries):
    ids = np.asarray(ids)
    assert np.issubdtype(ids.dtype, np.integer) and len(ids) == len(frame)
    assert ids.min() >= 1 and ids.max() < len(data)
    assert (data.date.iloc[ids].to_numpy()-data.date.iloc[ids-1].to_numpy() == np.timedelta64(1,'D')).all()
    result = frame.copy().reset_index(drop=True)
    result['BLH_lag1'] = data.BLH.iloc[ids-1].to_numpy(float)
    result['context_id'] = ids
    result['context_date'] = data.date.iloc[ids].dt.strftime('%Y-%m-%d').to_numpy()
    features, details = mixing_features(result[INPUTS].to_numpy(float), boundaries, BASE)
    for index, name in enumerate(TAIL):
        np.testing.assert_array_equal(features[:,index], result[name].to_numpy(float)) if name in BASE else None
    for name in TAIL[len(BASE):]:
        result[name] = features[:,TAIL.index(name)]
    for name, values in details.items():
        result[name] = values
    return result


def input_summary(frame):
    return dict(n=len(frame), current_floor_count=int(frame.current_height_floor_applied.sum()),
                previous_floor_count=int(frame.previous_height_floor_applied.sum()),
                raw_ratio_undefined_count=int((~frame.raw_height_ratio_defined).sum()),
                ratio_clip_low_count=int(frame.ratio_clip_low.sum()), ratio_clip_high_count=int(frame.ratio_clip_high.sum()),
                proxy_min=float(frame.PM_dilution_proxy.min()), proxy_max=float(frame.PM_dilution_proxy.max()))


def compose(old, tail, boundaries, mode):
    return MixingLayerRegressor(old, tail if mode == 'mixing_hgb' else None,
                                dict(boundaries), list(BASE), list(INPUTS), list(TAIL), mode)


def fit_tail(stage, key, x, raw, y, weights, seed, cutoff, old, boundaries, folder):
    folder.mkdir(parents=True)
    parameters = dict(prev.HGB, random_state=seed)
    audit = dict(stage=stage, key=key, fit_seed=seed, train_end=cutoff, parameters=parameters,
        x_sha256=common.array_sha(x), raw_input_sha256=common.array_sha(raw), y_sha256=common.array_sha(y),
        sample_weight_sha256=common.array_sha(weights), x_shape=list(x.shape), x_dtype=str(x.dtype),
        base_hash=joblib.hash(old.base), gate_hash=joblib.hash(old.gate), boundaries=boundaries,
        feature_names=TAIL, raw_input_names=INPUTS, actual_new_HGB_fits=1)
    dump(folder/'fit_audit.json', audit)
    start = time.perf_counter()
    tail = HistGradientBoostingRegressor(**parameters).fit(x, y, sample_weight=weights)
    FIT_RECORDS.append(dict(stage=stage,key=key,fit_seed=seed,actual_new_HGB_fits=1,seconds=time.perf_counter()-start))
    pd.DataFrame(FIT_RECORDS).to_csv(OUT/'fit_counts.csv',index=False)
    joblib.dump(tail,folder/'tail.joblib',compress=3)
    event('tail_fitted',stage=stage,key=key,cumulative_fits=len(FIT_RECORDS))
    return tail


def save_result(folder, model, frame, reference, selected, copy_from=None):
    folder.mkdir(parents=True)
    raw = frame[INPUTS].to_numpy(float)
    details = model.predict_details(raw)
    for key, expected in (('base_prediction',reference[1]),('gate_probability',reference[3]),('mixing_fraction',reference[4])):
        np.testing.assert_array_equal(details[key],expected)
    p = details['predicted_pm25']
    assert np.isfinite(p).all() and (p >= 0).all()
    if copy_from is None:
        joblib.dump(dict(model=model,feature_names=INPUTS,tail_feature_names=TAIL,mode=model.mode,
                        task='same_day',formally_adopted=False),folder/'predictor.joblib',compress=3)
    else:
        shutil.copy2(copy_from,folder/'predictor.joblib')
    np.testing.assert_allclose(joblib.load(folder/'predictor.joblib')['model'].predict(raw),p,rtol=0,atol=1e-10)
    pd.DataFrame(dict(date=frame.date.dt.strftime('%Y-%m-%d').to_numpy(),
                      observed_pm25=frame.PM25.to_numpy(float),**details)).to_csv(folder/'predictions.csv',index=False)
    dump(folder/'policy.json',dict(selected=selected,mode=model.mode,
        raw_input_names=INPUTS,tail_feature_names=TAIL,uses_frozen_route=model.mode!='proxy_unrouted',
        pure_proxies_are_diagnostics_not_selectable=True))
    return p


def inner_stage(data, specs):
    rows, pairings = [], []
    needed = {}
    for fold,(_,_,years) in prev.FOLDS.items():
        for year in years:
            needed.setdefault(year,{})[specs[fold]['id']] = specs[fold]
    for year,routes in sorted(needed.items()):
        start = pd.Timestamp(f'{year}-03-01')
        end = start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        cutoff = str((start-pd.Timedelta(days=1)).date())
        boundaries = bounds_for(data,cutoff,f'inner_year_{year}')
        real0 = data.iloc[7:][data.iloc[7:].date.lt(start)]
        val0 = data[data.date.between(start,end)]
        real = add_inputs(real0,data,real0.index.to_numpy(int),boundaries)
        validation = add_inputs(val0,data,val0.index.to_numpy(int),boundaries)
        folder = OUT/'inner'/f'year_{year}'
        folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv',index=False)
        validation.to_csv(folder/'validation_inputs.csv',index=False)
        dump(folder/'input_diagnostics.json',dict(real=input_summary(real),validation=input_summary(validation)))
        x, raw, y = real[TAIL].to_numpy(float), real[INPUTS].to_numpy(float), real.PM25.to_numpy(float)
        weights = raw_tail_weights(y,'flat_8'); weights = weights/weights.mean()
        controls = {}
        for sid,spec in routes.items():
            source = track(CONTROLS/f'year_{year}'/sid/'squared_error/predictor.joblib')
            old = joblib.load(source)['model']
            assert old.spec == spec and old.feature_names == BASE and old.tail.random_state == 42
            saved = csv(source.parent/'predictions.csv')
            np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),validation.PM25.to_numpy())
            assert saved.date.tolist() == validation.date.dt.strftime('%Y-%m-%d').tolist()
            np.testing.assert_allclose(old.predict(validation[BASE].to_numpy(float)),saved.predicted_pm25.to_numpy(),rtol=0,atol=1e-10)
            controls[sid] = (old,source)
        reference_old = next(iter(controls.values()))[0]
        for old,_ in controls.values():
            assert joblib.hash(old.base) == joblib.hash(reference_old.base)
            assert joblib.hash(old.tail) == joblib.hash(reference_old.tail)
        tail = fit_tail('inner',f'year_{year}',x,raw,y,weights,42,cutoff,reference_old,boundaries,folder/'fitted_tail')
        for sid,(old,source) in controls.items():
            reference = old.predict_components(validation[BASE].to_numpy(float))
            for objective in FIXED:
                model = compose(old,tail,boundaries,objective)
                dest = folder/sid/objective
                p = save_result(dest,model,validation,reference,objective)
                if objective == 'original_hgb':
                    np.testing.assert_array_equal(p,reference[0])
                rows.append(dict(year=year,spec_id=sid,candidate=objective,n_train=len(real),train_end=cutoff,
                    model_path=str(dest/'predictor.joblib'),predictions_path=str(dest/'predictions.csv'),
                    **common.metrics(validation.PM25.to_numpy(float),p)))
            pairings.append(dict(year=year,spec_id=sid,source_model=str(source),boundaries=boundaries,
                base_hash=joblib.hash(old.base),gate_hash=joblib.hash(old.gate),new_tail_hash=joblib.hash(tail),
                route_reuses_same_year_fitted_tail=True,x_sha256=common.array_sha(x),
                y_sha256=common.array_sha(y),weights_sha256=common.array_sha(weights)))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv',index=False)
        event('inner_year_complete',year=year,routes=list(routes))
    assert len(rows) == 20 and len(FIT_RECORDS) == 4
    table, choices, comparisons = pd.DataFrame(rows), {}, []
    for fold,(_,_,years) in prev.FOLDS.items():
        outcomes = []
        for year in years:
            pair = table[table.year.eq(year)&table.spec_id.eq(specs[fold]['id'])].set_index('candidate')
            old,new = pair.loc['original_hgb'],pair.loc['mixing_hgb']
            ob,nb = abs(old.bias_high),abs(new.bias_high)
            outcomes.append(dict(year=year,high_ratio=float(new.rmse_high/old.rmse_high),
                overall_ratio=float(new.rmse_all/old.rmse_all),clean_ratio=float(new.rmse_clean/old.rmse_clean),
                abs_bias_ratio=float(nb/ob) if ob>=1 else None,
                near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True))
        mean_high = float(np.mean([row['high_ratio'] for row in outcomes]))
        ratios = [row['abs_bias_ratio'] for row in outcomes if row['abs_bias_ratio'] is not None]
        mean_bias = float(np.mean(ratios)) if ratios else 1.
        mean_all = float(np.mean([row['overall_ratio'] for row in outcomes]))
        passed = bool(max(row['high_ratio'] for row in outcomes)<=1.05 and mean_high<=.98
            and max(row['overall_ratio'] for row in outcomes)<=1.05 and max(row['clean_ratio'] for row in outcomes)<=1.10
            and (mean_bias<=.95 if ratios else True) and all(row['near_zero_bias_nonworse'] for row in outcomes))
        record = dict(fold=fold,candidate='mixing_hgb',inner_years=years,outcomes=outcomes,
            mean_high_ratio=mean_high,mean_abs_bias_ratio=mean_bias,mean_overall_ratio=mean_all,
            eligible=passed,score=.6*mean_high+.3*mean_bias+.1*mean_all)
        comparisons.append(record)
        choices[fold] = dict(selected_candidate='mixing_hgb' if passed else 'original_hgb',
            spec=specs[fold],inner_years=years,fallback=not passed,comparison=record)
    dump(OUT/'inner_pairing_audits.json',pairings)
    dump(OUT/'inner_candidate_summaries.json',comparisons)
    dump(OUT/'inner_selection_frozen.json',dict(decisions=choices,no_outer_data_used=True,
        only_mixing_hgb_selectable=True,inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv'),
        protocol_sha256=prev.sha(OUT/'protocol_before_fitting.json')))
    event('selection_frozen',choices={key:value['selected_candidate'] for key,value in choices.items()})
    return choices


def generated_frame(data,fold,seed,arm):
    if arm == 'real_only':
        return None
    prefix = prev.OLD/f'fold_{fold}'
    labels = csv(prefix/'eligible_training_clusters.csv')
    quota = js(prefix/'quota_capped_inverse.json')
    if arm == 'bootstrap':
        rng = np.random.default_rng(seed+811)
        chosen = np.concatenate([rng.choice(np.flatnonzero(labels.cluster.to_numpy()==c),size=q,replace=True)
                                 for c,q in enumerate(quota['quotas']) if q])
        ids = labels.endpoint_id.to_numpy(int)[chosen]
        frame = data.iloc[ids][joint.FULL_NAMES+prev.HISTORY].copy().reset_index(drop=True)
        frame['context_id'] = ids
        frame['requested_cluster'] = labels.cluster.to_numpy(int)[chosen]
        return frame
    frame = csv(prefix/f'seed_{seed}/class_and_moments/final/synthetic.csv')
    assert np.isfinite(frame.context_id).all() and np.equal(frame.context_id,np.floor(frame.context_id)).all()
    frame[joint.FULL_NAMES] = frame[joint.FULL_NAMES].astype(np.float32)
    ids = frame.context_id.to_numpy(int)
    assert ids.min()>=7 and ids.max()<len(data) and data.date.iloc[ids].le(prev.FOLDS[fold][0]).all()
    for name in prev.HISTORY:
        frame[name] = data.iloc[ids][name].to_numpy(float)
    quality = joint.accepted_physics(frame,data[data.date.le(prev.FOLDS[fold][0])],quota['total'])
    counts = np.bincount(frame.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
    assert quality['passed'] and np.array_equal(counts,np.asarray(quota['quotas']))
    dest = OUT/f'fold_{fold}'/f'seed_{seed}'/arm
    dest.mkdir(parents=True)
    dump(dest/'generator_quality.json',quality)
    return frame


def outer_stage(data,choices):
    rows,bins,phases,pairings = [],[],[],[]
    mapping = dict(real_only='real_only',bootstrap='bootstrap',parent_epoch100='original_direction')
    for fold,(end,val_end,_) in prev.FOLDS.items():
        boundaries = bounds_for(data,end,f'outer_{fold}')
        inventory = csv(prev.OLD/f'fold_{fold}/eligible_training_clusters.csv')
        ids = inventory.endpoint_id.to_numpy(int)
        assert data.date.iloc[ids].le(end).all()
        real = add_inputs(data.iloc[ids],data,ids,boundaries)
        val0 = data[data.date.gt(end)&data.date.le(val_end)]
        validation = add_inputs(val0,data,val0.index.to_numpy(int),boundaries)
        folder = OUT/f'fold_{fold}'
        folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv',index=False)
        validation.to_csv(folder/'validation_inputs.csv',index=False)
        dump(folder/'input_diagnostics.json',dict(real=input_summary(real),validation=input_summary(validation)))
        yv = validation.PM25.to_numpy(float)
        cache = {}
        for seed in prev.SEEDS:
            for arm in ARMS:
                source = track(prev.OUT/f'fold_{fold}'/f'seed_{seed}/environment_history_26'/mapping[arm]/'guarded/predictor.joblib')
                old = joblib.load(source)['model']
                assert old.spec == choices[fold]['spec'] and old.feature_names == BASE
                saved = csv(source.parent/'predictions.csv')
                reference = old.predict_components(validation[BASE].to_numpy(float))
                np.testing.assert_allclose(reference[0],saved.predicted_pm25.to_numpy(),rtol=0,atol=1e-10)
                np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),yv)
                assert saved.date.tolist() == validation.date.dt.strftime('%Y-%m-%d').tolist()
                generated0 = generated_frame(data,fold,seed,arm)
                generated = None if generated0 is None else add_inputs(generated0,data,generated0.context_id.to_numpy(int),boundaries)
                inputs = folder/f'seed_{seed}'/arm
                inputs.mkdir(parents=True,exist_ok=True)
                if generated is not None:
                    generated.to_csv(inputs/'generated_training.csv',index=False)
                    dump(inputs/'generated_input_diagnostics.json',input_summary(generated))
                n_fake = 0 if generated is None else len(generated)
                x = real[TAIL].to_numpy(float) if generated is None else np.vstack([real[TAIL].to_numpy(float),generated[TAIL].to_numpy(float)])
                raw = real[INPUTS].to_numpy(float) if generated is None else np.vstack([real[INPUTS].to_numpy(float),generated[INPUTS].to_numpy(float)])
                y = real.PM25.to_numpy(float) if generated is None else np.r_[real.PM25.to_numpy(float),generated.PM25.to_numpy(float)]
                rw = raw_tail_weights(real.PM25.to_numpy(float),'flat_8'); rw=rw/rw.mean()
                weights = np.r_[rw,np.full(n_fake,.25)]
                fit_seed = int(old.tail.random_state)
                key = (common.array_sha(x),common.array_sha(y),common.array_sha(weights),fit_seed)
                reused = arm == 'real_only' and key in cache
                if reused:
                    tail = cache[key]
                else:
                    tail = fit_tail('outer',f'{fold}/{seed}/{arm}',x,raw,y,weights,fit_seed,end,old,boundaries,inputs/'fitted_tail')
                    if arm == 'real_only':
                        cache[key] = tail
                pairings.append(dict(fold=fold,seed=seed,arm=arm,actual_new_fit=not reused,cache_reused=reused,
                    fit_seed=fit_seed,source_model=str(source),boundaries=boundaries,
                    x_sha256=common.array_sha(x),raw_input_sha256=common.array_sha(raw),y_sha256=common.array_sha(y),
                    sample_weight_sha256=common.array_sha(weights),n_real=len(real),n_generated=n_fake,
                    real_weight_sum=float(rw.sum()),synthetic_weight_sum=.25*n_fake,
                    base_hash=joblib.hash(old.base),gate_hash=joblib.hash(old.gate),tail_hash=joblib.hash(tail)))
                models = {name:compose(old,tail,boundaries,name) for name in FIXED}
                selected = choices[fold]['selected_candidate']
                models['training_selected'] = models[selected]
                for objective,model in models.items():
                    target = inputs/objective
                    p = save_result(target,model,validation,reference,selected if objective=='training_selected' else objective,
                                    copy_from=inputs/selected/'predictor.joblib' if objective=='training_selected' else None)
                    peak = int(np.argmax(yv)); maximum=int(np.argmax(p))
                    rows.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,selected_candidate=selected,
                        model_path=str(target/'predictor.joblib'),predictions_path=str(target/'predictions.csv'),
                        n_real=len(real),n_generated=n_fake,peak_date=str(validation.date.iloc[peak].date()),
                        peak_observed=float(yv[peak]),peak_prediction=float(p[peak]),
                        maximum_prediction_date=str(validation.date.iloc[maximum].date()),maximum_prediction=float(p[maximum]),
                        observed_at_maximum_prediction=float(yv[maximum]),**common.metrics(yv,p)))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(yv>lo)&(yv<=hi); error=p[mask]-yv[mask]
                        bins.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,bin_index=index,n=int(mask.sum()),
                            rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,bias=float(error.mean()) if len(error) else None))
                    change = yv-validation.PM25_lag1.to_numpy(float)
                    for phase,pmask in (('rise',change>0),('fall',change<0),('unchanged',change==0)):
                        for band,bmask in (('all',np.ones(len(yv),bool)),('high',yv>75)):
                            mask=pmask&bmask; error=p[mask]-yv[mask]
                            phases.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,phase=phase,band=band,n=int(mask.sum()),
                                rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                                bias=float(error.mean()) if len(error) else None,
                                mae=float(np.mean(abs(error))) if len(error) else None))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv',index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv',index=False)
                pd.DataFrame(phases).to_csv(OUT/'phase_metrics.csv',index=False)
                dump(OUT/'outer_pairing_audits.json',pairings)
                event('outer_arm_complete',fold=fold,seed=seed,arm=arm,selected=selected)
    assert len(rows)==135 and len(bins)==675 and len(phases)==810 and len(FIT_RECORDS)==25


def main():
    if OUT.exists():
        raise FileExistsError('Refusing to overwrite fixed experiment')
    OUT.mkdir(parents=True)
    for path in (Path(__file__),ROOT/'mixing_layer_models.py',ROOT/'run_high_concentration_optimization.py',
                 ROOT/'run_tail_augmentation_hgb_20261015.py',ROOT/'full_environment_gan.py',
                 ROOT/'high_concentration_models.py',ROOT/'run_experiment.py',prev.SOURCE,
                 ROOT/'混合层稀释代理_下一轮实验草案_20261015.md'):
        track(path)
    frozen = js(prev.OUT/'inner_selection_frozen.json')
    specs={fold:row['environment_history_26']['guarded']['spec'] for fold,row in frozen['decisions'].items()}
    protocol=dict(client_date='2026-10-15',candidate='mixing_hgb',parameters=dict(prev.HGB),
        raw_input_names=INPUTS,base_gate_names=BASE,tail_names=TAIL,
        formula='r=clip(max(Hprev,floor)/max(Hcurrent,floor),real_prefix_min_ratio,real_prefix_max_ratio); log_H_ratio=-log(r); proxy=PMlag1*r',
        boundary_rule='complete real prefix including first7 context days; strictly positive finite real BLH, floor=min; all daily pairs both in prefix, ratio bounds=min/max',
        generated_context='original float32 endpoint current BLH; true data[context_id-1] previous BLH; original fields unchanged',
        zero_generated_BLH='allowed by old physics; diagnostic raw ratio undefined NaN, derived ratio uses positive height floor',
        transforms_are_not_new_independent_events=True,scientific_scope='statistical mixing-layer dilution proxy, not closed mass conservation or full chemistry',
        fixed_controls=['original_hgb','proxy_routed','proxy_unrouted'],selectable=['mixing_hgb'],
        routing='base/gate read original26 only; new HGB tail reads29; proxy_unrouted bypasses mixing',
        new_tail_nonnegative_floor=True,no_upper_output_clamp=True,
        real_weights='flat8 >75; normalize original real only sum=Nreal',synthetic_weight=.25,
        generator_qualification='unchanged original DI/RI directions, domains, identities, peak bound and exact AP quota',
        guards=dict(max_high_ratio=1.05,mean_high_ratio=.98,max_all_ratio=1.05,max_clean_ratio=1.10,
                    mean_absolute_bias_ratio=.95,near_zero_abs_bias_threshold=1.,near_zero_bias_rule='nonworse; exclude from relative-bias mean'),
        fallback='original_hgb',folds=prev.FOLDS,seeds=prev.SEEDS,arms=ARMS,frozen_specs=specs,
        inner_routes='2018blend;2019blend/gate;2020gate;2021gate, same-year tail shared',
        expected_fits=dict(inner_HGB=4,outer_HGB=21,total_HGB=25,new_GAN=0,new_gate=0,boundary_computations=7),
        real_only_display_slots_share_one_actual_seed42_model=True,
        phase_diagnostics='observed PMt-PMt-1 >0/<0/=0, all/high subsets; posthoc only, never inference inputs or selection',
        no_outer_selection=True,no_test_scoring=True,old_incumbents_replaced=False,existing_validation_is_exploratory=True,
        task='same-day estimation using current environment and observed history through t-1',
        primary_references=['https://acp.copernicus.org/articles/18/17705/2018/',
                            'https://acp.copernicus.org/articles/8/3761/2008/acp-8-3761-2008.pdf'])
    dump(OUT/'protocol_before_fitting.json',protocol)
    snapshot=OUT/'code_snapshot'; snapshot.mkdir()
    for path in list(SOURCES):
        if path.endswith('.py'):
            shutil.copy2(path,snapshot/Path(path).name)
    dump(OUT/'source_integrity_before.json',SOURCES)
    with threadpool_limits(4):
        data=prev.load_data()
        choices=inner_stage(data[data.date.le('2022-02-28')].copy(),specs)
        outer_stage(data,choices)
    assert all(prev.sha(path)==digest for path,digest in SOURCES.items())
    dump(OUT/'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,new_inner_tail_fits=4,new_outer_tail_fits=21,
        actual_new_regressor_fits=25,new_GAN_fits=0,new_gate_fits=0,boundary_metadata_computations=len(BOUND_RECORDS),
        inner_metric_rows=20,outer_prediction_rows=135,outer_bin_rows=675,phase_rows=810,
        no_test_scoring=True,old_incumbents_replaced=False,only_training_inner_selection=True,
        existing_validation_is_exploratory=True))
    event('experiment_complete',actual_new_regressor_fits=25)


if __name__=='__main__':
    main()
