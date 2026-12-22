"""Chronological, smooth tail ablations with frozen GAN/base/gate.

No new GAN or gate fits. Inner years choose one method per fold before any
outer evaluation. Fixed-method outer rows remain exploratory ablations.
"""
from pathlib import Path
import json
import shutil
import time
import run_high_concentration_optimization as prev  # sklearn before torch
import run_tail_augmentation_hgb_20261015 as common
import full_environment_gan as joint
from high_concentration_models import ConcentrationRegressor, raw_tail_weights
import numpy as np
import pandas as pd
import joblib
from smooth_tail_models import SmoothRidgeTail
from threadpoolctl import threadpool_limits

ROOT = prev.ROOT
OUT = ROOT/'outputs/smooth_tail_20261015'
CONTROLS = ROOT/'outputs/quantile_tail_optimization_20261014/inner'
FEATURES = list(prev.FEATURES['environment_history_26'])
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
CANDIDATES = ('linear_ridge', 'quadratic_ridge')
SOURCES = {}
FIT_RECORDS = []


def track(path):
    path = Path(path)
    SOURCES[str(path)] = prev.sha(path)
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def event(name, **values):
    row = dict(event=name, **values)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    with (OUT/'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False)+'\n')


def parameters(candidate, seed):
    if candidate in CANDIDATES:
        return dict(degree=1 if candidate == 'linear_ridge' else 2, regularization=.1)
    raise ValueError(candidate)


def fit_tail(stage, key, candidate, x, y, weights, real_x, seed, cutoff, base, gate, folder):
    folder.mkdir(parents=True, exist_ok=True)
    audit = dict(stage=stage, key=key, candidate=candidate, fit_seed=seed, train_end=cutoff,
        x_sha256=common.array_sha(x), y_sha256=common.array_sha(y), sample_weight_sha256=common.array_sha(weights),
        x_shape=list(x.shape), x_dtype=str(x.dtype), y_dtype=str(y.dtype),
        parameters=parameters(candidate, seed), base_hash=joblib.hash(base), gate_hash=joblib.hash(gate),
        real_x_sha256=common.array_sha(real_x), n_preprocessing_real=len(real_x),
        seed_role='source-context label only; ridge and preprocessing have no randomness',
        alpha=.1*len(real_x), scaler_fit_uses_real_unweighted_only=True,
        new_Ridge_fits=1, new_StandardScaler_fits=2, new_PolynomialFeatures_metadata_fits=1)
    dump(folder/'fit_audit.json', audit)
    estimator = SmoothRidgeTail(**audit['parameters'])
    start = time.perf_counter()
    estimator.fit(x, y, sample_weight=weights, real_x=real_x)
    FIT_RECORDS.append(dict(stage=stage, key=key, candidate=candidate, fit_seed=seed,
                            actual_new_fits=1, new_Ridge_fits=1, new_StandardScaler_fits=2,
                            new_PolynomialFeatures_metadata_fits=1, seconds=time.perf_counter()-start))
    pd.DataFrame(FIT_RECORDS).to_csv(OUT/'fit_counts.csv', index=False)
    joblib.dump(estimator, folder/'tail.joblib', compress=3)
    event('tail_fitted', stage=stage, key=key, candidate=candidate, cumulative_fits=len(FIT_RECORDS))
    return estimator


def save_result(folder, model, validation, reference, copy_from=None):
    folder.mkdir(parents=True, exist_ok=True)
    x = validation[FEATURES].to_numpy(float)
    prediction, base, tail, gate, fraction = model.predict_components(x)
    raw_tail = model.tail.predict_raw(x) if hasattr(model.tail, 'predict_raw') else tail.copy()
    for actual, expected in ((base, reference[1]), (gate, reference[3]), (fraction, reference[4])):
        np.testing.assert_array_equal(actual, expected)
    assert np.isfinite(prediction).all() and (prediction >= 0).all()
    if copy_from is None:
        joblib.dump(dict(model=model, feature_names=FEATURES, spec=model.spec, task='same_day',
                        exploratory=True, formally_adopted=False), folder/'predictor.joblib', compress=3)
    else:
        shutil.copy2(copy_from, folder/'predictor.joblib')
    reloaded = joblib.load(folder/'predictor.joblib')['model'].predict(x)
    np.testing.assert_allclose(reloaded, prediction, rtol=0, atol=1e-9)
    pd.DataFrame(dict(date=validation.date.to_numpy(), observed_pm25=validation.PM25.to_numpy(float),
        predicted_pm25=prediction, base_prediction=base, tail_prediction=tail,
        raw_tail_prediction=raw_tail, tail_floor_applied=raw_tail < 0,
        gate_probability=gate, mixing_fraction=fraction)).to_csv(folder/'predictions.csv', index=False)
    return prediction


def inner_stage(data, specs):
    rows, pairings = [], []
    needed = {}
    for fold, (_, _, years) in prev.FOLDS.items():
        for year in years:
            needed.setdefault(year, {})[specs[fold]['id']] = specs[fold]
    for year, routes in sorted(needed.items()):
        start = pd.Timestamp(f'{year}-03-01')
        end = start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        real = data.iloc[7:][data.iloc[7:].date.lt(start)].copy()
        validation = data.loc[data.date.between(start, end)].copy()
        assert real.date.max() < validation.date.min()
        x, y = real[FEATURES].to_numpy(float), real.PM25.to_numpy(float)
        weights = raw_tail_weights(y, 'flat_8'); weights = weights/weights.mean()
        controls = {}
        for sid, spec in routes.items():
            source = track(CONTROLS/f'year_{year}'/sid/'squared_error/predictor.joblib')
            model = joblib.load(source)['model']
            assert model.spec == spec and model.feature_names == FEATURES and model.tail.random_state == 42
            old_frame = csv(source.parent/'predictions.csv')
            p = model.predict(validation[FEATURES].to_numpy(float))
            np.testing.assert_allclose(p, old_frame.predicted_pm25.to_numpy(float), rtol=0, atol=1e-10)
            np.testing.assert_array_equal(old_frame.observed_pm25.to_numpy(float), validation.PM25.to_numpy(float))
            np.testing.assert_array_equal(pd.to_datetime(old_frame.date).to_numpy(), validation.date.to_numpy())
            controls[sid] = (model, source)
        reference_model = next(iter(controls.values()))[0]
        for model, _ in controls.values():
            assert joblib.hash(model.base) == joblib.hash(reference_model.base)
            assert joblib.hash(model.tail) == joblib.hash(reference_model.tail)
        tails = {}
        for candidate in CANDIDATES:
            tails[candidate] = fit_tail('inner', f'year_{year}', candidate, x, y, weights, x, 42,
                str(real.date.max().date()), reference_model.base, reference_model.gate,
                OUT/'inner'/f'year_{year}'/'fitted_tails'/candidate)
        for sid, (control, source) in controls.items():
            reference = control.predict_components(validation[FEATURES].to_numpy(float))
            for candidate in ('original_hgb', *CANDIDATES):
                model = control if candidate == 'original_hgb' else ConcentrationRegressor(
                    control.base, tails[candidate], control.gate, dict(control.spec), FEATURES)
                folder = OUT/'inner'/f'year_{year}'/sid/candidate
                prediction = save_result(folder, model, validation, reference,
                    copy_from=source if candidate == 'original_hgb' else None)
                rows.append(dict(year=year, spec_id=sid, candidate=candidate,
                    n_train=len(real), train_end=str(real.date.max().date()),
                    validation_start=str(start.date()), validation_end=str(end.date()),
                    model_path=str(folder/'predictor.joblib'), predictions_path=str(folder/'predictions.csv'),
                    **common.metrics(validation.PM25.to_numpy(float), prediction)))
            pairings.append(dict(year=year, spec_id=sid, source_model=str(source),
                source_model_sha256=prev.sha(source), route_reuses_same_year_fitted_tails=True,
                base_hash=joblib.hash(control.base), gate_hash=joblib.hash(control.gate),
                x_sha256=common.array_sha(x), y_sha256=common.array_sha(y), weights_sha256=common.array_sha(weights)))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv', index=False)
        event('inner_year_complete', year=year, routes=list(routes))
    table = pd.DataFrame(rows)
    choices, summaries = {}, []
    for fold, (_, _, years) in prev.FOLDS.items():
        sid = specs[fold]['id']
        comparisons = []
        for candidate in CANDIDATES:
            outcomes = []
            for year in years:
                sub = table[table.year.eq(year)&table.spec_id.eq(sid)].set_index('candidate')
                old, new = sub.loc['original_hgb'], sub.loc[candidate]
                old_bias, new_bias = abs(old.bias_high), abs(new.bias_high)
                outcomes.append(dict(year=year, high_ratio=float(new.rmse_high/old.rmse_high),
                    overall_ratio=float(new.rmse_all/old.rmse_all), clean_ratio=float(new.rmse_clean/old.rmse_clean),
                    abs_bias_ratio=float(new_bias/old_bias) if old_bias >= 1 else None,
                    near_zero_bias_nonworse=bool(new_bias <= old_bias) if old_bias < 1 else True))
            mean_high = float(np.mean([r['high_ratio'] for r in outcomes]))
            relative_bias = [r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]
            mean_bias = float(np.mean(relative_bias)) if relative_bias else 1.
            mean_all = float(np.mean([r['overall_ratio'] for r in outcomes]))
            eligible = bool(max(r['high_ratio'] for r in outcomes) <= 1.05 and mean_high <= .98
                and max(r['overall_ratio'] for r in outcomes) <= 1.05
                and max(r['clean_ratio'] for r in outcomes) <= 1.10
                and (mean_bias <= .95 if relative_bias else True)
                and all(r['near_zero_bias_nonworse'] for r in outcomes))
            record = dict(fold=fold, candidate=candidate, inner_years=years, outcomes=outcomes,
                mean_high_ratio=mean_high, mean_abs_bias_ratio=mean_bias, mean_overall_ratio=mean_all,
                score=.6*mean_high+.3*mean_bias+.1*mean_all, eligible=eligible)
            comparisons.append(record); summaries.append(record)
        valid = [r for r in comparisons if r['eligible']]
        winner = min(valid, key=lambda r:(r['score'], r['candidate']))['candidate'] if valid else 'original_hgb'
        choices[fold] = dict(selected_candidate=winner, spec=specs[fold], inner_years=years,
            fallback=not bool(valid), comparisons=comparisons)
    dump(OUT/'inner_pairing_audits.json', pairings)
    dump(OUT/'inner_candidate_summaries.json', summaries)
    dump(OUT/'inner_selection_frozen.json', dict(decisions=choices, no_outer_data_used=True,
        inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv')))
    event('inner_selection_frozen', choices={f:v['selected_candidate'] for f,v in choices.items()})
    assert len(FIT_RECORDS) == 8
    return choices


def generated_frame(data, fold, seed, arm):
    if arm == 'real_only':
        return None
    prefix = prev.OLD/f'fold_{fold}'
    labels = csv(prefix/'eligible_training_clusters.csv')
    quota = js(prefix/'quota_capped_inverse.json')
    if arm == 'bootstrap':
        rng = np.random.default_rng(seed+811)
        chosen = np.concatenate([rng.choice(np.flatnonzero(labels.cluster.to_numpy()==c), size=q, replace=True)
                                 for c,q in enumerate(quota['quotas']) if q])
        ids = labels.endpoint_id.to_numpy(int)[chosen]
        frame = data.iloc[ids][joint.FULL_NAMES+prev.HISTORY].copy().reset_index(drop=True)
        frame['context_id'] = ids
        frame['requested_cluster'] = labels.cluster.to_numpy(int)[chosen]
        return frame
    frame = csv(prefix/f'seed_{seed}/class_and_moments/final/synthetic.csv')
    frame[joint.FULL_NAMES] = frame[joint.FULL_NAMES].astype(np.float32)
    ids = frame.context_id.to_numpy(int)
    assert data.date.iloc[ids].le(prev.FOLDS[fold][0]).all()
    for name in prev.HISTORY:
        frame[name] = data.iloc[ids][name].to_numpy(float)
    quality = joint.accepted_physics(frame, data[data.date.le(prev.FOLDS[fold][0])], quota['total'])
    counts = np.bincount(frame.requested_cluster.to_numpy(int), minlength=len(quota['quotas']))
    assert quality['passed'] and np.array_equal(counts, np.asarray(quota['quotas']))
    quality_folder = OUT/f'fold_{fold}'/f'seed_{seed}'/arm
    quality_folder.mkdir(parents=True, exist_ok=True)
    dump(quality_folder/'generator_quality.json', quality)
    return frame


def outer_stage(data, choices):
    rows, bins, pairings = [], [], []
    mapping = {'real_only':'real_only', 'bootstrap':'bootstrap', 'parent_epoch100':'original_direction'}
    for fold, (end, val_end, _) in prev.FOLDS.items():
        inventory = csv(prev.OLD/f'fold_{fold}/eligible_training_clusters.csv')
        real = data.iloc[inventory.endpoint_id.to_numpy(int)].copy()
        validation = data[data.date.gt(end)&data.date.le(val_end)].copy()
        xv, yv = validation[FEATURES].to_numpy(float), validation.PM25.to_numpy(float)
        cache = {}
        for seed in prev.SEEDS:
            for arm in ARMS:
                source = track(prev.OUT/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26'/mapping[arm]/'guarded/predictor.joblib')
                old = joblib.load(source)['model']
                assert old.spec == choices[fold]['spec'] and old.feature_names == FEATURES
                saved = csv(source.parent/'predictions.csv')
                reference = old.predict_components(xv)
                np.testing.assert_allclose(reference[0], saved.predicted_pm25, rtol=0, atol=1e-10)
                np.testing.assert_array_equal(saved.observed_pm25.to_numpy(float), yv)
                np.testing.assert_array_equal(pd.to_datetime(saved.date).to_numpy(), validation.date.to_numpy())
                generated = generated_frame(data, fold, seed, arm)
                n_fake = 0 if generated is None else len(generated)
                x = real[FEATURES].to_numpy(float) if generated is None else np.vstack([real[FEATURES].to_numpy(float), generated[FEATURES].to_numpy(float)])
                y = real.PM25.to_numpy(float) if generated is None else np.r_[real.PM25.to_numpy(float), generated.PM25.to_numpy(float)]
                rw = raw_tail_weights(real.PM25.to_numpy(float), 'flat_8'); rw = rw/rw.mean()
                weights = np.r_[rw, np.full(n_fake, .25)]
                inputs = OUT/f'fold_{fold}'/f'seed_{seed}'/arm
                inputs.mkdir(parents=True, exist_ok=True)
                if generated is not None:
                    generated.to_csv(inputs/'generated_training.csv', index=False)
                models = {'original_hgb': old}
                for candidate in CANDIDATES:
                    fit_seed = int(old.tail.random_state)
                    key = (candidate, common.array_sha(x), common.array_sha(y), common.array_sha(weights), fit_seed)
                    reused = arm == 'real_only' and key in cache
                    if reused:
                        tail = cache[key]
                    else:
                        tail = fit_tail('outer', f'{fold}/{seed}/{arm}', candidate, x, y, weights,
                            real[FEATURES].to_numpy(float), fit_seed, end, old.base, old.gate, inputs/'fitted_tails'/candidate)
                        if arm == 'real_only':
                            cache[key] = tail
                    models[candidate] = ConcentrationRegressor(old.base, tail, old.gate, dict(old.spec), FEATURES)
                    pairings.append(dict(fold=fold, seed=seed, arm=arm, candidate=candidate,
                        actual_new_fit=not reused, cache_reused=reused, fit_seed=fit_seed,
                        source_model=str(source), source_model_sha256=prev.sha(source),
                        x_sha256=common.array_sha(x), y_sha256=common.array_sha(y), sample_weight_sha256=common.array_sha(weights),
                        n_real=len(real), n_generated=n_fake, real_weight_sum=float(rw.sum()), synthetic_weight_sum=.25*n_fake,
                        base_hash=joblib.hash(old.base), gate_hash=joblib.hash(old.gate), tail_hash=joblib.hash(tail)))
                selected = choices[fold]['selected_candidate']
                models['training_selected'] = models[selected]
                for objective, model in models.items():
                    folder = inputs/objective
                    if objective == 'training_selected':
                        copy_from = inputs/selected/'predictor.joblib'
                    elif objective == 'original_hgb':
                        copy_from = source
                    else:
                        copy_from = None
                    p = save_result(folder, model, validation, reference, copy_from=copy_from)
                    peak = int(np.argmax(yv))
                    rows.append(dict(fold=fold, seed=seed, arm=arm, objective=objective,
                        selected_candidate=selected, model_path=str(folder/'predictor.joblib'),
                        predictions_path=str(folder/'predictions.csv'), n_real=len(real), n_generated=n_fake,
                        peak_date=str(validation.date.iloc[peak].date()), peak_observed=float(yv[peak]),
                        peak_prediction=float(p[peak]),
                        tail_raw_negative_count=int((model.tail.predict_raw(xv)<0).sum()) if hasattr(model.tail,'predict_raw') else 0,
                        tail_above_real_training_max_count=int((model.tail.predict(xv)>real.PM25.max()).sum()),
                        composite_above_real_training_max_count=int((p>real.PM25.max()).sum()),
                        max_composite_prediction=float(p.max()), **common.metrics(yv, p)))
                    for index, (lo, hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask = (yv > lo)&(yv <= hi); error = p[mask]-yv[mask]
                        bins.append(dict(fold=fold, seed=seed, arm=arm, objective=objective, bin_index=index,
                            n=int(mask.sum()), rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                            bias=float(error.mean()) if len(error) else None))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv', index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv', index=False)
                dump(OUT/'outer_pairing_audits.json', pairings)
                event('outer_arm_complete', fold=fold, seed=seed, arm=arm, selected=selected)
    assert len(rows) == 108 and len(bins) == 540 and len(FIT_RECORDS) == 50


def main():
    if OUT.exists():
        raise FileExistsError('Do not overwrite or silently repeat fixed experiment: '+str(OUT))
    OUT.mkdir(parents=True)
    for path in (Path(__file__), ROOT/'run_high_concentration_optimization.py', ROOT/'run_tail_augmentation_hgb_20261015.py',
                 ROOT/'full_environment_gan.py', ROOT/'run_experiment.py', ROOT/'high_concentration_models.py',
                 ROOT/'smooth_tail_models.py', prev.SOURCE):
        track(path)
    frozen = js(prev.OUT/'inner_selection_frozen.json')
    specs = {fold:row['environment_history_26']['guarded']['spec'] for fold,row in frozen['decisions'].items()}
    protocol = dict(client_date='2026-10-15', candidates={c:parameters(c,42) for c in CANDIDATES},
        features=FEATURES, folds=prev.FOLDS, seeds=prev.SEEDS, arms=ARMS, frozen_specs=specs,
        inner_controls='q75 round saved squared_error models; fit only on chronological real prefixes',
        inner_control_routes='2018 blend;2019 blend and gate;2020 gate;2021 gate',
        inner_new_tail_fits=8, outer_unique_tail_fits=42, maximum_total_new_tail_fits=50,
        real_weights='real flat8 >75, normalize on original real only, sum=Nreal', synthetic_weight=.25,
        model_change='tail only, frozen old base/gate/spec/data/weights; nonnegative tail floor; no upper-bound clamp',
        preprocessing='input StandardScaler real-only natural frequency; degree1/2 PolynomialFeatures no bias; basis StandardScaler real-only natural frequency',
        ridge='weighted squared loss + alpha*L2(coef); alpha=.1*Nreal, intercept unpenalized, solver=svd',
        raw_tail_and_floor_indicators_saved=True, transformed_features={'linear_ridge':26,'quadratic_ridge':377},
        scientific_scope='smooth statistical predictor ablation; no new physical monotonicity or conservation claim',
        additional_fit_calls={'StandardScaler':100,'PolynomialFeatures_metadata_only':50},
        source_seed_is_not_Ridge_randomness=True,
        generator_qualification='same saved original DI/RI directions, domains, identities, peak and AP quota; unchanged',
        guards=dict(max_high_ratio=1.05, mean_high_ratio=.98, max_all_ratio=1.05, max_clean_ratio=1.10,
                    mean_absolute_bias_ratio=.95, near_zero_abs_bias_threshold=1., near_zero_bias_rule='nonworse; exclude from relative-bias mean'),
        selection_score='.6*mean_high+.3*mean_absolute_bias+.1*mean_all',
        selection_tie='lexical candidate', fallback='original_hgb', one_choice_per_fold_for_all_arms=True,
        fixed_outer_ablations_retained_even_if_inner_rejects=True, no_outer_selection=True,
        real_only_display_seeds_share_one_actual_model=True, real_only_actual_fit_seed=42,
        new_GAN_fits=0, new_gate_fits=0, no_test_scoring=True, not_a_new_blind_test=True,
        existing_validation_is_exploratory=True, no_incumbent_replacement=True,
        task='same-day concentration estimation using observed history through t-1',
        official_APIs=['https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html',
                       'https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.StandardScaler.html',
                       'https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.PolynomialFeatures.html'])
    dump(OUT/'protocol_before_fitting.json', protocol)
    snapshot = OUT/'code_snapshot'; snapshot.mkdir()
    for path in list(SOURCES):
        if path.endswith('.py'):
            shutil.copy2(path, snapshot/Path(path).name)
    dump(OUT/'source_integrity_before.json', SOURCES)
    with threadpool_limits(4):
        data = prev.load_data()
        choices = inner_stage(data[data.date.le('2022-02-28')].copy(), specs)
        outer_stage(data, choices)
    assert all(prev.sha(p)==digest for p,digest in SOURCES.items())
    dump(OUT/'source_integrity_after.json', dict(unchanged=True, source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json', dict(completed=True, new_inner_tail_fits=8, new_outer_tail_fits=42,
        actual_new_regressor_fits=50, new_GAN_fits=0, new_gate_fits=0, outer_prediction_rows=108,
        new_StandardScaler_fits=100, new_PolynomialFeatures_metadata_fits=50,
        outer_bin_rows=540, no_test_scoring=True, old_incumbents_replaced=False,
        only_training_inner_selection=True, existing_validation_is_exploratory=True))
    event('experiment_complete', actual_new_regressor_fits=50)


if __name__ == '__main__':
    main()
