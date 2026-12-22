"""Two separate phase/fall interventions crossed with frozen rise anchors.

Explicit --run required. One intervention changes only phase real weights;
the other changes only nonrise inputs. No combined candidate, new rise or GAN.
"""
from pathlib import Path
import argparse
import ast
import json
import shutil
import time
import run_high_concentration_optimization as prev  # sklearn before torch
import run_density_rise_20261015 as prior
import run_tail_augmentation_hgb_20261015 as common
import full_environment_gan as joint
from density_rise_models_20261015 import DensityRiseComposite
from phase_weight_fall_models_20261016 import PhaseWeightFallComposite
from high_concentration_models import raw_tail_weights
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT = prev.ROOT
OUT = ROOT/'outputs/phase_weight_fall_20261016'
SOURCE = ROOT/'outputs/density_rise_20261015'
PROCESS = ROOT/'outputs/process_phase_20261015'
BASE, NAMES = list(prior.BASE), list(prior.NAMES)
LAG = BASE.index('PM25_lag1')
CONTROLS = ('original_hgb', 'q75_process_phase', 'density_y_delta_q75')
LEARNERS = ('natural_phase_38', 'nonrise_mse_38')
NEW = {'phase_natural_score': ('q75_process_phase', 'natural_phase_38'),
       'density_natural_score': ('density_y_delta_q75', 'natural_phase_38'),
       'phase_nonrise_mse_38': ('q75_process_phase', 'nonrise_mse_38'),
       'density_nonrise_mse_38': ('density_y_delta_q75', 'nonrise_mse_38')}
FIXED = (*CONTROLS, *NEW)
CANDIDATES = (*CONTROLS[1:], *NEW)
ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
SOURCES, FITS = {}, []


def track(path):
    path = Path(path).resolve(); digest = prev.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def event(name, **values):
    record = dict(event=name, **values)
    with (OUT/'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False)+'\n')
    print(json.dumps(record, ensure_ascii=False), flush=True)


def read_frame(path, cutoff=None, synthetic=False):
    f = csv(path)
    if synthetic:
        f[joint.FULL_NAMES] = f[joint.FULL_NAMES].astype(np.float32)
    assert np.isfinite(f[NAMES+['PM25']].to_numpy(float)).all()
    assert np.equal(f.context_id, np.floor(f.context_id)).all()
    if cutoff is not None:
        assert f.context_date.le(cutoff).all()
    return f


def arrays(real, extra):
    frame = real if extra is None else pd.concat([real, extra], ignore_index=True)
    x, y = frame[NAMES].to_numpy(float), frame.PM25.to_numpy(float)
    delta = y-x[:, LAG]
    rw = raw_tail_weights(real.PM25.to_numpy(float), 'flat_8'); rw = rw/rw.mean()
    w = np.r_[rw, np.full(len(frame)-len(real), .25)]
    return frame, x, y, delta, w


def old_phase(reference):
    p = reference.reference if isinstance(reference, DensityRiseComposite) else reference
    return p.reference.phase_tail


def check_source(real, extra, audit_path):
    a = js(audit_path)
    frame, x, y, delta, w = arrays(real, extra)
    items = dict(full_x38_sha256=common.array_sha(x), original_x26_sha256=common.array_sha(x[:, :26]),
                 current_y_sha256=common.array_sha(y), phase_labels_sha256=common.array_sha((delta > 0).astype(int)),
                 sample_weight_sha256=common.array_sha(w), context_id_sha256=common.array_sha(frame.context_id.to_numpy(int)))
    assert all(a[k] == v for k, v in items.items()), audit_path
    return dict(prior_audit=str(audit_path), exact_original_training_arrays=True, **items)


def fit_components(stage, key, real, extra, seed, cutoff, reference, source_audit, folder):
    folder.mkdir(parents=True)
    frame, x, y, delta, w = arrays(real, extra)
    mask = delta <= 0
    label = (delta > 0).astype(int)
    natural_weights = np.r_[np.ones(len(real)), np.full(len(frame)-len(real), .25)]
    assert mask.any() and frame.context_date.le(cutoff).all()
    np.savez_compressed(folder/'fit_arrays.npz', x38=x, y=y, delta=delta, weights=w,
                        nonrise_mask=mask, phase_label=label, natural_phase_weights=natural_weights,
                        context_id=frame.context_id.to_numpy(int), n_real=len(real))
    frozen = joblib.hash(reference)
    dump(folder/'training_audit.json', dict(stage=stage, key=key, train_end=cutoff, fit_seed=seed,
        n_real=len(real), n_generated=len(frame)-len(real), n_nonrise=int(mask.sum()),
        frozen_reference_hash=frozen, source_match=source_audit,
        x38_sha256=common.array_sha(x), y_sha256=common.array_sha(y), delta_sha256=common.array_sha(delta),
        weights_sha256=common.array_sha(w), nonrise_mask_sha256=common.array_sha(mask)))
    result = {}
    for learner in LEARNERS:
        is_phase = learner == 'natural_phase_38'
        fit_mask = np.ones(len(x), bool) if is_phase else mask
        xx = x[fit_mask]
        target = label[fit_mask] if is_phase else -delta[fit_mask]
        weights = natural_weights[fit_mask] if is_phase else w[fit_mask]
        params = dict(prev.GATE if is_phase else prev.HGB, random_state=seed)
        cls = HistGradientBoostingClassifier if is_phase else HistGradientBoostingRegressor
        process_ref = reference.reference if isinstance(reference, DensityRiseComposite) else reference
        old_model = process_ref.classifier if is_phase else old_phase(reference).nonrise
        assert old_model.get_params() == cls(**params).get_params()
        dump(folder/f'{learner}_fit_audit.json', dict(learner=learner, parameters=params, feature_names=NAMES,
            n_train=int(fit_mask.sum()), x_sha256=common.array_sha(xx), target_sha256=common.array_sha(target),
            weights_sha256=common.array_sha(weights), weight_sum=float(weights.sum()),
            fit_mask_sha256=common.array_sha(fit_mask), kind='classifier' if is_phase else 'regressor'))
        start = time.perf_counter()
        result[learner] = cls(**params).fit(xx, target, sample_weight=weights)
        if is_phase:
            np.testing.assert_array_equal(result[learner].classes_, [0, 1])
        joblib.dump(result[learner], folder/f'{learner}.joblib', compress=3)
        FITS.append(dict(stage=stage, key=key, learner=learner, fit_seed=seed, folder=str(folder),
                         kind='classifier' if is_phase else 'regressor',
                         actual_new_component_fits=1, seconds=time.perf_counter()-start))
        pd.DataFrame(FITS).to_csv(OUT/'fit_counts.csv', index=False)
        assert joblib.hash(reference) == frozen
        event('component_fitted', stage=stage, key=key, learner=learner, cumulative_fits=len(FITS))
    return result


def controls(parent, frame, spec):
    models, paths = {}, {}
    for mode in CONTROLS:
        path = track(parent/mode/'predictor.joblib')
        model = joblib.load(path)['model']
        saved = csv(path.parent/'predictions.csv')
        assert model.feature_names == NAMES and model.spec == spec
        assert saved.date.tolist() == frame.context_date.tolist()
        np.testing.assert_array_equal(saved.observed_pm25.to_numpy(float), frame.PM25.to_numpy(float))
        np.testing.assert_array_equal(model.predict(frame[NAMES].to_numpy(float)), saved.predicted_pm25.to_numpy(float))
        models[mode], paths[mode] = model, str(path)
    return models, paths


def compose(old, learners):
    models = dict(old)
    for mode, (anchor, learner) in NEW.items():
        models[mode] = PhaseWeightFallComposite(old[anchor], learners[learner], list(NAMES), learner, mode)
    return models


def save(folder, model, frame, anchor, copy_from=None):
    folder.mkdir(parents=True)
    x = frame[NAMES].to_numpy(float)
    d, ref = model.predict_details(x), anchor.predict_details(x)
    for name in ('base_prediction', 'gate_probability', 'mixing_fraction', 'original_prediction'):
        np.testing.assert_array_equal(d[name], ref[name])
    if isinstance(model, PhaseWeightFallComposite):
        unchanged = ['raw_rise_magnitude', 'rise_magnitude', 'rise_floor_applied']
        unchanged += ['raw_nonrise_magnitude', 'nonrise_magnitude'] if model.component_kind == 'natural_phase_38' else ['rise_probability']
        for name in unchanged:
            np.testing.assert_array_equal(d[name], ref[name])
        assert joblib.hash(model.reference) == joblib.hash(anchor)
    if copy_from is None:
        joblib.dump(dict(model=model, feature_names=NAMES, mode=model.mode, task='same_day',
                         exploratory=True, formally_adopted=False), folder/'predictor.joblib', compress=3)
    else:
        shutil.copy2(copy_from, folder/'predictor.joblib')
    loaded = joblib.load(folder/'predictor.joblib')['model'].predict_details(x)
    assert loaded.keys() == d.keys()
    for name in d:
        np.testing.assert_array_equal(loaded[name], d[name])
    pd.DataFrame(dict(date=frame.context_date.to_numpy(), observed_pm25=frame.PM25.to_numpy(float),
                     observed_lag1=frame.PM25_lag1.to_numpy(float), **d)).to_csv(folder/'predictions.csv', index=False)
    return d['predicted_pm25']


def select_inner(rows, specs):
    table = pd.DataFrame(rows); choices, summaries = {}, []
    for fold, (_, _, years) in prev.FOLDS.items():
        comparisons = []
        for candidate in CANDIDATES:
            outcomes = []
            for year in years:
                pair = table[table.year.eq(year) & table.spec_id.eq(specs[fold]['id'])].set_index('candidate')
                old, new = pair.loc['original_hgb'], pair.loc[candidate]
                ob, nb = abs(old.bias_high), abs(new.bias_high)
                outcomes.append(dict(year=year, high_ratio=float(new.rmse_high/old.rmse_high),
                    overall_ratio=float(new.rmse_all/old.rmse_all), clean_ratio=float(new.rmse_clean/old.rmse_clean),
                    abs_bias_ratio=float(nb/ob) if ob >= 1 else None,
                    near_zero_bias_nonworse=bool(nb <= ob) if ob < 1 else True))
            mh = float(np.mean([r['high_ratio'] for r in outcomes])); ma = float(np.mean([r['overall_ratio'] for r in outcomes]))
            bb = [r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]
            mb = float(np.mean(bb)) if bb else 1.
            eligible = bool(max(r['high_ratio'] for r in outcomes) <= 1.05 and mh <= .98
                and max(r['overall_ratio'] for r in outcomes) <= 1.05 and max(r['clean_ratio'] for r in outcomes) <= 1.10
                and (mb <= .95 if bb else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            record = dict(fold=fold, candidate=candidate, outcomes=outcomes, inner_years=years, mean_high_ratio=mh,
                mean_abs_bias_ratio=mb, mean_overall_ratio=ma, eligible=eligible, score=.6*mh+.3*mb+.1*ma)
            comparisons.append(record); summaries.append(record)
        valid = [r for r in comparisons if r['eligible']]
        selected = min(valid, key=lambda r:(r['score'], r['candidate']))['candidate'] if valid else 'original_hgb'
        choices[fold] = dict(selected_candidate=selected, spec=specs[fold], inner_years=years,
                             fallback=not bool(valid), comparisons=comparisons)
    dump(OUT/'inner_candidate_summaries.json', summaries)
    dump(OUT/'inner_selection_frozen.json', dict(decisions=choices, no_outer_data_used=True,
        inner_metrics_sha256=prev.sha(OUT/'inner_metrics.csv'), protocol_sha256=prev.sha(OUT/'protocol_before_fitting.json')))
    event('selection_frozen', choices={f:r['selected_candidate'] for f,r in choices.items()})
    return choices


def inner_stage(specs):
    needed, rows, pairings = {}, [], []
    for fold, (_, _, years) in prev.FOLDS.items():
        for year in years:
            needed.setdefault(year, {})[specs[fold]['id']] = specs[fold]
    for year, routes in sorted(needed.items()):
        cutoff = str((pd.Timestamp(f'{year}-03-01')-pd.Timedelta(days=1)).date())
        source = SOURCE/'inner'/f'year_{year}'
        real, val = read_frame(source/'real_training_inputs.csv', cutoff), read_frame(source/'validation_inputs.csv')
        folder = OUT/'inner'/f'year_{year}'; folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv', index=False); val.to_csv(folder/'validation_inputs.csv', index=False)
        matched = check_source(real, None, PROCESS/'inner'/f'year_{year}/fitted_classifier/training_audit.json')
        old = {sid:controls(source/sid, val, spec) for sid, spec in routes.items()}
        reference = next(iter(old.values()))[0]['q75_process_phase']
        for models, _ in old.values():
            assert joblib.hash(old_phase(models['q75_process_phase']).nonrise) == joblib.hash(old_phase(reference).nonrise)
        fitted = fit_components('inner', f'year_{year}', real, None, 42, cutoff, reference, matched, folder/'fitted_components')
        for sid, (models, paths) in old.items():
            for mode, model in compose(models, fitted).items():
                anchor = models[NEW[mode][0]] if mode in NEW else models['q75_process_phase']
                target = folder/sid/mode; p = save(target, model, val, anchor)
                rows.append(dict(year=year, spec_id=sid, candidate=mode, n_train=len(real), train_end=cutoff,
                    model_path=str(target/'predictor.joblib'), predictions_path=str(target/'predictions.csv'),
                    **common.metrics(val.PM25.to_numpy(float), p)))
            pairings.append(dict(year=year, spec_id=sid, source_models=paths, same_year_components_shared=True))
        pd.DataFrame(rows).to_csv(OUT/'inner_metrics.csv', index=False)
    assert len(rows) == 35 and len(FITS) == 8
    dump(OUT/'inner_pairing_audits.json', pairings)
    return select_inner(rows, specs)


def outer_stage(choices):
    assert (OUT/'inner_selection_frozen.json').exists()
    selection_sha = prev.sha(OUT/'inner_selection_frozen.json')
    rows, bins, phases, pairings = [], [], [], []
    for fold, (cutoff, _, _) in prev.FOLDS.items():
        source = SOURCE/f'fold_{fold}'
        real, val = read_frame(source/'real_training_inputs.csv', cutoff), read_frame(source/'validation_inputs.csv')
        folder = OUT/f'fold_{fold}'; folder.mkdir(parents=True)
        real.to_csv(folder/'real_training_inputs.csv', index=False); val.to_csv(folder/'validation_inputs.csv', index=False)
        cache = {}
        for seed in prev.SEEDS:
            for arm in ARMS:
                parent = source/f'seed_{seed}'/arm
                extra = None if arm == 'real_only' else read_frame(parent/'generated_training.csv', cutoff, arm == 'parent_epoch100')
                audit_seed = 42 if arm == 'real_only' else seed
                matched = check_source(real, extra, PROCESS/f'fold_{fold}'/f'seed_{audit_seed}'/arm/'fitted_classifier/training_audit.json')
                old, paths = controls(parent, val, choices[fold]['spec'])
                reference = old['q75_process_phase']; fit_seed = int(old_phase(reference).nonrise.random_state)
                destination = folder/f'seed_{seed}'/arm; destination.mkdir(parents=True)
                if extra is not None:
                    extra.to_csv(destination/'generated_training.csv', index=False)
                if arm == 'parent_epoch100':
                    quality_path = track(parent/'generator_quality.json'); assert js(quality_path)['passed']
                    shutil.copy2(quality_path, destination/'generator_quality.json')
                _, x, _, delta, w = arrays(real, extra)
                key = (common.array_sha(x), common.array_sha(delta), common.array_sha(w), fit_seed)
                reused = arm == 'real_only' and key in cache
                fitted = cache[key] if reused else fit_components('outer', f'{fold}/{seed}/{arm}', real, extra, fit_seed,
                    cutoff, reference, matched, destination/'fitted_components')
                if arm == 'real_only':
                    cache[key] = fitted
                selected = choices[fold]['selected_candidate']
                models = compose(old, fitted); models['training_selected'] = models[selected]
                pairings.append(dict(fold=fold, seed=seed, arm=arm, fit_seed=fit_seed,
                    actual_new_component_fits=0 if reused else 2, cache_reused=reused, source_models=paths, source_match=matched))
                yv = val.PM25.to_numpy(float); change = yv-val.PM25_lag1.to_numpy(float)
                for objective, model in models.items():
                    actual_mode = selected if objective == 'training_selected' else objective
                    anchor = old[NEW[actual_mode][0]] if actual_mode in NEW else reference
                    target = destination/objective
                    p = save(target, model, val, anchor,
                        destination/selected/'predictor.joblib' if objective == 'training_selected' else None)
                    peak, maximum = int(np.argmax(yv)), int(np.argmax(p))
                    rows.append(dict(fold=fold, seed=seed, arm=arm, objective=objective, selected_candidate=selected,
                        n_real=len(real), n_generated=0 if extra is None else len(extra),
                        model_path=str(target/'predictor.joblib'), predictions_path=str(target/'predictions.csv'),
                        peak_date=val.context_date.iloc[peak], peak_observed=float(yv[peak]), peak_prediction=float(p[peak]),
                        maximum_prediction_date=val.context_date.iloc[maximum], maximum_prediction=float(p[maximum]),
                        observed_at_maximum_prediction=float(yv[maximum]), **common.metrics(yv, p)))
                    for index, (lo, hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask = (yv > lo) & (yv <= hi); e = p[mask]-yv[mask]
                        bins.append(dict(fold=fold, seed=seed, arm=arm, objective=objective, bin_index=index, n=int(mask.sum()),
                            rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None, bias=float(e.mean()) if len(e) else None))
                    for phase, pmask in [('rise',change > 0),('fall',change < 0),('unchanged',change == 0)]:
                        for band, bmask in [('all',np.ones(len(yv),bool)),('high',yv > 75)]:
                            mask = pmask & bmask; e = p[mask]-yv[mask]
                            phases.append(dict(fold=fold, seed=seed, arm=arm, objective=objective, phase=phase, band=band,
                                n=int(mask.sum()), rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,
                                bias=float(e.mean()) if len(e) else None, mae=float(np.mean(abs(e))) if len(e) else None))
                pd.DataFrame(rows).to_csv(OUT/'validation_metrics.csv', index=False)
                pd.DataFrame(bins).to_csv(OUT/'concentration_bin_metrics.csv', index=False)
                pd.DataFrame(phases).to_csv(OUT/'phase_metrics.csv', index=False)
                dump(OUT/'outer_pairing_audits.json', pairings)
                assert prev.sha(OUT/'inner_selection_frozen.json') == selection_sha
                event('outer_arm_complete', fold=fold, seed=seed, arm=arm, selected=selected)
    assert len(FITS) == 50 and len(rows) == 216 and len(bins) == 1080 and len(phases) == 1296


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        parser.error('Explicit --run required')
    assert not OUT.exists(), 'Refusing to overwrite fixed experiment'
    OUT.mkdir(parents=True)
    source = js(SOURCE/'inner_selection_frozen.json')
    specs = {f:r['spec'] for f,r in source['decisions'].items()}
    for path, digest in js(SOURCE/'source_integrity_after.json')['source_sha256'].items():
        assert prev.sha(track(path)) == digest
    protocol = dict(client_date='2026-10-16', controls=CONTROLS, new_composites=NEW, new_learners=LEARNERS,
        fixed_methods=FIXED, selectable_candidates=CANDIDATES, raw_input_names=NAMES,
        component_parameters=dict(natural_phase_38=prev.GATE, nonrise_mse_38=prev.HGB),
        targets=dict(natural_phase_38='all training rows, label delta>0',nonrise_mse_38='target -delta, subset delta<=0 includes unchanged'),
        weights=dict(natural_phase_38='real each1 instead of normalized flat8, G each .25 unchanged, same total real mass Nreal',
                     nonrise_mse_38='original normalized flat8 and G each .25, no subset renormalization'),
        only_changed='phase weights flat8->natural real1 at same process38 OR nonrise features26->38 at same MSE/weights; no combined candidate',
        frozen='full source reference, all rise models, original base/gate/spec/GAN; phase and nonrise each stay frozen in the opposite intervention',
        fall_output='clip(raw_nonrise,0,observed_lag1); same as original nonrise floor/bound',
        no_current_true_phase_or_target_in_inference=True, no_new_physical_law=True,
        guards=dict(max_high_ratio=1.05,mean_high_ratio=.98,max_all_ratio=1.05,max_clean_ratio=1.10,mean_abs_bias_ratio=.95,
                    near_zero_abs_bias_threshold=1.,near_zero_bias_rule='nonworse; exclude relative mean'),
        score='.6*mean_high_ratio+.3*mean_abs_bias_ratio+.1*mean_overall_ratio; lexical tie-break', fallback='original_hgb',
        expected_actual_fits=dict(inner=8,outer=42,total=50,new_phase38_classifiers=25,new_nonrise38_regressors=25,new_GAN=0,new_rise=0,new_base=0,new_gate=0),
        expected_rows=dict(inner=35,outer=216,bins=1080,phases=1296), folds=prev.FOLDS,seeds=prev.SEEDS,arms=ARMS,
        actual_real_only_seed42_reused_for_three_display_slots=True,
        task='same-day estimation, not independent next-day forecasting',existing_validation_is_exploratory=True,
        no_test_numeric_loading=True,no_incumbent_replacement=True)
    snapshot = OUT/'code_snapshot'; snapshot.mkdir()
    pending = [Path(__file__).resolve(),ROOT/'phase_weight_fall_models_20261016.py']; seen = set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path); track(path); shutil.copy2(path, snapshot/path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names = [n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                local = ROOT/(name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:
                    pending.append(local)
    dump(OUT/'protocol_before_fitting.json',protocol); dump(OUT/'source_integrity_before.json',SOURCES)
    with threadpool_limits(4):
        choices = inner_stage(specs); outer_stage(choices)
    assert all(prev.sha(path) == digest for path,digest in SOURCES.items())
    dump(OUT/'source_integrity_after.json',dict(unchanged=True,source_sha256=SOURCES))
    dump(OUT/'experiment_complete.json',dict(completed=True,actual_new_fits=50,actual_new_nonrise_regressor_fits=25,
        actual_new_phase_classifier_fits=25,inner_fits=8,outer_fits=42,
        new_GAN_fits=0,new_rise_fits=0,new_base_fits=0,new_pollution_gate_fits=0,
        inner_metric_rows=35,outer_prediction_rows=216,bins=1080,phases=1296,no_test_numeric_loading=True,
        existing_validation_is_exploratory=True,no_incumbent_replacement=True))
    event('experiment_complete',actual_new_phase_classifier_fits=25,actual_new_nonrise_regressor_fits=25)


if __name__ == '__main__':
    main()
