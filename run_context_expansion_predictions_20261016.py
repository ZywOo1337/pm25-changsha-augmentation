"""Fixed q75/26 rising-expert evaluation after jointly qualified context pairs.

Only the rising regressor is refitted. No outer selection, new GAN fitting,
weight search, or post-hoc filling of rejected sample sets is permitted.
"""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import shutil
import time
import run_high_concentration_optimization as old  # sklearn before torch
import run_tail_augmentation_hgb_20261015 as common
import run_density_rise_20261015 as density
import run_process_phase_20261015 as process
import run_experiment as ex
import full_environment_gan as joint
from peak_rise_process_models_20261016 import FrozenPredictorReference, PeakRiseProcessComposite
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'outputs/context_expansion_20261016'
GEN = RUN / 'generation'
OUT = RUN / 'prediction'
SOURCE = ROOT / 'outputs/density_rise_20261015'
ORIGINAL = ROOT / 'outputs/class_consistency_20261013'
BASE, NAMES = list(density.BASE), list(density.NAMES)
NEW_ARMS = ('context_donor', 'context_gan')
OLD_ARMS = ('real_only', 'bootstrap', 'parent_epoch100')
SOURCES, FITS = {}, []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest, path
    SOURCES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def event(name, **values):
    row = dict(event=name, **values)
    with (OUT / 'progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(row, ensure_ascii=False), flush=True)


def prefix(fold):
    """Read the known training row count, never parse later target values."""
    prep = js(ORIGINAL / f'fold_{fold}/fold_preprocessing.json')
    path = track(old.SOURCE)
    frame = pd.read_csv(path, nrows=prep['n_train'], float_precision='round_trip')
    frame['date'] = pd.to_datetime(frame.Date.astype(str), format='%Y%m%d')
    assert len(frame) == prep['n_train']
    assert frame.date.iloc[-1].strftime('%Y-%m-%d') == old.FOLDS[fold][0]
    assert frame.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    frame = ex.engineer(frame)
    lag = frame.PM25.shift(1)
    frame['PM25_lag1'] = lag
    frame['PM25_lag2'] = frame.PM25.shift(2)
    frame['PM25_lag3'] = frame.PM25.shift(3)
    frame['PM25_past_mean3'] = lag.rolling(3, min_periods=3).mean()
    frame['PM25_past_mean7'] = lag.rolling(7, min_periods=7).mean()
    frame['PM25_past_std7'] = lag.rolling(7, min_periods=7).std(ddof=0)
    return frame


def prepare_extra(path, data):
    generated = csv(path)
    ids = generated.context_id.to_numpy(int)
    assert len(ids) and ids.min() >= 7 and ids.max() < len(data)
    assert np.array_equal(ids, generated.context_id.to_numpy())
    # The generator records actual float32 outputs separately. Restore exactly
    # that precision from CSV, just as in the existing generator comparisons.
    generated[joint.FULL_NAMES] = generated[joint.FULL_NAMES].astype(np.float32)
    for name in old.HISTORY:
        generated[name] = data[name].iloc[ids].to_numpy(float)
    frame = process.prepare(generated, data, ids)
    assert frame.context_date.le(old.FOLDS[data.attrs['fold']][0]).all()
    return frame


def snapshot():
    folder = OUT / 'code_snapshot'
    folder.mkdir()
    pending, seen = [Path(__file__).resolve()], set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path)
        track(path)
        shutil.copy2(path, folder / path.name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names = [v.name for v in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                local = ROOT / (name.split('.')[0] + '.py')
                if local.is_file() and local.resolve() not in seen:
                    pending.append(local)
    dump(OUT / 'code_snapshot_hashes.json', {str(p): sha(p) for p in sorted(seen)})


def protocol():
    return dict(client_date='2026-10-16', experiment='frozen generator history coverage, matched donor endpoint control',
        generation_run_root=str(RUN),
        fixed_old_arms=OLD_ARMS, fixed_new_arms=NEW_ARMS,
        all_new_arms_share_frozen_old_parent_GAN_composite=True,
        unchanged=dict(rise_dimension=26, rise_quantile=.75, routing='frozen p38 soft',
            original_real_density_weights=True, generated_per_row_weight=.25,
            base=True, pollution_gate=True, phase_classifier=True, nonrise=True, GAN_parameters=True),
        fit_parameters=dict(old.HGB, loss='quantile', quantile=.75),
        rise_target='current generated/real PM25 minus new context observed lag1',
        rise_mask='recompute delta>0 after context replacement; never inherit donor phase',
        generated_positive_row_counts_and_effective_rise_mass_may_differ=True,
        no_fake_weight_renormalization=True, max_new_rise_fits=18,
        paired_qualification='both slot-matched arms pass complete original quotas, symmetric history and transition filters, original pool physics; otherwise neither fitted',
        old_generation_comparison_changes_coverage_and_screening=True,
        principal_GAN_contrast='new context_gan versus the same jointly accepted context_donor plan',
        controls_real_and_old_bootstrap_are_contextual_not_frozen_component_contrasts=True,
        all_3_folds_and_3_seeds_fixed=True, inner_method_or_GAN_selection=False,
        fixed_algorithm_exploratory_outer_evaluation=True, no_incumbent_replacement=True,
        existing_validation_is_exploratory=True, no_new_independent_observed_events=True,
        no_test_numeric_parse_after_20230831=True,
        generated_context_metadata_excluded_from_X=True,
        task='same-day estimation; current environment and past observed concentrations',
        source_referenced_predictors_not_portable_standalone=True)


def metrics(frame, prediction, fast):
    y = frame.PM25.to_numpy(float)
    delta = y - frame.PM25_lag1.to_numpy(float)
    values = common.metrics(y, prediction)
    for name, mask in [('high_rise', (y > 75) & (delta > 0)),
                       ('high_fall', (y > 75) & (delta < 0)),
                       ('high_fast', (y > 75) & (delta >= fast))]:
        error = prediction[mask] - y[mask]
        values['n_' + name] = int(mask.sum())
        values['rmse_' + name] = float(np.sqrt(np.mean(error ** 2))) if len(error) else None
        values['bias_' + name] = float(error.mean()) if len(error) else None
    peak, maximum = int(np.argmax(y)), int(np.argmax(prediction))
    values.update(peak_date=frame.context_date.iloc[peak], peak_observed=float(y[peak]),
        peak_prediction=float(prediction[peak]), maximum_prediction=float(prediction[maximum]),
        maximum_prediction_date=frame.context_date.iloc[maximum],
        observed_at_maximum_prediction=float(y[maximum]),
        global_peak_date_offset_days=int((pd.Timestamp(frame.context_date.iloc[maximum]) - pd.Timestamp(frame.context_date.iloc[peak])).days),
        false_alarm_count=int(((prediction > 75) & (y <= 75)).sum()),
        missed_high_count=int(((prediction <= 75) & (y > 75)).sum()))
    return values


def save_prediction(folder, model, frame, source):
    folder.mkdir(parents=True)
    x = frame[NAMES].to_numpy(float)
    details, reference = model.predict_details(x), source.predict_details(x)
    for key in ('rise_probability', 'raw_nonrise_magnitude', 'nonrise_magnitude',
                'base_prediction', 'gate_probability', 'mixing_fraction', 'original_prediction'):
        np.testing.assert_array_equal(details[key], reference[key])
    d = details
    lag = frame.PM25_lag1.to_numpy(float)
    p = d['rise_probability']
    tail = np.maximum(0., lag + p * np.maximum(0., d['raw_rise_magnitude']) - (1. - p) * d['nonrise_magnitude'])
    expected = d['base_prediction'] + d['mixing_fraction'] * (tail - d['base_prediction'])
    np.testing.assert_array_equal(expected, d['predicted_pm25'])
    joblib.dump(dict(model=model, feature_names=NAMES, mode=model.mode, task='same_day',
                     formally_adopted=False, source_referenced_not_standalone=True), folder / 'predictor.joblib', compress=3)
    loaded = joblib.load(folder / 'predictor.joblib')['model'].predict_details(x)
    assert loaded.keys() == details.keys()
    for key in details:
        np.testing.assert_array_equal(details[key], loaded[key])
    pd.DataFrame(dict(date=frame.context_date.to_numpy(), observed_pm25=frame.PM25.to_numpy(float),
                     observed_lag1=lag, **details)).to_csv(folder / 'predictions.csv', index=False)
    return details['predicted_pm25']


def fit_pair(fold, seed, data, real, val, quality):
    parent = SOURCE / f'fold_{fold}/seed_{seed}/parent_epoch100'
    path = track(parent / 'density_y_delta_q75/predictor.joblib')
    source = joblib.load(path)['model']
    frozen = density.frozen_hashes(source.reference)
    source_details = source.predict_details(val[NAMES].to_numpy(float))
    source_saved = csv(path.parent / 'predictions.csv')
    for name, values in source_details.items():
        np.testing.assert_array_equal(values, source_saved[name].to_numpy())
    audit = js(parent / 'fitted_rises/training_audit.json')
    source_npz = track(parent / 'fitted_rises/density_y_delta_q75_fit_arrays.npz')
    with np.load(source_npz, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    for key, name in [('full_x38', 'full_x38_sha256'), ('full_x26', 'full_x26_sha256'),
                      ('full_y', 'full_y_sha256'), ('full_delta', 'full_delta_sha256'),
                      ('rise_mask', 'rise_mask_sha256')]:
        assert common.array_sha(arrays[key]) == audit[name]
    weights_audit = js(parent / 'fitted_rises/density_y_delta_q75_fit_audit.json')
    assert common.array_sha(arrays['changed_full_weights']) == weights_audit['full_weights_sha256']
    nr = audit['n_real']
    assert nr == len(real) and audit['train_end'] == old.FOLDS[fold][0]
    np.testing.assert_array_equal(arrays['full_x38'][:nr], real[NAMES].to_numpy(float))
    np.testing.assert_array_equal(arrays['full_y'][:nr], real.PM25.to_numpy(float))
    real_weights = arrays['changed_full_weights'][:nr]
    destination = OUT / f'fold_{fold}/seed_{seed}'
    generated_dir = GEN / f'fold_{fold}/seed_{seed}'
    with np.load(track(generated_dir / 'paired_accepted_arrays.npz'), allow_pickle=False) as z:
        actual = {k: z[k].copy() for k in z.files}
    pair_keys, prepared = None, {}
    for arm in NEW_ARMS:
        frame = prepare_extra(generated_dir / arm / 'generated.csv', data)
        assert len(frame) == quality['requested_total']
        keys = frame[['slot_id', 'context_id', 'requested_cluster']].to_numpy(int)
        if pair_keys is None:
            pair_keys = keys
        else:
            np.testing.assert_array_equal(keys, pair_keys)
        np.testing.assert_array_equal(frame[joint.FULL_NAMES].to_numpy(np.float32), actual['gan_full21' if arm == 'context_gan' else 'donor_full21'])
        np.testing.assert_array_equal(frame.context_id.to_numpy(int), actual['context_id'])
        np.testing.assert_array_equal(frame.slot_id.to_numpy(int), actual['slot_id'])
        prepared[arm] = frame
    for arm, extra in prepared.items():
        folder = destination / arm
        folder.mkdir(parents=True)
        extra.to_csv(folder / 'generated_training.csv', index=False)
        x = np.vstack([arrays['full_x38'][:nr], extra[NAMES].to_numpy(float)])
        y = np.r_[arrays['full_y'][:nr], extra.PM25.to_numpy(float)]
        delta = y - x[:, BASE.index('PM25_lag1')]
        rise = delta > 0
        weights = np.r_[real_weights, np.full(len(extra), .25)]
        np.testing.assert_array_equal(delta[:nr], arrays['full_delta'][:nr])
        np.testing.assert_array_equal(weights[:nr], arrays['changed_full_weights'][:nr])
        fit_dir = folder / 'fitted_rise'
        fit_dir.mkdir()
        np.savez_compressed(fit_dir / 'fit_arrays.npz', full_x38=x, full_x26=x[:, :26], full_y=y,
                            full_delta=delta, rise_mask=rise, full_weights=weights,
                            context_id=np.r_[arrays['context_id'][:nr], extra.context_id.to_numpy(int)])
        params = dict(old.HGB, random_state=seed, loss='quantile', quantile=.75)
        assert source.rise.get_params() == HistGradientBoostingRegressor(**params).get_params()
        record = dict(fold=fold, seed=seed, arm=arm, n_real=nr, n_generated=len(extra),
            n_real_rise=int(rise[:nr].sum()), n_generated_rise=int(rise[nr:].sum()),
            generated_total_weight=float(weights[nr:].sum()), generated_rise_weight=float(weights[nr:][rise[nr:]].sum()),
            real_weight_sum=float(real_weights.sum()), fit_weight_sum=float(weights[rise].sum()),
            fit_effective_sample_size=float(weights[rise].sum() ** 2 / np.sum(weights[rise] ** 2)),
            train_end=audit['train_end'], parameters=params, source_model_path=str(path), source_model_sha256=sha(path),
            source_training_arrays_path=str(source_npz), source_training_arrays_sha256=sha(source_npz),
            frozen_components=frozen, new_fits=1,
            full_x38_sha256=common.array_sha(x), full_y_sha256=common.array_sha(y),
            full_delta_sha256=common.array_sha(delta), rise_mask_sha256=common.array_sha(rise),
            full_weight_sha256=common.array_sha(weights),
            fit_x_sha256=common.array_sha(x[rise, :26]), fit_y_sha256=common.array_sha(delta[rise]),
            fit_weight_sha256=common.array_sha(weights[rise]))
        dump(fit_dir / 'training_audit.json', record)
        start = time.perf_counter()
        model = HistGradientBoostingRegressor(**params).fit(x[rise, :26], delta[rise], sample_weight=weights[rise])
        fitted = fit_dir / 'rise.joblib'
        joblib.dump(model, fitted, compress=3)
        np.testing.assert_array_equal(model.predict(x[rise, :26]), joblib.load(fitted).predict(x[rise, :26]))
        FITS.append(dict(fold=fold, seed=seed, arm=arm, new_fits=1, n_fit=int(rise.sum()),
                         model_path=str(fitted), folder=str(fit_dir), seconds=time.perf_counter() - start))
        pd.DataFrame(FITS).to_csv(OUT / 'fit_counts.csv', index=False)
        composite = PeakRiseProcessComposite(str(path), sha(path), str(fitted), sha(fitted),
                                             NAMES, BASE, arm, 26, .75, 'soft')
        predicted = save_prediction(folder / 'predictor', composite, val, source)
        assert density.frozen_hashes(source.reference) == frozen
        event('rise_fitted', fold=fold, seed=seed, arm=arm, cumulative_fits=len(FITS))
        yield arm, predicted, record, folder / 'predictor/predictions.csv'


def main():
    global RUN, GEN, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--print-protocol', action='store_true')
    parser.add_argument('--run-root', type=Path, default=RUN)
    args = parser.parse_args()
    if args.run == args.print_protocol:
        parser.error('Exactly one of --run or --print-protocol is required')
    RUN = args.run_root.resolve()
    GEN, OUT = RUN / 'generation', RUN / 'prediction'
    if args.print_protocol:
        print(json.dumps(protocol(), ensure_ascii=False, indent=2)); return
    complete = js(RUN / 'generation_complete.json')
    assert complete['completed']
    if OUT.exists():
        raise FileExistsError('Refusing to overwrite ' + str(OUT))
    OUT.mkdir()
    snapshot()
    dump(OUT / 'protocol_before_fitting.json', protocol())
    pd.DataFrame(columns=['fold', 'seed', 'arm', 'new_fits', 'n_fit', 'model_path', 'folder', 'seconds']).to_csv(OUT / 'fit_counts.csv', index=False)
    rows, skips = [], []
    with threadpool_limits(4):
        for fold in old.FOLDS:
            data = prefix(fold)
            data.attrs['fold'] = fold
            parent = SOURCE / f'fold_{fold}'
            real = csv(parent / 'real_training_inputs.csv')
            val = csv(parent / 'validation_inputs.csv')
            assert real.context_date.le(old.FOLDS[fold][0]).all()
            real_delta = real.PM25.to_numpy(float) - real.PM25_lag1.to_numpy(float)
            fast = float(np.quantile(real_delta[real_delta > 0], .9))
            for seed in old.SEEDS:
                # Reuse already audited, unchanged predictions for the three
                # old data arms; no nuisance models are refitted.
                for arm in OLD_ARMS:
                    saved = csv(parent / f'seed_{seed}/{arm}/density_y_delta_q75/predictions.csv')
                    np.testing.assert_array_equal(saved.date, val.context_date)
                    np.testing.assert_array_equal(saved.observed_pm25, val.PM25)
                    rows.append(dict(fold=fold, seed=seed, arm=arm, new_fits=0, status='frozen_reference',
                        predictions_path=str(parent / f'seed_{seed}/{arm}/density_y_delta_q75/predictions.csv'),
                        **metrics(val, saved.predicted_pm25.to_numpy(float), fast)))
                quality = js(GEN / f'fold_{fold}/seed_{seed}/paired_quality.json')
                if not quality['paired_qualified']:
                    skips.append(dict(fold=fold, seed=seed, skipped_arms=list(NEW_ARMS),
                                      reason='paired generation incomplete or symmetric quality failed',
                                      quality_path=str(GEN / f'fold_{fold}/seed_{seed}/paired_quality.json')))
                    event('pair_not_fitted', fold=fold, seed=seed)
                else:
                    for arm, pred, audit, path in fit_pair(fold, seed, data, real, val, quality):
                        rows.append(dict(fold=fold, seed=seed, arm=arm, new_fits=1, status='qualified_fixed_comparison',
                            predictions_path=str(path), n_generated=audit['n_generated'],
                            generated_rise_count=audit['n_generated_rise'], generated_rise_weight=audit['generated_rise_weight'],
                            **metrics(val, pred, fast)))
                pd.DataFrame(rows).to_csv(OUT / 'validation_metrics.csv', index=False)
                dump(OUT / 'skipped_pairings.json', skips)
    assert len(FITS) == 18 - 2 * len(skips) and len(rows) == 27 + len(FITS)
    assert all(sha(path) == digest for path, digest in SOURCES.items())
    dump(OUT / 'source_integrity_after.json', dict(unchanged=True, source_sha256=SOURCES))
    dump(OUT / 'experiment_complete.json', dict(completed=True, actual_new_rise_regressor_fits=len(FITS),
         qualified_seed_pairs=9 - len(skips), skipped_seed_pairs=len(skips),
         saved_prediction_collections=len(rows), new_GAN_fits=0, new_base_phase_nonrise_fits=0,
         outer_selection_performed=False, no_incumbent_replacement=True,
         existing_validation_is_exploratory=True, no_test_read_or_scoring=True))
    event('experiment_complete', actual_new_rise_regressor_fits=len(FITS), skipped_seed_pairs=len(skips))


if __name__ == '__main__':
    main()
