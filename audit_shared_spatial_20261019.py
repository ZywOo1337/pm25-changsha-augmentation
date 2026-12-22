"""Zero-fit audit of date-masked three-city direct/residual tree estimates.

No training runner is imported. The only numeric source files are the capped
city CSVs, training-only feature caches, and historical training-fold outputs.
All 27 JSON models are evaluated with independent NumPy tree arithmetic.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json
import hashlib
import audit_spatial_information_20261018 as preceding
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/shared_spatial_pilot_20261019'
PREFIX = ROOT/'data/multicity_training_prefix_20261018'
OLD = ROOT/'outputs/spatial_information_pilot_20261018'
REF = ROOT/'outputs/sequence_context_20261018'
REVIEW = ROOT/'diagnostics/shared_spatial_review_20261019'
CITIES = ['长沙', '湘潭', '株洲']
NEIGHBOURS = [[1, 2], [0, 2], [0, 1]]
SEEDS = [42, 2026, 3407]
ARMS = ['L56_local', 'S59_shared_direct', 'R59_shared_residual']
FOLDS = [('2018', '2018-03-01', '2019-02-28'), ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
ENV, HISTORY = preceding.ENV, preceding.HISTORY
metric_oracle = preceding.metric_oracle
close, field_error, json_predict = preceding.close, preceding.field_error, preceding.json_predict
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest, path
    SOURCES[str(path)] = digest
    return path


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8-sig'))


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def bank(path):
    with np.load(track(path), allow_pickle=False) as data:
        return {name:data[name].copy() for name in data.files}


def write(path, value):
    path = Path(path)
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def build(frames):
    """Independent per-city features with an explicit leave-target-out map."""
    dates = frames[0].Date.to_numpy(str)
    expected = pd.date_range('2015-03-01', '2021-02-21').strftime('%Y-%m-%d').to_numpy(str)
    np.testing.assert_array_equal(dates, expected)
    ids = np.arange(7, len(dates))
    local, pm = [], []
    for frame in frames:
        np.testing.assert_array_equal(frame.Date.to_numpy(str), dates)
        assert np.isfinite(frame.drop(columns='Date').to_numpy(float)).all()
        d = frame.copy()
        d['RH'] = d.RH.clip(0, 100)
        d['WS'] = np.hypot(d.U10, d.V10)
        d['DI'] = d.BLH*d.WS
        d['RI_proxy'] = d.NO2+d.MDA8
        past = d.PM25.shift(1)
        for lag in [1, 2, 3]:
            d[f'PM25_lag{lag}'] = d.PM25.shift(lag)
        d['PM25_past_mean3'] = past.rolling(3, min_periods=3).mean()
        d['PM25_past_mean7'] = past.rolling(7, min_periods=7).mean()
        d['PM25_past_std7'] = past.rolling(7, min_periods=7).std(ddof=0)
        environment = d[ENV].to_numpy(float)
        local.append(np.column_stack([environment[ids], d.iloc[ids][HISTORY].to_numpy(float),
                                      environment[ids]-environment[ids-1]]))
        pm.append(d.PM25.to_numpy(float))
    X = np.zeros((len(ids), 3, 59), dtype=np.float64)
    y = np.column_stack([values[ids] for values in pm])
    base = np.zeros_like(y)
    for city, others in enumerate(NEIGHBOURS):
        assert city not in others and len(set(others)) == 2
        extras = []
        for other in others:
            extras.extend([pm[other][ids-1], pm[other][ids-2], pm[other][ids-3],
                           pm[other][ids-1]-pm[other][ids-2]])
        current = np.column_stack([pm[other][ids] for other in others])
        X[:, city, :56] = np.column_stack([local[city]]+extras+[current[:, 0], current[:, 1]])
        X[:, city, 56+city] = 1.
        base[:, city] = current.mean(axis=1)
    return dict(X=X, y=y, base=base, dates=dates[ids], city=np.arange(3))


def setup():
    manifest = js(PREFIX/'source_manifest.json')
    assert manifest['numeric_cap'] == '2021-02-21'
    entries = {entry['city']:entry for entry in manifest['workbooks']}
    frames = []
    for city in CITIES:
        path = PREFIX/f'{city}.csv'
        assert sha(track(path)) == entries[city]['prefix_sha256']
        frames.append(csv(path))
    expected = build(frames)
    actual = bank(OUT/'training_features.npz')
    assert set(actual) == set(expected)
    for name in actual:
        np.testing.assert_array_equal(actual[name], expected[name])
    assert actual['X'].shape == (2178, 3, 59) and actual['y'].shape == actual['base'].shape == (2178, 3)
    assert int((actual['y'] < 0).sum()) == 2 and not (actual['y'][:, [0, 2]] < 0).any()
    old = bank(OLD/'training_features.npz')
    np.testing.assert_array_equal(actual['X'][:, 0, :56], old['S56_neighbour_same_day'])
    np.testing.assert_array_equal(actual['y'][:, 0], old['y'])
    np.testing.assert_array_equal(actual['dates'], old['dates'])
    training = bank(REF/'training_arrays.npz')
    np.testing.assert_array_equal(actual['X'][:, 0, :46], training['X_raw'])
    np.testing.assert_array_equal(actual['y'][:, 0], training['y_raw'])
    local_names = ENV+HISTORY+['change1_'+name for name in ENV]
    assert js(REF/'training_reference.json')['feature_names'] == local_names
    names = local_names.copy()
    for slot in [1, 2]:
        names += [f'N{slot}_PM25_lag{i}' for i in [1, 2, 3]]+[f'N{slot}_PM25_past_delta1']
    names += ['N1_PM25_same_day', 'N2_PM25_same_day', 'target_CS', 'target_XT', 'target_ZZ']
    assert js(OUT/'feature_names.json') == names
    # A target-current perturbation changes its label and other masks, but not
    # its own inference feature row or baseline. Files/models remain untouched.
    dependency_checks = []
    for city in range(3):
        modified = [frame.copy() for frame in frames]
        prefix_row = 1007
        modified[city].loc[prefix_row, 'PM25'] += 11.
        counterfactual = build(modified)
        endpoint = prefix_row-7
        np.testing.assert_array_equal(counterfactual['X'][endpoint, city], actual['X'][endpoint, city])
        assert counterfactual['base'][endpoint, city] == actual['base'][endpoint, city]
        assert counterfactual['y'][endpoint, city] != actual['y'][endpoint, city]
        assert all(not np.array_equal(counterfactual['X'][endpoint, other], actual['X'][endpoint, other])
                   for other in NEIGHBOURS[city])
        dependency_checks.append(dict(target_city=CITIES[city], target_current_excluded=True,
                                      other_masks_do_contain_it_do_not_mix_masks=True))
    return actual, names, dependency_checks


def split_check(data):
    dates = data['dates'].astype('datetime64[D]')
    descriptions = js(OUT/'expanding_splits.json')
    splits = {}
    for fold, start, end in FOLDS:
        train = np.flatnonzero(dates<=np.datetime64(start)-np.timedelta64(8, 'D'))
        validation = np.flatnonzero((dates>=np.datetime64(start))&(dates<=np.datetime64(end)))
        all_rows = (train[:, None]*3+np.arange(3)[None, :]).reshape(-1)
        label_valid = data['y'].reshape(-1)[all_rows] >= 0
        expected = dict(train_days=train, evaluation_days=validation, shared_train_rows=all_rows[label_valid],
                        shared_invalid_rows=all_rows[~label_valid], local_train_rows=train*3, evaluation_rows=validation*3)
        actual = bank(OUT/f'splits/fold_{fold}/split.npz')
        assert set(actual) == set(expected)
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
        assert len(actual['shared_train_rows']) == {'2018':3245, '2019':4339, '2020':5437}[fold]
        assert len(actual['shared_invalid_rows']) == (1 if fold=='2018' else 2)
        assert np.all(actual['shared_invalid_rows'] % 3 == 1)
        assert (dates[validation].min()-dates[train].max())/np.timedelta64(1, 'D') == 8
        assert np.all(np.diff(actual['shared_train_rows']) > 0)
        description = next(row for row in descriptions if str(row['fold']) == fold)
        assert description == dict(fold=fold, train_end=str(dates[train][-1]), start=start, end=end,
                 n_train_dates=len(train), n_shared_rows=len(actual['shared_train_rows']),
                 invalid_auxiliary_labels=len(actual['shared_invalid_rows']), n_CS_evaluation=len(validation))
        old = bank(OLD/f'oof/fold_{fold}/split.npz')
        np.testing.assert_array_equal(old['train_positions'], train)
        np.testing.assert_array_equal(old['validation_positions'], validation)
        splits[fold] = actual
    return splits


def model_check(seed, fold, arm, data, names, split, protocol):
    folder = OUT/f'fits/seed_{seed}/fold_{fold}/{arm}'
    cached = seed==42 and arm=='L56_local'
    X, Y, B = data['X'].reshape(-1, 59), data['y'].reshape(-1), data['base'].reshape(-1)
    rows = split['local_train_rows'] if arm=='L56_local' else split['shared_train_rows']
    columns = 56 if arm=='L56_local' else 59
    target = Y[rows]-B[rows] if arm=='R59_shared_residual' else Y[rows]
    actual = bank(folder/'fit_arrays.npz')
    np.testing.assert_array_equal(actual['X'], X[rows, :columns])
    np.testing.assert_array_equal(actual['y'], target)
    np.testing.assert_array_equal(actual['weight'], np.ones(len(rows)))
    if cached:
        source = OLD/f'oof/fold_{fold}/S56_neighbour_same_day'
        for name in ['model.json', 'model.cbm', 'fit_arrays.npz', 'predictions.csv', 'effective_parameters.json',
                     'learn_metrics.json', 'fit_receipt.json']:
            assert sha(track(folder/name)) == sha(track(source/name)), name
        reuse = js(folder/'reuse_receipt.json')
        assert reuse['actual_new_fits'] == 0 and reuse['original_information_and_parameters_identical']
        assert Path(reuse['source']).resolve() == source.resolve()
        original_names = js(OLD/'feature_names.json')['S56_neighbour_same_day']
        assert original_names[:46] == names[:46]
        np.testing.assert_array_equal(actual['feature_names'], np.asarray(original_names))
        model_names = original_names
    else:
        track(folder/'model.cbm')
        np.testing.assert_array_equal(actual['absolute_y'], Y[rows])
        np.testing.assert_array_equal(actual['base'], B[rows])
        np.testing.assert_array_equal(actual['row_ids'], rows)
        np.testing.assert_array_equal(actual['feature_names'], np.asarray(names[:columns]))
        assert (actual['absolute_y'] >= 0).all()
        model_names = names[:columns]
    receipt = js(folder/'fit_receipt.json')
    assert receipt['seed'] == seed and receipt['trees'] == 1200
    assert not receipt['validation_passed_to_fit'] and not receipt['early_stopping']
    if cached:
        assert not receipt['best_tree_selection'] and receipt['new_fits'] == 1
    else:
        assert receipt['actual_new_fits'] == 1 and not receipt['best_tree_selection']
        assert str(receipt['fold']) == fold and receipt['arm'] == arm
        assert receipt['ntrain'] == len(rows) and receipt['features'] == columns
        assert receipt['n_distinct_training_dates'] == len(split['train_days'])
        assert receipt['maximum_train_date'] == str(data['dates'][split['train_days'][-1]])
        assert receipt['negative_auxiliary_labels_excluded'] == (0 if arm=='L56_local' else len(split['shared_invalid_rows']))
    parameters = js(folder/'effective_parameters.json')
    for key, value in protocol['parameters'].items():
        if key in parameters:
            if isinstance(value, float):
                np.testing.assert_allclose(parameters[key], value, atol=1e-9, rtol=1e-6)
            else:
                assert parameters[key] == value, (key, parameters[key], value)
    assert parameters['random_seed'] == seed and not parameters['use_best_model']
    learn = js(folder/'learn_metrics.json')
    assert set(learn) == {'learn'} and len(learn['learn']['RMSE']) == 1200
    model = js(folder/'model.json')
    assert len(model['oblivious_trees']) == 1200
    assert [feature['feature_id'] for feature in model['features_info']['float_features']] == model_names
    assert not model['features_info'].get('categorical_features')
    vi, vr = split['evaluation_days'], split['evaluation_rows']
    output = json_predict(model, X[vr, :columns])
    np.testing.assert_array_equal(json_predict(model, X[vr[:1], :columns]), output[:1])
    raw = output+B[vr] if arm=='R59_shared_residual' else output
    frame = csv(folder/'predictions.csv')
    np.testing.assert_array_equal(frame.date.to_numpy(str), data['dates'][vi])
    np.testing.assert_array_equal(frame.observed_pm25, Y[vr])
    np.testing.assert_array_equal(frame.observed_lag1, X[vr, 20])
    forward_error = close(frame.unclipped_prediction, raw, 1e-9, 1e-12)
    close(frame.predicted_pm25, np.maximum(raw, 0.), 1e-9, 1e-12)
    if cached:
        frame['spatial_base'] = B[vr]
        frame['tree_output'] = frame.unclipped_prediction
    else:
        np.testing.assert_array_equal(frame.spatial_base, B[vr])
        close(frame.tree_output, output, 1e-9, 1e-12)
        np.testing.assert_array_equal(frame.unclipped_prediction,
             frame.tree_output.to_numpy()+frame.spatial_base.to_numpy() if arm=='R59_shared_residual' else frame.tree_output.to_numpy())
    return dict(seed=seed, fold=fold, arm=arm, passed=True, cached=cached, trees=1200,
                features=columns, train_rows=len(rows), negative_residual_labels_kept=int(np.sum(target<0)) if arm=='R59_shared_residual' else 0,
                max_JSON_forward_error=forward_error), frame


def pool(frame, events, folds):
    y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
    result = dict(n=len(y), n_high=int(np.sum(y>75)), n_clean=int(np.sum(y<=75)))
    for name, mask in [('all', np.ones(len(y), bool)), ('high', y>75), ('clean', y<=75)]:
        residual = p[mask]-y[mask]
        result['rmse_'+name] = float(np.sqrt(np.dot(residual, residual)/mask.sum()))
    weight = np.array([max(row['observed_peak']-75., 1.) for row in events])
    costs = np.array([abs(row['peak_offset_days']) if row['matched'] else 3. for row in events])
    amplitude = np.array([row['amplitude_error_at_observed_peak'] for row in events])
    result.update(weighted_timing_cost=float(weight@costs/weight.sum()), n_observed_events=len(events),
                  event_peak_amplitude_rmse=float(np.sqrt(np.mean(amplitude**2))))
    for key in ['n_missed_events', 'n_false_predicted_events', 'matched_peak_time_absolute_error_sum', 'n_matched_events', 'on_time_events']:
        result[key] = int(sum(row[key] for row in folds))
    result['matched_peak_time_mae'] = result['matched_peak_time_absolute_error_sum']/result['n_matched_events']
    return result


def gate_check(folds, pools, decision):
    rows = []
    for seed in SEEDS:
        local, primary = pools[(seed, 'L56_local')], pools[(seed, 'R59_shared_residual')]
        required = {key+'_not_more':primary[key]<=local[key] for key in ['rmse_all', 'rmse_high', 'rmse_clean',
                    'n_missed_events', 'n_false_predicted_events', 'matched_peak_time_absolute_error_sum', 'event_peak_amplitude_rmse']}
        f = {row['fold']:row for row in folds if row['seed']==seed and row['arm']=='R59_shared_residual'}
        c = {row['fold']:row for row in folds if row['seed']==seed and row['arm']=='L56_local'}
        required.update(weighted_timing_lower=primary['weighted_timing_cost']<local['weighted_timing_cost'],
                        timing_lower_in_two_folds=sum(f[fold]['weighted_timing_cost']<c[fold]['weighted_timing_cost'] for fold,_,_ in FOLDS)>=2)
        aligned = all(row['highest_event_matched'] and row['highest_event_offset_days']==0
                      and row['maximum_prediction_date']==row['peak_date'] for row in f.values())
        rows.append(dict(seed=seed, requirements=required, primary_passed=all(required.values()),
                         all_three_highest_processes_aligned=bool(aligned)))
    assert decision['primary'] == 'R59_shared_residual' and decision['results'] == rows
    assert decision['primary_passed_all_three'] == all(row['primary_passed'] for row in rows)
    repaired = all(row['primary_passed'] and row['all_three_highest_processes_aligned'] for row in rows)
    assert decision['training_screen_repaired'] == repaired
    assert not decision['final_problem_solved'] and not decision['adopted']
    return decision['primary_passed_all_three'], repaired


def precheck():
    """Audit immutable inputs while fit workers run; never read active models."""
    assert not (REVIEW/'precheck_receipt.json').exists()
    data, names, dependencies = setup()
    splits = split_check(data)
    for path, digest in js(OUT/'source_hashes.json').items():
        assert sha(track(path)) == digest, path
    for snapshot in (OUT/'code_snapshot').glob('*.py'):
        assert sha(track(snapshot)) == sha(track(ROOT/snapshot.name))
    REVIEW.mkdir(parents=True, exist_ok=True)
    receipt = dict(verified=True, audit_fits=0, models_read=0, optimizer_steps=0,
                   maximum_numeric_date='2021-02-21', all_features_targets_bases_bitwise_rebuilt=True,
                   target_current_dependency_tests=dependencies,
                   shared_training_rows=[len(splits[fold]['shared_train_rows']) for fold,_,_ in FOLDS],
                   excluded_negative_absolute_labels=[len(splits[fold]['shared_invalid_rows']) for fold,_,_ in FOLDS],
                   original_source_and_snapshot_hashes_verified=True, sources_verified=len(SOURCES),
                   auditor_sha256=sha(__file__))
    write(REVIEW/'precheck_source_hashes.json', SOURCES)
    write(REVIEW/'precheck_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


def main():
    assert not (REVIEW/'audit_receipt.json').exists(), 'Never overwrite a completed audit.'
    assert js(REVIEW/'precheck_receipt.json')['verified']
    repair = js(REVIEW/'audit_implementation_repair.json')
    assert repair['occurred'] and repair['new_model_fits'] == repair['audit_optimizer_steps'] == 0
    assert not repair['training_sources_modified'] and not repair['model_results_modified']
    for path, digest in js(REVIEW/'precheck_source_hashes.json').items():
        assert sha(track(path)) == digest, path
    complete = js(OUT/'run_complete.json')
    assert complete['completed'] and complete['new_predictor_fits'] == 24 and complete['cached_baselines'] == 3
    assert complete['new_GAN_fits'] == complete['actual_refits'] == 0
    assert complete['maximum_numeric_date'] == '2021-02-21' and not complete['old_internal_validation_read'] and not complete['outer_evaluation']
    protocol = js(OUT/'protocol_before_training.json')['protocol']
    assert protocol['primary'] == 'R59_shared_residual' and protocol['seeds'] == SEEDS and protocol['arms'] == ARMS
    assert protocol['folds'] == [list(item) for item in FOLDS] and protocol['gap_days'] == 7
    assert protocol['planned_new_fits'] == 24 and protocol['numeric_cap'] == '2021-02-21'
    confirmation = js(OUT/'human_task_confirmation.json')
    assert confirmation['answer'] == '当天浓度估计，先改善现有实验' and confirmation['same_day_current_neighbour_control_now_in_scope']
    prepared = js(OUT/'prepared.json')
    assert prepared['completed'] and prepared['protocol_sha256'] == sha(OUT/'protocol_before_training.json')
    data, names, dependencies = setup()
    splits = split_check(data)
    actual_metrics = csv(OUT/'fold_metrics.csv'); actual_metrics['fold'] = actual_metrics.fold.astype(str)
    actual_events = csv(OUT/'event_metrics.csv'); actual_events['fold'] = actual_events.fold.astype(str)
    checks, daily_frames, metrics, events, daily_detection = [], [], [], [], []
    for seed in SEEDS:
        worker = OUT/f'worker_seed_{seed}'
        finished = js(worker/'complete.json')
        assert finished['completed'] and finished['seed'] == seed and finished['actual_new_fits'] == (6 if seed==42 else 9)
        assert finished['cached'] == (3 if seed==42 else 0)
        assert js(worker/'started.json')['protocol_sha256'] == sha(OUT/'protocol_before_training.json')
        progress = [json.loads(line) for line in track(worker/'progress.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        started_rows = [row for row in progress if row['event']=='fit_started']
        done_rows = [row for row in progress if row['event']=='fit_completed']
        started = {(str(row['fold']), row['arm']) for row in started_rows}
        done = {(str(row['fold']), row['arm']) for row in done_rows}
        expected = {(fold, arm) for fold,_,_ in FOLDS for arm in ARMS if not (seed==42 and arm=='L56_local')}
        assert started == done == expected and len(started_rows) == len(done_rows) == len(expected)
        for fold, _, _ in FOLDS:
            split = splits[fold]; vi = split['evaluation_days']
            for arm in ARMS:
                check, frame = model_check(seed, fold, arm, data, names, split, protocol)
                checks.append(check)
                m, event_rows = metric_oracle.scores(data['dates'][vi], data['y'][vi, 0], data['X'][vi, 0, 20], frame.predicted_pm25.to_numpy(float))
                selected = actual_metrics[actual_metrics.seed.eq(seed)&actual_metrics.fold.eq(fold)&actual_metrics.arm.eq(arm)]
                assert len(selected) == 1
                for key, value in m.items():
                    if key in selected.columns:
                        field_error(selected.iloc[0][key], value)
                metrics.append(dict(seed=seed, fold=fold, arm=arm, **m))
                actual = actual_events[actual_events.seed.eq(seed)&actual_events.fold.eq(fold)&actual_events.arm.eq(arm)].sort_values('event_id')
                assert len(actual) == len(event_rows)
                for (_, observed), expected_event in zip(actual.iterrows(), event_rows):
                    for key, value in expected_event.items():
                        field_error(observed[key], value)
                    events.append(dict(seed=seed, fold=fold, arm=arm, **expected_event))
                diagnosis = preceding.daily_confusion(data['y'][vi, 0], frame.predicted_pm25.to_numpy(float), fold, arm)
                diagnosis['seed'] = seed
                diagnosis['reused'] = check['cached']
                daily_detection.append(diagnosis)
                frame['seed'], frame['fold'], frame['arm'] = seed, fold, arm
                daily_frames.append(frame)
            # Matched shared arms must have identical feature/absolute-label rows.
            direct = bank(OUT/f'fits/seed_{seed}/fold_{fold}/S59_shared_direct/fit_arrays.npz')
            residual = bank(OUT/f'fits/seed_{seed}/fold_{fold}/R59_shared_residual/fit_arrays.npz')
            for key in ['X', 'absolute_y', 'base', 'weight', 'row_ids', 'feature_names']:
                np.testing.assert_array_equal(direct[key], residual[key])
            np.testing.assert_array_equal(residual['y'], direct['y']-direct['base'])
            assert (residual['y'] < 0).any(), 'Negative residuals must not be dropped.'
    assert len(checks) == len(actual_metrics) == 27 and len(events) == len(actual_events) == 486
    expected_daily = pd.concat(daily_frames, ignore_index=True)
    daily = csv(OUT/'all_daily_predictions.csv'); daily['fold'] = daily.fold.astype(str)
    pd.testing.assert_frame_equal(daily, expected_daily, check_exact=True, check_dtype=False)
    assert len(daily) == 9801 and daily.groupby(['seed', 'arm']).size().eq(1089).all()
    assert actual_events.policy.eq('fixed1200').all()
    actual_pool = csv(OUT/'pooled_metrics.csv')
    pools, pooled_rows = {}, []
    for seed in SEEDS:
        for arm in ARMS:
            ef = [row for row in events if row['seed']==seed and row['arm']==arm]
            mf = [row for row in metrics if row['seed']==seed and row['arm']==arm]
            summary = pool(expected_daily[expected_daily.seed.eq(seed)&expected_daily.arm.eq(arm)], ef, mf)
            assert summary['n'] == 1089 and summary['n_observed_events'] == 54
            row = actual_pool[actual_pool.seed.eq(seed)&actual_pool.arm.eq(arm)]
            assert len(row) == 1
            for key, value in summary.items():
                field_error(row.iloc[0][key], value)
            pools[(seed, arm)] = summary
            pooled_rows.append(dict(seed=seed, arm=arm, **summary))
    expected_means = pd.DataFrame(pooled_rows).groupby('arm', sort=False).mean(numeric_only=True).drop(columns='seed')
    actual_means = csv(OUT/'three_seed_means.csv').set_index('arm')
    assert expected_means.index.tolist() == actual_means.index.tolist()
    for arm in ARMS:
        for key in expected_means.columns:
            field_error(actual_means.loc[arm, key], expected_means.loc[arm, key])
    passed, repaired = gate_check(metrics, pools, js(OUT/'screening_decision.json'))
    assert complete['primary_passed_all_three'] == passed and complete['training_screen_repaired'] == repaired
    inventory = csv(OUT/'fit_inventory.csv')
    inventory['fold'] = inventory.fold.astype(str)
    assert len(inventory) == 24 and inventory.actual_new_fits.sum() == 24 and inventory.trees.eq(1200).all()
    assert inventory.groupby('seed').size().to_dict() == {42:6, 2026:9, 3407:9}
    expected_inventory = {(seed, fold, arm) for seed in SEEDS for fold,_,_ in FOLDS for arm in ARMS
                          if not (seed==42 and arm=='L56_local')}
    assert set(zip(inventory.seed, inventory.fold.astype(str), inventory.arm)) == expected_inventory
    for seed in SEEDS:
        worker = OUT/f'worker_seed_{seed}'
        for filename, combined in [('fold_metrics.csv', actual_metrics), ('event_metrics.csv', actual_events),
                                   ('fit_inventory.csv', inventory), ('daily_predictions.csv', daily)]:
            individual = csv(worker/filename)
            if 'fold' in individual:
                individual['fold'] = individual.fold.astype(str)
            part = combined[combined.seed.eq(seed)].reset_index(drop=True)
            assert set(individual.columns) == set(part.columns)
            pd.testing.assert_frame_equal(individual.reindex(columns=part.columns).reset_index(drop=True),
                                          part, check_exact=True, check_dtype=False)
    for path, digest in js(OUT/'source_hashes.json').items():
        assert sha(track(path)) == digest, path
    snapshots = list((OUT/'code_snapshot').glob('*.py'))
    assert snapshots
    for snapshot in snapshots:
        assert sha(track(snapshot)) == sha(track(ROOT/snapshot.name))
    legacy = js(OUT/'legacy_protection_hashes.json')
    for path, digest in legacy.items():
        assert sha(path) == digest, path
    for filename in ['audit_shared_spatial_20261019.py', 'audit_spatial_information_20261018.py',
                     'audit_peak_window_timing_20261018.py', 'audit_seasonal_pilot_20261017.py']:
        track(ROOT/filename)
    REVIEW.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(events).to_csv(REVIEW/'independent_event_metrics.csv', index=False)
    pd.DataFrame(daily_detection).to_csv(REVIEW/'independent_daily_detection.csv', index=False)
    pd.DataFrame(pooled_rows).to_csv(REVIEW/'independent_pooled_metrics.csv', index=False)
    secondary = []
    for seed in SEEDS:
        for reference in ['L56_local', 'S59_shared_direct']:
            row = dict(seed=seed, comparison='R59_shared_residual minus '+reference)
            for key in pools[(seed, reference)]:
                row[key+'_difference'] = pools[(seed, 'R59_shared_residual')][key]-pools[(seed, reference)][key]
            secondary.append(row)
    pd.DataFrame(secondary).to_csv(REVIEW/'independent_secondary_comparisons.csv', index=False)
    result = dict(verified=True, time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  new_predictor_fits=24, cached_local_fits=3, new_GAN_fits=0, audit_fits=0, actual_refits=0,
                  maximum_numeric_date='2021-02-21', old_internal_validation_read=False, outer_evaluation=False,
                  original_workbooks_opened=0, task_same_day_explicitly_confirmed=True,
                  all_three_city_local46_rebuilt=True, all59_features_targets_bases_bitwise_rebuilt=True,
                  target_current_perturbation_dependency_checks=dependencies,
                  target_current_not_in_own_inference_row_or_base=True, no_cross_mask_prediction_recycling=True,
                  date_major_global_splits_seven_day_gaps_verified=True,
                  negative_absolute_label_exclusions=[1, 2, 2], negative_residual_labels_retained=True,
                  shared_direct_residual_X_rows_weights_identical=True,
                  cached_seed42_local56_byte_identical=True, cached_neighbor_feature_aliases_accounted_for=True,
                  JSON_models_checked=27, JSON_trees_evaluated=32400,
                  max_JSON_forward_error=max(row['max_JSON_forward_error'] for row in checks),
                  greedy_tree_training_replayed=False, fixed1200_no_eval_or_early_stopping=True,
                  all_fold_metrics_events_pools_and_gates_independently_recomputed=True,
                  inventory_fold_metadata_type_auditor_repair_disclosed=True,
                  per_seed_arm_evaluation_days=1089, per_seed_arm_observed_events=54,
                  daily_rows=9801, event_rows=486, different_seeds_not_claimed_independent_dates=True,
                  primary_passed_all_three=passed, training_screen_repaired=repaired,
                  final_problem_solved=False, adopted=False, CTGAN_fit_scope_unverified=True,
                  actual_daily_release_times_unverified=True, legacy_files_unchanged=len(legacy),
                  sources_verified=len(SOURCES), checks=checks)
    write(REVIEW/'source_hashes.json', SOURCES)
    write(REVIEW/'integrity_audit.json', result)
    receipt = {key:value for key,value in result.items() if key!='checks'}
    receipt.update(auditor_sha256=sha(__file__), integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--precheck', action='store_true')
    arguments = parser.parse_args()
    precheck() if arguments.precheck else main()
