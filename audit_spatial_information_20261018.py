"""Zero-fit audit of the capped three-city spatial information screen.

Uses only <=2021-02-21 city prefixes, training caches, and training-period OOF
artifacts. Rebuilds features and splits, evaluates 1200-tree JSON models with
NumPy, and independently recomputes events, pooling, and gates. No runner is
imported, no CatBoost runtime prediction or fitting is used.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import audit_peak_window_timing_20261018 as metric_oracle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/spatial_information_pilot_20261018'
PREFIX = ROOT/'data/multicity_training_prefix_20261018'
OLD = ROOT/'outputs/tabular_signal_20261018'
LOCAL = ROOT/'outputs/sequence_context_20261018'
REVIEW = ROOT/'diagnostics/spatial_information_review_20261018'
FOLDS = [('2018', '2018-03-01', '2019-02-28'), ('2019', '2019-03-01', '2020-02-29'),
         ('2020', '2020-03-01', '2021-02-21')]
ARMS = ['L46_local', 'P54_neighbour_past', 'S56_neighbour_same_day']
ENV = ['MDA8', 'NO2', 'BLH', 'RH', 'SLP', 'SSR', 'T2m', 'TCC', 'U10', 'V10',
       'U100', 'V100', 'U500', 'V500', 'U850', 'V850', 'TP', 'WS', 'DI', 'RI_proxy']
HISTORY = ['PM25_lag1', 'PM25_lag2', 'PM25_lag3', 'PM25_past_mean3', 'PM25_past_mean7', 'PM25_past_std7']
SOURCES = {}
close, field_error = metric_oracle.close, metric_oracle.field_error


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
    with np.load(track(path), allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def write(path, value):
    assert not Path(path).exists(), path
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def json_predict(model, X):
    """Standalone symmetric-tree float32-split / float64-leaf forward oracle."""
    x = np.asarray(X, dtype=np.float32)
    assert np.isfinite(x).all()
    mapping = {feature['feature_index']: feature['flat_feature_index']
               for feature in model['features_info']['float_features']}
    prediction = np.zeros(len(x), dtype=np.float64)
    for tree in model['oblivious_trees']:
        index = np.zeros(len(x), dtype=np.int64)
        for bit, split in enumerate(tree.get('splits') or []):
            assert split['split_type'] == 'FloatFeature'
            column = mapping[split['float_feature_index']]
            index |= (x[:, column] > np.float32(split['border'])).astype(np.int64) << bit
        leaves = np.asarray(tree['leaf_values'], dtype=np.float64)
        assert len(leaves) == 2**len(tree.get('splits') or [])
        prediction += leaves[index]
    scale, bias = model['scale_and_bias']
    assert len(bias) == 1
    return prediction*scale+bias[0]


def features():
    preparation = js(REVIEW/'准备收据.json')
    assert preparation['verified'] and preparation['maximum_numeric_date'] == '2021-02-21'
    assert preparation['local46_bitwise_max_error'] == preparation['local_target_bitwise_max_error'] == 0.
    for path, digest in js(REVIEW/'prefix_source_hashes.json').items():
        assert sha(track(path)) == digest, path
    manifest = js(PREFIX/'source_manifest.json')
    assert manifest['numeric_cap'] == '2021-02-21'
    source_entries = {entry['city']: entry for entry in manifest['workbooks']}
    frames = {city: csv(PREFIX/f'{city}.csv') for city in ['长沙', '湘潭', '株洲']}
    expected_dates = pd.date_range('2015-03-01', '2021-02-21').strftime('%Y-%m-%d').to_numpy(str)
    for city, frame in frames.items():
        assert len(frame) == 2185 and frame.Date.is_unique
        np.testing.assert_array_equal(frame.Date.to_numpy(str), expected_dates)
        assert np.isfinite(frame.drop(columns='Date').to_numpy(float)).all()
        assert sha(PREFIX/f'{city}.csv') == source_entries[city]['prefix_sha256']
    local = frames['长沙'].copy()
    local['RH'] = local.RH.clip(0, 100)
    local['WS'] = np.hypot(local.U10, local.V10)
    local['DI'] = local.BLH*local.WS
    local['RI_proxy'] = local.NO2+local.MDA8
    previous = local.PM25.shift(1)
    for lag in [1, 2, 3]:
        local[f'PM25_lag{lag}'] = local.PM25.shift(lag)
    local['PM25_past_mean3'] = previous.rolling(3, min_periods=3).mean()
    local['PM25_past_mean7'] = previous.rolling(7, min_periods=7).mean()
    local['PM25_past_std7'] = previous.rolling(7, min_periods=7).std(ddof=0)
    ids = np.arange(7, 2185)
    env = local[ENV].to_numpy(float)
    X46 = np.column_stack([env[ids], local.iloc[ids][HISTORY].to_numpy(float), env[ids]-env[ids-1]])
    local_names = ENV+HISTORY+['change1_'+name for name in ENV]
    old = bank(LOCAL/'training_arrays.npz')
    reference = js(LOCAL/'training_reference.json')
    assert reference['feature_names'] == local_names
    np.testing.assert_array_equal(X46, old['X_raw'])
    np.testing.assert_array_equal(local.PM25.to_numpy()[ids], old['y_raw'])
    np.testing.assert_array_equal(expected_dates[ids], old['dates'])
    extra, same_day, extra_names, same_names = [], [], [], []
    for city, code in [('湘潭', 'XT'), ('株洲', 'ZZ')]:
        pm = frames[city].PM25.to_numpy(float)
        extra.extend([pm[ids-1], pm[ids-2], pm[ids-3], pm[ids-1]-pm[ids-2]])
        extra_names.extend([f'{code}_PM25_lag{i}' for i in [1, 2, 3]]+[f'{code}_PM25_past_delta1'])
        same_day.append(pm[ids])
        same_names.append(f'{code}_PM25_same_day')
    X54 = np.column_stack([X46]+extra)
    X56 = np.column_stack([X54]+same_day)
    matrices = dict(zip(ARMS, [X46, X54, X56]))
    names = dict(zip(ARMS, [local_names, local_names+extra_names, local_names+extra_names+same_names]))
    saved, saved_names = bank(OUT/'training_features.npz'), js(OUT/'feature_names.json')
    assert set(saved) == {'dates', 'y', 'lag'} | set(ARMS)
    assert saved_names == names
    for arm in ARMS:
        assert matrices[arm].shape == (2178, {'L46_local':46, 'P54_neighbour_past':54, 'S56_neighbour_same_day':56}[arm])
        np.testing.assert_array_equal(saved[arm], matrices[arm])
        assert 'anomaly_score' not in names[arm] and not any('calendar' in name for name in names[arm])
    np.testing.assert_array_equal(saved['dates'], old['dates'])
    np.testing.assert_array_equal(saved['y'], old['y_raw'])
    np.testing.assert_array_equal(saved['lag'], old['X_raw'][:, 20])
    return saved, names


def fit_check(fold, arm, data, names, split, protocol):
    folder = OUT/f'oof/fold_{fold}/{arm}'
    ti, vi = split['train_positions'], split['validation_positions']
    X, y = data[arm], data['y']
    if arm == ARMS[0]:
        original = OLD/f'oof/fold_{fold}/C46_real'
        for name in ['predictions.csv', 'model.json', 'effective_parameters.json', 'learn_metrics.json', 'fit_receipt.json']:
            assert sha(track(folder/name)) == sha(track(original/name)), name
        actual = bank(original/'fit_arrays.npz')
        reuse = js(folder/'reuse_receipt.json')
        assert reuse['new_fits'] == 0 and Path(reuse['original_directory']).resolve() == original.resolve()
    else:
        actual = bank(folder/'fit_arrays.npz')
        track(folder/'model.cbm')
    np.testing.assert_array_equal(actual['X'], X[ti])
    np.testing.assert_array_equal(actual['y'], y[ti])
    np.testing.assert_array_equal(actual['weight'], np.ones(len(ti)))
    np.testing.assert_array_equal(actual['feature_names'], np.array(names[arm]))
    receipt = js(folder/'fit_receipt.json')
    assert receipt['seed'] == 42 and receipt['trees'] == 1200
    assert not receipt['validation_passed_to_fit'] and not receipt['early_stopping']
    if arm != ARMS[0]:
        assert not receipt['best_tree_selection'] and receipt['new_fits'] == 1
        assert receipt['features'] == X.shape[1] and receipt['ntrain'] == len(ti) and receipt['nvalidation'] == len(vi)
        assert receipt['train_last'] == str(data['dates'][ti][-1])
        assert receipt['actual_refits'] == 0
        assert receipt['recovered_after_receipt_error'] == (fold=='2018' and arm==ARMS[1])
    else:
        assert not receipt['best_iteration_selection'] and receipt['actual_new_fits'] == 1
    effective = js(folder/'effective_parameters.json')
    for key, value in protocol['hyperparameters'].items():
        if key in effective:
            if isinstance(value, float):
                np.testing.assert_allclose(effective[key], value, atol=1e-9, rtol=1e-6)
            else:
                assert effective[key] == value, (key, effective[key], value)
    assert effective['random_seed'] == 42 and not effective['use_best_model']
    learn = js(folder/'learn_metrics.json')
    assert set(learn) == {'learn'} and len(learn['learn']['RMSE']) == 1200
    model = js(folder/'model.json')
    assert len(model['oblivious_trees']) == 1200
    assert [feature['feature_id'] for feature in model['features_info']['float_features']] == names[arm]
    raw = json_predict(model, X[vi])
    predicted = np.maximum(raw, 0.)
    frame = csv(folder/'predictions.csv')
    np.testing.assert_array_equal(frame.date.to_numpy(str), data['dates'][vi])
    np.testing.assert_array_equal(frame.observed_pm25, y[vi])
    np.testing.assert_array_equal(frame.observed_lag1, data['lag'][vi])
    raw_error = close(frame.unclipped_prediction, raw, 1e-9, 1e-12)
    clipped_error = close(frame.predicted_pm25, predicted, 1e-9, 1e-12)
    np.testing.assert_array_equal(json_predict(model, X[vi][:1]), raw[:1])
    return dict(fold=fold, arm=arm, passed=True, trees=1200, features=X.shape[1],
                original_fit_replayed=arm==ARMS[0], raw_json_forward_max_error=raw_error,
                clipped_prediction_max_error=clipped_error), frame


def pooled(frame, events, fold_metrics):
    y, prediction = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
    result = dict(n=len(y))
    for suffix, mask in [('all', np.ones(len(y), bool)), ('high', y>75), ('clean', y<=75)]:
        residual = prediction[mask]-y[mask]
        result['n_'+suffix] = int(mask.sum())
        result['rmse_'+suffix] = float(np.sqrt(np.dot(residual, residual)/len(residual)))
    weights = np.array([max(row['observed_peak']-75., 1.) for row in events])
    costs = np.array([abs(row['peak_offset_days']) if row['matched'] else 3. for row in events])
    amplitude = np.array([row['amplitude_error_at_observed_peak'] for row in events])
    result.update(weighted_timing_cost=float(np.dot(weights, costs)/weights.sum()),
                  n_observed_events=len(events), event_peak_amplitude_rmse=float(np.sqrt(np.mean(amplitude**2))))
    for key in ['n_missed_events', 'n_false_predicted_events', 'matched_peak_time_absolute_error_sum', 'on_time_events']:
        result[key] = int(sum(row[key] for row in fold_metrics))
    matched = sum(row['n_matched_events'] for row in fold_metrics)
    result['matched_peak_time_mae'] = result['matched_peak_time_absolute_error_sum']/matched if matched else None
    return result


def daily_confusion(y, prediction, fold, arm):
    """Fold-generic daily diagnostics; no fixed 365-day/39-high assumption."""
    high, predicted = y>75, prediction>75
    tp = int(np.sum(high&predicted))
    fn = int(np.sum(high&~predicted))
    fp = int(np.sum(~high&predicted))
    tn = int(np.sum(~high&~predicted))
    assert tp+fn == int(high.sum()) and tp+fn+fp+tn == len(y)
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    return dict(fold=fold, arm=arm, seed=42, policy='fixed1200', reused=arm==ARMS[0],
                n=len(y), n_high=int(high.sum()), TP=tp, FN=fn, FP=fp, TN=tn,
                precision=precision, recall=recall,
                F1=2*precision*recall/(precision+recall) if precision+recall else 0.)


def decision_check(metrics, pool, saved):
    local, primary = pool[ARMS[0]], pool[ARMS[1]]
    requirements = {f'pooled_{key}_not_more':primary[key]<=local[key]
                    for key in ['rmse_all', 'rmse_high', 'rmse_clean']}
    c = {row['fold']:row for row in metrics if row['arm']==ARMS[0]}
    q = {row['fold']:row for row in metrics if row['arm']==ARMS[1]}
    requirements.update(pooled_weighted_timing_lower=primary['weighted_timing_cost']<local['weighted_timing_cost'],
                        missed_events_not_more=primary['n_missed_events']<=local['n_missed_events'],
                        false_events_not_more=primary['n_false_predicted_events']<=local['n_false_predicted_events'],
                        timing_lower_in_at_least_two_folds=sum(q[fold]['weighted_timing_cost']<c[fold]['weighted_timing_cost'] for fold,_,_ in FOLDS)>=2)
    folds = []
    for fold, _, _ in FOLDS:
        control, prediction = c[fold], q[fold]
        guards = all(prediction[key]<=control[key] for key in ['rmse_all', 'rmse_high', 'rmse_clean',
                      'n_missed_events', 'n_false_predicted_events', 'matched_peak_time_absolute_error_sum'])
        aligned = bool(prediction['highest_event_matched'] and prediction['highest_event_offset_days']==0
                       and prediction['maximum_prediction_date']==prediction['peak_date'])
        folds.append(dict(fold=fold, guards=bool(guards), highest_process_and_annual_peak_aligned=aligned))
    signal = all(requirements.values())
    assert saved['primary'] == ARMS[1] and saved['requirements'] == requirements and saved['folds'] == folds
    assert saved['signal_gate'] == signal
    solved = bool(signal and all(row['guards'] and row['highest_process_and_annual_peak_aligned'] for row in folds))
    assert saved['screen_solved'] == solved
    assert not saved['final_problem_solved'] and not saved['adopted']
    return signal, solved


def recovery_check(complete):
    """Verify explicit receipt-only recovery and the six frozen first-fit files."""
    assert complete['receipt_error_recovered'] and complete['actual_refits'] == 0
    failed = js(OUT/'failed_execution.json')
    started = js(OUT/'recovery_started.json')
    finished = js(OUT/'recovery_complete.json')
    assert failed['actual_fits_before_error'] == 1
    assert 'UFuncNoLoopError' in failed['error'] and 'train_last=' in failed['error']
    assert failed['source_protocol_parameters_objective_features_unchanged']
    assert started['planned_remaining_new_fits'] == 5 and started['total_planned_new_fits'] == 6
    assert not started['first_fit_repeated']
    assert started['original_training_started_sha256'] == sha(OUT/'training_started.json')
    assert started['original_runner_sha256'] == sha(track(ROOT/'run_spatial_information_pilot_20261018.py'))
    assert started['recovery_runner_sha256'] == sha(track(ROOT/'resume_spatial_information_pilot_20261018.py'))
    assert failed['first_fit_files'] == started['first_model_files']
    first_files = started['first_model_files']
    assert len(first_files) == 6
    assert {Path(path).name for path in first_files} == {'fit_arrays.npz', 'model.cbm', 'model.json',
             'effective_parameters.json', 'learn_metrics.json', 'predictions.csv'}
    first_folder = (OUT/f'oof/fold_2018/{ARMS[1]}').resolve()
    for path, digest in first_files.items():
        assert Path(path).resolve().parent == first_folder
        assert sha(track(path)) == digest, path
    assert finished['completed'] and finished['additional_actual_fits'] == 5 and finished['total_actual_fits'] == 6
    assert finished['first_model_files_unchanged'] and finished['original_code_protocol_sources_unchanged']
    assert finished['original_error_retained'] and finished['no_parameter_or_data_change']
    progress = [json.loads(line) for line in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    fits_started = [row for row in progress if row['event']=='fit_started']
    fits_completed = [row for row in progress if row['event']=='fit_completed']
    fits_recovered = [row for row in progress if row['event']=='fit_receipt_recovered']
    assert len(fits_started) == 6 and len(fits_completed) == 5 and len(fits_recovered) == 1
    expected = {(fold, arm) for fold,_,_ in FOLDS for arm in ARMS[1:]}
    assert {(str(row['fold']), row['arm']) for row in fits_started} == expected
    assert {(str(row['fold']), row['arm']) for row in fits_completed} == expected-{('2018', ARMS[1])}
    assert str(fits_recovered[0]['fold']) == '2018' and fits_recovered[0]['arm'] == ARMS[1]
    assert fits_recovered[0]['seconds'] is None
    return dict(error_record_preserved=True, first_completed_fit_files_unchanged=6,
                first_fit_repeated=False, additional_recovery_fits=5, total_recorded_actual_fits=6)


def main():
    assert not (REVIEW/'audit_receipt.json').exists(), 'Do not overwrite a completed audit.'
    assert (OUT/'run_complete.json').exists(), 'Wait for the completed six-fit run.'
    complete = js(OUT/'run_complete.json')
    audit_repair = js(REVIEW/'audit_implementation_repair.json')
    assert audit_repair['occurred'] and audit_repair['new_fits'] == audit_repair['audit_optimizer_steps'] == 0
    assert not audit_repair['old_helper_modified'] and not audit_repair['training_sources_modified'] and not audit_repair['model_results_modified']
    assert complete['completed'] and complete['new_predictor_fits'] == 6 and complete['cached_local_baselines'] == 3
    assert complete['new_GAN_fits'] == 0 and complete['maximum_numeric_date'] == '2021-02-21'
    assert not complete['old_internal_validation_read'] and not complete['outer_evaluation']
    recovery = recovery_check(complete)
    protocol = js(OUT/'protocol_before_training.json')['protocol']
    assert protocol['primary'] == ARMS[1] and protocol['seed'] == 42
    assert protocol['new_predictor_fits'] == 6 and protocol['replayed_local_fits'] == 3
    assert protocol['folds'] == [list(fold) for fold in FOLDS]
    assert protocol['gap_days'] == 7 and protocol['no_eval_set'] and protocol['no_early_stopping'] and protocol['no_best_tree_selection']
    assert js(OUT/'training_started.json')['protocol_sha256'] == sha(OUT/'protocol_before_training.json')
    data, names = features()
    descriptions = js(OUT/'expanding_splits.json')
    table = csv(OUT/'fold_metrics.csv')
    table['fold'] = table.fold.astype(str)
    actual_events = csv(OUT/'event_metrics.csv')
    actual_events['fold'] = actual_events.fold.astype(str)
    checks, daily_frames, metrics, independent_events, daily_detection = [], [], [], [], []
    dates = data['dates'].astype('datetime64[D]')
    for fold, start, end in FOLDS:
        split = bank(OUT/f'oof/fold_{fold}/split.npz')
        original_split = bank(OLD/f'oof/fold_{fold}/split.npz')
        train = np.flatnonzero(dates<=np.datetime64(start)-np.timedelta64(8, 'D'))
        validation = np.flatnonzero((dates>=np.datetime64(start))&(dates<=np.datetime64(end)))
        for key, expected in [('train_positions', train), ('validation_positions', validation)]:
            np.testing.assert_array_equal(split[key], expected)
            np.testing.assert_array_equal(original_split[key], expected)
        assert dates[validation].max() <= np.datetime64('2021-02-21')
        assert (dates[validation].min()-dates[train].max())/np.timedelta64(1, 'D') == 8
        description = next(row for row in descriptions if str(row['fold'])==fold)
        assert description['train_end'] == str(dates[train].max()) and description['start'] == start and description['end'] == end
        assert description['ntrain'] == len(train) and description['nvalidation'] == len(validation)
        for arm in ARMS:
            check, frame = fit_check(fold, arm, data, names, split, protocol)
            checks.append(check)
            m, event_rows = metric_oracle.scores(data['dates'][validation], data['y'][validation], data['lag'][validation],
                                                frame.predicted_pm25.to_numpy(float))
            expected = table[table.fold.eq(fold)&table.arm.eq(arm)]
            assert len(expected) == 1
            entry = expected.iloc[0]
            for key, value in m.items():
                if key in table.columns:
                    field_error(entry[key], value)
            metrics.append(dict(fold=fold, arm=arm, **m))
            actual = actual_events[actual_events.fold.eq(fold)&actual_events.arm.eq(arm)].sort_values('event_id')
            assert len(actual) == len(event_rows)
            for (_, observed), expected_event in zip(actual.iterrows(), event_rows):
                for key, value in expected_event.items():
                    field_error(observed[key], value)
                independent_events.append(dict(fold=fold, arm=arm, seed=42, **expected_event))
            daily_detection.append(daily_confusion(data['y'][validation], frame.predicted_pm25.to_numpy(float), fold, arm))
            frame['fold'], frame['arm'] = fold, arm
            daily_frames.append(frame)
    assert len(table) == 9 and table.seed.eq(42).all()
    assert actual_events.seed.eq(42).all() and actual_events.policy.eq('fixed1200').all()
    expected_daily = pd.concat(daily_frames, ignore_index=True)
    daily = csv(OUT/'all_daily_predictions.csv')
    daily['fold'] = daily.fold.astype(str)
    pd.testing.assert_frame_equal(daily, expected_daily, check_exact=True, check_dtype=False)
    assert expected_daily.groupby('arm').size().eq(1089).all()
    pooled_saved = js(OUT/'pooled_metrics.json')
    independent_pool = {}
    for arm in ARMS:
        independent_pool[arm] = pooled(expected_daily[expected_daily.arm.eq(arm)],
                                       [row for row in independent_events if row['arm']==arm],
                                       [row for row in metrics if row['arm']==arm])
        assert set(independent_pool[arm]) == set(pooled_saved[arm])
        for key, value in independent_pool[arm].items():
            field_error(pooled_saved[arm][key], value)
    decision = js(OUT/'screening_decision.json')
    signal, solved = decision_check(metrics, independent_pool, decision)
    assert complete['signal_gate'] == signal and complete['screen_solved'] == solved
    inventory = csv(OUT/'fit_inventory.csv')
    assert len(inventory) == 6 and inventory.new_fits.sum() == 6 and inventory.trees.eq(1200).all()
    assert inventory.actual_refits.eq(0).all() and inventory.recovered_after_receipt_error.sum() == 1
    assert set(zip(inventory.fold.astype(str), inventory.arm)) == {(fold, arm) for fold,_,_ in FOLDS for arm in ARMS[1:]}
    for path, digest in js(OUT/'source_hashes.json').items():
        assert sha(track(path)) == digest, path
    snapshots = list((OUT/'code_snapshot').glob('*.py'))
    assert snapshots
    for snapshot in snapshots:
        assert sha(track(snapshot)) == sha(track(ROOT/snapshot.name)), snapshot
    legacy = js(OUT/'legacy_protection_hashes.json')
    for path, digest in legacy.items():
        assert sha(path) == digest, path
    for name in ['audit_spatial_information_20261018.py', 'audit_spatial_prefix_20261018.py',
                 'audit_peak_window_timing_20261018.py', 'audit_seasonal_pilot_20261017.py']:
        track(ROOT/name)
    pd.DataFrame(independent_events).to_csv(REVIEW/'independent_event_metrics.csv', index=False)
    pd.DataFrame(daily_detection).to_csv(REVIEW/'independent_daily_detection.csv', index=False)
    write(REVIEW/'independent_pooled_metrics.json', independent_pool)
    result = dict(verified=True, time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  new_predictor_fits=6, replayed_local_fits=3, new_GAN_fits=0, audit_fits=0,
                  maximum_numeric_date='2021-02-21', workbooks_reopened=0,
                  old_internal_validation_arrays_read=False, outer_evaluation=False,
                  local46_and_targets_rebuilt_bitwise=True, all_spatial_features_rebuilt_bitwise=True,
                  past_neighbour_values_strictly_before_endpoint=True,
                  same_day_neighbour_arm_separately_identified=True, all_arms_same_day_estimation=True,
                  full_prefix_GAN_not_used=True, seven_day_gaps_and_three_chronological_splits_verified=True,
                  cached_local_parameters_fit_arrays_and_artifacts_exact=True,
                  post_fit_receipt_error_recovery_verified=True, recovery=recovery,
                  JSON_forward_models=9, JSON_forward_trees=10800,
                  max_JSON_forward_error=max(row['raw_json_forward_max_error'] for row in checks),
                  greedy_tree_training_replayed=False, fixed1200_no_validation_fit_or_early_stopping=True,
                  fold_metrics_events_pooling_and_gates_independently_recomputed=True,
                  fold_generic_daily_diagnostic_auditor_repair_disclosed=True,
                  daily_rows=len(expected_daily), event_rows=len(independent_events),
                  sources_verified=len(SOURCES), legacy_files_unchanged=len(legacy),
                  signal_gate=signal, screen_solved=solved, final_problem_solved=False, adopted=False,
                  CTGAN_imputation_scope_unverified=True, actual_city_daily_release_time_unverified=True,
                  checks=checks)
    write(REVIEW/'audit_source_hashes.json', SOURCES)
    write(REVIEW/'integrity_audit.json', result)
    receipt = {key:value for key,value in result.items() if key!='checks'}
    receipt.update(auditor_sha256=sha(__file__), integrity_sha256=sha(REVIEW/'integrity_audit.json'))
    write(REVIEW/'audit_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
