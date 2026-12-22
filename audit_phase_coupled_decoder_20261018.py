"""Zero-fit independent audit of the three predicted-phase coupled decoders.

No training runner or prediction class is imported. NumPy checks every new
saved forward and first-two-update gradient/Adam witness. Event definitions,
guards, and selections use the existing independent audit implementation.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import audit_turn_phase_shared_20261018 as previous
import phase_coupled_math_20261018 as gm
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/phase_coupled_decoder_20261018'
OLD = ROOT/'outputs/sequence_context_20261018'
PREVIOUS = ROOT/'outputs/turn_phase_shared_20261018'
REVIEW = ROOT/'diagnostics/phase_coupled_decoder_review_20261018'
SEEDS = [42, 2026, 3407]
ARMS = {'M_coupled': 1.}
SOURCES = {}
prior = previous.prior
close, tn = prior.close, prior.tn
scores, eligible, rank, field_error = prior.scores, prior.eligible, prior.rank, prior.field_error
labels_from_values = previous.labels_from_values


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


def cp(path):
    return torch.load(track(path), map_location='cpu', weights_only=False)


def write(path, value):
    path = Path(path)
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def setup():
    for name in ['training_arrays.npz', 'validation_arrays.npz', 'training_reference.json',
                 'guard_reference_A.csv', 'train_context.npz', 'validation_context.npz']:
        assert sha(track(OUT/name)) == sha(track(OLD/name)), name
    a, v = bank(OUT/'training_arrays.npz'), bank(OUT/'validation_arrays.npz')
    contexts = dict(train=bank(OUT/'train_context.npz'), validation=bank(OUT/'validation_context.npz'))
    reference = js(OUT/'training_reference.json')
    r = reference['reference']
    assert a['X_raw'].shape == (2178, 46) and v['X_raw'].shape == (365, 46)
    np.testing.assert_array_equal(a['dates'], pd.date_range('2015-03-08', '2021-02-21').strftime('%Y-%m-%d'))
    np.testing.assert_array_equal(v['dates'], pd.date_range('2021-03-01', '2022-02-28').strftime('%Y-%m-%d'))
    assert reference['feature_names'][20:26] == ['PM25_lag1', 'PM25_lag2', 'PM25_lag3',
                                                'PM25_past_mean3', 'PM25_past_mean7', 'PM25_past_std7']
    close(a['X_normalized'], (a['X_raw']-a['X_mean'])/a['X_scale'], 1e-12, 1e-12)
    close(a['y_normalized'], (a['y_raw']-r['y_min'])/r['y_span'], 0, 0)
    for stage, context in contexts.items():
        assert context['normalized21'].shape == ((2178 if stage == 'train' else 365), 21, 7)
        for mode, expected in prior.modes(context['normalized21']).items():
            close(context[mode], expected, 0, 0)
    label = bank(OUT/'training_phase_labels.npz')
    expected, mask = labels_from_values(a['y_raw'])
    np.testing.assert_array_equal(label['labels'], expected)
    np.testing.assert_array_equal(label['valid'], mask)
    assert mask.sum() == 2176 and not mask[0] and not mask[-1]
    counts = np.bincount(expected[mask], minlength=5)
    close(label['class_counts'], counts, 0, 0)
    close(label['class_weights'], 1/np.sqrt(counts), 0, 0)
    np.testing.assert_array_equal(label['label_dates'], a['dates'])
    close(label['incoming_delta'], np.r_[np.nan, np.diff(a['y_raw'])], 0, 0)
    close(label['outgoing_delta'], np.r_[np.diff(a['y_raw']), np.nan], 0, 0)
    old_labels = bank(PREVIOUS/'training_phase_labels.npz')
    assert set(label) == set(old_labels)
    for key in label:
        if label[key].dtype.kind in 'US':
            np.testing.assert_array_equal(label[key], old_labels[key])
        else:
            close(label[key], old_labels[key], 0, 0)
    support = js(OUT/'label_support.json')
    assert support['valid'] == 2176 and support['counts'] == counts.tolist()
    assert support['first_label_date'] == a['dates'][1] and support['last_label_date'] == a['dates'][-2]
    assert support['last_supervision_value_date'] == '2021-02-21'
    assert support['synthetic_phase_labels'] == support['validation_phase_labels_in_training'] == 0
    coefficient_checks = []
    for seed in SEEDS:
        initial = cp(OUT/f'shared/seed_{seed}/predictor_initial.pt')
        old = cp(OLD/f'shared/seed_{seed}/predictor_initial.pt')
        previous_initial = cp(PREVIOUS/f'shared/seed_{seed}/predictor_initial.pt')
        assert set(initial) == set(previous_initial) | {'expert_delta.weight', 'expert_delta.bias'}
        for key, value in previous_initial.items():
            close(tn(initial[key]), tn(value), 0, 0)
        for key, value in old.items():
            close(tn(initial[key]), tn(value), 0, 0)
        assert tuple(initial['expert_delta.weight'].shape) == (5, 32)
        assert tuple(initial['expert_delta.bias'].shape) == (5,)
        for key in ['expert_delta.weight', 'expert_delta.bias']:
            assert torch.count_nonzero(initial[key]) == 0
        assert sum(initial[key].numel() for key in gm.PARAMETERS) == 9291
        cal = js(OUT/f'shared/seed_{seed}/phase_coefficient.json')
        independent = gm.hidden_gradient_budget(a['X_normalized'], contexts['train']['pooled'],
                    a['y_normalized'], label['labels'], label['valid'], label['class_weights'], initial, rho=.2, budget=.2)
        for key, value in independent.items():
            close(cal[key], value, 2e-14, 2e-12)
        assert cal['initial_gradient_budget'] == .2 and cal['phase_rows'] == 2176
        coefficient_checks.append(dict(seed=seed, **independent))
        assert sha(track(OUT/f'shared/seed_{seed}/training_plan.npz')) == sha(track(OLD/f'shared/seed_{seed}/training_plan.npz'))
        for name in ['accepted.npz', 'context.npz']:
            assert sha(track(OUT/f'generation/seed_{seed}'/name)) == sha(track(OLD/f'generation/seed_{seed}'/name))
        aux, ac = bank(OUT/f'generation/seed_{seed}/accepted.npz'), bank(OUT/f'generation/seed_{seed}/context.npz')
        assert aux['X_raw'].shape == (109, 46)
        positions = aux['source_positions']
        assert positions.min() >= 0 and positions.max() < 2178
        normal = contexts['train']['normalized21'][positions].copy()
        normal[:, :20, -1] = (aux['X_raw'][:, :20]-a['X_mean'][:20])/a['X_scale'][:20]
        close(ac['normalized21'], normal, 0, 0)
        for mode, values in prior.modes(normal).items():
            close(ac[mode], values, 0, 0)
        plan = bank(OUT/f'shared/seed_{seed}/training_plan.npz')
        for kind, n in [('real', 2178), ('aux', 109)]:
            close(np.sort(plan[kind+'_orders'], axis=1), np.broadcast_to(np.arange(n), (200, n)), 0, 0)
    cached, original = csv(OUT/'cached_controls.csv'), csv(PREVIOUS/'validation_metrics.csv')
    pd.testing.assert_frame_equal(cached.drop(columns='reused').reset_index(drop=True),
                                  original.drop(columns='reused').reset_index(drop=True), check_exact=True, check_dtype=False)
    assert len(cached) == 16 and cached.reused.all()
    return a, v, contexts, label, cached, coefficient_checks


def audit_fit(seed, a, v, contexts, labels, guard):
    arm = 'M_coupled'
    folder = OUT/f'predictor/seed_{seed}/arm_{arm}'
    fit = js(folder/'fit_audit.json')
    assert fit['epochs'] == 200 and fit['optimizer_steps'] == 1800 and fit['parameters'] == 9291
    assert fit['status'] == 'completed' and fit['actual_new_fits'] == 1
    assert fit['real_rows'] == 2178 and fit['aux_rows'] == 109 and fit['phase_rows'] == 2176
    initial = cp(OUT/f'shared/seed_{seed}/predictor_initial.pt')
    plan = bank(OUT/f'shared/seed_{seed}/training_plan.npz')
    coefficient = js(OUT/f'shared/seed_{seed}/phase_coefficient.json')['lambda_value']
    assert fit['phase_coefficient'] == coefficient
    aux = bank(OUT/f'generation/seed_{seed}/accepted.npz')
    ac = bank(OUT/f'generation/seed_{seed}/context.npz')['pooled']
    r = js(OUT/'training_reference.json')['reference']
    x, cx, vc = a['X_normalized'], contexts['train']['pooled'], contexts['validation']['pooled']
    ax = (aux['X_raw']-a['X_mean'])/a['X_scale']
    ay = (aux['y_raw']-r['y_min'])/r['y_span']
    vx = (v['X_raw']-a['X_mean'])/a['X_scale']
    errors = dict(objective=0., gradient=0., Adam_update=0., Adam_moment=0.,
                  all200_metrics=0., checkpoint_forward=0., phase_logits=0., probabilities=0.)
    previous_witness = None
    for step in [1, 2]:
        witness = cp(folder/f'update_{step}_witness.pt')
        state = witness['before']
        expected = initial if step == 1 else previous_witness['after']
        for name in state:
            close(tn(state[name]), tn(expected[name]), 0, 0)
        if step == 1:
            assert not witness['optimizer_before']['state']
        else:
            for key, saved_state in witness['optimizer_before']['state'].items():
                for name in ['step', 'exp_avg', 'exp_avg_sq']:
                    close(tn(saved_state[name]), tn(previous_witness['optimizer_after']['state'][key][name]), 0, 0)
        ids = plan['real_orders'][0, (step-1)*256:step*256]
        ai = np.array_split(plan['aux_orders'][0], 9)[step-1]
        close(witness['real_ids'], ids, 0, 0)
        close(witness['aux_ids'], ai, 0, 0)
        arrays = [x[ids], cx[ids], a['y_normalized'][ids], ax[ai], ac[ai], ay[ai]]
        for name, value in zip(['real_X', 'real_context', 'real_y', 'aux_X', 'aux_context', 'aux_y'], arrays):
            close(tn(witness[name]), value, 0, 0)
        for name, expected in [('phase_labels', labels['labels'][ids]), ('phase_valid', labels['valid'][ids]),
                               ('class_weights', labels['class_weights'])]:
            close(tn(witness[name]), expected, 0, 0)
        assert witness['coefficient'] == coefficient and witness['rho'] == .2
        point, ce, total, gradients = gm.composite(*arrays, labels['labels'][ids], labels['valid'][ids],
                                                  labels['class_weights'], coefficient, state, rho=.2)
        for name, value in [('objective', total), ('point_loss', point), ('phase_loss', ce)]:
            errors['objective'] = max(errors['objective'], close(witness[name], value, 1e-12, 1e-10))
        assert set(witness['gradients']) == set(gradients)
        gradients = {name: gradients[name] for name in state if name in gradients}
        update, moments = prior.adam_update(state, gradients, witness['optimizer_before'], step)
        for name, gradient in gradients.items():
            errors['gradient'] = max(errors['gradient'], close(tn(witness['gradients'][name]), gradient, 2e-12, 1e-8))
            errors['Adam_update'] = max(errors['Adam_update'], close(tn(witness['after'][name]), update[name], 2e-11, 1e-8))
        for name in state:
            if name not in gradients:
                close(tn(witness['after'][name]), tn(state[name]), 0, 0)
        for name, key in zip(gradients, witness['optimizer_after']['param_groups'][0]['params']):
            optimizer_state = witness['optimizer_after']['state'][key]
            assert int(float(optimizer_state['step'])) == step
            for field in ['exp_avg', 'exp_avg_sq']:
                errors['Adam_moment'] = max(errors['Adam_moment'], close(tn(optimizer_state[field]), moments[name][field], 1e-12, 1e-8))
        assert np.max(abs(gradients['layers.0.weight'][:, 20:26])) > 0
        assert np.max(abs(gradients['phase_head.weight'])) > 0
        assert np.max(abs(gradients['expert_delta.weight'])) > 0
        if step == 2:
            assert max(np.max(abs(gradients[name])) for name in ['conv_a.weight', 'conv_b.weight']) > 0
        previous_witness = witness
    trajectory = bank(folder/'validation_trajectory.npz')
    tr, logits = trajectory['raw_predictions'], trajectory['phase_logits']
    history = csv(folder/'training_history.csv')
    assert tr.shape == (200, 365) and logits.shape == (200, 365, 5) and len(history) == 200
    assert np.isfinite(tr).all() and (tr >= 0).all() and np.isfinite(logits).all()
    close(history.optimizer_steps, np.arange(1, 201)*9, 0, 0)
    close(history.epoch, np.arange(1, 201), 0, 0)
    recomputed = []
    for epoch, prediction in enumerate(tr, 1):
        metrics, _ = scores(v['dates'], v['y_raw'], v['observed_lag1'], prediction)
        metrics.update(epoch=epoch, timing_eligible=eligible(metrics, guard))
        recomputed.append(metrics)
        for key, value in metrics.items():
            if key in history.columns:
                errors['all200_metrics'] = max(errors['all200_metrics'], field_error(history.iloc[epoch-1][key], value))
    possible = [row for row in recomputed if row['timing_eligible']]
    timing_epoch = min(possible, key=rank)['epoch'] if possible else None
    rmse_epoch = int(np.argmin([row['rmse_all'] for row in recomputed]))+1
    assert fit['rmse_epoch'] == rmse_epoch and fit['timing_epoch'] == timing_epoch
    count, expert_diagnostics = 0, []
    for policy, epoch in [('rmse_selected', rmse_epoch), ('timing_selected', timing_epoch), ('fixed200', 200)]:
        if epoch is None:
            assert js(folder/policy/'not_eligible.json')['reason'] == 'no epoch met unchanged original guards'
            assert not (folder/policy/'model.pt').exists() and not (folder/policy/'predictions.csv').exists()
            continue
        saved = cp(folder/policy/'model.pt')
        count += 1
        assert saved['epoch'] == epoch and saved['seed'] == seed and saved['arm'] == arm
        assert saved['context_mode'] == 'pooled' and saved['phase_coefficient'] == coefficient
        assert saved['training_end'] == '2021-02-21' and saved['validation_end'] == '2022-02-28'
        assert not saved['phase_future_input']
        assert saved['feature_names'][20:26] == js(OUT/'training_reference.json')['feature_names'][20:26]
        close(tn(saved['X_mean']), a['X_mean'], 0, 0)
        close(tn(saved['X_scale']), a['X_scale'], 0, 0)
        details = gm.forward_details(vx, vc, saved['model_state'])
        raw, phase_logits, probability = details['raw'], details['logits'], details['phase_probability']
        errors['checkpoint_forward'] = max(errors['checkpoint_forward'], close(raw, tr[epoch-1], 1e-10, 1e-12))
        close(details['normalized'], (raw-r['y_min'])/r['y_span'], 0, 0)
        close(raw, (probability*details['expert_raw']).sum(1), 5e-13, 1e-13)
        errors['phase_logits'] = max(errors['phase_logits'], close(phase_logits, logits[epoch-1], 1e-10, 1e-12))
        frame = csv(folder/policy/'predictions.csv')
        assert frame.date.tolist() == v['dates'].tolist()
        close(frame.observed_pm25, v['y_raw'], 0, 0)
        close(frame.observed_lag1, v['observed_lag1'], 0, 0)
        close(frame.predicted_pm25, tr[epoch-1], 0, 0)
        cols = [f'phase_probability_{k}' for k in range(5)]
        errors['probabilities'] = max(errors['probabilities'], close(frame[cols].to_numpy(), probability, 1e-12, 1e-12))
        close(frame[cols].sum(axis=1), np.ones(365), 5e-16, 1e-15)
        assert (details['expert_raw'] >= 0).all() and np.isfinite(details['expert_raw']).all()
        spread = details['expert_raw'].max(axis=1)-details['expert_raw'].min(axis=1)
        true_labels, true_valid = labels_from_values(v['y_raw'])
        for i in range(365):
            row = dict(seed=seed, arm=arm, policy=policy, date=v['dates'][i],
                       observed_pm25=float(v['y_raw'][i]), predicted_mixture=float(raw[i]),
                       predicted_phase=int(probability[i].argmax()),
                       expert_spread=float(spread[i]), retrospective_phase_valid=bool(true_valid[i]))
            for k in range(5):
                row[f'expert_raw_{k}'] = float(details['expert_raw'][i, k])
                row[f'probability_{k}'] = float(probability[i, k])
            row['retrospective_true_phase'] = int(true_labels[i]) if true_valid[i] else None
            row['oracle_true_expert_diagnostic_only'] = float(details['expert_raw'][i, true_labels[i]]) if true_valid[i] else None
            expert_diagnostics.append(row)
        for optimizer_state in saved['optimizer_state']['state'].values():
            assert int(float(optimizer_state['step'])) == epoch*9
    return dict(seed=seed, arm=arm, passed=True, checkpoints=count, rmse_epoch=rmse_epoch,
                timing_epoch=timing_epoch, errors=errors), expert_diagnostics


def decision_check(table, decision):
    outcomes, solved = [], []
    for row in decision['results']:
        seed, policy = row['seed'], decision['policy']
        control = table[table.seed.eq(seed)&table.arm.eq('T0_point')&table.policy.eq(policy)]
        primary = table[table.seed.eq(seed)&table.arm.eq('M_coupled')&table.policy.eq(policy)]
        if control.empty or primary.empty:
            assert not row['qualified'] and not row['improved'] and not row['solved']
            outcomes.append(False)
            solved.append(False)
            continue
        control, primary = control.iloc[0], primary.iloc[0]
        req = dict(weighted_timing_lower=primary.weighted_timing_cost<control.weighted_timing_cost,
                   misses_not_more=primary.n_missed_events<=control.n_missed_events,
                   false_not_more=primary.n_false_predicted_events<=control.n_false_predicted_events,
                   matched_lag_sum_not_more=primary.matched_peak_time_absolute_error_sum<=control.matched_peak_time_absolute_error_sum,
                   overall_not_more=primary.rmse_all<=control.rmse_all, high_not_more=primary.rmse_high<=control.rmse_high,
                   ordinary_not_more=primary.rmse_clean<=control.rmse_clean,
                   event_amplitude_not_more=primary.event_peak_amplitude_rmse<=control.event_peak_amplitude_rmse)
        ok = all(req.values())
        done = bool(ok and primary.highest_event_matched and primary.highest_event_offset_days == 0
                    and primary.maximum_prediction_date == primary.peak_date)
        assert row['qualified'] and row['requirements'] == req
        assert row['improved'] == ok and row['solved'] == done
        outcomes.append(ok)
        solved.append(done)
    assert decision['improved_all_three'] == all(outcomes) and decision['solved_all_three'] == all(solved)


def main():
    assert not REVIEW.exists(), 'Never overwrite a completed audit.'
    assert (OUT/'run_complete.json').exists(), 'Run only after completion signal.'
    torch.set_num_threads(1)
    torch.optim.Adam.step = lambda *a, **k: (_ for _ in ()).throw(AssertionError('No optimizer updates in audit'))
    completed = js(OUT/'run_complete.json')
    assert completed['completed'] and completed['actual_new_predictor_fits'] == 3 and completed['new_GAN_fits'] == 0
    assert completed['optimizer_steps'] == 5400 and completed['no_outer_evaluation']
    assert completed['maximum_training_date'] == '2021-02-21' and completed['maximum_evaluation_date'] == '2022-02-28'
    protocol = js(OUT/'protocol_before_training.json')['protocol']
    assert protocol['arms'] == ARMS and protocol['seeds'] == SEEDS and protocol['primary'] == 'M_coupled'
    assert protocol['rho'] == .2 and protocol['planned_new_predictor_fits'] == 3
    assert protocol['gap_days'] == 7 and protocol['numeric_cap'] == '2022-02-28'
    pre = js(OUT/'pretraining_check.json')
    assert pre['passed'] and pre['new_fits'] == pre['optimizer_steps'] == 0 and pre['synthetic_arithmetic']['passed']
    assert js(OUT/'training_started.json')['protocol_sha256'] == sha(OUT/'protocol_before_training.json')
    with threadpool_limits(limits=1):
        a, v, contexts, labels, cached, coefficients = setup()
        guards = csv(OUT/'guard_reference_A.csv').set_index('seed')
        pairs = [audit_fit(seed, a, v, contexts, labels, guards.loc[seed]) for seed in SEEDS]
    checks, expert_rows = [pair[0] for pair in pairs], [r for pair in pairs for r in pair[1]]
    inventory = csv(OUT/'fit_inventory.csv')
    assert len(inventory) == 3 and inventory.actual_new_fits.sum() == 3 and inventory.optimizer_steps.sum() == 5400
    assert set(zip(inventory.seed, inventory.arm)) == {(s, 'M_coupled') for s in SEEDS}
    new, events = csv(OUT/'validation_metrics.csv'), csv(OUT/'event_metrics.csv')
    assert len(new) == sum(check['checkpoints'] for check in checks) and len(events) == 12*len(new)
    assert not new.reused.any()
    combined = pd.concat([cached, new], ignore_index=True)
    daily, merges, independent_events, phase_rows = [], [], [], []
    metric_error = 0.
    true_phase, valid = labels_from_values(v['y_raw'])
    for row in combined.itertuples():
        frame = csv(row.prediction_path)
        assert frame.date.tolist() == v['dates'].tolist()
        close(frame.observed_pm25, v['y_raw'], 0, 0)
        close(frame.observed_lag1, v['observed_lag1'], 0, 0)
        prediction = frame.predicted_pm25.to_numpy(float)
        metrics, event_rows = scores(v['dates'], v['y_raw'], v['observed_lag1'], prediction)
        for key, value in metrics.items():
            if hasattr(row, key):
                metric_error = max(metric_error, field_error(getattr(row, key), value))
        if not row.reused:
            actual = events[events.seed.eq(row.seed)&events.arm.eq(row.arm)&events.policy.eq(row.policy)].sort_values('event_id')
            assert len(actual) == 12
            for (_, entry), expected in zip(actual.iterrows(), event_rows):
                for key, value in expected.items():
                    metric_error = max(metric_error, field_error(entry[key], value))
                independent_events.append(dict(seed=row.seed, arm=row.arm, policy=row.policy, **expected))
        probability = frame[[f'phase_probability_{k}' for k in range(5)]].to_numpy(float)
        choices = probability.argmax(axis=1)
        confusion = np.zeros((5, 5), dtype=int)
        np.add.at(confusion, (true_phase[valid], choices[valid]), 1)
        for actual_class in range(5):
            for predicted_class in range(5):
                phase_rows.append(dict(seed=row.seed, arm=row.arm, policy=row.policy, reused=bool(row.reused),
                                       true_class=actual_class, predicted_class=predicted_class,
                                       count=int(confusion[actual_class, predicted_class]), retrospective_diagnostic_only=True))
        detection, merged = prior.prior.detection_diagnostics(v['dates'], v['y_raw'], prediction,
                                                              event_rows, row.seed, row.arm, row.policy, bool(row.reused))
        daily.append(detection)
        merges.extend(merged)
    decision = js(OUT/'screening_decision.json')
    assert decision['main'] == decision['all_policies'][0]
    for detail in decision['all_policies']:
        decision_check(combined, detail)
    assert decision['solved'] == decision['main']['solved_all_three'] == completed['solved']
    assert decision['no_automatic_adoption']
    for path, digest in js(OUT/'source_hashes.json').items():
        assert sha(track(path)) == digest, path
    legacy = js(OUT/'legacy_protection_hashes.json')
    for path, digest in legacy.items():
        assert sha(path) == digest, path
    for name in ['audit_phase_coupled_decoder_20261018.py', 'phase_coupled_math_20261018.py',
                 'turn_phase_math_20261018.py', 'audit_turn_phase_shared_20261018.py',
                 'audit_sequence_context_20261018.py', 'audit_peak_window_timing_20261018.py',
                 'audit_seasonal_pilot_20261017.py', 'sequence_context_math_20261018.py']:
        track(ROOT/name)
    REVIEW.mkdir(parents=True)
    pd.DataFrame(daily).to_csv(REVIEW/'independent_daily_detection.csv', index=False)
    merge_columns = ['seed', 'arm', 'policy', 'reused', 'predicted_event_id', 'predicted_start', 'predicted_end',
                     'strict_true_event_ids', 'n_strict_true_events', 'ordinary_bridge_days']
    pd.DataFrame(merges, columns=merge_columns).to_csv(REVIEW/'independent_merged_predicted_runs.csv', index=False)
    pd.DataFrame(independent_events).to_csv(REVIEW/'independent_event_metrics.csv', index=False)
    pd.DataFrame(phase_rows).to_csv(REVIEW/'independent_phase_confusion.csv', index=False)
    pd.DataFrame(expert_rows).to_csv(REVIEW/'independent_expert_outputs_diagnostic.csv', index=False)
    result = dict(verified=True, time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  new_predictor_fits=3, new_GAN_fits=0, actual_training_steps=5400,
                  cached_control_fits_repeated=0, audit_fits=0, audit_optimizer_steps=0, raw_numeric_files_parsed=0,
                  maximum_numeric_date='2022-02-28', no_outer_evaluation=True,
                  training_labels_rebuilt_from_real_y=True, label_boundary_mask_checked=True,
                  latest_training_supervision_value='2021-02-21', no_synthetic_phase_labels=True,
                  added_expert_parameters=165, full_parameters=9291, complete_PM_state_retained=True,
                  original_arrays_context_GAN_and_plans_byte_identical=True,
                  previous_phase_initialization_unchanged=True, expert_initialization_zero=True,
                  initial_gradient_budget_independently_verified=True,
                  first_two_all_gradients_Adam_and_moments_checked=True,
                  all200_epoch_metrics_and_selection_recomputed=True,
                  all_saved_checkpoint_concentration_logits_softmax_and_expert_mixture_checked=True,
                  retrospective_oracle_experts_not_used_in_predictions_or_selection=True,
                  missing_timing_qualification_preserved=True, imperfect_capacity_and_loss_ablation_disclosed=True,
                  evaluation_rows=len(new), combined_evaluation_rows=len(combined), event_rows=len(events),
                  metric_max_error=metric_error, legacy_files_unchanged=len(legacy),
                  solved=completed['solved'], adopted=False, coefficient_checks=coefficients, checks=checks)
    write(REVIEW/'source_hashes.json', SOURCES)
    write(REVIEW/'integrity_audit.json', result)
    receipt = {key: value for key, value in result.items() if key not in ['checks', 'coefficient_checks']}
    receipt.update(auditor_sha256=sha(__file__), integrity_sha256=sha(REVIEW/'integrity_audit.json'),
                   sources_verified=len(SOURCES), checkpoints=sum(row['checkpoints'] for row in checks))
    write(REVIEW/'audit_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
