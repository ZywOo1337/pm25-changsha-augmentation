"""Zero-fit independent arithmetic, selection, and event audit of six fits.

No training runner or prediction model is imported. Saved capped artifacts are
checked with NumPy forward/VJP and independent event/Adam implementations.
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import audit_sequence_context_20261018 as prior
import turn_phase_math_20261018 as gm
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/turn_phase_shared_20261018'
OLD = ROOT / 'outputs/sequence_context_20261018'
REVIEW = ROOT / 'diagnostics/turn_phase_shared_review_20261018'
SEEDS = [42, 2026, 3407]
ARMS = {'T0_point': 0., 'T_phase': 1.}
POLICIES = ['rmse_selected', 'timing_selected', 'fixed200']
SOURCES = {}
close, tn = prior.close, prior.tn
scores, eligible, rank, field_error = prior.scores, prior.eligible, prior.rank, prior.field_error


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


def labels_from_values(y):
    """Independent interval-sign construction, with both edge rows invalid."""
    labels = np.full(len(y), 4, dtype=np.int64)
    mask = np.zeros(len(y), dtype=bool)
    for i in range(1, len(y) - 1):
        incoming, outgoing = y[i] - y[i - 1], y[i + 1] - y[i]
        if incoming > 5 and outgoing > 5:
            labels[i] = 0
        elif incoming > 5 and outgoing < -5:
            labels[i] = 1
        elif incoming < -5 and outgoing < -5:
            labels[i] = 2
        elif incoming < -5 and outgoing > 5:
            labels[i] = 3
        mask[i] = True
    return labels, mask


def coefficient_check(initial, a, context, label):
    """Compute both dL/dh32 norms explicitly; no autograd or model import."""
    prediction, _, logits, cache = gm._forward_cache(a['X_normalized'], context, initial)
    state = {key: tn(value) for key, value in initial.items()}
    sigmoid = np.exp(-np.logaddexp(0., -cache['z']))
    dpoint = (2 * (prediction - a['y_normalized']) * sigmoid / len(prediction))[:, None]
    gp = dpoint @ state['layers.4.weight']
    active = np.flatnonzero(label['valid'])
    values = logits[active]
    shifted = values - values.max(axis=1, keepdims=True)
    probability = np.exp(shifted)
    probability /= probability.sum(axis=1, keepdims=True)
    target = label['labels'][active]
    sample_weight = label['class_weights'][target]
    selected = probability[np.arange(len(active)), target]
    ce = float(-np.dot(sample_weight, np.log(selected)) / sample_weight.sum())
    probability[np.arange(len(active)), target] -= 1
    dl = np.zeros_like(logits)
    dl[active] = probability * sample_weight[:, None] / sample_weight.sum()
    gc = dl @ state['phase_head.weight']
    pnorm, cnorm = np.linalg.norm(gp), np.linalg.norm(gc)
    return dict(lambda_value=float(.2 * pnorm / cnorm), point_loss=float(np.mean((prediction-a['y_normalized'])**2)),
                phase_CE=ce, point_hidden_gradient_norm=float(pnorm), phase_hidden_gradient_norm=float(cnorm))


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
        values = context['normalized21']
        assert values.shape == ((2178 if stage == 'train' else 365), 21, 7)
        for mode, expected in prior.modes(values).items():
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
    support = js(OUT/'label_support.json')
    assert support['valid'] == 2176 and support['counts'] == counts.tolist()
    assert support['first_label_date'] == a['dates'][1] and support['last_label_date'] == a['dates'][-2]
    assert support['last_supervision_value_date'] == '2021-02-21'
    assert support['synthetic_phase_labels'] == support['validation_phase_labels_in_training'] == 0
    coefficient_checks = []
    for seed in SEEDS:
        initial = cp(OUT/f'shared/seed_{seed}/predictor_initial.pt')
        old = cp(OLD/f'shared/seed_{seed}/predictor_initial.pt')
        assert set(initial) == set(old) | {'phase_head.weight', 'phase_head.bias'}
        for key, value in old.items():
            close(tn(initial[key]), tn(value), 0, 0)
        assert tuple(initial['phase_head.weight'].shape) == (5, 32)
        assert tuple(initial['phase_head.bias'].shape) == (5,)
        assert sum(initial[key].numel() for key in gm.PARAMETERS) == 9126
        assert sum(initial[key].numel() for key in ['phase_head.weight', 'phase_head.bias']) == 165
        cal = js(OUT/f'shared/seed_{seed}/phase_coefficient.json')
        independently = coefficient_check(initial, a, contexts['train']['pooled'], label)
        for key, value in independently.items():
            close(cal[key], value, 2e-14, 2e-12)
        assert cal['initial_gradient_budget'] == .2 and cal['phase_rows'] == 2176
        coefficient_checks.append(dict(seed=seed, **independently))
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
    cached = csv(OUT/'cached_controls.csv')
    original = csv(OLD/'validation_metrics.csv')
    original = original[original.arm.eq('P_pool')].reset_index(drop=True)
    pd.testing.assert_frame_equal(cached.drop(columns='reused').reset_index(drop=True),
                                  original.drop(columns='reused', errors='ignore'), check_exact=True, check_dtype=False)
    assert cached.reused.all()
    return a, v, contexts, label, cached, coefficient_checks


def audit_fit(seed, arm, a, v, contexts, labels, guard):
    folder = OUT/f'predictor/seed_{seed}/arm_{arm}'
    fit = js(folder/'fit_audit.json')
    assert fit['epochs'] == 200 and fit['optimizer_steps'] == 1800 and fit['parameters'] == 9126
    assert fit['status'] == 'completed' and fit['actual_new_fits'] == 1
    assert fit['real_rows'] == 2178 and fit['aux_rows'] == 109 and fit['phase_rows'] == 2176
    init = cp(OUT/f'shared/seed_{seed}/predictor_initial.pt')
    plan = bank(OUT/f'shared/seed_{seed}/training_plan.npz')
    cal = js(OUT/f'shared/seed_{seed}/phase_coefficient.json')
    coefficient = ARMS[arm]*cal['lambda_value']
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
    previous = None
    for step in [1, 2]:
        witness = cp(folder/f'update_{step}_witness.pt')
        state = witness['before']
        expected = init if step == 1 else previous['after']
        for name in state:
            close(tn(state[name]), tn(expected[name]), 0, 0)
        if step == 1:
            assert not witness['optimizer_before']['state']
        else:
            for key, saved_state in witness['optimizer_before']['state'].items():
                for name in ['step', 'exp_avg', 'exp_avg_sq']:
                    close(tn(saved_state[name]), tn(previous['optimizer_after']['state'][key][name]), 0, 0)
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
        assert witness['coefficient'] == coefficient
        point, ce, total, gradients = gm.composite(*arrays, labels['labels'][ids], labels['valid'][ids],
                                                  labels['class_weights'], coefficient, state)
        for name, value in [('objective', total), ('point_loss', point), ('phase_loss', ce)]:
            errors['objective'] = max(errors['objective'], close(witness[name], value, 1e-12, 1e-10))
        assert set(witness['gradients']) == set(gradients)
        # Preserve the state-dict/named-parameter insertion order in the Adam oracle.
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
        if arm == 'T0_point':
            for name in ['phase_head.weight', 'phase_head.bias']:
                assert np.count_nonzero(gradients[name]) == 0
                close(tn(witness['after'][name]), tn(init[name]), 0, 0)
        else:
            assert np.max(abs(gradients['phase_head.weight'])) > 0
        if step == 2:
            assert max(np.max(abs(gradients[name])) for name in ['conv_a.weight', 'conv_b.weight']) > 0
        previous = witness
    trajectory = bank(folder/'validation_trajectory.npz')
    tr, logits = trajectory['raw_predictions'], trajectory['phase_logits']
    h = csv(folder/'training_history.csv')
    assert tr.shape == (200, 365) and logits.shape == (200, 365, 5) and len(h) == 200
    assert np.isfinite(tr).all() and (tr >= 0).all() and np.isfinite(logits).all()
    close(h.optimizer_steps, np.arange(1, 201)*9, 0, 0)
    close(h.epoch, np.arange(1, 201), 0, 0)
    recomputed = []
    for epoch, prediction in enumerate(tr, 1):
        metrics, _ = scores(v['dates'], v['y_raw'], v['observed_lag1'], prediction)
        metrics.update(epoch=epoch, timing_eligible=eligible(metrics, guard))
        recomputed.append(metrics)
        for key, value in metrics.items():
            if key in h.columns:
                errors['all200_metrics'] = max(errors['all200_metrics'], field_error(h.iloc[epoch-1][key], value))
    possible = [row for row in recomputed if row['timing_eligible']]
    timing_epoch = min(possible, key=rank)['epoch'] if possible else None
    rmse_epoch = int(np.argmin([row['rmse_all'] for row in recomputed]))+1
    assert fit['rmse_epoch'] == rmse_epoch and fit['timing_epoch'] == timing_epoch
    control_error = None
    if arm == 'T0_point':
        old = bank(OLD/f'predictor/seed_{seed}/arm_P_pool/validation_trajectory.npz')['raw_predictions']
        control_error = close(tr, old, 1e-10, 1e-12)
        match = js(folder/'exact_point_control_check.json')
        assert match['passed'] and match['epochs'] == 200
        close(match['max_error'], control_error, 1e-15, 1e-12)
    count = 0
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
        normalized, raw, phase_logits = gm.forward(vx, vc, saved['model_state'])
        errors['checkpoint_forward'] = max(errors['checkpoint_forward'], close(raw, tr[epoch-1], 1e-10, 1e-12))
        close(normalized, (raw-r['y_min'])/r['y_span'], 0, 0)
        errors['phase_logits'] = max(errors['phase_logits'], close(phase_logits, logits[epoch-1], 1e-10, 1e-12))
        probability = np.exp(phase_logits-phase_logits.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        frame = csv(folder/policy/'predictions.csv')
        assert frame.date.tolist() == v['dates'].tolist()
        close(frame.observed_pm25, v['y_raw'], 0, 0)
        close(frame.observed_lag1, v['observed_lag1'], 0, 0)
        close(frame.predicted_pm25, tr[epoch-1], 0, 0)
        probability_columns = [f'phase_probability_{k}' for k in range(5)]
        errors['probabilities'] = max(errors['probabilities'], close(frame[probability_columns].to_numpy(), probability, 1e-12, 1e-12))
        close(frame[probability_columns].sum(axis=1), np.ones(365), 5e-16, 1e-15)
        if arm == 'T0_point':
            for name in ['phase_head.weight', 'phase_head.bias']:
                close(tn(saved['model_state'][name]), tn(init[name]), 0, 0)
        for optimizer_state in saved['optimizer_state']['state'].values():
            assert int(float(optimizer_state['step'])) == epoch*9
    return dict(seed=seed, arm=arm, passed=True, checkpoints=count,
                rmse_epoch=rmse_epoch, timing_epoch=timing_epoch,
                point_control_max_error=control_error, errors=errors)


def decision_check(table, decision):
    outcomes, solved = [], []
    for row in decision['results']:
        seed, policy = row['seed'], decision['policy']
        control = table[table.seed.eq(seed)&table.arm.eq('T0_point')&table.policy.eq(policy)]
        primary = table[table.seed.eq(seed)&table.arm.eq('T_phase')&table.policy.eq(policy)]
        if control.empty or primary.empty:
            assert not row['qualified'] and not row['improved'] and not row['solved']
            outcomes.append(False)
            solved.append(False)
            continue
        control, primary = control.iloc[0], primary.iloc[0]
        requirements = dict(weighted_timing_lower=primary.weighted_timing_cost<control.weighted_timing_cost,
                            misses_not_more=primary.n_missed_events<=control.n_missed_events,
                            false_not_more=primary.n_false_predicted_events<=control.n_false_predicted_events,
                            matched_lag_sum_not_more=primary.matched_peak_time_absolute_error_sum<=control.matched_peak_time_absolute_error_sum,
                            overall_not_more=primary.rmse_all<=control.rmse_all,
                            high_not_more=primary.rmse_high<=control.rmse_high,
                            ordinary_not_more=primary.rmse_clean<=control.rmse_clean,
                            event_amplitude_not_more=primary.event_peak_amplitude_rmse<=control.event_peak_amplitude_rmse)
        ok = all(requirements.values())
        done = bool(ok and primary.highest_event_matched and primary.highest_event_offset_days == 0
                    and primary.maximum_prediction_date == primary.peak_date)
        assert row['qualified'] and row['requirements'] == requirements
        assert row['improved'] == ok and row['solved'] == done
        outcomes.append(ok)
        solved.append(done)
    assert decision['improved_all_three'] == all(outcomes)
    assert decision['solved_all_three'] == all(solved)


def main():
    assert not REVIEW.exists(), 'Never overwrite a completed audit.'
    assert (OUT/'run_complete.json').exists(), 'Run only after completion signal.'
    torch.set_num_threads(1)
    torch.optim.Adam.step = lambda *a, **k: (_ for _ in ()).throw(AssertionError('No optimizer updates in audit'))
    completed = js(OUT/'run_complete.json')
    assert completed['completed'] and completed['actual_new_predictor_fits'] == 6 and completed['new_GAN_fits'] == 0
    assert completed['optimizer_steps'] == 10800 and completed['no_outer_evaluation']
    assert completed['maximum_training_date'] == '2021-02-21' and completed['maximum_evaluation_date'] == '2022-02-28'
    protocol = js(OUT/'protocol_before_training.json')['protocol']
    assert protocol['arms'] == ARMS and protocol['seeds'] == SEEDS and protocol['primary'] == 'T_phase'
    assert protocol['phase_epsilon'] == 5. and protocol['planned_new_predictor_fits'] == 6
    assert protocol['gap_days'] == 7 and protocol['numeric_cap'] == '2022-02-28'
    pre = js(OUT/'pretraining_check.json')
    assert pre['passed'] and pre['new_fits'] == pre['optimizer_steps'] == 0
    assert pre['synthetic_arithmetic']['passed']
    started = js(OUT/'training_started.json')
    assert started['protocol_sha256'] == sha(OUT/'protocol_before_training.json')
    with threadpool_limits(limits=1):
        a, v, contexts, labels, cached, coefficient_checks = setup()
        guards = csv(OUT/'guard_reference_A.csv').set_index('seed')
        checks = [audit_fit(seed, arm, a, v, contexts, labels, guards.loc[seed]) for seed in SEEDS for arm in ARMS]
    inventory = csv(OUT/'fit_inventory.csv')
    assert len(inventory) == 6 and inventory.actual_new_fits.sum() == 6 and inventory.optimizer_steps.sum() == 10800
    assert set(zip(inventory.seed, inventory.arm)) == {(s, arm) for s in SEEDS for arm in ARMS}
    new, events = csv(OUT/'validation_metrics.csv'), csv(OUT/'event_metrics.csv')
    assert len(new) == sum(check['checkpoints'] for check in checks) and len(events) == 12*len(new)
    assert not new.reused.any()
    combined = pd.concat([cached, new], ignore_index=True)
    daily, merges, independent_events = [], [], []
    metric_error = 0.
    phase_rows = []
    val_labels, val_valid = labels_from_values(v['y_raw'])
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
            phase_prob = frame[[f'phase_probability_{k}' for k in range(5)]].to_numpy(float)
            choice = phase_prob.argmax(axis=1)
            confusion = np.zeros((5, 5), dtype=int)
            np.add.at(confusion, (val_labels[val_valid], choice[val_valid]), 1)
            for actual_class in range(5):
                for predicted_class in range(5):
                    phase_rows.append(dict(seed=row.seed, arm=row.arm, policy=row.policy,
                                           true_class=actual_class, predicted_class=predicted_class,
                                           count=int(confusion[actual_class, predicted_class]),
                                           retrospective_diagnostic_only=True))
        detection, merged = prior.prior.detection_diagnostics(v['dates'], v['y_raw'], prediction,
                                                              event_rows, row.seed, row.arm, row.policy, bool(row.reused))
        daily.append(detection)
        merges.extend(merged)
    decision = js(OUT/'screening_decision.json')
    assert decision['main'] == decision['all_policies'][0]
    for detail in decision['all_policies']:
        decision_check(new, detail)
    assert decision['solved'] == decision['main']['solved_all_three'] == completed['solved']
    assert decision['no_automatic_adoption']
    for path, digest in js(OUT/'source_hashes.json').items():
        assert sha(track(path)) == digest, path
    legacy = js(OUT/'legacy_protection_hashes.json')
    for path, digest in legacy.items():
        assert sha(path) == digest, path
    for name in ['audit_turn_phase_shared_20261018.py', 'turn_phase_math_20261018.py',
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
    result = dict(verified=True, time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  new_predictor_fits=6, new_GAN_fits=0, actual_training_steps=10800,
                  audit_fits=0, audit_optimizer_steps=0, raw_numeric_files_parsed=0,
                  maximum_numeric_date='2022-02-28', no_outer_evaluation=True,
                  training_labels_rebuilt_from_real_y=True, label_boundary_mask_checked=True,
                  latest_training_supervision_value='2021-02-21', no_synthetic_phase_labels=True,
                  added_head_parameters=165, full_parameters=9126, complete_PM_state_retained=True,
                  original_arrays_context_GAN_and_plans_byte_identical=True,
                  initial_gradient_budget_independently_verified=True,
                  first_two_all_gradients_Adam_and_moments_checked=True,
                  point_control_all200_values_reproduced=True,
                  all200_epoch_metrics_and_selection_recomputed=True,
                  all_saved_checkpoint_concentration_logits_and_softmax_checked=True,
                  retrospective_validation_phase_not_used_in_selection=True,
                  missing_timing_qualification_preserved=True,
                  evaluation_rows=len(new), combined_evaluation_rows=len(combined), event_rows=len(events),
                  metric_max_error=metric_error, legacy_files_unchanged=len(legacy),
                  solved=completed['solved'], adopted=False, coefficient_checks=coefficient_checks, checks=checks)
    write(REVIEW/'source_hashes.json', SOURCES)
    write(REVIEW/'integrity_audit.json', result)
    receipt = {key: value for key, value in result.items() if key not in ['checks', 'coefficient_checks']}
    receipt.update(auditor_sha256=sha(__file__), integrity_sha256=sha(REVIEW/'integrity_audit.json'),
                   sources_verified=len(SOURCES), checkpoints=sum(row['checkpoints'] for row in checks))
    write(REVIEW/'audit_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
