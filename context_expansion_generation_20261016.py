"""Frozen-GAN paired context expansion; generation requires an explicit call.

This module never fits a model, AP clustering, scaler or transition threshold.
The preparation functions do not evaluate G or the environmental mapping.
Context selection is supplied by an immutable train-only slot plan; no context
or donor is changed after a generated endpoint has been evaluated.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import sklearn  # establish the established sklearn-before-torch import order
import numpy as np
import pandas as pd
import torch
import full_environment_gan as joint
import run_experiment as ex

ATTEMPTS = 64
NOISE_VERSION = 'context_expansion_20261016/v1/independent-slot-noise'
NAMES = tuple(joint.FULL_NAMES)
PRIMITIVES = tuple(joint.PRIMITIVES)
NONNEGATIVE = ('PM25', 'MDA8', 'NO2', 'BLH', 'SLP', 'SSR', 'T2m', 'TP')
PLAN_REQUIRED = ('slot_id', 'requested_cluster', 'context_id', 'donor_endpoint_id')
SUMMARY_METADATA_KEYS = ('paired_qualified', 'requested_total', 'n_accepted_pair', 'quota_complete',
    'quality', 'generator_candidates_evaluated', 'static_control_rejection_slots',
    'accepted_cross_AP_slots', 'plan_sha256', 'noise_bank_sha256')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes()).hexdigest()


def state_sha(state):
    h = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous().numpy()
        h.update(key.encode()+b'\0')
        h.update(array_sha(value).encode()+b'\0')
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


@dataclass
class FrozenGAN:
    generator: object
    mapping: object
    config: dict
    checkpoint: Path
    receipt: dict
    device: object

    def assert_unchanged(self):
        assert file_sha(self.checkpoint) == self.receipt['checkpoint_sha256']
        assert state_sha(self.generator.state_dict()) == self.receipt['generator_state_sha256']
        assert state_sha(self.mapping.state_dict()) == self.receipt['mapping_state_sha256']
        assert canonical_sha(self.config) == self.receipt['config_sha256']
        assert all(not module.training for module in self.generator.modules())
        assert all(not module.training for module in self.mapping.modules())


def load_frozen_generator(checkpoint, device='cpu'):
    """Strictly restore one epoch100 generator and mapping, without a forward."""
    checkpoint = Path(checkpoint).resolve()
    device = torch.device(device)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert int(saved['epoch']) == 100
    assert tuple(saved['primitive_names']) == PRIMITIVES
    config = dict(saved['config'])
    assert config['window'] == 7 and config['noise_dim'] == 8
    g = joint.BoundedGenerator(len(PRIMITIVES), config, saved['generator']['class_means'].numpy()).to(device)
    g.load_state_dict(saved['generator'], strict=True)
    m = joint.FullEnvironmentalMap(saved['mapping']['full_minimum'].numpy(),
        saved['mapping']['full_span'].numpy(), config['pm_maximum']).to(device)
    m.load_state_dict(saved['mapping'], strict=True)
    g.eval()
    m.eval()
    receipt = dict(checkpoint_path=str(checkpoint), checkpoint_sha256=file_sha(checkpoint),
        epoch=100, generator_state_sha256=state_sha(saved['generator']),
        mapping_state_sha256=state_sha(saved['mapping']), config_sha256=canonical_sha(config),
        strict_restore=True, new_GAN_fits=0, critic_used=False,
        primitive_names=list(PRIMITIVES), full_names=list(NAMES),
        device=str(device), evaluation_mode=True, no_gradient_updates=True)
    result = FrozenGAN(g, m, config, checkpoint, receipt, device)
    result.assert_unchanged()
    return result


@dataclass
class GenerationInputs:
    train: object
    context: object
    endpoint_ids: object
    labels: object
    minimum: object
    span: object
    quotas: object
    selected: list
    centers: object
    cluster_info: dict
    envelope: dict
    receipt: dict


def build_transition_envelope(train, endpoint_ids):
    """Training-eligible current-minus-past1; PM alone uses log1p change."""
    ids = np.asarray(endpoint_ids, dtype=int)
    raw = train[list(NAMES)].to_numpy(float)
    assert len(ids) and ids.min() >= 1 and ids.max() < len(raw)
    assert np.isfinite(raw).all() and (raw[:, 0] >= 0).all()
    changes = raw[ids]-raw[ids-1]
    changes[:, 0] = np.log1p(raw[ids, 0])-np.log1p(raw[ids-1, 0])
    lower, upper = changes.min(axis=0), changes.max(axis=0)
    tolerance = np.maximum(1e-6, 1e-6*np.maximum.reduce([np.abs(lower), np.abs(upper), upper-lower]))
    return dict(names=list(NAMES), pm_dimension='log1p(current_PM25)-log1p(past1_PM25)',
        other_dimensions='raw current-minus-past1, including WS/DI/RI_proxy',
        training_eligible_rows=len(ids), lower=lower.tolist(), upper=upper.tolist(),
        tolerance=tolerance.tolist(), training_transition_sha256=array_sha(changes),
        training_endpoint_ids_sha256=array_sha(ids), no_absolute_PM_increment_cap=True,
        statistical_transition_envelope_not_a_closed_physical_law=True)


def prepare_generation_inputs(train, preprocessing, inventory, quotas, centers, frozen):
    """Rebuild exact old minmax 7x18 contexts, without calling G or mapping."""
    train = train.copy().reset_index(drop=True)
    assert 'date' in train and len(train) == int(preprocessing['n_train'])
    dates = pd.to_datetime(train.date)
    assert dates.is_monotonic_increasing and dates.is_unique
    assert dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    assert dates.iloc[-1] == pd.Timestamp(preprocessing['train_end'])
    raw = train[list(NAMES)].to_numpy(float)
    assert np.isfinite(raw).all()
    minimum = np.asarray(preprocessing['full_minimum'], dtype=float)
    span = np.asarray(preprocessing['full_span'], dtype=float)
    np.testing.assert_allclose(raw.min(axis=0), minimum, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.maximum(raw.max(axis=0)-minimum, 1e-8), span, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(minimum.astype(np.float32), frozen.mapping.full_minimum.detach().cpu().numpy())
    np.testing.assert_array_equal(span.astype(np.float32), frozen.mapping.full_span.detach().cpu().numpy())
    assert float(raw[:, 0].max()) == frozen.config['pm_maximum']
    normalized = ((raw-minimum)/span).astype(np.float32)
    contexts, _, ids = ex.construct_windows(normalized[:, :len(PRIMITIVES)], 7)
    np.testing.assert_array_equal(ids, inventory.endpoint_id.to_numpy(int))
    assert dates.iloc[ids].tolist() == pd.to_datetime(inventory.date).tolist()
    labels = inventory.cluster.to_numpy(int)
    assert len(labels) == len(ids) and labels.min() >= 0
    quotas = np.asarray(quotas, dtype=int)
    assert len(quotas) == frozen.config['n_classes'] and (quotas >= 0).all() and quotas.sum() > 0
    assert labels.max() < len(quotas)
    np.testing.assert_allclose(quotas/quotas.sum(), frozen.config['gan_class_probabilities'], rtol=0, atol=1e-15)
    envelope = build_transition_envelope(train, ids)
    receipt = dict(train_start=str(dates.iloc[0].date()), train_end=str(dates.iloc[-1].date()),
        n_train=len(train), n_eligible=len(ids), context_window=7,
        context_shape=list(contexts.shape), context_sha256=array_sha(contexts),
        training_raw21_sha256=array_sha(raw), endpoint_ids_sha256=array_sha(ids),
        native_AP_labels_sha256=array_sha(labels), full_minimum_sha256=array_sha(minimum),
        full_span_sha256=array_sha(span), AP_refitted=False, scaler_refitted=False,
        no_outer_numeric_rows_read=True, envelope_sha256=canonical_sha(envelope),
        input_scaling='original float64 fold minmax then float32; never plan zscore descriptors')
    return GenerationInputs(train, contexts, ids, labels, minimum, span, quotas,
        list(preprocessing['selection']['selected']), centers.copy(), dict(preprocessing['clustering']), envelope, receipt)


def validate_plan(plan, inputs):
    """Validate an already resolved one-context/one-donor plan for every slot."""
    plan = plan.copy().reset_index(drop=True)
    for source, destination in [('requested_endpoint_AP', 'requested_cluster'), ('donor_id', 'donor_endpoint_id'),
                                ('context_native_AP', 'context_native_cluster')]:
        if destination not in plan and source in plan:
            plan[destination] = plan[source]
    assert set(PLAN_REQUIRED) <= set(plan.columns), PLAN_REQUIRED
    assert len(plan) == int(inputs.quotas.sum()) and plan.slot_id.is_unique
    for name in ('requested_cluster', 'context_id', 'donor_endpoint_id'):
        values = plan[name].to_numpy(float)
        assert np.isfinite(values).all() and np.equal(values, np.floor(values)).all()
        plan[name] = values.astype(int)
    ids = set(inputs.endpoint_ids.tolist())
    assert set(plan.context_id) <= ids and set(plan.donor_endpoint_id) <= ids
    target = plan.requested_cluster.to_numpy(int)
    assert (target >= 0).all() and (target < len(inputs.quotas)).all()
    np.testing.assert_array_equal(np.bincount(target, minlength=len(inputs.quotas)), inputs.quotas)
    native = dict(zip(inputs.endpoint_ids.tolist(), inputs.labels.tolist()))
    actual_native = plan.context_id.map(native).to_numpy(int)
    if 'context_native_cluster' in plan:
        np.testing.assert_array_equal(plan.context_native_cluster.to_numpy(int), actual_native)
    plan['context_native_cluster'] = actual_native
    plan['donor_native_cluster'] = plan.donor_endpoint_id.map(native).to_numpy(int)
    np.testing.assert_array_equal(plan.donor_native_cluster, target)
    plan['context_cross_AP'] = actual_native != target
    if 'is_cross_AP' in plan:
        np.testing.assert_array_equal(plan.is_cross_AP.to_numpy(bool), plan.context_cross_AP.to_numpy(bool))
    positions = dict(zip(inputs.endpoint_ids.tolist(), range(len(inputs.endpoint_ids))))
    for key, source in [('context_position', 'context_id'), ('donor_position', 'donor_endpoint_id')]:
        if key in plan:
            np.testing.assert_array_equal(plan[key].to_numpy(int), plan[source].map(positions).to_numpy(int))
    if 'maximum_noise_attempts' in plan:
        assert plan.maximum_noise_attempts.eq(ATTEMPTS).all()
    if 'post_rejection_context_change_forbidden' in plan:
        assert plan.post_rejection_context_change_forbidden.all()
    plan['slot_index'] = np.arange(len(plan), dtype=int)
    return plan


def preflight(plan, inputs, frozen):
    """No random candidates, no G/mapping forward and no output directory."""
    plan = validate_plan(plan, inputs)
    frozen.assert_unchanged()
    return dict(verified=True, new_fits=0, generator_forward_calls=0,
        mapping_forward_calls=0, generated_candidates=0, slots=len(plan),
        quotas=inputs.quotas.tolist(), target_total=int(inputs.quotas.sum()),
        planned_cross_AP_slots=int(plan.context_cross_AP.sum()), attempts_per_slot=ATTEMPTS,
        context_and_donor_are_frozen=True, post_generation_context_switch=False,
        checkpoint=frozen.receipt, input_receipt=inputs.receipt,
        transition_envelope_sha256=canonical_sha(inputs.envelope))


def slot_noise_seed(fold, seed, slot_id):
    text = f'{NOISE_VERSION}|{fold}|{int(seed)}|{str(slot_id)}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little') % (2**63-1)


def make_slot_noise_bank(plan, fold, seed, noise_dim):
    banks, seeds = [], []
    for slot in plan.slot_id:
        derived = slot_noise_seed(fold, seed, slot)
        generator = torch.Generator(device='cpu').manual_seed(derived)
        banks.append(torch.randn(ATTEMPTS, noise_dim, generator=generator, dtype=torch.float32).numpy())
        seeds.append(derived)
    return np.stack(banks), seeds


def _class_diagnostics(raw, requested, inputs):
    frame = pd.DataFrame(raw, columns=NAMES)
    info, selected, centers = inputs.cluster_info, inputs.selected, inputs.centers
    env = (frame[selected].to_numpy(float)-np.asarray(info['feature_minimum']))/np.asarray(info['feature_span'])
    center = (centers[selected].to_numpy(float)-np.asarray(info['feature_minimum']))/np.asarray(info['feature_span'])
    env /= np.maximum(np.linalg.norm(env, axis=1, keepdims=True), 1e-8)
    center /= np.maximum(np.linalg.norm(center, axis=1, keepdims=True), 1e-8)
    similarity = np.exp(-.5*((raw[:, 0, None]-centers.PM25.to_numpy(float))/info['sigma_y'])**2)*(env@center.T)
    assigned = similarity.argmax(axis=1)
    np.testing.assert_array_equal(assigned, ex.classify_generated(frame, selected, centers, info))
    other = similarity.copy()
    other[np.arange(len(raw)), requested] = -np.inf
    margin = similarity[np.arange(len(raw)), requested]-other.max(axis=1)
    return assigned, margin


def candidate_diagnostics(raw, requested, context_ids, inputs, maximum):
    """Inspect actual mapped21 candidates; expected identities never replace them."""
    raw = np.asarray(raw, dtype=float)
    requested, context_ids = np.asarray(requested, int), np.asarray(context_ids, int)
    assert raw.shape == (len(requested), len(NAMES)) and len(context_ids) == len(raw)
    finite = np.isfinite(raw).all(axis=1)
    assigned = np.full(len(raw), -1, int)
    margin = np.full(len(raw), np.nan)
    if finite.any():
        assigned[finite], margin[finite] = _class_diagnostics(raw[finite], requested[finite], inputs)
    pos = {name: index for index, name in enumerate(NAMES)}
    expected_ws = np.hypot(raw[:, pos['U10']], raw[:, pos['V10']])
    expected_di = raw[:, pos['BLH']]*expected_ws
    expected_ri = raw[:, pos['NO2']]+raw[:, pos['MDA8']]
    ws_error, di_error, ri_error = (np.abs(raw[:, pos[name]]-expected) for name, expected in
        [('WS', expected_ws), ('DI', expected_di), ('RI_proxy', expected_ri)])
    domain = (raw[:, [pos[n] for n in NONNEGATIVE]] >= 0).all(axis=1)
    domain &= (raw[:, pos['RH']] >= 0) & (raw[:, pos['RH']] <= 100)
    domain &= (raw[:, pos['TCC']] >= 0) & (raw[:, pos['TCC']] <= 1)
    prior = inputs.train.iloc[context_ids-1][list(NAMES)].to_numpy(float)
    transitions = raw-prior
    with np.errstate(invalid='ignore', divide='ignore'):
        transitions[:, 0] = np.log1p(raw[:, 0])-np.log1p(prior[:, 0])
    lo, hi, tol = (np.asarray(inputs.envelope[k], float) for k in ('lower', 'upper', 'tolerance'))
    low_fail, high_fail = transitions < lo-tol, transitions > hi+tol
    transition_finite = np.isfinite(transitions).all(axis=1)
    failures = dict(nonfinite=~finite, AP_mismatch=assigned != requested, domain=~domain,
                    PM_training_cap=raw[:, 0] > maximum,
                    identity_WS=ws_error > 1e-4, identity_DI=di_error > .02, identity_RI=ri_error > .001,
                    transition_nonfinite=~transition_finite,
                    transition_below=low_fail.any(axis=1), transition_above=high_fail.any(axis=1))
    passed = ~np.column_stack(list(failures.values())).any(axis=1)
    details = dict(assigned_cluster=assigned, requested_AP_margin=margin, passed=passed,
                   expected_WS=expected_ws, expected_DI=expected_di, expected_RI_proxy=expected_ri,
                   identity_WS_abs_error=ws_error, identity_DI_abs_error=di_error, identity_RI_abs_error=ri_error)
    details.update({'reject_'+name: value for name, value in failures.items()})
    for j, name in enumerate(NAMES):
        details['transition_'+name] = transitions[:, j]
        details['reject_transition_low_'+name] = low_fail[:, j]
        details['reject_transition_high_'+name] = high_fail[:, j]
    return pd.DataFrame(details)


def _mapped_control(plan, inputs, frozen):
    donor = inputs.train.iloc[plan.donor_endpoint_id.to_numpy(int)][list(PRIMITIVES)].to_numpy(float)
    tensor = torch.as_tensor(donor, dtype=torch.float32, device=frozen.device)
    scaled = (tensor-frozen.mapping.full_minimum[:len(PRIMITIVES)])/frozen.mapping.full_span[:len(PRIMITIVES)]
    with torch.no_grad():
        _, mapped = frozen.mapping(scaled)
        premap = scaled*frozen.mapping.full_span[:len(PRIMITIVES)]+frozen.mapping.full_minimum[:len(PRIMITIVES)]
    return donor, scaled.detach().cpu().numpy(), premap.detach().cpu().numpy(), mapped.detach().cpu().numpy()


def _ledger_row(plan_row, control, control_diagnostic, donor_original, control_scaled,
                control_premap, noise_seed, attempt_index, noise, gan=None,
                gan_scaled=None, gan_premap=None, gan_diagnostic=None, accepted_sequence=None):
    row = {'plan_'+str(name): value for name, value in plan_row.items()}
    row.update(slot_id=plan_row['slot_id'], requested_cluster=int(plan_row['requested_cluster']),
        context_id=int(plan_row['context_id']), donor_endpoint_id=int(plan_row['donor_endpoint_id']),
        context_native_cluster=int(plan_row['context_native_cluster']),
        attempted=gan is not None, generator_attempted=gan is not None,
        attempt_index=attempt_index, noise_seed=str(noise_seed), noise_index=attempt_index if gan is not None else None,
        accepted_sequence=accepted_sequence, control_passed=bool(control_diagnostic['passed']),
        gan_passed=bool(gan_diagnostic['passed']) if gan_diagnostic is not None else None,
        pair_accepted=bool(gan_diagnostic['passed'] and control_diagnostic['passed']) if gan_diagnostic is not None else False,
        static_control_rejection=gan is None)
    for name, value in control_diagnostic.items():
        row['control_'+name] = value
    if gan_diagnostic is not None:
        for name, value in gan_diagnostic.items():
            row['gan_'+name] = value
    for index, name in enumerate(NAMES):
        row['control_actual_'+name] = float(control[index])
        row['gan_actual_'+name] = float(gan[index]) if gan is not None else np.nan
    for index, name in enumerate(PRIMITIVES):
        row['donor_original_'+name] = float(donor_original[index])
        row['control_scaled_'+name] = float(control_scaled[index])
        row['control_premap_'+name] = float(control_premap[index])
        row['control_mapping_change_'+name] = float(control[index]-donor_original[index])
        row['gan_scaled_'+name] = float(gan_scaled[index]) if gan_scaled is not None else np.nan
        row['gan_premap_'+name] = float(gan_premap[index]) if gan_premap is not None else np.nan
    for j in range(len(noise) if noise is not None else 0):
        row[f'noise_{j}'] = float(noise[j])
    return row


def _begin_generation(folder, plan, inputs, frozen, noise_bank, fold, seed, plan_source_path):
    """Freeze bounds, complete noise bank and plan before either mapping forward."""
    folder = Path(folder)
    assert not folder.exists(), f'Refusing to overwrite {folder}'
    folder.mkdir(parents=True)
    dump_json(folder / 'transition_envelope.json', inputs.envelope)
    plan.to_csv(folder / 'resolved_slot_plan.csv', index=False)
    np.savez_compressed(folder / 'slot_noise_bank.npz', noise=noise_bank)
    receipt = dict(fold=fold, seed=int(seed), preflight=preflight(plan, inputs, frozen),
        plan_source_path=str(Path(plan_source_path).resolve()), plan_source_sha256=file_sha(plan_source_path),
        resolved_plan_sha256=file_sha(folder / 'resolved_slot_plan.csv'),
        transition_envelope_file_sha256=file_sha(folder / 'transition_envelope.json'),
        transition_envelope_content_sha256=canonical_sha(inputs.envelope),
        noise_bank_file_sha256=file_sha(folder / 'slot_noise_bank.npz'), noise_bank_array_sha256=array_sha(noise_bank),
        source_module_sha256=file_sha(__file__),
        numeric_source_scope='training prefix only',
        before_generator_or_mapping_forward=True)
    dump_json(folder / 'pre_forward_integrity.json', receipt)
    return receipt


def generate_paired_set(plan, inputs, frozen, fold, seed, *, output_folder, plan_source_path):
    """Explicit generation entry point; both arms accept the exact same slots."""
    plan = validate_plan(plan, inputs)
    frozen.assert_unchanged()
    noise_bank, noise_seeds = make_slot_noise_bank(plan, fold, seed, frozen.config['noise_dim'])
    pre_forward = _begin_generation(output_folder, plan, inputs, frozen, noise_bank, fold, seed, plan_source_path)
    donor, control_scaled, control_premap, control_raw = _mapped_control(plan, inputs, frozen)
    requested, context_ids = plan.requested_cluster.to_numpy(int), plan.context_id.to_numpy(int)
    control_diag = candidate_diagnostics(control_raw, requested, context_ids, inputs, frozen.config['pm_maximum'])
    accepted = np.zeros(len(plan), bool)
    accepted_gan = np.full((len(plan), len(NAMES)), np.nan, dtype=np.float32)
    accepted_attempt = np.full(len(plan), -1, int)
    accepted_sequence = np.full(len(plan), -1, int)
    attempts = np.zeros(len(plan), int)
    ledger = []
    sequence = 0
    for i in np.flatnonzero(~control_diag.passed.to_numpy(bool)):
        ledger.append(_ledger_row(plan.iloc[i].to_dict(), control_raw[i], control_diag.iloc[i].to_dict(),
            donor[i], control_scaled[i], control_premap[i], noise_seeds[i], -1, None))
    position = {int(endpoint): j for j, endpoint in enumerate(inputs.endpoint_ids)}
    for attempt in range(ATTEMPTS):
        pending = np.flatnonzero(control_diag.passed.to_numpy(bool) & ~accepted)
        if not len(pending):
            break
        # Noise is preallocated by slot, so accepted slots cannot shift streams.
        for indices in np.array_split(pending, max(1, int(np.ceil(len(pending)/512)))):
            positions = np.array([position[int(context_ids[i])] for i in indices], dtype=int)
            c = torch.as_tensor(inputs.context[positions], dtype=torch.float32, device=frozen.device)
            z = torch.as_tensor(noise_bank[indices, attempt], dtype=torch.float32, device=frozen.device)
            labels = torch.as_tensor(requested[indices], dtype=torch.long, device=frozen.device)
            with torch.no_grad():
                scaled = frozen.generator(c, z, labels)
                premap = scaled*frozen.mapping.full_span[:len(PRIMITIVES)]+frozen.mapping.full_minimum[:len(PRIMITIVES)]
                _, raw = frozen.mapping(scaled)
            scaled, premap, raw = (v.detach().cpu().numpy() for v in (scaled, premap, raw))
            diag = candidate_diagnostics(raw, requested[indices], context_ids[indices], inputs, frozen.config['pm_maximum'])
            for local, i in enumerate(indices):
                attempts[i] += 1
                pair_good = bool(diag.passed.iloc[local])
                if pair_good:
                    accepted[i], accepted_gan[i], accepted_attempt[i] = True, raw[local], attempt
                    accepted_sequence[i] = sequence
                    sequence += 1
                ledger.append(_ledger_row(plan.iloc[i].to_dict(), control_raw[i], control_diag.iloc[i].to_dict(),
                    donor[i], control_scaled[i], control_premap[i], noise_seeds[i], attempt,
                    noise_bank[i, attempt], raw[local], scaled[local], premap[local],
                    diag.iloc[local].to_dict(), int(accepted_sequence[i]) if pair_good else None))
    selected = np.flatnonzero(accepted)
    frames = {}
    for arm, raw in [('context_gan', accepted_gan[selected]), ('context_donor', control_raw[selected])]:
        f = pd.DataFrame(raw, columns=NAMES)
        f['context_id'] = context_ids[selected]
        f['requested_cluster'] = requested[selected]
        f['assigned_cluster'] = requested[selected]
        f['slot_id'] = selected.astype(int)
        f['plan_slot_id'] = plan.slot_id.iloc[selected].to_numpy()
        f['donor_endpoint_id'] = plan.donor_endpoint_id.iloc[selected].to_numpy(int)
        f['context_native_cluster'] = plan.context_native_cluster.iloc[selected].to_numpy(int)
        f['accepted_attempt'] = accepted_attempt[selected]
        f['accepted_sequence'] = accepted_sequence[selected]
        f['synthetic_weight'] = .25
        frames[arm] = f
    slot_summary = plan.copy()
    slot_summary['control_passed'] = control_diag.passed.to_numpy(bool)
    slot_summary['G_candidates_evaluated'] = attempts
    slot_summary['pair_accepted'] = accepted
    slot_summary['accepted_attempt'] = accepted_attempt
    slot_summary['accepted_sequence'] = accepted_sequence
    slot_summary['noise_seed'] = [str(v) for v in noise_seeds]
    slot_summary['noise_bank_row_sha256'] = [array_sha(noise_bank[i]) for i in range(len(plan))]
    completion = pd.DataFrame(dict(cluster=np.arange(len(inputs.quotas)), requested=inputs.quotas,
        accepted=np.bincount(requested[selected], minlength=len(inputs.quotas))))
    quality = {arm: joint.accepted_physics(frame, inputs.train, int(inputs.quotas.sum())) for arm, frame in frames.items()}
    coverage = {}
    for arm, frame in frames.items():
        lag = inputs.train.PM25.to_numpy(float)[frame.context_id.to_numpy(int)-1]
        delta = frame.PM25.to_numpy(float)-lag
        coverage[arm] = dict(n_rows=len(frame), positive_delta_rows=int((delta > 0).sum()),
            positive_delta_synthetic_weight_mass=.25*int((delta > 0).sum()),
            highlag_gt75_delta_gt100_rows=int(((lag > 75) & (delta > 100)).sum()),
            n_distinct_contexts=int(frame.context_id.nunique()),
            maximum_positive_delta=float(delta[delta > 0].max()) if (delta > 0).any() else None,
            unchanged_independent_real_events=0)
    quota_complete = bool(accepted.all())
    pair_qualified = bool(quota_complete and all(value['passed'] for value in quality.values()))
    frozen.assert_unchanged()
    metadata = dict(fold=fold, seed=int(seed), target_total=len(plan), accepted_pairs=int(accepted.sum()),
        requested_total=len(plan), n_accepted_pair=int(accepted.sum()), paired_qualified=pair_qualified,
        quota_complete=quota_complete, both_new_arms_qualified=pair_qualified,
        either_pool_failure_blocks_both_downstream_fits=True,
        quotas=inputs.quotas.tolist(), synthetic_per_row_weight=.25,
        target_synthetic_weight_mass=.25*len(plan), accepted_synthetic_weight_mass=.25*int(accepted.sum()),
        attempts_per_slot_cap=ATTEMPTS, generator_candidates_evaluated=int(attempts.sum()),
        static_control_rejection_slots=int((~control_diag.passed.to_numpy(bool)).sum()),
        context_switched_after_G_evaluation=False, donor_switched_after_G_evaluation=False,
        whole_pool_reseed_or_reselection=False, noise_version=NOISE_VERSION,
        noise_bank_sha256=array_sha(noise_bank), noise_shape=list(noise_bank.shape),
        control_precision_policy='original18 float64 retained in ledger; both arms frozen float32 mapping/domain/PM transform',
        donor_changes_are_disclosed=True, actual_GAN_derived_values_never_repaired=True,
        transition_envelope_sha256=canonical_sha(inputs.envelope),
        plan_sha256=pre_forward['plan_source_sha256'],
        pre_forward_integrity_sha256=file_sha(Path(output_folder) / 'pre_forward_integrity.json'),
        statistical_transition_envelope_not_new_physical_law=True,
        checkpoint=frozen.receipt, input_receipt=inputs.receipt,
        accepted_cross_AP_slots=int(plan.context_cross_AP.to_numpy(bool)[selected].sum()),
        accepted_native_context_slots=int((~plan.context_cross_AP.to_numpy(bool)[selected]).sum()),
        coverage=coverage, quality=quality, new_GAN_fits=0, new_predictor_fits=0)
    assert set(SUMMARY_METADATA_KEYS) <= set(metadata)
    return dict(frames=frames, attempts=pd.DataFrame(ledger), slots=slot_summary,
                completion=completion, metadata=metadata, envelope=inputs.envelope,
                noise_bank=noise_bank, resolved_plan=plan, pre_forward_receipt=pre_forward)


def save_generation(result, folder):
    """Save a completed or explicitly failed pair; never overwrite old files."""
    folder = Path(folder)
    assert folder.is_dir() and (folder / 'pre_forward_integrity.json').is_file()
    pre = result['pre_forward_receipt']
    assert file_sha(folder / 'transition_envelope.json') == pre['transition_envelope_file_sha256']
    assert file_sha(folder / 'resolved_slot_plan.csv') == pre['resolved_plan_sha256']
    assert file_sha(folder / 'slot_noise_bank.npz') == pre['noise_bank_file_sha256']
    assert file_sha(pre['plan_source_path']) == pre['plan_source_sha256']
    assert file_sha(__file__) == pre['source_module_sha256']
    for arm, frame in result['frames'].items():
        destination = folder / arm
        assert not destination.exists(), f'Refusing to overwrite {destination}'
        destination.mkdir()
        frame.to_csv(destination / 'generated.csv', index=False)
    gan, donor = (result['frames'][arm] for arm in ('context_gan', 'context_donor'))
    for column in ('context_id', 'slot_id', 'requested_cluster', 'assigned_cluster', 'plan_slot_id'):
        np.testing.assert_array_equal(gan[column], donor[column])
    np.savez_compressed(folder / 'paired_accepted_arrays.npz',
        gan_full21=gan[list(NAMES)].to_numpy(np.float32), donor_full21=donor[list(NAMES)].to_numpy(np.float32),
        context_id=gan.context_id.to_numpy(int), slot_id=gan.slot_id.to_numpy(int),
        target_AP=gan.requested_cluster.to_numpy(int), plan_slot_id=gan.plan_slot_id.to_numpy(str),
        donor_endpoint_id=gan.donor_endpoint_id.to_numpy(int))
    result['attempts'].to_csv(folder / 'all_candidate_attempts.csv', index=False)
    result['slots'].to_csv(folder / 'slot_summary.csv', index=False)
    result['completion'].to_csv(folder / 'quota_completion.csv', index=False)
    dump_json(folder / 'paired_quality.json', result['metadata'])
    # Round-trip restore of both endpoint matrices is mandatory before fitting.
    for arm, expected in [('context_gan', gan), ('context_donor', donor)]:
        restored = pd.read_csv(folder / arm / 'generated.csv', float_precision='round_trip')
        np.testing.assert_array_equal(restored[list(NAMES)].to_numpy(np.float32), expected[list(NAMES)].to_numpy(np.float32))
        np.testing.assert_array_equal(restored.context_id.to_numpy(int), expected.context_id.to_numpy(int))
        np.testing.assert_array_equal(restored.slot_id.to_numpy(int), expected.slot_id.to_numpy(int))
    dump_json(folder / 'generated_output_hashes.json', {str(p.relative_to(folder)): file_sha(p) for p in folder.rglob('*') if p.is_file()})
