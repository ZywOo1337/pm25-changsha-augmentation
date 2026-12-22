"""V2 screened, predeclared primary/native chains using the nine frozen GANs.

The v1 files and results are never modified. V2 explicitly permits a second
predeclared native context after the first candidate fails; the first jointly
accepted endpoint fixes both arms. No whole-pool retry or extra context exists.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import torch
import context_expansion_generation_20261016 as base

ATTEMPTS = 64
NOISE_VERSION = 'context_expansion_screened_20261016/v2/two-stage-independent-noise'
NAMES, PRIMITIVES = base.NAMES, base.PRIMITIVES
SUMMARY_METADATA_KEYS = (*base.SUMMARY_METADATA_KEYS, 'accepted_primary_slots', 'accepted_fallback_slots')
load_frozen_generator = base.load_frozen_generator
prepare_generation_inputs = base.prepare_generation_inputs
file_sha, dump_json, array_sha, canonical_sha = base.file_sha, base.dump_json, base.array_sha, base.canonical_sha


def normalize_chain(primary, chain, inputs):
    primary = base.validate_plan(primary, inputs)
    assert 'candidate_stage' in chain and len(chain) == 2*len(primary)
    stages = []
    for stage in (0, 1):
        selected = chain.loc[chain.candidate_stage.eq(stage)].copy()
        assert len(selected) == len(primary) and selected.slot_id.is_unique
        selected = selected.set_index('slot_id').loc[primary.slot_id].reset_index()
        selected = base.validate_plan(selected, inputs)
        np.testing.assert_array_equal(selected.slot_id, primary.slot_id)
        np.testing.assert_array_equal(selected.requested_cluster, primary.requested_cluster)
        np.testing.assert_array_equal(selected.donor_endpoint_id, primary.donor_endpoint_id)
        assert selected.candidate_stage.eq(stage).all()
        if 'maximum_noise_attempts_per_candidate' in selected:
            assert selected.maximum_noise_attempts_per_candidate.eq(ATTEMPTS).all()
        for flag in ('predeclared_native_fallback_allowed', 'unplanned_context_or_donor_change_forbidden'):
            if flag in selected:
                assert selected[flag].all()
        if stage == 0:
            np.testing.assert_array_equal(selected.context_id, primary.context_id)
        else:
            np.testing.assert_array_equal(selected.context_id, selected.donor_endpoint_id)
            assert (selected.context_native_cluster == selected.requested_cluster).all()
        if 'candidate_id' not in selected:
            selected['candidate_id'] = selected.slot_id.astype(str)+f':stage{stage}'
        selected['stage_name'] = 'primary' if stage == 0 else 'native_fallback'
        stages.append(selected)
    normalized = pd.concat(stages, ignore_index=True)
    assert normalized.candidate_id.is_unique
    return primary, stages, normalized


def preflight(primary, chain, inputs, frozen):
    primary, stages, normalized = normalize_chain(primary, chain, inputs)
    frozen.assert_unchanged()
    return dict(verified=True, new_fits=0, generator_forward_calls=0, mapping_forward_calls=0,
        generated_candidates=0, slots=len(primary), chain_rows=len(normalized),
        target_total=int(inputs.quotas.sum()), quotas=inputs.quotas.tolist(),
        primary_cross_AP_slots=int(stages[0].context_cross_AP.sum()),
        primary_static_pass=int(stages[0].static_control_passed.sum()) if 'static_control_passed' in stages[0] else None,
        fallback_static_pass=int(stages[1].static_control_passed.sum()) if 'static_control_passed' in stages[1] else None,
        attempts_per_candidate=64, maximum_candidates_per_slot=2,
        no_third_candidate=True, first_jointly_accepted_predeclared_candidate=True,
        no_pool_or_outer_driven_reordering=True, checkpoint=frozen.receipt,
        input_receipt=inputs.receipt, transition_envelope_sha256=canonical_sha(inputs.envelope))


def candidate_noise_seed(fold, seed, slot_id, stage):
    key = f'{NOISE_VERSION}|{fold}|{int(seed)}|{str(slot_id)}|stage{int(stage)}'
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little') % (2**63-1)


def make_noise_bank(primary, fold, seed, noise_dim):
    bank = np.empty((len(primary), 2, ATTEMPTS, noise_dim), dtype=np.float32)
    seeds = []
    for i, slot in enumerate(primary.slot_id):
        values = []
        for stage in (0, 1):
            derived = candidate_noise_seed(fold, seed, slot, stage)
            generator = torch.Generator(device='cpu').manual_seed(derived)
            bank[i, stage] = torch.randn(ATTEMPTS, noise_dim, generator=generator, dtype=torch.float32).numpy()
            values.append(derived)
        seeds.append(values)
    return bank, seeds


def begin(folder, primary, chain, inputs, frozen, bank, fold, seed, primary_path, chain_path):
    folder = Path(folder)
    assert not folder.exists(), f'Refusing to overwrite {folder}'
    folder.mkdir(parents=True)
    dump_json(folder / 'transition_envelope.json', inputs.envelope)
    primary.to_csv(folder / 'primary_slot_plan_before_forward.csv', index=False)
    chain.to_csv(folder / 'candidate_chain_before_forward.csv', index=False)
    np.savez_compressed(folder / 'candidate_noise_bank.npz', noise=bank)
    receipt = dict(fold=fold, seed=int(seed),
        primary_source_path=str(Path(primary_path).resolve()), primary_source_sha256=file_sha(primary_path),
        chain_source_path=str(Path(chain_path).resolve()), chain_source_sha256=file_sha(chain_path),
        frozen_primary_sha256=file_sha(folder / 'primary_slot_plan_before_forward.csv'),
        frozen_chain_sha256=file_sha(folder / 'candidate_chain_before_forward.csv'),
        transition_envelope_file_sha256=file_sha(folder / 'transition_envelope.json'),
        transition_envelope_content_sha256=canonical_sha(inputs.envelope),
        noise_bank_file_sha256=file_sha(folder / 'candidate_noise_bank.npz'), noise_bank_array_sha256=array_sha(bank),
        module_sha256=file_sha(__file__), v1_helper_sha256=file_sha(base.__file__),
        before_generator_or_mapping_forward=True, checkpoint=frozen.receipt, input_receipt=inputs.receipt,
        native_fallback_is_predeclared_version2_not_v1=True)
    dump_json(folder / 'pre_forward_integrity.json', receipt)
    return receipt


def generate_paired_set(primary, chain, inputs, frozen, fold, seed, *, output_folder, primary_path, chain_path):
    primary, stages, chain = normalize_chain(primary, chain, inputs)
    frozen.assert_unchanged()
    bank, noise_seeds = make_noise_bank(primary, fold, seed, frozen.config['noise_dim'])
    pre = begin(output_folder, primary, chain, inputs, frozen, bank, fold, seed, primary_path, chain_path)
    donor, control_scaled, control_premap, control_raw = base._mapped_control(primary, inputs, frozen)
    requested = primary.requested_cluster.to_numpy(int)
    diagnostics = [base.candidate_diagnostics(control_raw, requested, stage.context_id.to_numpy(int),
        inputs, frozen.config['pm_maximum']) for stage in stages]
    for stage, diagnostic in zip(stages, diagnostics):
        if 'static_control_passed' in stage:
            np.testing.assert_array_equal(stage.static_control_passed.to_numpy(bool), diagnostic.passed.to_numpy(bool))
    accepted = np.zeros(len(primary), bool)
    accepted_gan = np.full((len(primary), len(NAMES)), np.nan, np.float32)
    accepted_stage, accepted_attempt, accepted_sequence = (np.full(len(primary), -1, int) for _ in range(3))
    attempted = np.zeros((len(primary), 2), int)
    stage_entered = np.zeros((len(primary), 2), bool)
    ledger, sequence = [], 0
    lookup = {int(value): i for i, value in enumerate(inputs.endpoint_ids)}
    for stage_index in (0, 1):
        stage, control_diag = stages[stage_index], diagnostics[stage_index]
        active = ~accepted
        stage_entered[active, stage_index] = True
        static_failed = np.flatnonzero(active & ~control_diag.passed.to_numpy(bool))
        for i in static_failed:
            row = base._ledger_row(stage.iloc[i].to_dict(), control_raw[i], control_diag.iloc[i].to_dict(),
                donor[i], control_scaled[i], control_premap[i], noise_seeds[i][stage_index], -1, None)
            row.update(candidate_stage=stage_index, candidate_id=str(stage.candidate_id.iloc[i]),
                       stage_name=stage.stage_name.iloc[i], slot_index=int(i))
            ledger.append(row)
        for attempt in range(ATTEMPTS):
            pending = np.flatnonzero(active & control_diag.passed.to_numpy(bool) & ~accepted)
            if not len(pending):
                break
            for indices in np.array_split(pending, max(1, int(np.ceil(len(pending)/512)))):
                context_ids = stage.context_id.to_numpy(int)[indices]
                positions = np.array([lookup[int(value)] for value in context_ids], int)
                c = torch.as_tensor(inputs.context[positions], dtype=torch.float32, device=frozen.device)
                z = torch.as_tensor(bank[indices, stage_index, attempt], dtype=torch.float32, device=frozen.device)
                labels = torch.as_tensor(requested[indices], dtype=torch.long, device=frozen.device)
                with torch.no_grad():
                    scaled = frozen.generator(c, z, labels)
                    premap = scaled*frozen.mapping.full_span[:len(PRIMITIVES)]+frozen.mapping.full_minimum[:len(PRIMITIVES)]
                    _, raw = frozen.mapping(scaled)
                scaled, premap, raw = (value.detach().cpu().numpy() for value in (scaled, premap, raw))
                diag = base.candidate_diagnostics(raw, requested[indices], context_ids, inputs, frozen.config['pm_maximum'])
                for local, i in enumerate(indices):
                    attempted[i, stage_index] += 1
                    good = bool(diag.passed.iloc[local])
                    if good:
                        accepted[i], accepted_gan[i] = True, raw[local]
                        accepted_stage[i], accepted_attempt[i], accepted_sequence[i] = stage_index, attempt, sequence
                        sequence += 1
                    row = base._ledger_row(stage.iloc[i].to_dict(), control_raw[i], control_diag.iloc[i].to_dict(),
                        donor[i], control_scaled[i], control_premap[i], noise_seeds[i][stage_index], attempt,
                        bank[i, stage_index, attempt], raw[local], scaled[local], premap[local],
                        diag.iloc[local].to_dict(), int(accepted_sequence[i]) if good else None)
                    row.update(candidate_stage=stage_index, candidate_id=str(stage.candidate_id.iloc[i]),
                               stage_name=stage.stage_name.iloc[i], slot_index=int(i))
                    ledger.append(row)
    selected = np.flatnonzero(accepted)
    actual_context = np.array([int(stages[int(accepted_stage[i])].context_id.iloc[i]) for i in selected], int)
    actual_native = np.array([int(stages[int(accepted_stage[i])].context_native_cluster.iloc[i]) for i in selected], int)
    frames = {}
    for arm, values in [('context_gan', accepted_gan[selected]), ('context_donor', control_raw[selected])]:
        frame = pd.DataFrame(values, columns=NAMES)
        frame['context_id'], frame['slot_id'] = actual_context, selected.astype(int)
        frame['plan_slot_id'] = primary.slot_id.iloc[selected].to_numpy()
        frame['requested_cluster'], frame['assigned_cluster'] = requested[selected], requested[selected]
        frame['donor_endpoint_id'] = primary.donor_endpoint_id.iloc[selected].to_numpy(int)
        frame['context_native_cluster'] = actual_native
        frame['accepted_stage'], frame['accepted_attempt'] = accepted_stage[selected], accepted_attempt[selected]
        frame['accepted_sequence'] = accepted_sequence[selected]
        frame['candidate_id'] = [str(stages[int(accepted_stage[i])].candidate_id.iloc[i]) for i in selected]
        frame['synthetic_weight'] = .25
        frames[arm] = frame
    slots = primary.copy()
    slots['primary_control_passed'], slots['fallback_control_passed'] = diagnostics[0].passed, diagnostics[1].passed
    for stage_index in (0, 1):
        slots[f'stage{stage_index}_entered'] = stage_entered[:, stage_index]
        slots[f'stage{stage_index}_G_candidates_evaluated'] = attempted[:, stage_index]
        slots[f'stage{stage_index}_noise_seed'] = [str(value[stage_index]) for value in noise_seeds]
    slots['pair_accepted'], slots['accepted_stage'], slots['accepted_attempt'] = accepted, accepted_stage, accepted_attempt
    slots['accepted_sequence'] = accepted_sequence
    slots['actual_accepted_context_id'] = -1
    slots.loc[selected, 'actual_accepted_context_id'] = actual_context
    slots['actual_accepted_context_native_AP'] = -1
    slots.loc[selected, 'actual_accepted_context_native_AP'] = actual_native
    completion = pd.DataFrame(dict(cluster=np.arange(len(inputs.quotas)), requested=inputs.quotas,
        accepted=np.bincount(requested[selected], minlength=len(inputs.quotas))))
    quality = {arm: base.joint.accepted_physics(frame, inputs.train, int(inputs.quotas.sum())) for arm, frame in frames.items()}
    qualified = bool(accepted.all() and all(value['passed'] for value in quality.values()))
    coverage = {}
    for arm, frame in frames.items():
        lag = inputs.train.PM25.to_numpy(float)[frame.context_id.to_numpy(int)-1]
        delta = frame.PM25.to_numpy(float)-lag
        coverage[arm] = dict(n_rows=len(frame), positive_delta_rows=int((delta > 0).sum()),
            positive_delta_synthetic_weight_mass=.25*int((delta > 0).sum()),
            highlag_gt75_delta_gt100_rows=int(((lag > 75) & (delta > 100)).sum()),
            distinct_contexts=int(frame.context_id.nunique()), new_independent_real_events=0)
    metadata = dict(version='v2_screened', fold=fold, seed=int(seed),
        paired_qualified=qualified, requested_total=len(primary), n_accepted_pair=int(accepted.sum()), quota_complete=bool(accepted.all()),
        quality=quality, coverage=coverage, generator_candidates_evaluated=int(attempted.sum()),
        static_control_rejection_slots=int(sum((stage_entered[:, j] & ~diagnostics[j].passed.to_numpy(bool)).sum() for j in (0, 1))),
        accepted_cross_AP_slots=int((actual_native != requested[selected]).sum()),
        accepted_primary_slots=int((accepted_stage == 0).sum()), accepted_fallback_slots=int((accepted_stage == 1).sum()),
        accepted_native_context_slots=int((actual_native == requested[selected]).sum()),
        plan_sha256=pre['primary_source_sha256'], candidate_chain_sha256=pre['chain_source_sha256'],
        noise_bank_sha256=array_sha(bank), noise_bank_shape=list(bank.shape), noise_version=NOISE_VERSION,
        per_candidate_attempt_cap=64, maximum_candidates_per_slot=2, first_joint_success=True,
        predeclared_native_fallback_may_follow_primary_G_rejection=True,
        no_unplanned_context_or_donor_switch=True, no_pool_or_outer_driven_reordering=True,
        failed_quota_or_either_pool_blocks_both_new_arms=True,
        generated_per_row_weight=.25, target_generated_weight=.25*len(primary),
        accepted_generated_weight=.25*int(accepted.sum()), positive_rise_mass_may_differ=True,
        original_AP_quota_and_physics_thresholds_unchanged=True,
        control_mapping_change_disclosed=True, actual_GAN_values_not_repaired=True,
        no_new_closed_physical_law=True, no_new_independent_real_events=True,
        checkpoint=frozen.receipt, input_receipt=inputs.receipt,
        pre_forward_integrity_sha256=file_sha(Path(output_folder) / 'pre_forward_integrity.json'),
        new_GAN_fits=0, new_predictor_fits=0)
    assert set(SUMMARY_METADATA_KEYS) <= set(metadata)
    frozen.assert_unchanged()
    return dict(frames=frames, slots=slots, attempts=pd.DataFrame(ledger), completion=completion,
                metadata=metadata, pre_forward_receipt=pre)


def save_generation(result, folder):
    folder = Path(folder)
    pre = result['pre_forward_receipt']
    for filename, key in [('primary_slot_plan_before_forward.csv', 'frozen_primary_sha256'),
                          ('candidate_chain_before_forward.csv', 'frozen_chain_sha256'),
                          ('transition_envelope.json', 'transition_envelope_file_sha256'),
                          ('candidate_noise_bank.npz', 'noise_bank_file_sha256')]:
        assert file_sha(folder / filename) == pre[key]
    assert file_sha(pre['primary_source_path']) == pre['primary_source_sha256']
    assert file_sha(pre['chain_source_path']) == pre['chain_source_sha256']
    assert file_sha(__file__) == pre['module_sha256'] and file_sha(base.__file__) == pre['v1_helper_sha256']
    for arm, frame in result['frames'].items():
        target = folder / arm
        assert not target.exists()
        target.mkdir()
        frame.to_csv(target / 'generated.csv', index=False)
    gan, donor = (result['frames'][arm] for arm in ('context_gan', 'context_donor'))
    for column in ('context_id', 'slot_id', 'plan_slot_id', 'requested_cluster', 'assigned_cluster', 'accepted_stage'):
        np.testing.assert_array_equal(gan[column], donor[column])
    np.savez_compressed(folder / 'paired_accepted_arrays.npz', gan_full21=gan[list(NAMES)].to_numpy(np.float32),
        donor_full21=donor[list(NAMES)].to_numpy(np.float32), context_id=gan.context_id.to_numpy(int),
        slot_id=gan.slot_id.to_numpy(int), target_AP=gan.requested_cluster.to_numpy(int),
        plan_slot_id=gan.plan_slot_id.to_numpy(str), donor_endpoint_id=gan.donor_endpoint_id.to_numpy(int),
        accepted_stage=gan.accepted_stage.to_numpy(int), accepted_attempt=gan.accepted_attempt.to_numpy(int))
    result['attempts'].to_csv(folder / 'all_candidate_attempts.csv', index=False)
    result['slots'].to_csv(folder / 'slot_summary.csv', index=False)
    result['completion'].to_csv(folder / 'quota_completion.csv', index=False)
    result['slots'].to_csv(folder / 'accepted_slot_resolution.csv', index=False)
    dump_json(folder / 'paired_quality.json', result['metadata'])
    for arm, frame in result['frames'].items():
        restored = pd.read_csv(folder / arm / 'generated.csv', float_precision='round_trip')
        np.testing.assert_array_equal(restored[list(NAMES)].to_numpy(np.float32), frame[list(NAMES)].to_numpy(np.float32))
        for key in ('context_id', 'slot_id', 'accepted_stage'):
            np.testing.assert_array_equal(restored[key].to_numpy(int), frame[key].to_numpy(int))
    dump_json(folder / 'generated_output_hashes.json', {str(p.relative_to(folder)): file_sha(p) for p in folder.rglob('*') if p.is_file()})
