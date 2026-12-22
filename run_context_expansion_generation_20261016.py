"""Nine frozen-GAN paired context expansions; explicit --run is required.

--preflight restores weights and verifies training-only plans, minmax contexts,
transition envelopes and quotas without evaluating G or the mapping and without
creating OUT. A completed generation stage may contain qualified or failed pairs;
the completion flag never means that generation quality passed.
"""
from pathlib import Path
import argparse
import ast
import json
import shutil
import time
import run_high_concentration_optimization as previous  # sklearn before torch
import context_plan_20261016 as planning
import context_expansion_generation_20261016 as generation
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/context_expansion_20261016'
FOLDS = ('main', 'historical_2020', 'historical_2021')
SEEDS = (42, 2026, 3407)
SOURCES = {}


def track(path):
    path = Path(path).resolve()
    digest = generation.file_sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest, path
    SOURCES[str(path)] = digest
    return path


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def assert_sources_unchanged():
    assert all(generation.file_sha(path) == digest for path, digest in SOURCES.items())


def protocol(plan_root, manifest):
    return dict(client_date='2026-10-16', version='context_expansion_v1_corrected_RH',
        plan_root=str(plan_root), plan_manifest_sha256=generation.file_sha(plan_root / 'context_plan_manifest.json'),
        folds=planning.FOLDS, seeds=SEEDS, fixed_generator='class_and_moments/epoch_100',
        GANs_retrained=False, AP_or_scaler_refitted=False, new_predictor_fits=0,
        slot='one preplanned donor and one primary history; native fallback only if fixed in plan',
        cross_AP_condition_combination_is_an_extra_assumption=True,
        after_G_candidate_context_or_donor_switch=False, candidate_queue_is_diagnostic_only=True,
        attempts_per_slot=generation.ATTEMPTS,
        noise='independent fixed CPU torch float32 64x8 bank per fold/seed/original textual slot_id',
        noise_seed_formula='first8 little-endian SHA256(version|fold|seed|slot_id) modulo (2**63-1)',
        noise_version=generation.NOISE_VERSION,
        context_scaling='exact original float64 fold minmax then float32 7x18; never planning zscore',
        control_mapping='donor original physical18->float32->same frozen mapping; raw donor retained; mapping changes disclosed',
        same_row_acceptance='finite, domain, original PM cap, AP target agreement, original identity tolerances, frozen transition envelope',
        transition=dict(reference='eligible real training current-minus-past1',
            PM='log1p(current)-log1p(past1)', other20='raw differences including WS/DI/RI_proxy',
            bounds='each variable min/max, no absolute PM delta bound',
            tolerance='max(1e-6,1e-6*max(abs(lo),abs(hi),hi-lo))',
            no_new_closed_physical_law=True),
        joint_acceptance=True, control_static_rejection='G attempted=false; no fake rejected G candidate',
        original_global_physics_gate_unchanged=True,
        quota_or_either_pool_failure='both new arms unqualified; neither may be fitted',
        fixed_original_N_AP_quotas=True, generated_per_row_weight=.25,
        effective_positive_rise_mask_mass_may_differ=True, no_renormalization=True,
        CSV_precision='FULL_NAMES restored float32 and compared exactly with accepted NPZ before fitting',
        accepted_NPZ_keys=['gan_full21', 'donor_full21', 'context_id', 'slot_id', 'target_AP', 'plan_slot_id', 'donor_endpoint_id'],
        numeric_slot_id='zero-based frozen primary plan row; original textual id preserved as plan_slot_id',
        outputs='generation/fold_F/seed_S/{context_gan,context_donor}/generated.csv',
        no_outer_or_test_numeric_target_read=True, no_new_independent_real_events=True,
        completion_is_not_quality_success=True, maximum_seed_pair_attempts=9,
        no_outer_method_selection=True, existing_validation_is_exploratory=True,
        plan_manifest_training_only=manifest['no_outer_or_test_numeric_targets_read'])


def prepare_all(plan_root, device='cpu'):
    plan_root = Path(plan_root).resolve()
    assert set(('paired_qualified', 'requested_total', 'n_accepted_pair', 'quota_complete', 'quality',
        'generator_candidates_evaluated', 'static_control_rejection_slots', 'accepted_cross_AP_slots',
        'plan_sha256', 'noise_bank_sha256')) <= set(generation.SUMMARY_METADATA_KEYS)
    assert plan_root.name == 'v1_corrected_RH', 'Invalid older draft plans must not be used'
    manifest = js(plan_root / 'context_plan_manifest.json')
    assert manifest['completed'] and manifest['new_generated_rows'] == 0 and manifest['new_fits'] == 0
    assert manifest['no_outer_or_test_numeric_targets_read'] and manifest['all_source_files_unchanged']
    for source, digest in manifest['source_sha256'].items():
        assert generation.file_sha(track(source)) == digest
    for relative, digest in manifest['output_sha256'].items():
        assert generation.file_sha(track(plan_root / relative)) == digest
    prepared, preflight_rows = [], []
    for fold in FOLDS:
        bundle = planning.load_training_contexts(fold)
        for source, digest in bundle['source_sha256'].items():
            assert generation.file_sha(track(source)) == digest
        source_folder = planning.OLD / f'fold_{fold}'
        centers = csv(source_folder / 'cluster_centers.csv')
        inventory = csv(source_folder / 'eligible_training_clusters.csv')
        for seed in SEEDS:
            checkpoint = track(source_folder / f'seed_{seed}/class_and_moments/checkpoints/epoch_100.pt')
            frozen = generation.load_frozen_generator(checkpoint, device=device)
            inputs = generation.prepare_generation_inputs(bundle['data'], bundle['preprocessing'], inventory,
                bundle['quotas'], centers, frozen)
            np.testing.assert_array_equal(inputs.context, bundle['normalized_history'])
            plan_path = track(plan_root / f'fold_{fold}/seed_{seed}_primary_plan.csv')
            plan = csv(plan_path)
            audit = generation.preflight(plan, inputs, frozen)
            preflight_rows.append(dict(fold=fold, seed=seed, **audit))
            prepared.append(dict(fold=fold, seed=seed, plan_path=plan_path, plan=plan, inputs=inputs, frozen=frozen))
    assert len(prepared) == 9
    assert_sources_unchanged()
    return manifest, prepared, preflight_rows


def snapshot_code():
    destination = OUT / 'code_snapshot'
    destination.mkdir()
    pending = [Path(__file__).resolve(), Path(generation.__file__).resolve(), Path(planning.__file__).resolve()]
    seen = set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path)
        track(path)
        shutil.copy2(path, destination / path.name)
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            names = [n.name for n in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                candidate = ROOT / (name.split('.')[0]+'.py')
                if candidate.is_file() and candidate.resolve() not in seen:
                    pending.append(candidate)
    generation.dump_json(OUT / 'code_snapshot_hashes.json', {str(p): generation.file_sha(p) for p in sorted(seen)})


def event(name, **values):
    row = dict(event=name, **values)
    with (OUT / 'generation_progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def run(plan_root, manifest, prepared, preflight_rows):
    assert not OUT.exists(), f'Refusing to overwrite {OUT}'
    OUT.mkdir(parents=True)
    snapshot_code()
    generation.dump_json(OUT / 'protocol_before_generation.json', protocol(plan_root, manifest))
    generation.dump_json(OUT / 'generation_preflight.json', dict(verified=True, seed_pairs=preflight_rows,
        generator_forward_calls=0, mapping_forward_calls=0, new_fits=0))
    generation.dump_json(OUT / 'source_integrity_before.json', dict(source_sha256=SOURCES))
    summary = []
    for item in prepared:
        fold, seed = item['fold'], item['seed']
        folder = OUT / f'generation/fold_{fold}/seed_{seed}'
        started = time.perf_counter()
        event('generation_started', fold=fold, seed=seed)
        try:
            result = generation.generate_paired_set(item['plan'], item['inputs'], item['frozen'], fold, seed,
                output_folder=folder, plan_source_path=item['plan_path'])
            q = result['metadata']
            assert set(generation.SUMMARY_METADATA_KEYS) <= set(q)
            row = dict(fold=fold, seed=seed, status='qualified' if q['paired_qualified'] else 'qualification_failed',
                requested_total=q['requested_total'], n_accepted_pair=q['n_accepted_pair'], paired_qualified=q['paired_qualified'],
                quota_complete=q['quota_complete'], context_gan_physics=q['quality']['context_gan']['passed'],
                context_donor_physics=q['quality']['context_donor']['passed'],
                generator_candidates_evaluated=q['generator_candidates_evaluated'],
                static_control_rejections=q['static_control_rejection_slots'],
                accepted_cross_AP_slots=q['accepted_cross_AP_slots'],
                plan_sha256=q['plan_sha256'], noise_bank_sha256=q['noise_bank_sha256'],
                quality_path=str(folder / 'paired_quality.json'))
            # Validate the driver interface before saving any successful quality
            # receipt, so a summary-key bug cannot overwrite a valid result.
            generation.save_generation(result, folder)
        except Exception as failure:
            # A failed attempt cannot authorize fitting either new arm. Do not
            # invent accepted counts when a runtime error prevented their save.
            folder.mkdir(parents=True, exist_ok=True)
            row = dict(fold=fold, seed=seed, status='runtime_failed', requested_total=int(item['inputs'].quotas.sum()),
                n_accepted_pair=None, paired_qualified=False, quota_complete=False,
                error_type=type(failure).__name__, error=str(failure),
                quality_path=str(folder / 'paired_quality.json'))
            generation.dump_json(folder / 'paired_quality.json', dict(**row, new_GAN_fits=0, new_predictor_fits=0,
                runtime_failure_is_not_quality_success=True, neither_new_arm_may_be_fitted=True))
        item['frozen'].assert_unchanged()
        assert_sources_unchanged()
        row['seconds'] = time.perf_counter()-started
        summary.append(row)
        pd.DataFrame(summary).to_csv(OUT / 'generation_summary.csv', index=False)
        event('generation_pair_finished', fold=fold, seed=seed, status=row['status'],
              paired_qualified=row['paired_qualified'], n_accepted_pair=row['n_accepted_pair'])
    assert len(summary) == 9
    assert_sources_unchanged()
    generation.dump_json(OUT / 'source_integrity_after.json', dict(unchanged=True, source_sha256=SOURCES))
    complete = dict(completed=True, seed_pair_attempts=9,
        paired_qualified=sum(bool(row['paired_qualified']) for row in summary),
        paired_unqualified=sum(not bool(row['paired_qualified']) for row in summary),
        runtime_failed=sum(row['status']=='runtime_failed' for row in summary),
        new_GAN_fits=0, new_predictor_fits=0, all_sources_unchanged=True,
        no_outer_or_test_numeric_target_read=True, no_new_independent_real_events=True,
        completion_does_not_imply_quality_success=True,
        every_unqualified_pair_blocks_both_new_predictor_arms=True)
    generation.dump_json(OUT / 'generation_complete.json', complete)
    event('generation_complete', **complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan-root', type=Path, default=planning.DEFAULT_OUT)
    args = parser.parse_args()
    if args.preflight == args.run:
        parser.error('Exactly one of --preflight or --run is required')
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        manifest, prepared, audits = prepare_all(args.plan_root, device='cpu')
        if args.preflight:
            compact = [dict(fold=row['fold'], seed=row['seed'], target_total=row['target_total'],
                planned_cross_AP_slots=row['planned_cross_AP_slots'], transition_envelope_sha256=row['transition_envelope_sha256'],
                checkpoint_sha256=row['checkpoint']['checkpoint_sha256']) for row in audits]
            print(json.dumps(dict(verified=True, new_fits=0, generator_forward_calls=0, mapping_forward_calls=0,
                generated_candidates=0, output_created=False, seed_pairs=compact), ensure_ascii=False, indent=2))
            return
        run(Path(args.plan_root).resolve(), manifest, prepared, audits)


if __name__ == '__main__':
    main()
