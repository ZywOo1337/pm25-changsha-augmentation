"""V2 screened primary/native context generation, independent of frozen v1.

--preflight strictly restores/checks all nine pairs without generator or mapping
forward calls or output creation. --run alone evaluates the predeclared chains.
Completion records all nine attempts; it never implies that all pools qualified.
"""
from pathlib import Path
import argparse
import ast
import json
import shutil
import time
import run_high_concentration_optimization as previous  # sklearn before torch
import context_plan_screened_20261016 as planning
import context_expansion_screened_generation_20261016 as generation
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/context_expansion_screened_20261016'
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
    return dict(client_date='2026-10-16', version='context_expansion_v2_screened',
        v1_source_and_results_frozen=True, distinct_from_v1=True,
        plan_root=str(plan_root), plan_manifest_sha256=generation.file_sha(plan_root / 'context_plan_manifest.json'),
        folds=planning.FOLDS, seeds=SEEDS, fixed_generator='class_and_moments/epoch_100',
        new_GAN_fits=0, new_predictor_fits=0, AP_or_minmax_scaler_refitted=False,
        static_plan_filter='training real donor through same frozen mapping/domain/AP/21-transition; no G output used for planning',
        history_radius_season_phase_and_source_rules='unchanged v1 corrected training calibration',
        chain='primary then same-donor native history, both written before any G candidate',
        maximum_candidate_stages=2, attempts_per_stage=64, no_third_context=True,
        selection='first jointly accepted candidate within fixed stage then noise-index order',
        native_fallback_after_G_failure_is_explicit_v2_change=True,
        unplanned_context_or_donor_switch=False, pool_or_outer_driven_reordering=False,
        noise_version=generation.NOISE_VERSION,
        noise_seed_formula='first8 little-endian SHA256(version|fold|seed|slot_id|stage) modulo (2**63-1)',
        noise='complete independent CPU float32 N×2×64×8 bank saved before forward',
        G_input='exact old float64 fold minmax then float32 7x18, never planning descriptors',
        donor_control='same target-AP original18 mapped by frozen float32 environmental map; actual18 and numeric changes logged',
        symmetric_row_gate='finite/domain/original PM cap/AP agreement/identity guards/frozen 21-transition envelope',
        transition=dict(PM='log1p(current)-log1p(past1)', others='20 raw differences including derived WS/DI/RI',
            bounds='min/max of original training eligible transitions',
            tolerance='max(1e-6,1e-6*max(abs(lo),abs(hi),hi-lo))',
            absolute_delta_cap_added=False, closed_physical_law_claim=False),
        final_context_for_both_arms='actual jointly accepted stage context, same fixed endpoint donor',
        old_global_pool_physics_unchanged=True,
        incomplete_quota_or_either_global_failure='neither new arm may be fitted',
        original_AP_quotas_N_and_generated_weight_preserved=True, generated_per_row_weight=.25,
        positive_delta_training_mask_mass_may_differ=True, fake_weight_renormalized=False,
        NPZ_float32_endpoints_are_authoritative=True,
        numeric_slot_id='frozen primary row ordinal; original textual id stored separately',
        no_outer_or_test_numeric_target_read=True, no_new_independent_real_events=True,
        no_inner_or_outer_method_selection=True, existing_validation_is_exploratory=True,
        completed_flag_is_not_quality_success=True,
        plan_manifest_training_only=manifest['no_outer_or_test_numeric_targets_read'])


def prepare_all(plan_root, device='cpu'):
    plan_root = Path(plan_root).resolve()
    assert plan_root.name == 'v2_screened'
    manifest = js(plan_root / 'context_plan_manifest.json')
    assert manifest['completed'] and manifest['new_GAN_fits'] == 0 and manifest['new_predictor_fits'] == 0
    assert manifest['generator_forward_calls'] == 0
    assert manifest['no_outer_or_test_numeric_targets_read'] and manifest['all_sources_unchanged']
    for path, digest in manifest['source_sha256'].items():
        assert generation.file_sha(track(path)) == digest
    for path, digest in manifest['output_sha256'].items():
        assert generation.file_sha(track(plan_root / path)) == digest
    prepared, audits = [], []
    for fold in FOLDS:
        bundle = planning.load_training_contexts(fold)
        for path, digest in bundle['source_sha256'].items():
            assert generation.file_sha(track(path)) == digest
        source = planning.old.OLD / f'fold_{fold}'
        inventory, centers = csv(source / 'eligible_training_clusters.csv'), csv(source / 'cluster_centers.csv')
        for seed in SEEDS:
            checkpoint = track(source / f'seed_{seed}/class_and_moments/checkpoints/epoch_100.pt')
            frozen = generation.load_frozen_generator(checkpoint, device=device)
            inputs = generation.prepare_generation_inputs(bundle['data'], bundle['preprocessing'], inventory,
                bundle['quotas'], centers, frozen)
            np.testing.assert_array_equal(inputs.context, bundle['normalized_history'])
            primary_path = track(plan_root / f'fold_{fold}/seed_{seed}_primary_plan.csv')
            chain_path = track(plan_root / f'fold_{fold}/seed_{seed}_candidate_chain.csv')
            primary, chain = csv(primary_path), csv(chain_path)
            audit = generation.preflight(primary, chain, inputs, frozen)
            audits.append(dict(fold=fold, seed=seed, **audit))
            prepared.append(dict(fold=fold, seed=seed, inputs=inputs, frozen=frozen,
                primary=primary, chain=chain, primary_path=primary_path, chain_path=chain_path))
    assert len(prepared) == 9
    assert_sources_unchanged()
    return manifest, prepared, audits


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
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names = [value.name for value in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                local = ROOT / (name.split('.')[0]+'.py')
                if local.is_file() and local.resolve() not in seen:
                    pending.append(local)
    generation.dump_json(OUT / 'code_snapshot_hashes.json', {str(path): generation.file_sha(path) for path in sorted(seen)})


def event(name, **values):
    record = dict(event=name, **values)
    with (OUT / 'generation_progress.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def run(plan_root, manifest, prepared, audits):
    assert not OUT.exists(), f'Refusing to overwrite {OUT}'
    OUT.mkdir(parents=True)
    snapshot_code()
    generation.dump_json(OUT / 'protocol_before_generation.json', protocol(plan_root, manifest))
    generation.dump_json(OUT / 'generation_preflight.json', dict(verified=True, seed_pairs=audits,
        G_forward_calls=0, mapping_forward_calls=0, new_fits=0))
    generation.dump_json(OUT / 'source_integrity_before.json', dict(source_sha256=SOURCES))
    summary = []
    for item in prepared:
        fold, seed = item['fold'], item['seed']
        folder = OUT / f'generation/fold_{fold}/seed_{seed}'
        start = time.perf_counter()
        event('generation_started', fold=fold, seed=seed)
        try:
            result = generation.generate_paired_set(item['primary'], item['chain'], item['inputs'], item['frozen'], fold, seed,
                output_folder=folder, primary_path=item['primary_path'], chain_path=item['chain_path'])
            q = result['metadata']
            assert set(generation.SUMMARY_METADATA_KEYS) <= set(q)
            row = dict(fold=fold, seed=seed, status='qualified' if q['paired_qualified'] else 'qualification_failed',
                paired_qualified=q['paired_qualified'], requested_total=q['requested_total'], n_accepted_pair=q['n_accepted_pair'],
                quota_complete=q['quota_complete'], context_gan_physics=q['quality']['context_gan']['passed'],
                context_donor_physics=q['quality']['context_donor']['passed'],
                accepted_primary_slots=q['accepted_primary_slots'], accepted_fallback_slots=q['accepted_fallback_slots'],
                accepted_cross_AP_slots=q['accepted_cross_AP_slots'],
                generator_candidates_evaluated=q['generator_candidates_evaluated'],
                static_control_rejections=q['static_control_rejection_slots'],
                plan_sha256=q['plan_sha256'], noise_bank_sha256=q['noise_bank_sha256'],
                quality_path=str(folder / 'paired_quality.json'))
            generation.save_generation(result, folder)
        except Exception as failure:
            folder.mkdir(parents=True, exist_ok=True)
            row = dict(fold=fold, seed=seed, status='runtime_failed', paired_qualified=False,
                requested_total=int(item['inputs'].quotas.sum()), n_accepted_pair=None,
                quota_complete=False, error_type=type(failure).__name__, error=str(failure),
                quality_path=str(folder / 'paired_quality.json'))
            generation.dump_json(folder / 'paired_quality.json', dict(**row, new_GAN_fits=0, new_predictor_fits=0,
                runtime_failure_is_not_quality_success=True, neither_new_arm_may_be_fitted=True))
        item['frozen'].assert_unchanged()
        assert_sources_unchanged()
        row['seconds'] = time.perf_counter()-start
        summary.append(row)
        pd.DataFrame(summary).to_csv(OUT / 'generation_summary.csv', index=False)
        event('generation_pair_finished', fold=fold, seed=seed, status=row['status'],
              paired_qualified=row['paired_qualified'], n_accepted_pair=row['n_accepted_pair'])
    assert len(summary) == 9
    assert_sources_unchanged()
    generation.dump_json(OUT / 'source_integrity_after.json', dict(unchanged=True, source_sha256=SOURCES))
    complete = dict(completed=True, version='v2_screened', seed_pair_attempts=9,
        paired_qualified=sum(bool(row['paired_qualified']) for row in summary),
        paired_unqualified=sum(not bool(row['paired_qualified']) for row in summary),
        runtime_failed=sum(row['status']=='runtime_failed' for row in summary),
        new_GAN_fits=0, new_predictor_fits=0, all_sources_unchanged=True,
        no_outer_or_test_numeric_target_read=True, no_new_independent_real_events=True,
        completed_flag_is_not_quality_success=True, any_unqualified_pair_blocks_both_new_arms=True)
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
        manifest, prepared, audits = prepare_all(args.plan_root)
        if args.preflight:
            rows = [dict(fold=a['fold'], seed=a['seed'], slots=a['slots'], chain_rows=a['chain_rows'],
                primary_cross_AP_slots=a['primary_cross_AP_slots'], primary_static_pass=a['primary_static_pass'],
                fallback_static_pass=a['fallback_static_pass']) for a in audits]
            print(json.dumps(dict(verified=True, new_fits=0, G_forward_calls=0, mapping_forward_calls=0,
                generated_candidates=0, output_created=False, seed_pairs=rows), ensure_ascii=False, indent=2))
            return
        run(Path(args.plan_root).resolve(), manifest, prepared, audits)


if __name__ == '__main__':
    main()
