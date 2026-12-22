"""V2 training-only static endpoint/history screening and predeclared fallback.

V1 files, donors, history thresholds, distances and allocation rules are frozen.
Only real donors pass through the already frozen mapping here; G is not called.
"""
from pathlib import Path
import argparse
import json
import shutil
import sklearn  # before torch in this Windows runtime
import numpy as np
import pandas as pd
import torch
import context_plan_20261016 as old
import context_expansion_generation_20261016 as generation

ROOT=old.ROOT
V1=old.DEFAULT_OUT
DEFAULT_OUT=ROOT/'diagnostics/context_expansion_design_20261016/v2_screened'
FOLDS=old.FOLDS
SEEDS=old.SEEDS
PRIMITIVES=old.PRIMITIVES
FULL_NAMES=old.FULL_NAMES
load_training_contexts=old.load_training_contexts
sha=old.sha


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def protocol():
    return dict(version='v2_screened_predeclared_native_fallback_20261016',new_GAN_fits=0,
        new_predictor_fits=0,generator_forward_calls=0,
        source='every V1 history-qualified target-AP/context pair, original nearest donor unchanged',
        history_radius_season_phase_source_embargo_PM_shape_and_allocation_rules_unchanged=True,
        static_primary_screen='actual frozen float32 mapped real donor + proposed context; same candidate_diagnostics as V1 generator',
        unchanged_acceptance=['finite','domain','AP','PM training maximum','WS/DI/RI identity tolerances',
            '21-dimensional frozen training transition minmax envelope and tolerance'],
        static_screen_before_primary_selection=True,
        screening_is_generic_all_candidates_not_V1_failed_slot_specific=True,
        nearest_donor_reassignment_after_rejection=False,
        selection='unchanged V1 history-level/source round robin applied to statically passing pairs',
        primary_no_eligible_cross='original V1 native fallback policy, explicitly marked',
        fallback='same primary donor endpoint with its own native context; fixed before generation',
        chain='two predeclared stages per slot: primary then native fallback',
        no_unplanned_context_or_donor_change=True,
        noise='64 independent fixed noise vectors per slot-stage; primary exhausted before stage1',
        pair_acceptance='GAN and donor control must jointly accept the same stage/context',
        fallback_static_qualification_recorded=True,
        static_native_fallback_is_not_used_to_change_primary_donor=True,
        fixed_quotas_totals_generated_weight_point25_and_global_physics=True,
        quota_failure='both new arms ineligible for downstream fits; keep actual accepted count',
        no_new_independent_events=True,no_closed_dynamical_or_chemical_law_claim=True,
        no_validation_or_test_numeric_targets_read=True)


def _checked_sources():
    manifest_path=V1/'context_plan_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest['completed'] and manifest['all_source_files_unchanged']
    sources=dict(manifest['source_sha256'])
    for name,digest in manifest['output_sha256'].items():
        path=V1/name
        assert sha(path)==digest,('V1 output changed',path)
        sources[str(path.resolve())]=digest
    sources[str(manifest_path.resolve())]=sha(manifest_path)
    assert all(sha(path)==digest for path,digest in sources.items())
    return sources,manifest


def _prepare_fold(bundle,source_hashes):
    folder=old.OLD/f"fold_{bundle['fold']}"
    inventory=pd.read_csv(folder/'eligible_training_clusters.csv')
    centers=pd.read_csv(folder/'cluster_centers.csv',float_precision='round_trip')
    source_hashes[str((folder/'cluster_centers.csv').resolve())]=sha(folder/'cluster_centers.csv')
    frozen_by_seed={};receipts={}
    for seed in SEEDS:
        checkpoint=folder/f'seed_{seed}/class_and_moments/checkpoints/epoch_100.pt'
        frozen=generation.load_frozen_generator(checkpoint,'cpu')
        frozen_by_seed[seed]=frozen;receipts[str(seed)]=frozen.receipt
        source_hashes[str(checkpoint.resolve())]=sha(checkpoint)
    mapping_states={value.receipt['mapping_state_sha256'] for value in frozen_by_seed.values()}
    assert len(mapping_states)==1,'Different seed mappings require a separately frozen seed-specific static plan'
    assert len({float(value.config['pm_maximum']) for value in frozen_by_seed.values()})==1
    frozen=frozen_by_seed[SEEDS[0]]
    inputs=generation.prepare_generation_inputs(bundle['data'],bundle['preprocessing'],inventory,
        bundle['quotas'],centers,frozen)
    np.testing.assert_array_equal(inputs.context,bundle['normalized_history'])
    return inputs,frozen,frozen_by_seed,receipts


def screen_all_candidates(bundle,inputs,frozen,v1_folder):
    source=v1_folder/'qualified_cross_AP_candidates.csv'
    candidates=pd.read_csv(source,float_precision='round_trip')
    candidates['source_v1_candidate_index']=np.arange(len(candidates))
    # Map each eligible real endpoint once; duplication cannot add new endpoints.
    native_plan=pd.DataFrame(dict(donor_endpoint_id=bundle['ids']))
    donor,scaled,premap,mapped=generation._mapped_control(native_plan,inputs,frozen)
    native_diagnostic=generation.candidate_diagnostics(mapped,bundle['labels'],bundle['ids'],inputs,
        frozen.config['pm_maximum'])
    positions=candidates.donor_position.to_numpy(int)
    np.testing.assert_array_equal(bundle['ids'][positions],candidates.donor_id.to_numpy(int))
    repeated=mapped[positions]
    diagnostic=generation.candidate_diagnostics(repeated,candidates.requested_endpoint_AP.to_numpy(int),
        candidates.context_id.to_numpy(int),inputs,frozen.config['pm_maximum'])
    # Verify direct repeated mapping is bitwise identical to expansion by donor ID.
    probe=candidates.iloc[:min(128,len(candidates))]
    _,_,_,direct=generation._mapped_control(pd.DataFrame(dict(donor_endpoint_id=probe.donor_id.to_numpy(int))),inputs,frozen)
    np.testing.assert_array_equal(direct,mapped[probe.donor_position.to_numpy(int)])
    ledger=pd.concat([candidates.reset_index(drop=True),diagnostic.add_prefix('static_')],axis=1)
    ledger['fallback_native_static_passed']=native_diagnostic.passed.to_numpy(bool)[positions]
    screened=ledger.loc[ledger.static_passed].copy().reset_index(drop=True)
    return dict(all_ledger=ledger,screened=screened,native_diagnostic=native_diagnostic,
        donor_raw18=donor,mapped_scaled18=scaled,mapped_premap18=premap,mapped_raw21=mapped,
        mapping_forward_calls=2,mapped_original_endpoints=len(donor),
        direct_repeat_probe_count=len(probe),static_pass_count=int(diagnostic.passed.sum()))


def _filtered_analysis(v1_folder,screened):
    with np.load(v1_folder/'eligibility_matrix.npz',allow_pickle=False) as a:
        eligible=np.zeros_like(a['eligible'])
        anchors=a['anchor_position'].copy();best=a['best_distance'].copy()
    for row in screened.itertuples(index=False):
        eligible[int(row.requested_endpoint_AP),int(row.context_position)]=True
        assert anchors[int(row.requested_endpoint_AP),int(row.context_position)]==int(row.donor_position)
    reachability=pd.read_csv(v1_folder/'AP_reachability.csv',float_precision='round_trip')
    radius=float(reachability.radius.iloc[0])
    return dict(candidates=screened,eligible=eligible,anchor_position=anchors,best_distance=best,
        reachability=reachability,radius=radius)


def build_plan_chain(bundle,analysis,screening,seed):
    primary,queue=old.build_slot_plan(bundle,analysis,seed)
    assert old.verify_primary_plan(bundle,analysis,primary)
    meta=bundle['metadata'];natives=screening['native_diagnostic']
    selected_lookup={(int(row.requested_endpoint_AP),int(row.context_id)):row
        for row in screening['screened'].itertuples(index=False)}
    chains=[]
    for slot_order,row in primary.iterrows():
        base=row.to_dict();donor=int(row.donor_position)
        if row.is_cross_AP:
            selected=selected_lookup[(int(row.requested_endpoint_AP),int(row.context_id))]
            source_index=int(selected.source_v1_candidate_index)
            static_pass=bool(selected.static_passed)
        else:
            source_index=-1;static_pass=bool(natives.passed.iloc[donor])
        primary.loc[slot_order,'source_v1_candidate_index']=source_index
        primary.loc[slot_order,'static_control_passed']=static_pass
        primary.loc[slot_order,'fallback_context_id']=int(row.donor_id)
        primary.loc[slot_order,'fallback_context_position']=donor
        primary.loc[slot_order,'fallback_context_native_AP']=int(row.requested_endpoint_AP)
        primary.loc[slot_order,'fallback_context_source_event']=str(meta.source_unit.iloc[donor])
        primary.loc[slot_order,'fallback_static_control_passed']=bool(natives.passed.iloc[donor])
        for stage in (0,1):
            item=dict(base)
            # The legacy V1 field forbids all changes; V2 permits only this exact
            # predeclared chain, never an unplanned post-rejection substitution.
            item.pop('post_rejection_context_change_forbidden',None)
            item.update(slot_order=slot_order,candidate_stage=stage,
                stage_name='primary' if stage==0 else 'native_fallback',
                candidate_id=f"{row.slot_id}:stage{stage}",
                source_v1_candidate_index=source_index if stage==0 else -1,
                source_v1_primary_candidate_index=source_index,
                predeclared_native_fallback_allowed=True,
                unplanned_context_or_donor_change_forbidden=True,
                maximum_noise_attempts_per_candidate=64,
                static_control_passed=static_pass if stage==0 else bool(natives.passed.iloc[donor]))
            if stage==1:
                lag=float(meta.lag1.iloc[donor])
                item.update(context_id=int(row.donor_id),context_position=donor,
                    context_native_AP=int(row.requested_endpoint_AP),
                    history_start_id=int(row.donor_id)-7,history_end_id=int(row.donor_id)-1,
                    context_source_event=str(meta.source_unit.iloc[donor]),
                    context_history_event=str(meta.history_source_event.iloc[donor]),
                    history_level=0 if lag<=35 else 1 if lag<=75 else 2,lag1=lag,
                    past_delta=float(meta.past_delta.iloc[donor]),is_cross_AP=False,
                    fallback_native=True,fallback_reason='predeclared_same_donor_native_history',
                    history_distance=0.,candidate_rank=-1,
                    maximum_possible_delta=float(row.generator_float32_upper)-lag)
            chains.append(item)
    primary=primary.drop(columns=['post_rejection_context_change_forbidden'])
    for key in ('source_v1_candidate_index','fallback_context_id','fallback_context_position','fallback_context_native_AP'):
        primary[key]=primary[key].astype(int)
    primary['predeclared_native_fallback_allowed']=True
    primary['unplanned_context_or_donor_change_forbidden']=True
    chain=pd.DataFrame(chains)
    assert len(chain)==2*len(primary) and chain.candidate_id.is_unique
    assert chain.groupby('slot_id').candidate_stage.apply(list).apply(lambda a:a==[0,1]).all()
    for _,pair in chain.groupby('slot_id',sort=False):
        assert pair.donor_id.nunique()==1 and pair.requested_endpoint_AP.nunique()==1
        assert int(pair.iloc[1].context_id)==int(pair.iloc[0].donor_id)
    return primary,chain,queue


def generate_screened_plans(out=DEFAULT_OUT):
    out=Path(out).resolve()
    if out.exists():raise FileExistsError('Refusing to overwrite V2 screened plan directory')
    sources,v1_manifest=_checked_sources()
    for p in (Path(__file__),Path(generation.__file__),Path(old.__file__)):
        sources[str(p.resolve())]=sha(p)
    out.mkdir(parents=True)
    dump(out/'protocol_before_static_screening.json',protocol())
    shutil.copy2(__file__,out/Path(__file__).name)
    results=[]
    for fold in FOLDS:
        bundle=load_training_contexts(fold);sources.update(bundle['source_sha256'])
        inputs,frozen,frozen_by_seed,receipts=_prepare_fold(bundle,sources)
        v1_folder=V1/f'fold_{fold}'
        screened=screen_all_candidates(bundle,inputs,frozen,v1_folder)
        analysis=_filtered_analysis(v1_folder,screened['screened'])
        folder=out/f'fold_{fold}';folder.mkdir()
        screened['all_ledger'].to_csv(folder/'all_v1_candidates_static_qualification.csv.gz',index=False,compression='gzip')
        screened['screened'].to_csv(folder/'static_qualified_cross_AP_candidates.csv.gz',index=False,compression='gzip')
        native=pd.concat([bundle['metadata'].reset_index(drop=True),screened['native_diagnostic'].add_prefix('static_')],axis=1)
        native.to_csv(folder/'native_endpoint_static_qualification.csv',index=False)
        np.savez_compressed(folder/'frozen_mapping_real_endpoint_arrays.npz',
            endpoint_ids=bundle['ids'],original18=screened['donor_raw18'],scaled18=screened['mapped_scaled18'],
            premap18=screened['mapped_premap18'],mapped21=screened['mapped_raw21'])
        np.savez_compressed(folder/'screened_eligibility_matrix.npz',eligible=analysis['eligible'],
            anchor_position=analysis['anchor_position'],context_ids=bundle['ids'],quotas=bundle['quotas'])
        dump(folder/'transition_envelope.json',inputs.envelope)
        dump(folder/'frozen_mapping_receipts.json',dict(seeds=receipts,
            mapping_states_identical_across_seeds=True,generator_forward_calls=0,
            mapping_forward_calls=screened['mapping_forward_calls'],
            repeated_mapping_probe_exact=True,direct_repeat_probe_count=screened['direct_repeat_probe_count']))
        counts=[]
        for seed in SEEDS:
            primary,chain,queue=build_plan_chain(bundle,analysis,screened,seed)
            primary.to_csv(folder/f'seed_{seed}_primary_plan.csv',index=False)
            chain.to_csv(folder/f'seed_{seed}_candidate_chain.csv',index=False)
            queue.to_csv(folder/f'seed_{seed}_screened_candidate_queue_DIAGNOSTIC_ONLY.csv.gz',index=False,compression='gzip')
            counts.append(dict(seed=seed,slots=len(primary),chain_candidates=len(chain),
                primary_cross_AP=int(primary.is_cross_AP.sum()),
                primary_static_pass=int(primary.static_control_passed.sum()),
                native_fallback_static_pass=int(primary.fallback_static_control_passed.sum()),
                highlag_cross_primary=int((primary.is_cross_AP&primary.lag1.gt(75)).sum())))
        for loaded in frozen_by_seed.values():loaded.assert_unchanged()
        result=dict(fold=fold,v1_all_history_qualified_pairs=len(screened['all_ledger']),
            static_qualified_pairs=len(screened['screened']),
            mapped_real_endpoint_rows=screened['mapped_original_endpoints'],
            native_endpoint_static_pass=int(screened['native_diagnostic'].passed.sum()),
            native_endpoint_rows=len(screened['native_diagnostic']),seed_plans=counts)
        results.append(result);print(json.dumps(result,ensure_ascii=False),flush=True)
    assert all(sha(path)==digest for path,digest in sources.items())
    manifest=dict(completed=True,new_GAN_fits=0,new_predictor_fits=0,generator_forward_calls=0,
        mapping_forward_calls=2*len(FOLDS),only_real_training_endpoints_mapped=True,
        no_outer_or_test_numeric_targets_read=True,all_sources_unchanged=True,
        source_sha256=sources,v1_manifest_sha256=sha(V1/'context_plan_manifest.json'),
        fold_results=results,
        output_sha256={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()},
        all_chains_predeclared_before_G=True,no_new_independent_real_events=True)
    dump(out/'context_plan_manifest.json',manifest)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-plan',action='store_true')
    parser.add_argument('--print-protocol',action='store_true')
    args=parser.parse_args()
    if args.print_protocol:print(json.dumps(protocol(),ensure_ascii=False,indent=2))
    elif args.run_plan:
        torch.set_num_threads(4)
        generate_screened_plans()
    else:parser.error('--run-plan or --print-protocol required; no G forward or fitting implemented')
