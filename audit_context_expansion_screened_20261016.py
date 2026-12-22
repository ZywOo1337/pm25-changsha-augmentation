"""Independent zero-G-forward audit of V2 static screening and two-stage chains."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import sklearn  # preserve the local sklearn-before-torch OpenMP load order
import torch
from threadpoolctl import threadpool_limits
import audit_context_expansion_20261016 as V

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'outputs/context_expansion_screened_20261016'
PLAN=ROOT/'diagnostics/context_expansion_design_20261016/v2_screened'
SOURCES={};V.SOURCES=SOURCES;V.A.SOURCES=SOURCES;V.A.core.SOURCES=SOURCES;V.A.process.SOURCES=SOURCES
track=V.track;csv=V.csv;js=V.js;npz=V.npz;same=V.same
FULL=V.FULL;PRIMITIVES=V.PRIMITIVES


def envelope_from(training):
    raw=training['raw21'];ids=training['ids']
    d=raw[ids]-raw[ids-1]
    d[:,0]=np.log1p(raw[ids,0])-np.log1p(raw[ids-1,0])
    lo,hi=d.min(axis=0),d.max(axis=0)
    tol=np.maximum(1e-6,1e-6*np.maximum.reduce([abs(lo),abs(hi),hi-lo]))
    return d,lo,hi,tol


def compare_columns(left,right,columns):
    assert len(left)==len(right)
    for name in columns:
        a,b=left[name].to_numpy(),right[name].to_numpy()
        if pd.isna(a).any() or pd.isna(b).any():
            same(pd.isna(a),pd.isna(b));m=~pd.isna(a);same(a[m],b[m])
        else:same(a,b)


def static_audit(fold):
    # V1 independent reconstruction uses the original training prefix only.
    t=V.training_and_plan(fold);folder=PLAN/f'fold_{fold}'
    d,lo,hi,tol=envelope_from(t)
    env=js(folder/'transition_envelope.json');same(env['lower'],lo);same(env['upper'],hi);same(env['tolerance'],tol)
    assert env['training_transition_sha256']==V.A.core.array_sha(d)
    t['envelope']=env
    mapped=npz(folder/'frozen_mapping_real_endpoint_arrays.npz')
    ids=t['ids'];raw=t['data'][PRIMITIVES].to_numpy(float)
    same(mapped['endpoint_ids'],ids);same(mapped['original18'],raw[ids])
    minimum,span=t['minimum'].astype(np.float32),t['span'].astype(np.float32)
    scaled=(raw[ids].astype(np.float32)-minimum[:18])/span[:18]
    same(mapped['scaled18'],scaled)
    fake=pd.DataFrame({**{'control_scaled_'+n:mapped['scaled18'][:,j] for j,n in enumerate(PRIMITIVES)},
        **{'control_premap_'+n:mapped['premap18'][:,j] for j,n in enumerate(PRIMITIVES)},
        **{'control_actual_'+n:mapped['mapped21'][:,j] for j,n in enumerate(FULL)},
        **{'donor_original_'+n:raw[ids,j] for j,n in enumerate(PRIMITIVES)},
        **{'control_mapping_change_'+n:mapped['mapped21'][:,j].astype(float)-raw[ids,j] for j,n in enumerate(PRIMITIVES)}})
    V.verify_mapped(fake,'control_',t['minimum'],t['span'],t['prep']['maximum'],raw[ids])
    native=csv(folder/'native_endpoint_static_qualification.csv')
    native_diag=V.check_diagnostics(native,'static_',mapped['mapped21'],t['labels'],ids,t)
    old=csv(V.PLAN/f'fold_{fold}/qualified_cross_AP_candidates.csv')
    allc=csv(folder/'all_v1_candidates_static_qualification.csv.gz')
    compare_columns(allc,old,list(old.columns))
    same(allc.source_v1_candidate_index,np.arange(len(old)))
    positions=allc.donor_position.to_numpy(int)
    expected=V.check_diagnostics(allc,'static_',mapped['mapped21'][positions],
        allc.requested_endpoint_AP.to_numpy(int),allc.context_id.to_numpy(int),t)
    same(allc.fallback_native_static_passed,np.asarray(native_diag['passed'])[positions])
    screened=csv(folder/'static_qualified_cross_AP_candidates.csv.gz')
    selected=allc.loc[expected['passed']].reset_index(drop=True)
    compare_columns(screened,selected,list(selected.columns))
    assert screened.static_passed.all()
    matrix=npz(folder/'screened_eligibility_matrix.npz')
    expected_matrix=np.zeros_like(matrix['eligible'])
    expected_matrix[screened.requested_endpoint_AP.to_numpy(int),screened.context_position.to_numpy(int)]=True
    same(matrix['eligible'],expected_matrix);same(matrix['context_ids'],ids);same(matrix['quotas'],t['quotas'])
    oldm=npz(V.PLAN/f'fold_{fold}/eligibility_matrix.npz')
    same(matrix['anchor_position'],oldm['anchor_position'])
    primary_plans={};chains={}
    for seed in (42,2026,3407):
        primary=csv(folder/f'seed_{seed}_primary_plan.csv')
        chain=csv(folder/f'seed_{seed}_candidate_chain.csv')
        assert len(primary)==t['quotas'].sum() and len(chain)==2*len(primary)
        assert primary.slot_id.is_unique and chain.candidate_id.is_unique
        same(np.bincount(primary.requested_endpoint_AP.to_numpy(int),minlength=len(t['quotas'])),t['quotas'])
        for target,q in enumerate(t['quotas']):
            if q==0:continue
            subset=screened[screened.requested_endpoint_AP.eq(target)]
            order=V.balanced(subset,np.random.default_rng(seed+811+1009*target))
            pp=primary[primary.requested_endpoint_AP.eq(target)]
            for j,row in enumerate(pp.itertuples(index=False)):
                assert row.slot_id==f'{fold}:{seed}:AP{target:03d}:{j:03d}'
                if j<len(order):
                    expected_row=subset.loc[order[j]]
                    assert row.is_cross_AP and row.context_id==expected_row.context_id and row.donor_id==expected_row.donor_id
                    assert row.source_v1_candidate_index==expected_row.source_v1_candidate_index
                    assert row.static_control_passed
                else:assert row.context_id==row.donor_id and row.fallback_native
        for i,row in primary.iterrows():
            c=chain[chain.slot_id.eq(row.slot_id)].sort_values('candidate_stage')
            assert len(c)==2;same(c.candidate_stage,[0,1])
            assert c.donor_id.eq(row.donor_id).all() and c.requested_endpoint_AP.eq(row.requested_endpoint_AP).all()
            assert c.iloc[0].context_id==row.context_id and c.iloc[1].context_id==row.donor_id
            assert c.iloc[1].context_native_AP==row.requested_endpoint_AP
            assert c.maximum_noise_attempts_per_candidate.eq(64).all()
            assert c.predeclared_native_fallback_allowed.all() and c.unplanned_context_or_donor_change_forbidden.all()
            dp=int(row.donor_position)
            assert row.fallback_static_control_passed==bool(native_diag['passed'][dp])
            assert c.iloc[1].static_control_passed==bool(native_diag['passed'][dp])
        primary_plans[seed]=primary;chains[seed]=chain
    t.update(mapped=mapped,primary=primary_plans,chains=chains)
    t['static_audit']=dict(fold=fold,v1_candidates=len(old),screened_candidates=len(screened),
        all_generic_static_screening_decisions_exact=True,old_nearest_donors_not_reassigned=True,
        independently_verified_two_stage_plans=3,no_G_forward=True)
    return t


def run():
    assert not (RUN/'generation_integrity_audit.json').exists(),'Refusing overwrite'
    track(__file__);track(V.__file__)
    prior=js(V.RUN/'generation_integrity_audit.json');assert prior['verified'] and prior['status']=='passed'
    manifest=js(PLAN/'context_plan_manifest.json')
    assert manifest['completed'] and manifest['generator_forward_calls']==0
    assert manifest['new_GAN_fits']==0 and manifest['new_predictor_fits']==0
    for path,digest in manifest['source_sha256'].items():assert V.A.core.sha(track(path))==digest
    for path,digest in manifest['output_sha256'].items():assert V.A.core.sha(track(PLAN/path))==digest
    complete=js(RUN/'generation_complete.json');assert complete['completed'] and complete['seed_pair_attempts']==9
    protocol=js(RUN/'protocol_before_generation.json')
    assert protocol['maximum_candidate_stages']==2 and protocol['attempts_per_stage']==64
    assert not protocol['unplanned_context_or_donor_switch'] and not protocol['pool_or_outer_driven_reordering']
    assert protocol['plan_manifest_sha256']==V.A.core.sha(PLAN/'context_plan_manifest.json')
    integrity=js(RUN/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():assert V.A.core.sha(track(path))==digest
    for path,digest in js(RUN/'code_snapshot_hashes.json').items():
        assert V.A.core.sha(path)==digest and V.A.core.sha(RUN/'code_snapshot'/Path(path).name)==digest
    summary=csv(RUN/'generation_summary.csv');assert len(summary)==9
    checks=[];static_checks=[]
    for fold in V.FOLDS:
        t=static_audit(fold);static_checks.append(t['static_audit'])
        for seed in (42,2026,3407):
            folder=RUN/f'generation/fold_{fold}/seed_{seed}'
            q=js(folder/'paired_quality.json')
            sr=summary[summary.fold.eq(fold)&summary.seed.eq(seed)];assert len(sr)==1
            if sr.iloc[0].status=='runtime_failed':
                assert not q['paired_qualified'] and q['neither_new_arm_may_be_fitted']
                checks.append(dict(fold=fold,seed=seed,qualified=False,runtime_failure_recorded=True));continue
            pre=js(folder/'pre_forward_integrity.json');assert pre['before_generator_or_mapping_forward']
            source_primary=PLAN/f'fold_{fold}/seed_{seed}_primary_plan.csv'
            source_chain=PLAN/f'fold_{fold}/seed_{seed}_candidate_chain.csv'
            assert Path(pre['primary_source_path']).resolve()==source_primary.resolve()
            assert Path(pre['chain_source_path']).resolve()==source_chain.resolve()
            assert V.A.core.sha(source_primary)==pre['primary_source_sha256']==q['plan_sha256']
            assert V.A.core.sha(source_chain)==pre['chain_source_sha256']==q['candidate_chain_sha256']
            for filename,key in [('primary_slot_plan_before_forward.csv','frozen_primary_sha256'),
                ('candidate_chain_before_forward.csv','frozen_chain_sha256'),
                ('transition_envelope.json','transition_envelope_file_sha256'),('candidate_noise_bank.npz','noise_bank_file_sha256')]:
                assert V.A.core.sha(folder/filename)==pre[key]
            primary=csv(folder/'primary_slot_plan_before_forward.csv');chain=csv(folder/'candidate_chain_before_forward.csv')
            compare_columns(primary,t['primary'][seed],list(t['primary'][seed].columns))
            source=t['chains'][seed].set_index(['slot_id','candidate_stage'])
            cc=chain.set_index(['slot_id','candidate_stage']).loc[source.index].reset_index()
            compare_columns(cc,t['chains'][seed],list(t['chains'][seed].columns))
            envelope=js(folder/'transition_envelope.json')
            assert V.canonical(envelope)==V.canonical(t['envelope'])==pre['transition_envelope_content_sha256']
            stages=[chain[chain.candidate_stage.eq(stage)].set_index('slot_id').loc[primary.slot_id].reset_index() for stage in (0,1)]
            bank=npz(folder/'candidate_noise_bank.npz')['noise']
            assert bank.shape==(len(primary),2,64,8) and bank.dtype==np.float32
            assert V.A.core.array_sha(bank)==pre['noise_bank_array_sha256']==q['noise_bank_sha256']
            noise_seeds=np.empty((len(primary),2),object)
            for i,slot in enumerate(primary.slot_id):
                for stage in (0,1):
                    text=f'context_expansion_screened_20261016/v2/two-stage-independent-noise|{fold}|{seed}|{slot}|stage{stage}'
                    ns=int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little')%(2**63-1)
                    expected=torch.randn(64,8,generator=torch.Generator(device='cpu').manual_seed(ns),dtype=torch.float32).numpy()
                    same(bank[i,stage],expected);noise_seeds[i,stage]=ns
            v1q=js(V.RUN/f'generation/fold_{fold}/seed_{seed}/paired_quality.json')
            assert q['checkpoint']==v1q['checkpoint']
            assert q['input_receipt']==v1q['input_receipt']
            ledger=csv(folder/'all_candidate_attempts.csv');slots=csv(folder/'slot_summary.csv')
            assert len(slots)==len(primary)
            assert ledger.candidate_stage.isin([0,1]).all()
            slot_lookup={str(slot):i for i,slot in enumerate(primary.slot_id)}
            ords=np.asarray([slot_lookup[str(slot)] for slot in ledger.slot_id],int)
            stage_ids=ledger.candidate_stage.to_numpy(int)
            requested=primary.requested_cluster.to_numpy(int)[ords]
            donors=primary.donor_endpoint_id.to_numpy(int)[ords]
            contexts=np.asarray([stages[s].context_id.iloc[i] for i,s in zip(ords,stage_ids)],int)
            same(ledger.context_id,contexts);same(ledger.donor_endpoint_id,donors);same(ledger.requested_cluster,requested)
            control_raw=ledger[['control_actual_'+k for k in FULL]].to_numpy(float)
            V.check_diagnostics(ledger,'control_',control_raw,requested,contexts,t)
            V.verify_mapped(ledger,'control_',t['minimum'],t['span'],t['prep']['maximum'],t['data'].iloc[donors][PRIMITIVES].to_numpy(float))
            nativepos={int(v):i for i,v in enumerate(t['ids'])}
            same(control_raw.astype(np.float32),t['mapped']['mapped21'][[nativepos[int(v)] for v in donors]])
            attempted=ledger.generator_attempted.to_numpy(bool);same(ledger.attempted,attempted)
            gl=ledger.loc[attempted]
            if len(gl):
                raw=gl[['gan_actual_'+k for k in FULL]].to_numpy(float)
                V.check_diagnostics(gl,'gan_',raw,requested[attempted],contexts[attempted],t)
                V.verify_mapped(gl,'gan_',t['minimum'],t['span'],t['prep']['maximum'])
                ai=gl.attempt_index.to_numpy(int)
                same(gl[[f'noise_{k}' for k in range(8)]].to_numpy(np.float32),bank[ords[attempted],stage_ids[attempted],ai])
            accepted=np.zeros(len(primary),bool);accepted_stage=np.full(len(primary),-1,int)
            accepted_attempt=np.full(len(primary),-1,int);actual_context=np.full(len(primary),-1,int)
            n_attempts=np.zeros((len(primary),2),int)
            for i,row in primary.iterrows():
                ll=ledger[ledger.slot_id.eq(row.slot_id)]
                assert len(ll)>0
                for stage in (0,1):
                    ss=ll[ll.candidate_stage.eq(stage)]
                    entered=not accepted[i]
                    assert bool(slots.loc[i,f'stage{stage}_entered'])==entered
                    if not entered:
                        assert len(ss)==0;continue
                    assert len(ss)>=1
                    control=bool(ss.control_passed.iloc[0]);same(ss.control_passed,np.full(len(ss),control))
                    assert str(slots.loc[i,f'stage{stage}_noise_seed'])==str(noise_seeds[i,stage])
                    if not control:
                        assert len(ss)==1 and not ss.generator_attempted.iloc[0] and ss.attempt_index.iloc[0]==-1
                        assert not ss.pair_accepted.iloc[0]
                    else:
                        assert ss.generator_attempted.all() and len(ss)<=64
                        same(ss.attempt_index,np.arange(len(ss)))
                        good=ss.gan_passed.to_numpy(bool);same(ss.pair_accepted,good)
                        if good.any():
                            assert good[-1] and good.sum()==1
                            accepted[i]=True;accepted_stage[i]=stage;accepted_attempt[i]=len(ss)-1
                            actual_context[i]=stages[stage].context_id.iloc[i]
                        else:assert len(ss)==64
                        n_attempts[i,stage]=len(ss)
                    same(slots.loc[i,f'stage{stage}_G_candidates_evaluated'],n_attempts[i,stage])
            same(slots.pair_accepted,accepted);same(slots.accepted_stage,accepted_stage)
            same(slots.accepted_attempt,accepted_attempt);same(slots.actual_accepted_context_id,actual_context)
            selected=np.flatnonzero(accepted)
            aa=npz(folder/'paired_accepted_arrays.npz')
            same(aa['slot_id'],selected);same(aa['context_id'],actual_context[selected])
            same(aa['accepted_stage'],accepted_stage[selected]);same(aa['accepted_attempt'],accepted_attempt[selected])
            same(aa['target_AP'],primary.requested_cluster.to_numpy(int)[selected])
            same(aa['donor_endpoint_id'],primary.donor_endpoint_id.to_numpy(int)[selected])
            same(aa['plan_slot_id'],primary.slot_id.to_numpy(str)[selected])
            qualities={};native_map=dict(zip(t['ids'],t['labels']))
            actual_native=np.asarray([native_map[int(i)] for i in actual_context[selected]],int)
            for arm,key in [('context_gan','gan_full21'),('context_donor','donor_full21')]:
                frame=csv(folder/arm/'generated.csv');same(frame[FULL].to_numpy(np.float32),aa[key])
                for col,vals in [('slot_id',selected),('context_id',actual_context[selected]),('requested_cluster',aa['target_AP']),
                    ('assigned_cluster',aa['target_AP']),('donor_endpoint_id',aa['donor_endpoint_id']),
                    ('accepted_stage',accepted_stage[selected]),('accepted_attempt',accepted_attempt[selected]),('context_native_cluster',actual_native)]:same(frame[col],vals)
                same(frame.synthetic_weight,np.full(len(frame),.25))
                for j,i in enumerate(selected):
                    ll=ledger[ledger.slot_id.eq(primary.slot_id.iloc[i])&ledger.pair_accepted];assert len(ll)==1
                    prefix='gan_' if arm=='context_gan' else 'control_'
                    same(frame[FULL].iloc[j].to_numpy(np.float32),ll[[prefix+'actual_'+c for c in FULL]].iloc[0].to_numpy(np.float32))
                if len(frame):
                    frame[FULL]=frame[FULL].astype(np.float32)
                    quality=V.A.core.physical_quality(frame,t['data'],int(t['quotas'].sum()))
                    V.A.core.check_numbers(quality,q['quality'][arm])
                else:
                    quality=dict(passed=False,quota_complete=False,n_generated=0,reason='empty generation')
                    assert q['quality'][arm]==quality
                qualities[arm]=quality
                lag=t['data'].PM25.to_numpy(float)[frame.context_id.to_numpy(int)-1]
                delta=frame.PM25.to_numpy(float)-lag
                V.A.core.check_numbers(dict(n_rows=len(frame),positive_delta_rows=int((delta>0).sum()),
                    positive_delta_synthetic_weight_mass=.25*int((delta>0).sum()),
                    highlag_gt75_delta_gt100_rows=int(((lag>75)&(delta>100)).sum()),distinct_contexts=int(frame.context_id.nunique()),
                    new_independent_real_events=0),q['coverage'][arm])
            qualified=bool(accepted.all() and all(k['passed'] for k in qualities.values()))
            assert q['paired_qualified']==qualified and q['quota_complete']==bool(accepted.all())
            assert q['n_accepted_pair']==len(selected) and q['generator_candidates_evaluated']==int(n_attempts.sum())
            assert q['accepted_primary_slots']==int((accepted_stage==0).sum())
            assert q['accepted_fallback_slots']==int((accepted_stage==1).sum())
            assert q['accepted_cross_AP_slots']==int((actual_native!=aa['target_AP']).sum())
            assert q['accepted_native_context_slots']==int((actual_native==aa['target_AP']).sum())
            assert q['no_unplanned_context_or_donor_switch'] and q['no_pool_or_outer_driven_reordering']
            assert q['failed_quota_or_either_pool_blocks_both_new_arms']
            assert bool(sr.iloc[0].paired_qualified)==qualified
            comp=csv(folder/'quota_completion.csv');same(comp.requested,t['quotas'])
            same(comp.accepted,np.bincount(aa['target_AP'],minlength=len(t['quotas'])))
            for path,digest in js(folder/'generated_output_hashes.json').items():assert V.A.core.sha(track(folder/path))==digest
            checks.append(dict(fold=fold,seed=seed,qualified=qualified,requested=len(primary),accepted=len(selected),
                accepted_primary=int((accepted_stage==0).sum()),accepted_fallback=int((accepted_stage==1).sum()),
                all_recorded_AP_domain_transition_mapping_checks_verified=True,
                all_slot_stage_noise_banks_and_first_joint_acceptance_verified=True,
                both_arms_actual_resolved_contexts_exact=True,no_G_forward_by_audit=True))
        print(f'V2 independent audit verified fold {fold} static screening and two-stage resolution.',flush=True)
    assert len(checks)==9 and complete['paired_qualified']==sum(c['qualified'] for c in checks)
    assert all(V.A.core.sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,GAN_forward_calls_by_audit=0,
        GAN_forward_replayed=False,independent_static_screening_and_transition_decisions_verified=True,
        no_new_thresholds_or_donor_reassignment=True,all_predeclared_noise_stage_order_and_first_acceptance_verified=True,
        all_actual_contexts_and_slot_AP_quotas_shared_between_arms=True,
        all_failed_pools_blocked_for_downstream=True,all9_planned_seed_pairs_reported=True,
        continuous_diagnostic_max_abs_error=V.DIAGNOSTIC_MAX_ERROR,continuous_diagnostic_tolerance=1e-12,
        actual_values_noise_plans_and_all_decision_bits_exact=True,no_outer_or_test_numeric_parse=True,
        sources_unchanged=True,static_checks=static_checks,generation_checks=checks,
        source_sha256=SOURCES,auditor_script_sha256=V.A.core.sha(__file__))
    (RUN/'generation_integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','static_checks')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    with threadpool_limits(4):run()
